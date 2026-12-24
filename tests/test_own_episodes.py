"""Upload route for our own episodes: who may call it, what ends up in the feed."""
import os
import shutil
import threading
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.infra.database import get_db_connection
from tests.test_own_show import seed_regular_shows, use_fresh_data_dir

KEY = "k" * 64
AUTH = {"Authorization": f"Bearer {KEY}"}
HOME = "https://pods.akeslo.home"
GUID = "markets-2026-12-17-am"
URL = "/api/own-episodes"


@pytest.fixture
def probe(monkeypatch):
    """Stand-in for ffprobe: our fake audio starts with MP3, all else is refused."""
    from app.core import own_show

    def fake(path):
        if not Path(path).read_bytes().startswith(b"MP3"):
            raise own_show.BadUpload("not an MP3 file")
        return 588.4

    monkeypatch.setattr(own_show, "probe_mp3", fake)


@pytest.fixture
def home(tmp_path, monkeypatch, probe):
    use_fresh_data_dir(monkeypatch, tmp_path)
    monkeypatch.setattr(settings, "OWN_EPISODE_KEY", KEY)
    from app.main import app

    return TestClient(app, base_url=HOME)


def fields(**changes):
    return {"guid": GUID, "title": "Thursday morning", "pub_date": "2026-12-17T05:40:00-05:00",
            "notes": "<p>Hello</p>", "script": "Good morning.", **changes}


def post(client, audio=b"MP3 one", headers=AUTH, **changes):
    files = {"audio": ("a.mp3", audio, "audio/mpeg")} if audio is not None else {"x": ("", b"")}
    return client.post(URL, data=fields(**changes), files=files, headers=headers, follow_redirects=False)


def state(client, guid=GUID):
    return client.get(f"{URL}/{guid}", headers=AUTH).json()


def feed_path():
    return Path(settings.FEEDS_DIR) / "markets-briefing.xml"


def feed_items():
    return ET.parse(feed_path()).getroot().findall("channel/item")


def audio_file(item):
    url = item.find("enclosure").get("url")
    prefix = "https://pods.example/audio/"
    assert url.startswith(prefix + "markets-briefing/")
    return Path(settings.PODCASTS_DIR) / url[len(prefix):]


def rows():
    with get_db_connection() as conn:
        return conn.execute("SELECT COUNT(*) FROM subscriptions").fetchone()[0]


# --- who may call it --------------------------------------------------------

def test_refuses_without_key(home):
    assert post(home, headers={}).status_code == 401
    assert home.get(f"{URL}/{GUID}").status_code == 401
    assert rows() == 0


@pytest.mark.parametrize("value", ["Bearer wrong", f"Basic {KEY}", KEY, "Bearer ", "Bearer \xe9"])
def test_refuses_wrong_key(home, value):
    assert post(home, headers={"Authorization": value.encode("latin-1")}).status_code == 401
    assert rows() == 0


@pytest.mark.parametrize("key", [None, "", "  "])
def test_no_key_configured_is_503(home, monkeypatch, key):
    monkeypatch.setattr(settings, "OWN_EPISODE_KEY", key)
    assert post(home).status_code == 503
    assert post(home, headers={"Authorization": "Bearer "}).status_code == 503


@pytest.mark.parametrize("host", ["pods.akeslo.com", "pods.akeslo.home.evil.example", "testserver", "10.99.2.2:8000"])
def test_refuses_public_host(home, host):
    assert post(home, headers={**AUTH, "Host": host}).status_code == 404
    assert rows() == 0


def test_forwarded_host_is_not_believed(home):
    headers = {**AUTH, "Host": "pods.akeslo.com", "X-Forwarded-Host": "pods.akeslo.home"}
    assert post(home, headers=headers).status_code == 404


@pytest.mark.parametrize("address", ["203.0.113.9", ""])
def test_refuses_cloudflare_header(home, address):
    assert post(home, headers={**AUTH, "CF-Connecting-IP": address}).status_code == 404
    assert rows() == 0


@pytest.mark.parametrize("method,path", [("GET", f"{URL}/{GUID}"), ("DELETE", URL), ("POST", URL + "/"), ("GET", URL)])
def test_public_address_sees_nothing_at_all(home, method, path):
    response = home.request(method, path, headers={**AUTH, "Host": "pods.akeslo.com"}, follow_redirects=False)
    assert response.status_code == 404


async def send_endless_upload(host):
    """Below TestClient, which reads the whole body first. Returns the status
    and how many 1 MB pieces the app took."""
    from app.main import app

    taken, sent = 0, []

    async def receive():
        nonlocal taken
        taken += 1
        head = b'--b\r\nContent-Disposition: form-data; name="audio"; filename="a.mp3"\r\n\r\n' if taken == 1 else b""
        return {"type": "http.request", "body": head + b"x" * (1024 * 1024), "more_body": taken < 200}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "path": URL,
             "raw_path": URL.encode(), "root_path": "", "scheme": "https", "query_string": b"",
             "client": ("10.0.0.1", 1), "server": ("x", 443),
             "headers": [(b"host", host), (b"authorization", AUTH["Authorization"].encode()),
                         (b"content-type", b"multipart/form-data; boundary=b")]}
    await app(scope, receive, send)
    return sent[0]["status"], taken


async def test_address_is_checked_before_key_and_body(home, monkeypatch):
    monkeypatch.setattr(settings, "OWN_EPISODE_KEY", None)
    assert await send_endless_upload(b"pods.akeslo.com") == (404, 0)


def test_works_when_the_site_login_is_on(home):
    with get_db_connection() as conn:
        conn.execute("UPDATE app_settings SET auth_enabled = 1")
        conn.commit()
    assert post(home).status_code == 202
    assert state(home)["state"] == "ready"
    # Only these paths skip the login.
    assert home.get("/api/subscriptions", headers=AUTH, follow_redirects=False).status_code == 302


# --- what it accepts --------------------------------------------------------

@pytest.mark.parametrize("guid", ["", "other", "markets-2026-12-17-noon", "markets-2026-12-17-am-r12",
                                  "markets-2026-12-17-am\n", "../markets-2026-12-17-am",
                                  "markets-٢026-12-17-am", "podcast-ep1", "podcast-ocean-ep",
                                  "podcast-ocean-salt-ep1x", "podcast-Ocean-salt-ep1",
                                  "podcast-ocean-salt-ep1-2"])
def test_refuses_bad_guid(home, guid):
    assert post(home, guid=guid).status_code == 422
    assert rows() == 0


@pytest.mark.parametrize("slot", ["am", "mid", "pm", "week", "ahead", "mid-r2"])
def test_accepts_every_slot(home, slot):
    guid = f"markets-2026-12-17-{slot}"
    assert post(home, guid=guid).status_code == 202
    assert state(home, guid)["state"] == "ready"


@pytest.mark.parametrize("guid", ["podcast-ocean-salt-ep1", "podcast-x-ep0", "podcast-a-b-c-ep12",
                                  "podcast-ep-ep1", "podcast-2026-ep9"])
def test_accepts_podcast_guids(home, guid):
    assert post(home, guid=guid).status_code == 202
    status = state(home, guid)
    assert status["state"] == "ready"
    assert status["in_feed"] is True


def test_podcast_episode_lands_in_the_show_feed(home):
    assert post(home, guid="podcast-ocean-salt-ep1", title="Ocean salt",
                notes="<p>Salt.</p>", script="Sea salt.").status_code == 202
    (item,) = ET.parse(feed_path().with_name("hermit-podcasts.xml")).findall("channel/item")
    assert item.find("guid").text == "podcast-ocean-salt-ep1"
    assert item.find("title").text == "Ocean salt"


@pytest.mark.parametrize("change", [{"title": " "}, {"script": ""}, {"pub_date": "soon"},
                                    {"pub_date": "2026-12-17T05:40:00"}, {"pub_date": "0001-01-01T00:00:00+10:00"}])
def test_refuses_bad_fields(home, change):
    assert post(home, **change).status_code == 422


def test_refuses_empty_audio_instead_of_changing_the_voice(home):
    assert post(home, audio=b"").status_code == 422


def test_refuses_a_body_that_is_not_a_form(home):
    assert home.post(URL, json=fields(), headers=AUTH).status_code == 422
    assert home.post(URL, content=b"junk", headers={**AUTH, "Content-Type": "multipart/form-data"}).status_code == 422


def test_refuses_large_file(home, monkeypatch):
    from app.api import own_episodes

    monkeypatch.setattr(own_episodes, "MAX_AUDIO_BYTES", 1000)
    assert post(home, audio=b"MP3" + b"x" * 998).status_code == 413
    assert post(home, audio=b"MP3" + b"x" * 997).status_code == 202


async def test_large_file_is_stopped_while_it_arrives(home):
    status, taken = await send_endless_upload(b"pods.akeslo.home")
    assert status == 413
    assert taken < 50


# --- what comes out ---------------------------------------------------------

def test_upload_lands_in_show_feed_with_audio(home):
    response = post(home)
    assert response.status_code == 202
    assert response.json() == {"guid": GUID, "state": "saving"}
    assert state(home) == {"guid": GUID, "state": "ready", "voice": "upload", "seconds": 588, "in_feed": True}

    (item,) = feed_items()
    assert item.find("title").text == "Thursday morning"
    assert item.find("guid").text == GUID
    assert item.find("pubDate").text.startswith("Thu, 17 Dec 2026 05:40:00")
    assert item.find("description").text == "<p>Hello</p>"
    assert audio_file(item).read_bytes() == b"MP3 one"
    assert item.find("enclosure").get("length") == str(len(b"MP3 one"))
    assert os.listdir(os.path.join(settings.DATA_DIR, "own-incoming")) == []


def test_stays_out_of_the_main_feed(home):
    seed_regular_shows()
    post(home)
    unified = (Path(settings.FEEDS_DIR) / "unified.xml").read_text()
    assert GUID not in unified and "v1" in unified


def test_same_guid_twice_is_one_item_with_new_audio(home):
    post(home)
    first = audio_file(feed_items()[0])
    post(home, audio=b"MP3 number two", title="Corrected")

    (item,) = feed_items()
    assert item.find("title").text == "Corrected"
    assert audio_file(item).read_bytes() == b"MP3 number two"
    assert item.find("enclosure").get("length") == "14"
    # A phone that read the feed a second ago can still fetch what it was told.
    assert first.exists() and first != audio_file(item)

    post(home, audio=b"MP3 three")
    assert not first.exists()


def test_two_uploads_of_one_guid_at_once(home):
    threads = [threading.Thread(target=post, args=(home,), kwargs={"audio": b"MP3 %d" % i}) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    (item,) = feed_items()
    assert state(home)["state"] == "ready" and state(home)["in_feed"]
    assert item.find("enclosure").get("length") == str(audio_file(item).stat().st_size)
    with get_db_connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM subscriptions").fetchone()[0] == 1


def test_a_slow_older_upload_does_not_replace_a_newer_one(home):
    from app.core import own_show

    incoming = own_show.incoming_dir()
    paths = [os.path.join(incoming, n) for n in ("old.mp3", "new.mp3")]
    for path in paths:
        Path(path).write_bytes(b"MP3 " + os.path.basename(path).encode())
    older = own_show.begin_upload(GUID, "upload")
    newer = own_show.begin_upload(GUID, "upload")
    args = ("2026-12-17T10:40:00+00:00", "", "Hi.")

    own_show.save_own_episode(GUID, "New", *args, paths[1], upload_id=newer)
    own_show.save_own_episode(GUID, "Old", *args, paths[0], upload_id=older)

    (item,) = feed_items()
    assert item.find("title").text == "New"
    assert audio_file(item).read_bytes() == b"MP3 new.mp3"
    assert state(home)["state"] == "ready"


def test_missing_audio_uses_amy(home, monkeypatch):
    from app.core import own_show
    from app.core.ai_services import AdDetector

    with get_db_connection() as conn:
        conn.execute("UPDATE app_settings SET piper_model = 'en_GB-cori-high.onnx'")
        conn.commit()
    spoken = []

    async def ensure(self, model):
        spoken.append(model)

    class Done:
        returncode = 0

        async def communicate(self, input=None):
            spoken.append(input.decode())
            return b"", b""

    async def run(*command, **kwargs):
        spoken.append(command[command.index("--model") + 1])
        Path(kwargs["env"]["TTS_OUTPUT_PATH"]).write_bytes(b"WAV")
        return Done()

    def to_mp3(wav, mp3):
        assert Path(wav).read_bytes() == b"WAV"
        Path(mp3).write_bytes(b"MP3 amy")

    monkeypatch.setattr(AdDetector, "_ensure_piper_model", ensure)
    monkeypatch.setattr("app.core.ai_services.asyncio.create_subprocess_exec", run)
    monkeypatch.setattr(own_show, "wav_to_mp3", to_mp3)

    assert post(home, audio=None, script="Good morning.").status_code == 202

    assert spoken == ["en_US-amy-medium.onnx", "en_US-amy-medium.onnx", "Good morning."]
    assert state(home) == {"guid": GUID, "state": "ready", "voice": "piper", "seconds": 588, "in_feed": True}
    assert audio_file(feed_items()[0]).read_bytes() == b"MP3 amy"
    assert os.listdir(own_show.incoming_dir()) == []


def test_not_mp3_fails_and_keeps_old_episode(home):
    post(home)
    before = feed_path().read_bytes()

    assert post(home, audio=b"RIFF not mp3", title="Broken").status_code == 202

    assert state(home) == {"guid": GUID, "state": "failed", "voice": "upload", "seconds": None, "in_feed": True}
    assert feed_path().read_bytes() == before
    assert audio_file(feed_items()[0]).read_bytes() == b"MP3 one"


def test_unknown_episode_is_404(home):
    assert home.get(f"{URL}/{GUID}", headers=AUTH).status_code == 404


def test_operator_can_delete_and_it_leaves_the_feed(home):
    post(home)
    with get_db_connection() as conn:
        ep = conn.execute("SELECT id FROM episodes").fetchone()[0]
    assert home.delete(f"/api/episodes/{ep}", headers={"Origin": HOME}).status_code == 200
    assert feed_items() == []
    assert state(home)["in_feed"] is False
    post(home)
    assert state(home)["in_feed"] is True


def test_restart_marks_a_half_saved_upload_failed(home):
    from app.core import own_show

    own_show.begin_upload(GUID, "upload")
    leftover = Path(own_show.incoming_dir()) / "half.mp3"
    leftover.write_bytes(b"x")
    assert state(home)["state"] == "saving"

    own_show.recover_uploads()

    assert state(home)["state"] == "failed"
    assert not leftover.exists()


# --- the feed file ----------------------------------------------------------

def test_feed_write_is_atomic(home, monkeypatch):
    from app.core import rss_gen

    seed_regular_shows()
    post(home)
    unified = Path(settings.FEEDS_DIR) / "unified.xml"
    before = feed_path().read_bytes(), unified.read_bytes()

    def broken(*args, **kwargs):
        raise OSError("disk full")

    gen = rss_gen.RSSGenerator()
    with monkeypatch.context() as patch:
        patch.setattr(rss_gen.os, "replace", broken)
        with pytest.raises(OSError):
            gen.generate_feed(gen.sub_repo.get_by_slug("markets-briefing").id)
        with pytest.raises(OSError):
            gen.generate_unified_feed()

    assert (feed_path().read_bytes(), unified.read_bytes()) == before
    assert not [n for n in os.listdir(unified.parent) if n.endswith(".tmp")]


def test_feed_is_never_half_written_for_a_reader(home):
    """Readers hammer the file while it is rewritten."""
    from app.core.rss_gen import RSSGenerator

    post(home, notes="<p>" + "word " * 20000 + "</p>")
    gen = RSSGenerator()
    sub_id = gen.sub_repo.get_by_slug("markets-briefing").id
    stop, bad = threading.Event(), []

    def read():
        while not stop.is_set():
            try:
                ET.parse(feed_path())
            except Exception as e:  # noqa: BLE001
                bad.append(e)
                return

    reader = threading.Thread(target=read)
    reader.start()
    for _ in range(30):
        gen.generate_feed(sub_id)
    stop.set()
    reader.join()
    assert not bad


# --- notes ------------------------------------------------------------------

def test_script_tag_in_notes_is_removed(home):
    post(home, notes='<p onclick="x()">Hi<script>alert(1)</script></p><img src=x onerror=y>')
    assert feed_items()[0].find("description").text == "<p>Hi</p>"


@pytest.mark.parametrize("dirty,clean", [
    ('<ul><li>A<li>B</ul>', '<ul><li>A</li><li>B</li></ul>'),
    ('<a href="https://x.example/?a=1&amp;b=2">x</a>', '<a href="https://x.example/?a=1&amp;b=2">x</a>'),
    ('<a href="http://x.example">x</a>', 'x'),
    ('<a href="javascript:alert(1)">x</a>', 'x'),
    ('<a href=" https://x.example">x</a>', 'x'),
    ('<a href="https://">x</a>', 'x'),
    ('<a href="https://[bad">x</a>', 'x'),
    ('<a href=\'https://x.example/"onmouseover=1\'>x</a>', '<a href="https://x.example/&quot;onmouseover=1">x</a>'),
    ('&lt;script&gt;alert(1)&lt;/script&gt;', '&lt;script&gt;alert(1)&lt;/script&gt;'),
    ('one<br>two<br/>three', 'one<br>two<br>three'),
    ('<b>bold</b> <style>p{}</style>text</p>', 'bold text'),
    ('<p>a ]]> b <![CDATA[ c</p>', None),
    ('<scr<script>x</script>ipt>', None),
    ('a\x0bb\x00c', 'abc'),
])
def test_notes_allow_list(dirty, clean):
    from app.core.own_show import clean_notes

    out = clean_notes(dirty)
    if clean is not None:
        assert out == clean
    assert "<script" not in out and "]]>" not in out and "<![" not in out
    assert clean_notes(out) == out


def test_notes_reach_the_feeds_as_html_and_as_text(home):
    link = "https://x.example/a?utm_source=rss&amp;id=7#part"
    notes = (f'<p>Main story</p>\n<ul>\n<li>Rates held, <a href="{link}">CNBC</a></li>\n'
             '<li>Oil fell<br>again</li>\n</ul>\n<p>Sources &amp; more</p>')
    post(home, notes=notes)
    with get_db_connection() as conn:
        conn.execute("UPDATE subscriptions SET in_unified = 1")
        conn.commit()
    from app.core.rss_gen import RSSGenerator

    main = ET.parse(RSSGenerator().generate_unified_feed()).getroot().findall("channel/item")
    for (item,) in (feed_items(), main):
        assert item.find("description").text == notes
        assert item.find("{http://purl.org/rss/1.0/modules/content/}encoded").text == notes
        assert item.find("{http://www.itunes.com/dtds/podcast-1.0.dtd}summary").text == (
            "Main story\n\n"
            "- Rates held, CNBC (https://x.example/a?utm_source=rss&id=7#part)\n"
            "- Oil fell\nagain\n\n"
            "Sources & more")


def test_text_notes_do_not_repeat_a_bare_link():
    from app.core.own_show import notes_to_text

    assert notes_to_text('<a href="https://x.example">https://x.example</a>') == "https://x.example"


@pytest.mark.parametrize("sent,shown,utc", [
    ("2026-12-17T05:40:00-05:00", "Thu, 17 Dec 2026 05:40:00 -0500", "2026-12-17T10:40:00+00:00"),
    ("2026-07-16T20:00:00-04:00", "Thu, 16 Jul 2026 20:00:00 -0400", "2026-07-17T00:00:00+00:00"),
])
def test_pub_date_keeps_its_offset_and_instant(home, sent, shown, utc):
    from datetime import datetime
    from email.utils import parsedate_to_datetime

    post(home, pub_date=sent)
    text = feed_items()[0].find("pubDate").text
    assert text == shown
    assert parsedate_to_datetime(text) == datetime.fromisoformat(utc)


def test_awkward_text_cannot_break_the_feeds(home):
    post(home, title="A & B ]]]]>> <![CD<![CDATA[ATA[ \x07 <b>", notes="<p>a ]]> b &lt;![CDATA[ c \x0b</p>")
    with get_db_connection() as conn:
        conn.execute("UPDATE subscriptions SET in_unified = 1")
        conn.commit()
    from app.core.rss_gen import RSSGenerator

    ET.parse(RSSGenerator().generate_unified_feed())
    assert feed_items()[0].find("title").text.startswith("A & B")


# --- real audio -------------------------------------------------------------

@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg")
def test_real_probe_and_conversion(tmp_path):
    import subprocess

    from app.core.own_show import BadUpload, probe_mp3, wav_to_mp3

    wav, mp3 = str(tmp_path / "a.wav"), str(tmp_path / "a.mp3")
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=3", wav], check=True)
    wav_to_mp3(wav, mp3)
    assert 2.9 < probe_mp3(mp3) < 3.2

    playlist = b"#EXTM3U\n#EXT-X-TARGETDURATION:3\n#EXTINF:3,\n" + mp3.encode() + b"\n#EXT-X-ENDLIST\n"
    for name, content in (("wav", Path(wav).read_bytes()), ("text", b"hello " * 500), ("list", playlist),
                          ("junk", bytes(range(256)) * 400)):
        fake = tmp_path / f"{name}.mp3"
        fake.write_bytes(content)
        with pytest.raises(BadUpload):
            probe_mp3(str(fake))


def test_custom_promotion_and_live_feeds(home):
    first = 'podcast-gardens-ep1'
    assert post(home,guid=first).status_code == 202
    def ids(slug):
        return {x.text for x in ET.parse(feed_path().with_name(slug+'.xml')).findall('channel/item/guid')}
    assert ids('hermit-podcasts') == {first}
    second = 'podcast-gardens-ep2'
    assert post(home,guid=second).status_code == 202
    assert ids('series-gardens') == {first,second}
    assert ids('hermit-podcasts') == set()
    assert ids('unified') == {first,second}
    assert state(home,first)['in_feed']
    assert post(home,guid=first).status_code == 202
    assert ids('series-gardens') == {first,second}


def test_named_series_first_episode(home):
    assert post(home,guid="podcast-abc-ep1",series_title="ABC").status_code == 202
    path = feed_path().with_name("series-abc.xml")
    assert ET.parse(path).findtext("channel/title") == "ABC"
    path.write_text("stale")
    assert "podcast-abc-ep1" in home.get("/feeds/series-abc.xml").text


def test_database_refresh_preserves_credentials(home):
    from app.infra.database import get_db_connection, ensure_global_feed_token
    guid = "podcast-audio-ep1"
    post(home,guid=guid)
    with get_db_connection() as c:
        c.execute("UPDATE app_settings SET enable_feed_auth=1,auth_enabled=0")
        c.execute("UPDATE episodes SET title='Updated' WHERE guid=?",(guid,))
        c.commit()
    token = ensure_global_feed_token()
    for path in ["/feed/unified","/feeds/hermit-podcasts.xml"]:
        r = home.get(path,params={"auth":token})
        assert "Updated" in r.text
        assert "auth="+token in ET.fromstring(r.text).find("channel/item/enclosure").get("url")
        assert home.get(path).status_code == 401


def test_old_links_survive_series_move_and_feed_toggle(home):
    from app.infra.database import get_db_connection
    from app.core import own_show
    guid = "podcast-serial-ep1"
    post(home,guid=guid)
    old = ET.parse(feed_path().with_name("hermit-podcasts.xml")).find("channel/item/enclosure").get("url")
    post(home,guid="podcast-serial-ep2")
    with get_db_connection() as conn:
        sid = conn.execute("SELECT id FROM subscriptions WHERE slug='series-serial'").fetchone()[0]
    assert home.get(old.removeprefix("https://pods.example")).content == b"MP3 one"
    assert home.get(f"/subscriptions/{sid}/art.png").content.startswith(bytes.fromhex("89504e47"))
    page = home.get(f"/subscriptions/{sid}")
    assert 'Publishing settings' in page.text
    assert home.post(f"/subscriptions/{sid}/publishing",headers={"Origin":HOME},data={"retention_days":30},follow_redirects=False).status_code == 303
    assert guid not in home.get("/feed/unified").text
    assert guid in home.get("/feeds/series-serial.xml").text
    own_show.delete_own_episode(guid)
    assert guid not in home.get("/feeds/series-serial.xml").text
