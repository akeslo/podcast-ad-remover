"""The cover must load from the public address, and an episode can be deleted by hand.

On the public address only the feed and audio paths skip the site login, so the
cover is served next to the audio and needs the same feed token.
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from app.core import own_show
from app.core.config import settings
from app.core.rss_gen import RSSGenerator
from app.infra.database import ensure_global_feed_token, get_db_connection
from app.web.router import _inject_enclosure_credential
from tests.test_own_episodes import GUID, home, post, probe, state  # noqa: F401
from tests.test_own_show import COVER_URL, ITUNES, data, seed_regular_shows  # noqa: F401

SHIPPED = Path("app/web/static/markets-briefing.png")
SLUG = "markets-briefing"


def sql(statement, *values):
    with get_db_connection() as conn:
        rows = conn.execute(statement, values).fetchall()
        conn.commit()
        return rows


def cover():
    return Path(settings.PODCASTS_DIR) / SLUG / "cover.png"


def feed(name=SLUG):
    return Path(settings.FEEDS_DIR) / f"{name}.xml"


def test_cover_is_copied_next_to_the_audio_and_again_when_missing(data):
    for _ in range(2):
        own_show.ensure_own_show()
        assert cover().read_bytes() == SHIPPED.read_bytes()
        cover().unlink()


def test_startup_moves_an_existing_show_to_the_new_cover(data):
    sub = own_show.ensure_own_show()
    cover().unlink()
    sql("UPDATE subscriptions SET in_unified = 1, image_url = 'https://pods.example/static/markets-briefing.png'")

    own_show.on_startup()

    (row,) = sql("SELECT id, image_url, in_unified FROM subscriptions")
    assert (row["id"], row["image_url"], row["in_unified"]) == (sub.id, COVER_URL, 1)
    assert cover().exists()


def test_startup_does_not_create_the_show(data):
    own_show.on_startup()
    assert sql("SELECT * FROM subscriptions") == []


def test_feed_cover_loads_with_the_token_the_feed_was_read_with(home):
    post(home)
    sql("UPDATE app_settings SET enable_feed_auth = 1, auth_enabled = 0")
    token = ensure_global_feed_token()

    xml = home.get(f"/feeds/{SLUG}.xml?auth={token}").text
    url = ET.fromstring(xml).find(f"channel/{ITUNES}image").get("href")
    assert url == f"{COVER_URL}?auth={token}"

    path = url.removeprefix("https://pods.example")
    image = home.get(path)
    assert (image.status_code, image.headers["content-type"]) == (200, "image/png")
    assert image.content == SHIPPED.read_bytes()
    assert home.get(path.split("?")[0]).status_code == 401


@pytest.mark.parametrize("href", [
    "https://a.example/i.png",
    "https://a.example/audio/i.png",
    "https://pods.example.evil.example/audio/i.png",
    "https://pods.example@evil.example/audio/i.png",
    "http://pods.example/audio/i.png",
    "https://pods.example/static/unified_feed_cover.png",
    "https://evil.example/?u=https://pods.example/audio/i.png",
])
def test_token_never_goes_to_another_image(data, href):
    xml = f'<rss><itunes:image href="{href}" /></rss>'
    assert _inject_enclosure_credential(xml, "SECRET") == xml


def test_token_is_added_to_our_own_image_in_both_feeds(data):
    seed_regular_shows()
    sub = own_show.ensure_own_show()
    sql("UPDATE subscriptions SET in_unified = 1 WHERE id = ?", sub.id)
    sql("INSERT INTO episodes (subscription_id, guid, title, original_url, status, local_filename)"
        " VALUES (?, ?, 't', 'own://x', 'completed', ?)", sub.id, GUID, str(cover().with_name("a.mp3")))
    gen = RSSGenerator()
    for path in (gen.generate_feed(sub.id), gen.generate_unified_feed()):
        out = _inject_enclosure_credential(Path(path).read_text(), "SECRET")
        assert f'<itunes:image href="{COVER_URL}?auth=SECRET"' in out
    assert 'href="https://a.example/i.png"' in out
    assert 'unified_feed_cover.png"' in out


# --- python -m app.core.own_show delete <guid> -------------------------------

def test_delete_removes_every_trace_of_one_episode(home):
    other = "markets-2026-12-17-pm"
    post(home)
    post(home, guid=other)
    sql("UPDATE subscriptions SET in_unified = 1")
    RSSGenerator().generate_unified_feed()
    assert GUID in feed("unified").read_text()

    assert own_show.main(["delete", GUID]) == 0

    assert [r["guid"] for r in sql("SELECT guid FROM episodes")] == [other]
    assert [r["guid"] for r in sql("SELECT guid FROM own_uploads")] == [other]
    assert not (cover().parent / GUID).exists()
    assert (cover().parent / other).exists() and cover().exists()
    for name in (SLUG, "unified"):
        assert GUID not in feed(name).read_text() and other in feed(name).read_text()

    post(home)
    assert state(home)["in_feed"] is True


@pytest.mark.parametrize("guid", ["g4", "g2", "markets-2026-01-01-am", "", "..", "../news-views"])
def test_delete_refuses_what_is_not_in_our_show(home, guid, capsys):
    seed_regular_shows()
    post(home)
    folder = Path(settings.PODCASTS_DIR) / "news-views" / "g2"
    folder.mkdir(parents=True)
    before = sql("SELECT COUNT(*) FROM episodes")[0][0]

    assert own_show.main(["delete", guid]) == 1

    assert "not an episode of our show" in capsys.readouterr().err
    assert sql("SELECT COUNT(*) FROM episodes")[0][0] == before
    assert folder.exists() and (cover().parent / GUID).exists()


def test_delete_waits_for_an_upload_that_is_still_saving(home, capsys):
    """Otherwise the upload would put the episode straight back."""
    post(home)
    own_show.begin_upload(GUID, "upload")
    assert own_show.main(["delete", GUID]) == 1
    assert "still being saved" in capsys.readouterr().err
    assert state(home)["in_feed"] is True


def test_delete_without_a_show_creates_nothing(data):
    assert own_show.main(["delete", GUID]) == 1
    assert sql("SELECT * FROM subscriptions") == []


def test_delete_runs_as_a_command(home):
    import os
    import subprocess
    import sys

    post(home)
    done = subprocess.run([sys.executable, "-m", "app.core.own_show", "delete", GUID],
                          env={**os.environ, "DATA_DIR": settings.DATA_DIR}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert GUID in done.stdout
    assert GUID not in feed().read_text()
    assert COVER_URL in feed().read_text()


def test_browser_cover_uses_static_art(data, client):
    sub = own_show.ensure_own_show()
    for path in ("/", f"/subscriptions/{sub.id}"):
        page = client.get(path)
        assert page.status_code == 200
        assert 'src="/static/markets-briefing.png"' in page.text
        assert '/audio/markets-briefing/cover.png' not in page.text
