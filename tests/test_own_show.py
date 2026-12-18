"""The show we publish ourselves (source_type 'own').

Nothing that checks feeds, removes ads, retries or recovers may touch it, and
adding it must not change one byte of any other feed.
"""
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from app.core.config import settings
from app.infra.database import get_db_connection, init_db

SAME_ORIGIN = {"Origin": "http://testserver"}
FIXTURES = Path(__file__).parent / "fixtures"
COVER_URL = "https://pods.example/audio/markets-briefing/cover.png"
ITUNES = "{http://www.itunes.com/dtds/podcast-1.0.dtd}"


def use_fresh_data_dir(monkeypatch, path):
    """A database and feed folder of its own, so other tests cannot leak in."""
    monkeypatch.setattr(settings, "DATA_DIR", str(path))
    for folder in (os.path.dirname(settings.DB_PATH), settings.PODCASTS_DIR,
                   settings.FEEDS_DIR, settings.MODELS_DIR):
        os.makedirs(folder, exist_ok=True)
    init_db()
    with get_db_connection() as conn:
        conn.execute("UPDATE app_settings SET app_external_url = 'https://pods.example'")
        conn.commit()


def seed_regular_shows():
    """One RSS show and one YouTube show, with awkward text on purpose."""
    with get_db_connection() as conn:
        conn.execute(
            "INSERT INTO subscriptions (id, feed_url, title, slug, description, image_url, source_type)"
            " VALUES (1, 'https://a.example/feed?x=1&y=2', 'News & Views', 'news-views',"
            " 'About <b>news</b>', 'https://a.example/i.png', 'rss')")
        conn.execute(
            "INSERT INTO subscriptions (id, feed_url, title, slug, source_type)"
            " VALUES (2, 'https://youtube.example/c', 'Clips', 'clips', 'youtube')")
        rows = [
            (1, "g/1 a", "First &amp; <one>", "2026-12-10 10:00:00", 61, 1000,
             "bad ]]> end &amp; <b>x</b>", None, 0, "completed"),
            (1, "g2", "Second", "2026-12-11 10:00:00.123456", 0, 0, None, None, 0, "completed"),
            (1, "g3", "Summed up", "2026-12-12T10:00:00", 5, 7, "plain",
             "This episode includes “quotes”", 0, "completed"),
            (1, "g4", "Waiting", "2026-12-13 10:00:00", 5, 7, "plain", None, 0, "pending"),
            (2, "v1", "Video", "2026-12-11 12:00:00", 90, 5000, "line\nline", None, 1, "completed"),
        ]
        for sub_id, guid, title, pub, secs, size, desc, summary, video, status in rows:
            slug = "news-views" if sub_id == 1 else "clips"
            name = "processed.mp4" if video else "processed.mp3"
            conn.execute(
                "INSERT INTO episodes (subscription_id, guid, title, pub_date, original_url, duration,"
                " file_size, description, ai_summary, is_video, status, local_filename)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (sub_id, guid, title, pub, "https://a.example/" + guid.replace(" ", ""), secs, size,
                 desc, summary, video, status,
                 os.path.join(settings.PODCASTS_DIR, slug, guid.replace("/", "_").replace(" ", "_"), name)))
        conn.commit()


@pytest.fixture
def data(tmp_path, monkeypatch):
    use_fresh_data_dir(monkeypatch, tmp_path)


def add_own_episode(sub_id, guid="markets-2026-12-17-am", status="completed", pub="2026-12-17 10:30:00"):
    with get_db_connection() as conn:
        cur = conn.execute(
            "INSERT INTO episodes (subscription_id, guid, title, pub_date, original_url, duration,"
            " description, status, file_size, local_filename, processed_at)"
            " VALUES (?, ?, 'Thursday morning', ?, 'own://x', 60, '<p>Notes</p>', ?, 10, ?, CURRENT_TIMESTAMP)",
            (sub_id, guid, pub, status,
             os.path.join(settings.PODCASTS_DIR, "markets-briefing", guid, "a.mp3")))
        conn.commit()
        return cur.lastrowid


def status_of(episode_id):
    with get_db_connection() as conn:
        return conn.execute("SELECT status FROM episodes WHERE id = ?", (episode_id,)).fetchone()[0]


def own_show():
    from app.core.own_show import ensure_own_show
    return ensure_own_show()


def test_ensure_own_show_is_idempotent(data):
    from app.core.own_show import OWN_FEED_URL

    first, second = own_show(), own_show()

    assert first.id == second.id
    assert first.feed_url == OWN_FEED_URL == "own://markets-briefing"
    assert (first.title, first.slug, first.source_type) == ("Markets Briefing", "markets-briefing", "own")
    assert first.retention_limit == 75
    assert first.in_unified is False
    assert first.image_url == COVER_URL
    with get_db_connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM subscriptions").fetchone()[0] == 1


def test_ensure_own_show_keeps_a_later_yes_to_the_main_feed(data):
    sub = own_show()
    with get_db_connection() as conn:
        conn.execute("UPDATE subscriptions SET in_unified = 1 WHERE id = ?", (sub.id,))
        conn.commit()
    assert own_show().in_unified is True


def test_cover_image_is_shipped():
    path = Path("app/web/static/markets-briefing.png")
    head = path.read_bytes()[:26]
    assert head[:8] == b"\x89PNG\r\n\x1a\n"
    assert int.from_bytes(head[16:20], "big") == int.from_bytes(head[20:24], "big") == 1400


async def test_hourly_check_skips_own(data, monkeypatch):
    from app.core.feed import FeedManager
    from app.core.processor import Processor

    seed_regular_shows()
    sub = own_show()
    with get_db_connection() as conn:
        conn.execute("DELETE FROM subscriptions WHERE source_type = 'youtube'")
        conn.commit()
    asked = []
    monkeypatch.setattr(FeedManager, "parse_episodes", lambda url: asked.append(url) or [])

    await Processor().check_feeds()
    await Processor().check_feeds(subscription_id=sub.id)

    assert asked == ["https://a.example/feed?x=1&y=2"]


@pytest.mark.parametrize("path", [
    "/api/subscriptions/{sub}/check",
    "/subscriptions/{sub}/settings",
    "/api/episodes/{ep}/process",
    "/api/episodes/{ep}/reprocess",
    "/episodes/{ep}/download",
    "/admin/queue/retry/{ep}",
])
def test_process_check_and_reprocess_refuse_own(data, client, path):
    sub = own_show()
    ep = add_own_episode(sub.id)

    response = client.post(path.format(sub=sub.id, ep=ep), headers=SAME_ORIGIN, follow_redirects=False)

    assert response.status_code == 409, response.text
    assert status_of(ep) == "completed"
    with get_db_connection() as conn:
        row = conn.execute("SELECT guid, is_manual_download FROM episodes WHERE id = ?", (ep,)).fetchone()
        limit = conn.execute("SELECT retention_limit FROM subscriptions WHERE id = ?", (sub.id,)).fetchone()[0]
    assert row["guid"] == "markets-2026-12-17-am"
    assert not row["is_manual_download"]
    assert limit == 75


async def test_processor_itself_leaves_own_alone(data):
    from app.core.processor import Processor

    ep = add_own_episode(own_show().id)
    await Processor().process_episode(ep)
    assert await Processor().version_episode(ep) is False
    assert status_of(ep) == "completed"


def test_queue_retry_all_and_restart_recovery_skip_own(data, client, monkeypatch):
    from app.core.processor import Processor
    from app.infra.repository import EpisodeRepository

    async def nothing(self):
        return None

    monkeypatch.setattr(Processor, "process_queue", nothing)
    sub = own_show()
    # These states never happen in normal use. If one ever does, the ad
    # remover still must not pick the episode up.
    waiting = add_own_episode(sub.id, "markets-2026-12-17-am", "pending")
    running = add_own_episode(sub.id, "markets-2026-12-17-pm", "processing")
    limited = add_own_episode(sub.id, "markets-2026-12-18-am", "rate_limited")
    repo = EpisodeRepository()

    assert repo.get_pending() == []
    repo.requeue_stuck()
    client.post("/admin/queue/retry-all", headers=SAME_ORIGIN, follow_redirects=False)

    assert [status_of(e) for e in (waiting, running, limited)] == ["pending", "processing", "rate_limited"]


def test_other_shows_are_still_queued_and_recovered(data):
    from app.infra.repository import EpisodeRepository

    seed_regular_shows()
    own_show()
    repo = EpisodeRepository()
    assert [r["guid"] for r in repo.get_pending()] == ["g4"]
    with get_db_connection() as conn:
        conn.execute("UPDATE episodes SET status = 'processing' WHERE guid = 'g4'")
        conn.commit()
    repo.requeue_stuck()
    assert [r["status"] for r in repo.get_pending()] == ["failed"]


@pytest.mark.parametrize("method,path,body", [
    ("post", "/api/subscriptions", {"json": {"feed_url": "own://markets-briefing"}}),
    ("post", "/add", {"data": {"feed_url": " OWN://markets-briefing"}}),
])
def test_own_address_cannot_be_subscribed_to(data, client, method, path, body):
    getattr(client, method)(path, headers=SAME_ORIGIN, follow_redirects=False, **body)
    with get_db_connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM subscriptions").fetchone()[0] == 0


def test_own_feed_title_has_no_ad_free(data):
    from app.core.rss_gen import RSSGenerator

    sub = own_show()
    add_own_episode(sub.id)
    path = RSSGenerator().generate_feed(sub.id)

    channel = ET.parse(path).getroot().find("channel")
    assert channel.find("title").text == "Markets Briefing"
    assert "ad-free" not in Path(path).read_text().lower()
    assert "own://" not in channel.find("link").text
    assert channel.find(f"{ITUNES}image").get("href") == COVER_URL
    # A podcast app must get the notes as HTML, not as visible tags.
    assert channel.find("item/description").text == "<p>Notes</p>"


def test_unified_feed_respects_flag(data):
    from app.core.rss_gen import RSSGenerator

    seed_regular_shows()
    sub = own_show()
    add_own_episode(sub.id)

    def guids():
        return [g.text for g in ET.parse(RSSGenerator().generate_unified_feed()).getroot().iter("guid")]

    before = guids()
    assert "markets-2026-12-17-am" not in before
    with get_db_connection() as conn:
        conn.execute("UPDATE subscriptions SET in_unified = 1 WHERE id = ?", (sub.id,))
        conn.commit()
    assert guids() == ["markets-2026-12-17-am"] + before


def test_other_feeds_unchanged(data):
    """Compared with files written by the code as it was before this show existed."""
    from app.core.rss_gen import RSSGenerator

    seed_regular_shows()
    add_own_episode(own_show().id)
    gen = RSSGenerator()

    for path, name in ((gen.generate_feed(1), "feed_rss_before_own_show.xml"),
                       (gen.generate_feed(2), "feed_youtube_before_own_show.xml"),
                       (gen.generate_unified_feed(), "feed_unified_before_own_show.xml")):
        assert Path(path).read_bytes() == (FIXTURES / name).read_bytes(), name


def test_retention_keeps_75(data):
    from app.core.retention import select_expired_episodes

    sub = own_show()
    # The count is the backstop behind the 3-day rule: switch the days off to see it alone.
    with get_db_connection() as conn:
        conn.execute("UPDATE subscriptions SET retention_days = NULL WHERE id = ?", (sub.id,))
        conn.commit()
    ids = [add_own_episode(sub.id, f"markets-2026-{1 + i // 28:02d}-{1 + i % 28:02d}-am",
                           pub=f"2026-{1 + i // 28:02d}-{1 + i % 28:02d} 10:00:00") for i in range(76)]
    with get_db_connection() as conn:
        assert [e.id for e in select_expired_episodes(conn)] == [ids[0]]


async def test_deleting_an_own_episode_removes_it_from_both_feeds(data, client):
    from app.core.rss_gen import RSSGenerator

    sub = own_show()
    with get_db_connection() as conn:
        conn.execute("UPDATE subscriptions SET in_unified = 1 WHERE id = ?", (sub.id,))
        conn.commit()
    ep = add_own_episode(sub.id)
    folder = Path(settings.PODCASTS_DIR) / "markets-briefing" / "markets-2026-12-17-am"
    folder.mkdir(parents=True)
    (folder / "a.mp3").write_bytes(b"x")
    feeds = [RSSGenerator().generate_feed(sub.id), RSSGenerator().generate_unified_feed()]
    assert all("markets-2026-12-17-am" in Path(f).read_text() for f in feeds)

    assert client.delete(f"/api/episodes/{ep}", headers=SAME_ORIGIN).status_code == 200

    assert not folder.exists()
    assert not any("markets-2026-12-17-am" in Path(f).read_text() for f in feeds)
