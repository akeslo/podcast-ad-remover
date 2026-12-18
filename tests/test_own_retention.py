"""Our own show keeps its last retention_days of episodes; outside shows are untouched."""
import sqlite3
from datetime import datetime, timedelta, timezone

from app.core.retention import REASON_OWN_PAST_DAYS, select_expired_episodes
from tests.test_retention import db, _add_ep  # noqa: F401  (fixture reuse)


def _hours_ago_utc(h: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(hours=h)).strftime("%Y-%m-%d %H:%M:%S")


def _add(db_path, id, slug, source_type, retention_days, retention_limit=75):
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO subscriptions (id, title, feed_url, slug, source_type, retention_days, retention_limit) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (id, slug, f"own://{slug}" if source_type == "own" else f"http://x.invalid/{slug}",
         slug, source_type, retention_days, retention_limit),
    )
    conn.commit()
    conn.close()


def _selected(db_path):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        return {i.id: i.reason for i in select_expired_episodes(conn)}
    finally:
        conn.close()


def test_own_show_keeps_the_last_three_days_only(db):
    _add(db, 1, "markets-briefing", "own", 3)
    _add_ep(db, 10, 1, "new", pub_date=_hours_ago_utc(1))
    _add_ep(db, 11, 1, "edge-in", pub_date=_hours_ago_utc(71))
    _add_ep(db, 12, 1, "edge-out", pub_date=_hours_ago_utc(73))
    _add_ep(db, 13, 1, "old", pub_date=_hours_ago_utc(24 * 6))
    _add_ep(db, 14, 1, "busy", status="processing", pub_date=_hours_ago_utc(24 * 6))
    _add_ep(db, 15, 1, "undated", pub_date=None)

    assert _selected(db) == {12: REASON_OWN_PAST_DAYS, 13: REASON_OWN_PAST_DAYS}


def test_outside_shows_never_keep_by_age(db):
    _add(db, 2, "rss-show", "rss", 3, retention_limit=5)
    _add(db, 3, "yt-show", "youtube", 3, retention_limit=5)
    _add_ep(db, 20, 2, "old-rss", pub_date=_hours_ago_utc(24 * 40))
    _add_ep(db, 30, 3, "old-yt", pub_date=_hours_ago_utc(24 * 40))

    assert _selected(db) == {}


def test_own_show_without_retention_days_keeps_everything(db):
    _add(db, 1, "markets-briefing", "own", None)
    _add_ep(db, 10, 1, "old", pub_date=_hours_ago_utc(24 * 20))

    assert _selected(db) == {}


def test_new_own_show_starts_with_three_days():
    from app.core.own_show import OWN_RETENTION_DAYS
    assert OWN_RETENTION_DAYS == 3
