"""The show we publish ourselves.

Every other subscription is an outside feed this app downloads and cuts ads
from. This one has no outside feed: its finished episodes are handed to us, so
the feed check, the ad removal and every retry or recovery path skip it
(`source_type = 'own'`).
"""
from app.core.models import Subscription
from app.infra.database import get_db_connection
from app.infra.repository import SubscriptionRepository

OWN_SOURCE_TYPE = "own"
OWN_URL_SCHEME = "own://"
OWN_FEED_URL = OWN_URL_SCHEME + "markets-briefing"
OWN_SLUG = "markets-briefing"
OWN_TITLE = "Markets Briefing"
OWN_DESCRIPTION = "What moved the markets and what is coming up."
OWN_RETENTION_LIMIT = 75  # about 30 days at 17 episodes a week


def ensure_own_show() -> Subscription:
    """Return our show, creating it on first use.

    An existing row is returned as it is, so a later change such as joining
    the main feed (`in_unified = 1`) survives the next episode.
    """
    from app.core.rss_gen import RSSGenerator

    repo = SubscriptionRepository()
    sub = repo.get_by_url(OWN_FEED_URL)
    if sub:
        return sub

    image_url = f"{RSSGenerator()._get_base_url()}/static/{OWN_SLUG}.png"
    with get_db_connection() as conn:
        # OR IGNORE: two first uploads at once both end up with the one row.
        conn.execute(
            """
            INSERT OR IGNORE INTO subscriptions
                (feed_url, title, slug, description, image_url, source_type,
                 retention_limit, in_unified, remove_ads, remove_promos)
            VALUES (?, ?, ?, ?, ?, ?, ?, 0, 0, 0)
            """,
            (OWN_FEED_URL, OWN_TITLE, OWN_SLUG, OWN_DESCRIPTION, image_url,
             OWN_SOURCE_TYPE, OWN_RETENTION_LIMIT),
        )
        conn.commit()
    sub = repo.get_by_url(OWN_FEED_URL)
    if not sub:
        raise RuntimeError(f"another subscription already uses the name {OWN_SLUG}")
    return sub


def is_own_url(url: str) -> bool:
    return (url or "").strip().lower().startswith(OWN_URL_SCHEME)


def is_own_subscription(subscription_id: int) -> bool:
    with get_db_connection() as conn:
        return conn.execute(
            "SELECT 1 FROM subscriptions WHERE id = ? AND source_type = ?",
            (subscription_id, OWN_SOURCE_TYPE),
        ).fetchone() is not None


def is_own_episode(episode_id: int) -> bool:
    with get_db_connection() as conn:
        return conn.execute(
            "SELECT 1 FROM episodes e JOIN subscriptions s ON s.id = e.subscription_id "
            "WHERE e.id = ? AND s.source_type = ?",
            (episode_id, OWN_SOURCE_TYPE),
        ).fetchone() is not None
