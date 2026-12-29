"""ZAP 40014: JSON responses escape HTML-significant characters.

Every dict-returning route serialises through HtmlSafeJSONResponse (the FastAPI
app's default_response_class), so < > & inside any string value come back as
\\u003c \\u003e \\u0026: the parsed values are identical, but the raw body can
never be inlined into HTML and executed by a consumer that does not escape.
"""

from app.core.models import SubscriptionCreate
from app.infra.database import get_db_connection
from app.infra.repository import SubscriptionRepository


def test_api_subscriptions_escapes_html(client):
    repo = SubscriptionRepository()
    feed_url = "https://example.com/feed.xml?a=1&b=2"
    sub = repo.create(
        SubscriptionCreate(feed_url=feed_url),
        "<b>Heavy</b> & light",
        "zap-40014-escape-test",
        None,
    )
    with get_db_connection() as conn:
        conn.execute(
            "UPDATE subscriptions SET custom_instructions = ? WHERE id = ?",
            ('<script>alert("x")</script>', sub.id),
        )
        conn.commit()

    response = client.get("/api/subscriptions")
    assert response.status_code == 200

    body = response.text
    # The raw body never contains a bare < > & ...
    assert "<" not in body
    assert ">" not in body
    assert "&" not in body
    # ... the characters come back escaped instead.
    assert "\\u003c" in body
    # Parsed values are unchanged.
    mine = [s for s in response.json() if s["id"] == sub.id][0]
    assert mine["title"] == "<b>Heavy</b> & light"
    assert mine["feed_url"] == feed_url
    assert mine["custom_instructions"] == '<script>alert("x")</script>'


def test_health_json_unaffected(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}
