"""
ZAP 10104 (User Agent Fuzzer) against this app. This file is the proof that it
is a false alarm.

The rule sends one request again with different User-Agent values and reports
when the status code or the body hash differs from the original response. The
scan that produced the finding fuzzed two payloads on GET / (MSIE 7.0 and MSIE
8.0) and one on POST /add (MSIE 8.0), all against http://app:8000 (instances
in ~/secstack/state/activescan/podcast-ad-remover.zap.json, alert 10104).

Two facts make it fire whatever the header carries:

1. Nothing renders from the User-Agent. The request headers this app reads are
   origin, referer, host, x-forwarded-host, accept, x-requested-with,
   cf-connecting-ip, authorization and user-agent; the last of those is only
   written to the login_attempts table by POST /login (router.py:498 ->
   auth.py:223); no route reads it back into a response.
2. Every HTML response carries a fresh CSP nonce (security_headers.py:26,
   secrets.token_urlsafe(16) per request), so the body hash ZAP compares is
   never stable: two sends of one page differ from each other even when the
   User-Agent is the same. Measured on the live container on 2026-12-29: two
   renders of the login page, same User-Agent, 6537 bytes each, differing in
   exactly one line, the nonce attribute.

So these tests assert the shape of that claim: the fuzzed User-Agents answer
the same pages as each other once the nonce is removed; two sends of one
User-Agent differ in that nonce and nothing else.
"""
import re

# The exact payloads of the scan instances, kept verbatim so a future ZAP
# payload list can be compared against them.
ZAP_MSIE_7 = "Mozilla/4.0 (compatible; MSIE 7.0; Windows NT 6.0)"
ZAP_MSIE_8 = "Mozilla/4.0 (compatible; MSIE 8.0; Windows NT 6.1)"
DESKTOP = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"

_NONCE_RE = re.compile(r'nonce="[^"]*"')


def _without_nonces(body):
    """A page with every CSP nonce blanked: the part ZAP's hash really compares."""
    return _NONCE_RE.sub('nonce=""', body)


def _headers(user_agent):
    return {"User-Agent": user_agent}


def _post_headers(client, user_agent):
    """The same, plus a same-origin Origin: require_same_origin rejects an
    originless POST with a 403 before the route renders anything.

    The Origin is built with urlsplit from the client's base URL because
    httpx exposes ``URL.netloc`` as bytes here, which would put a literal
    ``b'testserver'`` in the header.
    """
    from urllib.parse import urlsplit

    parts = urlsplit(str(client.base_url))
    return {"User-Agent": user_agent, "Origin": f"{parts.scheme}://{parts.netloc}"}


def test_the_fuzzed_user_agents_get_the_same_dashboard(client):
    """GET / answers the same for MSIE 7.0, MSIE 8.0 and a desktop browser."""
    baseline = client.get("/", headers=_headers(DESKTOP))
    assert baseline.status_code == 200, baseline.text[:400]

    for user_agent in (ZAP_MSIE_7, ZAP_MSIE_8):
        response = client.get("/", headers=_headers(user_agent))
        assert response.status_code == baseline.status_code
        assert _without_nonces(response.text) == _without_nonces(baseline.text)


def test_the_fuzzed_user_agent_gets_the_same_answer_on_post_add(client):
    """The scan's third instance: POST /add replayed with the MSIE payloads."""
    # own:// short circuits the feed fetch (own_show.is_own_url), so the route
    # renders the dashboard with an error and touches no network.
    data = {"feed_url": "own://markets-briefing", "initial_count": "1"}
    baseline = client.post("/add", data=data, headers=_post_headers(client, DESKTOP))
    assert baseline.status_code == 200, baseline.text[:400]

    for user_agent in (ZAP_MSIE_7, ZAP_MSIE_8):
        response = client.post(
            "/add", data=data, headers=_post_headers(client, user_agent)
        )
        assert response.status_code == baseline.status_code
        assert _without_nonces(response.text) == _without_nonces(baseline.text)


def test_two_sends_of_one_user_agent_differ_only_in_the_nonce(client):
    """Why ZAP's hash comparison can never match: the nonce is per request."""
    first = client.get("/", headers=_headers(ZAP_MSIE_7))
    second = client.get("/", headers=_headers(ZAP_MSIE_7))

    assert first.text != second.text, "the nonce should make two sends differ"
    assert _without_nonces(first.text) == _without_nonces(second.text)
