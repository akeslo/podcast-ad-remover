"""ZAP 10031: the url query parameter of /subscribe/apple is escaped.

The parameter lands in the instruction input's value attribute. Jinja
autoescape is on (starlette's Jinja2Templates builds its environment with
select_autoescape(), and .html is one of its enabled extensions), so quotes
and angle brackets in the parameter come back as entities and cannot break
out of the quoted attribute. The other 10031 instances are POST form field
names (name="username" and friends), literal template attributes, not user
data.
"""


def test_subscribe_apple_escapes_url_attribute(client):
    payload = '"><svg onload=alert(1)>'
    response = client.get("/subscribe/apple", params={"url": payload})
    assert response.status_code == 200
    # The raw payload never lands in the page ...
    assert payload not in response.text
    # ... it lands escaped inside the quoted attribute instead.
    assert "&gt;&lt;svg onload=alert(1)&gt;" in response.text
