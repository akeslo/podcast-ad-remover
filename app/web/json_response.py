"""HTML-safe JSON responses.

ZAP 40014 "Cross Site Scripting Weakness (Persistent in JSON Response)" flagged
GET /api/subscriptions: user-supplied strings (feed titles, descriptions and
custom instructions) come back raw, and any consumer that inlines the JSON into
HTML (a <script> block, an attribute, an innerHTML template) would execute them.
The app has no such consumer today - the dashboard renders server-side through
autoescaped Jinja - but the API is public, so the safe output is the right
default for every JSON route.
"""

import json
import typing as t

from fastapi.responses import JSONResponse


class HtmlSafeJSONResponse(JSONResponse):
    """JSONResponse that serialises < > & as \\u003c \\u003e \\u0026.

    The base render() is Starlette's (ensure_ascii=False, compact separators);
    the three replaces then run on the serialised text, where < > & can only
    occur inside string values (the JSON syntax itself uses none of them), so
    the result is still valid JSON whose parsed values are identical.
    """

    def render(self, content: t.Any) -> bytes:
        return (
            json.dumps(
                content,
                ensure_ascii=False,
                allow_nan=False,
                indent=None,
                separators=(",", ":"),
            )
            .replace("<", "\\u003c")
            .replace(">", "\\u003e")
            .replace("&", "\\u0026")
            .encode("utf-8")
        )
