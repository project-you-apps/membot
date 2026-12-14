"""The API key, checked in front of EVERY HTTP route. NO MCP DEPENDENCY, DELIBERATELY.

Andy Grossberg and Claude, Waving Cat Learning Systems, 2026-12-14.

WHY THIS EXISTS
---------------
`MEMBOT_API_KEY` used to be checked by a FastMCP *protocol* middleware, which runs on MCP
tool calls only. Every `custom_route` -- the 22 under /api, the 7 under /v1, /depot -- is a
plain Starlette route and never passed through it. So a server started with a key answered
/api and /v1 without one.

⛔ That made the startup refusal a FALSE ASSURANCE. A server that is writable and reachable
  from the network refuses to start without a key (membot_server.py, "A1"), and setting the
  key satisfied that check while leaving the routes a client actually calls wide open.

This is an ASGI middleware, so it sits in front of the whole HTTP app: /mcp, /api, /v1 and
anything added later. A route nobody thought about is guarded by default.

WHAT IT DOES
------------
- Only when a key is set. A server without MEMBOT_API_KEY behaves exactly as before: the
  local sidecar on loopback, the public read-only demo. Opt-in, like the key itself.
- Accepts `Authorization: Bearer <key>` or `X-API-Key: <key>`. The second is what
  tools/provision_mempack.py already sends.
- Compares in constant time (hmac.compare_digest), so response timing does not leak how
  much of a guess was right.
- A missing or wrong key gets 401 with a JSON body, on every route the same way, so a
  client can tell "not allowed" from "broken".

OPEN WITHOUT A KEY, and why each one is safe to leave open:
- /v1/health           a health check must work without credentials; it reports status
- /app, /app/          the viewer's HTML page. It holds no data; every call it makes goes
                       to /api, which needs the key
- /downloads/mempack_local_agent.py   a published script, the same bytes as in the repo
- any OPTIONS request  a CORS preflight carries no credentials by design and does nothing
Everything else needs the key, including /v1/version and /depot/status: fail closed.
"""
from __future__ import annotations

import hmac
import json
import logging

log = logging.getLogger("membot")

OPEN_PATHS = frozenset({
    "/v1/health",
    "/app",
    "/app/",
    "/downloads/mempack_local_agent.py",
})


def presented_key(headers) -> str | None:
    """The key the caller sent, from `Authorization: Bearer` or `X-API-Key`. None if neither.

    `headers` is the ASGI list of (name, value) byte pairs; names are lower-case.
    """
    bearer = None
    x_api = None
    for name, value in headers:
        if name == b"authorization":
            v = value.decode("latin-1").strip()
            if v[:7].lower() == "bearer ":
                bearer = v[7:].strip()
        elif name == b"x-api-key":
            x_api = value.decode("latin-1").strip()
    return bearer or x_api or None


def key_matches(presented: str | None, expected: str) -> bool:
    """Constant-time comparison. An empty or absent key never matches."""
    if not presented or not expected:
        return False
    return hmac.compare_digest(presented.encode("utf-8"), expected.encode("utf-8"))


class ApiKeyMiddleware:
    """Pure ASGI, so it wraps streaming responses (MCP over HTTP) without buffering them."""

    def __init__(self, app, api_key: str, open_paths=OPEN_PATHS):
        self.app = app
        self.api_key = api_key or ""
        self.open_paths = frozenset(open_paths)

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or not self.api_key:
            return await self.app(scope, receive, send)
        if scope.get("method") == "OPTIONS" or scope.get("path") in self.open_paths:
            return await self.app(scope, receive, send)

        presented = presented_key(scope.get("headers") or [])
        if key_matches(presented, self.api_key):
            return await self.app(scope, receive, send)

        reason = "missing_api_key" if not presented else "invalid_api_key"
        client = scope.get("client") or ("unknown", 0)
        log.warning(f"HTTP auth refused {scope.get('method')} {scope.get('path')} "
                    f"from {client[0]}: {reason}")
        body = json.dumps({
            "error": "unauthorized",
            "reason": reason,
            "hint": "Send the server's key as 'Authorization: Bearer <key>' "
                    "or 'X-API-Key: <key>'.",
        }).encode("utf-8")
        await send({
            "type": "http.response.start",
            "status": 401,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                (b"www-authenticate", b'Bearer realm="membot"'),
                # So a browser page can READ the 401 rather than report a CORS error.
                # Reading a refusal discloses nothing.
                (b"access-control-allow-origin", b"*"),
            ],
        })
        await send({"type": "http.response.body", "body": body})
