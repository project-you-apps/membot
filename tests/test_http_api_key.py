"""The API key guards EVERY HTTP route: each rule watched in BOTH states.

Andy Grossberg and Claude, Waving Cat Learning Systems, 2026-12-14.

WHY. MEMBOT_API_KEY used to be checked on MCP tool calls only, so /api and /v1 answered
without it on a server that had one (http_auth.py explains). This proves the gap is closed
and that nothing changed for a server with no key.

TWO PARTS.
  A. The middleware alone, driven directly with ASGI messages. Fast, no server.
  B. A REAL server started with a key, hit over HTTP. Proves the wiring in
     membot_server.py, which part A cannot see. Then the SAME server started without
     a key, as the control: what B refuses with a key, it must answer without one.

The key is generated at run time, so nothing key-shaped is written into the source.

MUTATION. MEMBOT_TEST_MUTATE=accept_any makes the comparison accept anything; part A's
refusal arms must then FAIL. If they pass, they are not testing the comparison.

Run from membot/:  python tests/test_http_api_key.py > <log> 2>&1
NO MARKER GLYPHS IN OUTPUT. This prints to a cp1252 console.
"""
import asyncio
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import http_auth  # noqa: E402

if os.environ.get("MEMBOT_TEST_MUTATE") == "accept_any":
    http_auth.key_matches = lambda presented, expected: True
    print("MUTATION ACTIVE: accept_any (the refusal arms must FAIL)")

_fails = []
_passes = 0


def check(name, cond, detail=""):
    global _passes
    if cond:
        _passes += 1
        print(f"PASS  {name}")
    else:
        _fails.append(name)
        print(f"FAIL  {name}  {detail}")


KEY = secrets.token_hex(16)


# ---------------------------------------------------------------- part A: middleware
async def _inner_app(scope, receive, send):
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"reached"})


def call(mw, method, path, headers=()):
    """Drive the middleware with one request; return (status, body)."""
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(msg):
        sent.append(msg)

    scope = {"type": "http", "method": method, "path": path,
             "headers": [(k.lower().encode(), v.encode()) for k, v in headers],
             "client": ("127.0.0.1", 5555)}
    asyncio.run(mw(scope, receive, send))
    status = sent[0]["status"]
    body = b"".join(m.get("body", b"") for m in sent[1:])
    return status, body


with_key = http_auth.ApiKeyMiddleware(_inner_app, api_key=KEY)
no_key = http_auth.ApiKeyMiddleware(_inner_app, api_key="")

# A1: no key set -> nothing changes, on every kind of route (the opt-in state)
for path in ("/api/status", "/v1/search", "/mcp", "/depot/status"):
    s, b = call(no_key, "POST", path)
    check(f"A1 no key configured: {path} reaches the app", s == 200 and b == b"reached", s)

# A2: key set, guarded routes refuse a missing key, with the documented body
for path in ("/api/status", "/api/store", "/v1/search", "/v1/version", "/v1/cartridges",
             "/mcp", "/depot", "/depot/status"):
    s, b = call(with_key, "POST", path)
    ok = s == 401
    if ok:
        j = json.loads(b)
        ok = j.get("error") == "unauthorized" and j.get("reason") == "missing_api_key"
    check(f"A2 {path} without a key is 401 missing_api_key", ok, (s, b[:80]))

# A3: a wrong key is refused, and says so differently from a missing one
s, b = call(with_key, "POST", "/v1/search", [("Authorization", "Bearer " + KEY[:-1] + "x")])
check("A3a wrong Bearer key is 401 invalid_api_key",
      s == 401 and json.loads(b).get("reason") == "invalid_api_key", (s, b[:80]))
s, b = call(with_key, "POST", "/v1/search", [("X-API-Key", "not-the-key")])
check("A3b wrong X-API-Key is 401 invalid_api_key",
      s == 401 and json.loads(b).get("reason") == "invalid_api_key", (s, b[:80]))
s, b = call(with_key, "POST", "/v1/search", [("Authorization", "Bearer ")])
check("A3c an empty Bearer is 401 missing_api_key",
      s == 401 and json.loads(b).get("reason") == "missing_api_key", (s, b[:80]))
s, b = call(with_key, "POST", "/v1/search", [("Authorization", "Basic " + KEY)])
check("A3d the key under the wrong scheme is refused", s == 401, s)

# A4: the right key passes, either header, and the scheme is case-insensitive
for hdr in (("Authorization", "Bearer " + KEY), ("Authorization", "bearer " + KEY),
            ("X-API-Key", KEY)):
    s, b = call(with_key, "POST", "/v1/search", [hdr])
    check(f"A4 right key via {hdr[0]} ({hdr[1].split()[0] if ' ' in hdr[1] else 'raw'}) passes",
          s == 200 and b == b"reached", s)

# A5: the open list is open, and ONLY exactly those paths
for path in sorted(http_auth.OPEN_PATHS):
    s, _ = call(with_key, "GET", path)
    check(f"A5 open without a key: {path}", s == 200, s)
for path in ("/v1/health/", "/v1/healthz", "/V1/health", "/app/../api/search",
             "/app/x", "/downloads/other.py", "/"):
    s, _ = call(with_key, "GET", path)
    check(f"A6 near-miss is NOT open: {path}", s == 401, s)

# A7: preflights pass (they carry no credentials by design)
s, _ = call(with_key, "OPTIONS", "/v1/search")
check("A7 OPTIONS preflight passes without a key", s == 200, s)

# A8: the 401 is readable cross-origin and names the scheme
sent = []


async def _cap(msg):
    sent.append(msg)


async def _rcv():
    return {"type": "http.request", "body": b""}

asyncio.run(with_key({"type": "http", "method": "GET", "path": "/api/status",
                      "headers": [], "client": ("127.0.0.1", 1)}, _rcv, _cap))
hdrs = dict(sent[0]["headers"])
check("A8 401 carries WWW-Authenticate and a CORS allow-origin",
      hdrs.get(b"www-authenticate", b"").startswith(b"Bearer")
      and hdrs.get(b"access-control-allow-origin") == b"*", hdrs)

# A9: the comparison is constant-time (read from the source)
src = open(os.path.join(HERE, "http_auth.py"), encoding="utf-8").read()
check("A9 the comparison uses hmac.compare_digest", "hmac.compare_digest" in src)
srv = open(os.path.join(HERE, "membot_server.py"), encoding="utf-8").read()
check("A9b the MCP tool check no longer uses != on the key",
      "if token != api_key" not in srv and "_hmac.compare_digest(token" in srv)


# ---------------------------------------------------------------- part B: a real server
def start(port, key, log_path):
    env = dict(os.environ)
    env.update({"MEMBOT_WARM_EMBEDDER": "0", "CUDA_VISIBLE_DEVICES": "-1",
                "PYTHONIOENCODING": "utf-8"})
    env.pop("MEMBOT_API_KEY", None)
    if key:
        env["MEMBOT_API_KEY"] = key
    lf = open(log_path, "w", encoding="utf-8")
    p = subprocess.Popen([sys.executable, "membot_server.py", "--transport", "http",
                          "--host", "127.0.0.1", "--port", str(port)],
                         cwd=HERE, env=env, stdout=lf, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 120:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/health", timeout=2).read()
            return p, lf
        except Exception:
            time.sleep(0.3)
    p.kill()
    lf.close()
    raise RuntimeError(f"server on {port} never became healthy; see {log_path}")


def status(port, method, path, headers=None, body=None):
    data = json.dumps(body).encode() if body is not None else (b"{}" if method == "POST" else None)
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


import tempfile  # noqa: E402
tmp = tempfile.mkdtemp(prefix="membot-authtest-")
GUARDED = [("GET", "/api/status"), ("POST", "/v1/search"), ("GET", "/v1/version"),
           ("GET", "/depot/status")]

p, lf = start(8293, KEY, os.path.join(tmp, "with-key.log"))
try:
    for m, path in GUARDED:
        check(f"B1 real server WITH key: {m} {path} without a key is 401",
              status(8293, m, path) == 401)
    check("B1 real server WITH key: POST /mcp without a key is 401",
          status(8293, "POST", "/mcp", {"Accept": "application/json, text/event-stream"},
                 {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) == 401)
    check("B2 real server WITH key: /v1/health is open", status(8293, "GET", "/v1/health") == 200)
    check("B2 real server WITH key: /app is open", status(8293, "GET", "/app") == 200)
    for m, path in GUARDED:
        st = status(8293, m, path, {"Authorization": "Bearer " + KEY})
        check(f"B3 real server WITH key: {m} {path} with Bearer is not refused",
              st not in (401, 403), st)
    st = status(8293, "POST", "/v1/search", {"X-API-Key": KEY})
    check("B3 real server WITH key: /v1/search with X-API-Key is not refused",
          st not in (401, 403), st)
finally:
    p.terminate()
    p.wait(timeout=15)
    lf.close()
log_text = open(os.path.join(tmp, "with-key.log"), encoding="utf-8").read()
check("B4 the startup log says the key guards every route", "HTTP auth: every route" in log_text)
check("B4b the key itself is never written to the log", KEY not in log_text)

# B5: the control -- the SAME server WITHOUT a key answers what B1 refused
p, lf = start(8292, None, os.path.join(tmp, "no-key.log"))
try:
    for m, path in GUARDED:
        st = status(8292, m, path)
        check(f"B5 control, NO key: {m} {path} answers without one", st not in (401, 403), st)
finally:
    p.terminate()
    p.wait(timeout=15)
    lf.close()

print()
print(f"{_passes} passed, {len(_fails)} failed")
if _fails:
    print("FAILED:", ", ".join(_fails))
sys.exit(1 if _fails else 0)
