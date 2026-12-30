"""Three write modes, one rule for MCP and HTTP, and a version a running server reports. 0.9.0.

Andy Grossberg and Claude, 2026-12-30. Follow-up to GitHub issue #13: Dmitry Sergeev read the
fix at 9529e10 and found that POST /v1/notes calls note_add directly, so the gate in front of MCP
tool calls never saw it, and an anonymous caller on a public server without a key could still add
notes over HTTP while the changelog said they were refused.

THE MODES (readonly_gate.py):
  no flag       carts read-only, notes and a seat's state allowed
  --read-only   nothing is written, notes included (it used to be the default and was never read)
  --writable    writes allowed
  public, no key: search and read only, on MCP and HTTP alike
  --read-only --writable: refuses to start

What this proves:
  M1 the release version is one constant and every status surface reports it;
  M2 the gate's rule, directly, for every NOTE_AND_SEAT tool in each mode;
  M3 DMITRY'S CASE: on a public keyless server POST /v1/notes is refused and NO file changes,
     while GET /v1/notes still reads (the control);
  M4 --read-only: notes and seat tools refused over MCP, notes refused over HTTP, and nothing on
     disk changes even after searches and reads;
  M5 the default still lets a note through over HTTP and writes it (the control for M3/M4: a check
     that refuses in every state proves nothing);
  M6 --read-only --writable refuses to start (a real subprocess, exit code 6).
Measured on 9529e10 the same morning (an in-process probe, the same configuration as M3): the
anonymous POST returned 200 and a notes file and journal appeared beside the cart. This file
cannot run on 9529e10 as-is (it imports 0.9.0's VERSION and strict mode).

Run: python tests/test_read_only_modes.py
"""
import asyncio
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="ro_modes_"))
CARTS = TMP / "carts"
DATA = TMP / "data"
CARTS.mkdir()
DATA.mkdir()
CART = "attention-is-all-you-need"   # ships in this repo; copied, never touched in place
for f in (f"{CART}.cart.npz", f"{CART}.cart_manifest.json"):
    shutil.copy2(ROOT / "cartridges" / f, CARTS / f)
os.environ["MEMBOT_CARTRIDGE_DIRS"] = str(CARTS)
os.environ["MEMBOT_DATA_DIR"] = str(DATA)
os.environ.pop("MEMBOT_API_KEY", None)
sys.path.insert(0, str(ROOT))

import membot_server as ms  # noqa: E402
import readonly_gate as rog  # noqa: E402
import service_identity  # noqa: E402
import httpx  # noqa: E402
from fastmcp import Client  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def tree():
    """Every file under the sandbox and its hash. membot.log is excluded: it records refusals,
    which is the gate working, not a tool writing. Nothing else is excluded."""
    out = {}
    for p in sorted(TMP.rglob("*")):
        if p.is_file() and p.name != "membot.log":
            out[str(p.relative_to(TMP))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def changed(a, b):
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def mode(*, read_only, strict=False, public=False):
    ms._server_config["read_only"] = read_only
    ms._server_config["strict_read_only"] = strict
    ms._server_config["public_keyless"] = public


def text(r):
    return " ".join(getattr(c, "text", "") for c in (r.content or []))


NOTE = {"idx": 0, "kind": "why", "body": "a note from a caller nobody identified"}


async def main():
    ms.install_read_only_gate(public_keyless=False)
    app = ms.mcp.http_app()
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1")
    json_hdr = {"Content-Type": "application/json"}

    # ---- M1 version
    v = service_identity.VERSION
    parts = v.split(".")
    check("M1a VERSION is three numbers", len(parts) == 3 and all(p.isdigit() for p in parts), v)
    check("M1b the service block carries it", service_identity.service_block("x").get("version") == v)
    mode(read_only=True)
    st = getattr(ms.get_status, "fn", ms.get_status)()
    check("M1c get_status reports the version", f"version={v}" in st, st[:90])
    check("M1d get_status says what this server writes", "Writes: notes only" in st)
    r = await http.get("/v1/version")
    check("M1e /v1/version reports it", r.status_code == 200 and r.json().get("version") == v,
          str(r.json().get("version")))

    # ---- M2 the rule itself
    for t in sorted(rog.NOTE_AND_SEAT):
        a = rog.refusal(t, read_only=True, public_keyless=False, strict=False)
        b = rog.refusal(t, read_only=True, public_keyless=False, strict=True)
        c = rog.refusal(t, read_only=True, public_keyless=True, strict=False)
        d = rog.refusal(t, read_only=False, public_keyless=False, strict=False)
        if not (a is None and b and "--read-only" in b and c and d is None):
            check(f"M2 {t}: allowed by default, refused strict and public, allowed writable", False,
                  f"{a!r} / {b!r} / {c!r} / {d!r}")
            break
    else:
        check("M2 every note/seat tool: allowed by default, refused strict and public, allowed writable", True)
    check("M2b READ tools still run in strict mode",
          all(rog.refusal(t, read_only=True, public_keyless=False, strict=True) is None for t in rog.READ))
    check("M2c WRITE tools still refused without strict",
          all(rog.refusal(t, read_only=True, public_keyless=False) for t in rog.WRITE))

    mounted = getattr(ms.mount_cartridge, "fn", ms.mount_cartridge)(CART)
    check("M2d a real cart is mounted for the HTTP checks", "Mounted" in str(mounted), str(mounted)[:70])

    # ---- M3 Dmitry's case: public, no key, POST /v1/notes
    mode(read_only=True, public=True)
    before = tree()
    r = await http.post("/v1/notes", json=NOTE, headers=json_hdr)
    after = tree()
    check("M3a POST /v1/notes is refused on a public server without a key",
          r.status_code == 403 and r.json().get("reason") == "read_only", f"{r.status_code} {r.text[:90]}")
    check("M3b ...and no file changed", not changed(before, after), str(changed(before, after)[:4]))
    g = await http.get("/v1/notes", params={"idx": 0})
    check("M3c CONTROL: GET /v1/notes still reads there", g.status_code == 200, str(g.status_code))
    st = getattr(ms.get_status, "fn", ms.get_status)()
    check("M3d get_status says a public keyless server writes nothing", "Writes: none (public" in st)

    # ---- M4 --read-only: nothing is written
    mode(read_only=True, strict=True)
    before = tree()
    async with Client(ms.mcp) as c:
        refused = []
        for t in sorted(rog.NOTE_AND_SEAT):
            res = await c.call_tool(t, {}, raise_on_error=False)
            if not (res.is_error and "--read-only" in text(res)):
                refused.append(t)
        s1 = await c.call_tool("memory_search", {"query": "attention heads"}, raise_on_error=False)
        s2 = await c.call_tool("get_passage", {"idx": 1}, raise_on_error=False)
        s3 = await c.call_tool("seat_hot_stack", {}, raise_on_error=False)
        # The pool and path tools stay allowed in strict mode: they must not write either.
        cart_file = str(CARTS / f"{CART}.cart.npz")
        p1 = await c.call_tool("multi_mount", {"cart_path": cart_file}, raise_on_error=False)
        # Its own cart_id: multi_mount registered this file under the default id a moment ago.
        p2 = await c.call_tool("membox_mount", {"cart_path": cart_file, "cart_id": "membox-probe"},
                               raise_on_error=False)
        p3 = await c.call_tool("multi_search", {"query": "attention heads"}, raise_on_error=False)
    r = await http.post("/v1/notes", json=NOTE, headers=json_hdr)
    after = tree()
    check("M4a every note/seat tool is refused over MCP with --read-only", not refused,
          f"not refused: {refused}")
    check("M4b POST /v1/notes is refused with --read-only",
          r.status_code == 403 and "--read-only" in r.json().get("error", ""), f"{r.status_code}")
    check("M4c CONTROL: searching and reading still work",
          not s1.is_error and not s2.is_error and not s3.is_error, text(s1)[:60])
    check("M4d NO file changed, after refusals, reads AND pool mounts", not changed(before, after),
          str(changed(before, after)[:4]))
    # ⚠ Not `is_error`: these tools report failure as ordinary text ("membox_mount failed: ..."),
    #   which an is_error check passes. A control that cannot fail is not a control.
    check("M4e CONTROL: the pool mounts actually mounted (so M4d covered them)",
          text(p1).startswith("Mounted") and text(p2).startswith("Mounted")
          and not p3.is_error and "failed" not in text(p3)[:80],
          f"{text(p1)[:40]} | {text(p2)[:40]}")

    # ---- M5 the default lets a note through (so M3/M4 refuse because of the mode, not always)
    mode(read_only=True)
    before = tree()
    r = await http.post("/v1/notes", json=NOTE, headers=json_hdr)
    after = tree()
    check("M5a CONTROL: by default POST /v1/notes is accepted", r.status_code == 200, r.text[:90])
    check("M5b ...and the note is written to disk",
          any(k.endswith(".notes.json") for k in changed(before, after)), str(changed(before, after)[:3]))
    await http.aclose()

    # ---- M6 contradictory flags refuse to start
    p = subprocess.run([sys.executable, str(ROOT / "membot_server.py"), "--read-only", "--writable"],
                       capture_output=True, text=True, timeout=300, cwd=str(ROOT),
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    check("M6 --read-only with --writable refuses to start (exit 6)",
          p.returncode == 6 and "contradict" in (p.stderr + p.stdout), f"exit {p.returncode}")


try:
    asyncio.run(main())
finally:
    shutil.rmtree(TMP, ignore_errors=True)

n = len(results)
passed = sum(results)
print(f"\n{passed}/{n} passed")
sys.exit(0 if passed == n else 1)
