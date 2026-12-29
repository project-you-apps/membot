"""Read-only means nothing writes, and a caller's path stays inside the cartridge directories.

Andy Grossberg and Claude, 2026-12-28 (GitHub issue #13, reported by Dmitry Sergeev,
found with mcp-scanner).

⛔ WHY THIS FILE EXISTS. On a read-only server (the default, and the public demo's mode),
membox_imprint and the federate_* tools still wrote: each tool was meant to call
`_write_blocked` itself, and those did not. federate_publish also read any .json file on the
machine into a cart, and the path-taking tools mounted .npz files (which can run code on load)
from anywhere, network shares included.

What this proves, each against the REAL server object through an in-memory MCP client, so the
middleware is the one a caller actually goes through:
  A. every registered tool is classified in readonly_gate.py, exactly once (a new tool fails
     here until someone decides its class);
  B. on a read-only server every WRITE tool is refused AND no file changes in either a trusted
     folder or an outside one (hashing both trees); reads still work (the control);
  C. on a public server without a key, only reads are listed and runnable;
  D. on a WRITABLE server the path tools still refuse paths outside the cartridge directories,
     UNC paths, and a machine_id that walks out;
  E. the path rules directly: network paths refused before resolving, inside paths allowed.
On commit 646318f (before the fix) B fails: federate_publish creates files outside.

Run: python tests/test_read_only_gate_issue13.py
"""
import asyncio
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="ro_gate_13_"))
TRUSTED = TMP / "carts"          # the only cartridge directory
OUTSIDE = TMP / "elsewhere"      # a folder the server can write to, but must not
DATA = TMP / "data"
for d in (TRUSTED, OUTSIDE, DATA):
    d.mkdir(parents=True)
os.environ["MEMBOT_CARTRIDGE_DIRS"] = str(TRUSTED)
os.environ["MEMBOT_DATA_DIR"] = str(DATA)
sys.path.insert(0, str(ROOT))

import membot_server as ms  # noqa: E402
from fastmcp import Client  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


# The server's own log (DATA/membot.log) is excluded: it records each refusal, which is the gate
# working, not a tool writing. Nothing else is excluded.
def _counted(p):
    return p.is_file() and p.name != "membot.log"


def tree_files(*roots):
    out = {}
    for root in roots:
        for p in sorted(Path(root).rglob("*")):
            if _counted(p):
                out[str(p.relative_to(TMP))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def tree_hash(*roots):
    h = hashlib.sha256()
    for root in roots:
        for p in sorted(Path(root).rglob("*")):
            if p.name == "membot.log":
                continue
            h.update(str(p.relative_to(TMP)).encode())
            if p.is_file():
                h.update(p.read_bytes())
    return h.hexdigest()


# A session file outside, which federate_publish used to read into a cart.
SECRET = OUTSIDE / "settings.json"
SECRET.write_text(json.dumps({"entries": [{"text": "a private setting that must not be read"}]}))
FLEET_OUT = OUTSIDE / "fleet"


def dummy_args(tool):
    """Plausible arguments for any tool, pointing every path OUTSIDE the trusted folder."""
    schema = getattr(tool, "parameters", None) or getattr(tool, "inputSchema", None) or {}
    props = schema.get("properties", {})
    req = schema.get("required", [])
    args = {}
    for k in req:
        t = props.get(k, {}).get("type")
        if any(s in k for s in ("path", "dir", "file")):
            args[k] = str(OUTSIDE / ("x.cart.npz" if "path" in k else "d"))
        elif t == "integer":
            args[k] = 1
        elif t == "number":
            args[k] = 0.5
        elif t == "boolean":
            args[k] = False
        elif t == "array":
            args[k] = []
        else:
            args[k] = "x"
    if tool.name == "federate_publish":
        args.update(session_file=str(SECRET), machine_id="m1", fleet_dir=str(FLEET_OUT))
    if tool.name in ("federate_consolidate", "federate_migrate_jsonl"):
        args.update({"fleet_dir" if "fleet_dir" in props else "jsonl_dir": str(FLEET_OUT),
                     "output_dir": str(OUTSIDE / "out")})
    return args


def text(r):
    return " ".join(getattr(c, "text", "") for c in (r.content or []))


async def main():
    import readonly_gate as rog
    install = getattr(ms, "install_read_only_gate", None)   # absent on 646318f
    if install:
        install(public_keyless=False)
    registered = await ms.mcp.get_tools()
    names = set(registered)

    # ---- A. every tool classified exactly once
    classes = [getattr(rog, c, frozenset()) for c in ("READ", "NOTE_AND_SEAT", "POOL_AND_PATH", "WRITE")]
    overlap = set().union(*[a & b for i, a in enumerate(classes) for b in classes[i + 1:]])
    check("A1 no tool is in two classes", not overlap, str(sorted(overlap)))
    check("A2 every registered tool is classified", names <= rog.CLASSIFIED,
          f"unclassified: {sorted(names - rog.CLASSIFIED)}")
    check("A3 nothing classified that no longer exists", rog.CLASSIFIED <= names,
          f"stale: {sorted(rog.CLASSIFIED - names)}")

    # ---- B. read-only: every WRITE tool refused, nothing on disk changes
    ms._server_config["read_only"] = True
    ms._server_config["public_keyless"] = False
    before = tree_hash(TRUSTED, OUTSIDE, DATA)
    files_before = tree_files(TRUSTED, OUTSIDE, DATA)
    not_refused = []
    async with Client(ms.mcp) as c:
        for name in sorted(rog.WRITE & names):
            r = await c.call_tool(name, dummy_args(registered[name]), raise_on_error=False)
            if not (r.is_error and "read-only" in text(r)):
                not_refused.append(name)
        after = tree_hash(TRUSTED, OUTSIDE, DATA)   # before the control reads, which may keep bookkeeping
        files_after = tree_files(TRUSTED, OUTSIDE, DATA)
        ctl = await c.call_tool("list_cartridges", {}, raise_on_error=False)
        st = await c.call_tool("get_status", {}, raise_on_error=False)
    changed = sorted(k for k in set(files_before) | set(files_after) if files_before.get(k) != files_after.get(k))
    check("B1 every write tool is refused on a read-only server", not not_refused,
          f"not refused: {not_refused}")
    check("B2 no file changed anywhere (trusted, outside, data)", before == after,
          f"changed: {changed[:6]}")
    check("B3 nothing was created next to the outside session file", not FLEET_OUT.exists(),
          str(FLEET_OUT))
    check("B4 CONTROL: reads still work on a read-only server",
          not ctl.is_error and not st.is_error, text(ctl)[:80])

    # ---- C. public, no key: only reads are offered or run
    ms._server_config["public_keyless"] = True
    async with Client(ms.mcp) as c:
        listed = {t.name for t in await c.list_tools()}
        note = await c.call_tool("note_add", {"cart": "x", "idx": 0, "body": "hi"}, raise_on_error=False)
        mm = await c.call_tool("multi_mount", {"cart_path": str(TRUSTED / "a.cart.npz")}, raise_on_error=False)
        ls = await c.call_tool("list_cartridges", {}, raise_on_error=False)
    check("C1 a public keyless server lists only read tools", listed <= rog.READ,
          f"extra: {sorted(listed - rog.READ)}")
    check("C2 ...and still lists the read tools", rog.READ & names <= listed)
    check("C3 note writes are refused there", note.is_error and "public" in text(note), text(note)[:90])
    check("C4 path tools are refused there", mm.is_error and "public" in text(mm), text(mm)[:90])
    check("C5 CONTROL: reads work there", not ls.is_error)
    ms._server_config["public_keyless"] = False

    # ---- D. writable: the path checks hold on their own
    ms._server_config["read_only"] = False
    before = tree_hash(TRUSTED, OUTSIDE, DATA)
    async with Client(ms.mcp) as c:
        pub = await c.call_tool("federate_publish", {"session_file": str(SECRET), "machine_id": "m1",
                                                     "fleet_dir": str(FLEET_OUT)}, raise_on_error=False)
        mnt = await c.call_tool("multi_mount", {"cart_path": str(OUTSIDE / "x.cart.npz")}, raise_on_error=False)
        mbx = await c.call_tool("membox_mount", {"cart_path": r"\\attacker\share\x.cart.npz"}, raise_on_error=False)
        mbx2 = await c.call_tool("membox_mount", {"cart_path": "//attacker/share/x.cart.npz"}, raise_on_error=False)
        con = await c.call_tool("federate_consolidate", {"fleet_dir": str(TRUSTED)}, raise_on_error=False)
        inside_json = TRUSTED / "s.json"
        inside_json.write_text(json.dumps({"entries": [{"text": "x"}]}))
        trav = await c.call_tool("federate_publish", {"session_file": str(inside_json),
                                                      "machine_id": "../../escaped",
                                                      "fleet_dir": str(TRUSTED)}, raise_on_error=False)
        inside_json.unlink()
    after = tree_hash(TRUSTED, OUTSIDE, DATA)
    check("D1 federate_publish refuses an outside session file", "outside the server's cartridge" in text(pub), text(pub)[:90])
    check("D2 multi_mount refuses an outside cart", "outside the server's cartridge" in text(mnt), text(mnt)[:90])
    check("D3 membox_mount refuses a \\\\server\\share path", "network" in text(mbx), text(mbx)[:90])
    check("D4 membox_mount refuses a //server/share path", "network" in text(mbx2), text(mbx2)[:90])
    check("D5 federate_consolidate refuses its default output beside the trusted folder",
          "output folder" in text(con) and "outside" in text(con), text(con)[:110])
    check("D6 a machine_id that walks out is refused", "machine_id must be a plain name" in text(trav), text(trav)[:110])
    check("D7 nothing outside the trusted folder changed", not (OUTSIDE / "fleet").exists()
          and not (TMP / "escaped").exists() and not (TMP / "consolidated").exists())
    ms._server_config["read_only"] = True

    # ---- E. the path rules directly
    from cart_io import caller_path_refusal as pr, is_network_path, is_trusted_directory
    for p in (r"\\srv\share\x.npz", "//srv/share/x.npz", r"\\?\UNC\srv\share\x.npz", r"\\.\pipe\x", r"/\srv\x"):
        check(f"E1 network path refused before resolving: {p}", is_network_path(p) and pr(p, what="t") is not None)
    check("E2 is_trusted_directory refuses a UNC path", not is_trusted_directory(r"\\srv\share\carts\a.pkl"))
    check("E3 a file inside the trusted folder is allowed", pr(str(TRUSTED / "a.cart.npz"), what="t") is None)
    check("E4 the trusted folder itself is allowed as a directory", pr(str(TRUSTED), what="t", kind="dir") is None)
    check("E5 ...but not as a file", pr(str(TRUSTED), what="t") is not None)
    check("E6 a sibling sharing the prefix is refused", pr(str(TMP / "carts-evil" / "a.npz"), what="t") is not None)
    check("E7 dot-dot out of the trusted folder is refused", pr(str(TRUSTED / ".." / "elsewhere" / "a.npz"), what="t") is not None)
    import federate
    for bad in ("../x", "..", "a/b", r"a\b", "/abs", "C:x", ""):
        try:
            federate._machine_cart_path(str(TRUSTED), bad)
            ok = False
        except ValueError:
            ok = True
        check(f"E8 machine_id refused: {bad!r}", ok)
    check("E9 a plain machine_id is accepted", federate._machine_cart_path(str(TRUSTED), "cbp").endswith("kb.cart.npz"))


asyncio.run(main())
passed = sum(results)
print(f"\n{passed}/{len(results)} passed")
sys.exit(0 if passed == len(results) else 1)
