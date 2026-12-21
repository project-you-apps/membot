"""Sealing, wired into the server: every door, in BOTH states.

Andy Grossberg and Claude, Waving Cat Learning Systems, 2026-12-20.

tests/test_seal.py proves seal.py's rules. This file proves the SERVER obeys them -- that
each door which writes a cart, or a note, actually asks. A rule nobody calls is not a gate
(the "existence is not operation" lesson), and this file already earned its keep before it
first ran: writing it is how memory_store was found to skip the shared write check on
every mount that was not read-only.

Every refusal arm has a sibling: the same call on an unsealed cart (or a notes_only seal)
succeeds. Without the sibling, a door that refused everything would pass.

In-process, no embedding model: carts are written with save_as_npz and the tools are
called through their `.fn`, the way membot_rest_bridge calls them. The HTTP routes are
called with a real starlette Request.

Run from membot/:  python tests/test_seal_wiring.py > <log> 2>&1
NO MARKER GLYPHS IN OUTPUT. This prints to a cp1252 console.
"""
import asyncio
import hashlib
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ.setdefault("MEMBOT_WARM_EMBEDDER", "0")

import numpy as np  # noqa: E402

import cart_create  # noqa: E402
import cart_io  # noqa: E402
import journal  # noqa: E402
import membot_server as mb  # noqa: E402
import note_store  # noqa: E402
import seal  # noqa: E402
from starlette.requests import Request  # noqa: E402

_fails = []
_passes = 0


def check(name, ok, detail=""):
    global _passes
    if ok:
        _passes += 1
        print("  PASS  %s" % name)
    else:
        _fails.append(name)
        print("  FAIL  %s   %s" % (name, str(detail)[:300]))


def tool(name):
    t = getattr(mb, name)
    return getattr(t, "fn", t)


def fake_embed(text):
    seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
    return np.random.default_rng(seed).standard_normal(768).astype(np.float32)


ENV_KEYS = ("MEMBOT_PRINCIPAL", "MEMBOT_SEAL_KEY_FILE", "MEMBOT_SEAL_TRUSTED_KEYS",
            "MEMBOT_REQUIRE_SEAL", "MEMBOT_API_KEY", "MEMBOT_ALLOW_CREATE",
            "MEMBOT_IMPORT_DIR")
_saved_env = {k: os.environ.get(k) for k in ENV_KEYS}
_saved = (mb.BASE_DIR, mb.CARTRIDGE_DIRS, cart_io.CARTRIDGE_DIRS, cart_io.DATA_DIR,
          dict(mb._server_config))

ROOT = tempfile.mkdtemp(prefix="seal-wiring-")
CARTS = os.path.join(ROOT, "cartridges")
DATA = os.path.join(ROOT, "data")
KEYS = os.path.join(ROOT, "keys")
IMPORT = os.path.join(ROOT, "import")
for d in (CARTS, DATA, KEYS, IMPORT):
    os.makedirs(d, exist_ok=True)
KEY = os.path.join(KEYS, "server.pem")

SID = "sw%d" % os.getpid()


def write_cart(name, n=3):
    rng = np.random.default_rng(len(name))
    emb = rng.standard_normal((n, 768)).astype(np.float32)
    texts = ["%s passage %d about controls" % (name, i) for i in range(n)]
    path = os.path.join(CARTS, "%s.cart.npz" % name)
    mb.save_as_npz(path, emb, texts)
    mb.save_manifest(path, emb, len(texts), texts=texts)
    return path


def tamper_outside_membot(name):
    """The real attack: bypass every Membot door (which would refuse), write the file
    directly, and rebuild a manifest that matches it."""
    path = os.path.join(CARTS, "%s.cart.npz" % name)
    with np.load(path, allow_pickle=True) as d:
        members = {k: d[k] for k in d.files}
    texts = [str(t) for t in members["passages"]]
    texts[0] = texts[0] + " -- ALTERED"
    members["passages"] = np.array(texts, dtype=object)
    np.savez_compressed(path, **members)
    mb.save_manifest(path, members["embeddings"], len(texts), texts=texts)
    return path


def mount(name, sid=SID):
    return tool("mount_cartridge")(name, session_id=sid)


def make_request(method, path, name, body=None, headers=None):
    raw = json.dumps(body).encode("utf-8") if body is not None else b""
    hdrs = [(b"content-type", b"application/json")]
    for k, v in (headers or {}).items():
        hdrs.append((k.lower().encode(), v.encode()))
    scope = {"type": "http", "method": method, "path": path, "raw_path": path.encode(),
             "query_string": b"", "headers": hdrs, "path_params": {"name": name},
             "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8000),
             "scheme": "http", "http_version": "1.1", "root_path": ""}
    sent = {"done": False}

    async def receive():
        if sent["done"]:
            return {"type": "http.disconnect"}
        sent["done"] = True
        return {"type": "http.request", "body": raw, "more_body": False}
    return Request(scope, receive)


def call_route(fn, method, path, name, body=None):
    route = getattr(fn, "fn", fn)
    resp = asyncio.run(route(make_request(method, path, name, body)))
    return resp.status_code, json.loads(resp.body.decode("utf-8"))


try:
    mb.BASE_DIR = ROOT
    mb.CARTRIDGE_DIRS = [CARTS]
    cart_io.CARTRIDGE_DIRS = [CARTS]
    cart_io.DATA_DIR = DATA
    mb._server_config["read_only"] = False
    for k in ENV_KEYS:
        os.environ.pop(k, None)
    os.environ.update({"MEMBOT_PRINCIPAL": "Test Principal", "MEMBOT_SEAL_KEY_FILE": KEY,
                       "MEMBOT_ALLOW_CREATE": "1", "MEMBOT_IMPORT_DIR": IMPORT})
    seal.generate_key_file(KEY)

    # ------------------------------------------------------------------ W0
    print("W0 -- the fixture can fail")
    check("W0a the carts folder is the temp one", mb.CARTRIDGE_DIRS == [CARTS])
    check("W0b the server is writable for this test", not mb._server_config.get("read_only"))

    # ------------------------------------------------------------------ W1
    print("W1 -- mount: an intact seal loads, a broken one does not")
    write_cart("open1")
    reply = mount("open1")
    check("W1a SIBLING: an unsealed cart mounts", "SECURITY" not in reply, reply)
    seal.seal_cartridge(os.path.join(CARTS, "open1.cart.npz"), principal="Test Principal",
                        requested_by="tester", after_seal=seal.AFTER_NOTES_ONLY)
    reply = mount("open1")
    check("W1b an intact sealed cart mounts", "SECURITY" not in reply, reply)
    write_cart("broken1")
    seal.seal_cartridge(os.path.join(CARTS, "broken1.cart.npz"), principal="Test Principal",
                        requested_by="tester")
    try:
        write_cart("broken1", n=4)
        check("W1c precondition: Membot's own writer refuses to rebuild a sealed cart", False)
    except seal.SealRefusal:
        check("W1c precondition: Membot's own writer refuses to rebuild a sealed cart", True)
    tamper_outside_membot("broken1")
    reply = mount("broken1", sid=SID + "b")
    check("W1d a sealed cart whose evidence changed is REFUSED at mount",
          "SECURITY" in reply and "SEAL_BROKEN" in reply, reply)

    # ------------------------------------------------------------------ W2
    print("W2 -- memory_store and save_cartridge on a sealed mount")
    mount("open1")
    reply = tool("memory_store")("a new fact", session_id=SID)
    check("W2a memory_store on a sealed mount is refused, before any embedding",
          reply.startswith("Refused") and "sealed" in reply, reply)
    reply = tool("save_cartridge")(session_id=SID)
    check("W2b save_cartridge back over the sealed cart is refused",
          "sealed" in reply and "Saved" not in reply, reply)
    write_cart("plain2")
    mount("plain2", sid=SID + "p")
    reply = tool("save_cartridge")("open1", session_id=SID + "p")
    check("W2c 'save as' ONTO a sealed cart's name, from another mount, is refused",
          "SAVE REFUSED" in reply and "sealed" in reply, reply)
    check("W2d ...and the sealed cart still verifies afterwards",
          seal.verify_cartridge(os.path.join(CARTS, "open1.cart.npz"))["verdict"] == seal.INTACT)
    reply = tool("save_cartridge")(session_id=SID + "p")
    check("W2e SIBLING: saving the unsealed cart works", "sealed" not in reply.lower()
          and "refused" not in reply.lower(), reply)
    try:
        mb.save_as_npz(os.path.join(CARTS, "open1.cart.npz"),
                       np.zeros((1, 768), np.float32), ["x"])
        check("W2f the low-level writer refuses a sealed destination", False)
    except seal.SealRefusal:
        check("W2f the low-level writer refuses a sealed destination", True)

    # ------------------------------------------------------------------ W3
    print("W3 -- notes: notes_only seals accept them, read-only seals do not")
    reply = tool("note_add")(0, "why", "kept because the reviewer asked", session_id=SID)
    check("W3a a note on a notes_only seal is accepted", not reply.startswith("Refused")
          and "Could not" not in reply, reply)
    rep = seal.verify_cartridge(os.path.join(CARTS, "open1.cart.npz"))
    check("W3b ...the seal still holds, and verify counts the note",
          rep["verdict"] == seal.INTACT and rep["annotations"]["appended_since_seal"] >= 1,
          rep.get("annotations"))
    # A note written after sealing, then deleted from the notes file by hand: append-only
    # means the commentary too, and the journal witnessed the note.
    write_cart("notes1")
    n1 = os.path.join(CARTS, "notes1.cart.npz")
    seal.seal_cartridge(n1, principal="Test Principal", requested_by="tester",
                        after_seal=seal.AFTER_NOTES_ONLY)
    mount("notes1", sid=SID + "n")
    tool("note_add")(0, "why", "this one will be removed by hand", session_id=SID + "n")
    check("W3g baseline: the noted, sealed cart is INTACT",
          seal.verify_cartridge(n1)["verdict"] == seal.INTACT)
    sc = note_store.sidecar_path(n1)
    doc = json.loads(sc.read_text(encoding="utf-8"))
    doc["notes"] = []
    sc.write_text(json.dumps(doc), encoding="utf-8")
    rep = seal.verify_cartridge(n1)
    check("W3h a note deleted from the notes file breaks the seal (notes_removed)",
          rep["verdict"] == seal.BROKEN and "notes_removed" in rep["problems"],
          rep.get("problems"))
    write_cart("frozen1")
    seal.seal_cartridge(os.path.join(CARTS, "frozen1.cart.npz"), principal="Test Principal",
                        requested_by="tester", after_seal=seal.AFTER_NOTHING)
    mount("frozen1", sid=SID + "f")
    reply = tool("note_add")(0, "why", "should not land", session_id=SID + "f")
    check("W3c a note on a read-only seal is refused, as a refusal",
          reply.startswith("Refused") and "nothing allowed after sealing" in reply, reply)
    check("W3d ...and no notes sidecar was written",
          not note_store.sidecar_path(os.path.join(CARTS, "frozen1.cart.npz")).exists())
    reply = tool("propose_correction")(0, "error", "should not land either",
                                      session_id=SID + "f")
    check("W3e a proposal on a read-only seal is refused", reply.startswith("Refused"), reply)
    check("W3f the read-only cart still verifies INTACT",
          seal.verify_cartridge(os.path.join(CARTS, "frozen1.cart.npz"))["verdict"]
          == seal.INTACT)

    # ------------------------------------------------------------------ W4
    print("W4 -- add_to_cartridge: a sealed cart has no next draft")
    st, out = "ok", cart_create.create_cartridge(
        "created1", texts=["first draft text"], writable=True, writer="agent",
        embed_fn=fake_embed)
    out2 = cart_create.add_to_cartridge("created1", texts=["second"], writable=True,
                                        writer="agent", embed_fn=fake_embed)
    check("W4a SIBLING: before sealing, add_to_cartridge makes draft 2", out2["draft_no"] == 2)
    s = seal.seal_cartridge(out["path"], principal="Test Principal", requested_by="tester",
                            drafts=cart_create.drafts_for("created1"))
    check("W4b the seal names the sealed draft and the one before it",
          s["draft"]["draft_no"] == 2 and s["draft"]["prior_draft_hashes"]
          == [out["draft_hash"]], s["draft"])
    try:
        cart_create.add_to_cartridge("created1", texts=["third"], writable=True,
                                     writer="agent", embed_fn=fake_embed)
        check("W4c add_to_cartridge on the sealed cart is refused", False)
    except cart_create.Refusal as r:
        check("W4c add_to_cartridge on the sealed cart is refused (reason 'sealed')",
              r.reason == "sealed", r.reason)
    text, env, code = cart_create.reply("add_to_cartridge", cart_create.add_to_cartridge,
                                        "created1", texts=["third"], writable=True,
                                        writer="agent", embed_fn=fake_embed)
    check("W4d ...and over the wire it is a 409 with the reason named",
          code == 409 and env["reason"] == "sealed", (code, env))

    # ------------------------------------------------------------------ W5
    print("W5 -- POST /v1/cartridges/{name}/seal")
    write_cart("http1")
    code, env = call_route(mb.v1_seal_cartridge, "POST", "/v1/cartridges/http1/seal",
                           "http1", {"confirm": "http1"})
    check("W5a no API key configured -> refused, 403 seal_needs_api_key",
          code == 403 and env.get("reason") == "seal_needs_api_key", (code, env))
    os.environ["MEMBOT_API_KEY"] = "test-key-not-real"
    mb._server_config["read_only"] = True
    code, env = call_route(mb.v1_seal_cartridge, "POST", "/v1/cartridges/http1/seal",
                           "http1", {"confirm": "http1"})
    check("W5b read-only server -> 403 read_only", code == 403 and env.get("reason")
          == "read_only", (code, env))
    mb._server_config["read_only"] = False
    code, env = call_route(mb.v1_seal_cartridge, "POST", "/v1/cartridges/http1/seal",
                           "http1", {"after_seal": "nothing"})
    check("W5c no confirm -> 400 confirm_required, and it says not even a note could be added",
          code == 400 and env.get("reason") == "confirm_required"
          and "not even a note" in env.get("error", ""), (code, env))
    check("W5d ...and nothing was sealed", not seal.is_sealed(os.path.join(CARTS,
                                                                        "http1.cart.npz")))
    code, env = call_route(mb.v1_seal_cartridge, "POST", "/v1/cartridges/nosuch/seal",
                           "nosuch", {"confirm": "nosuch"})
    check("W5e an unknown cart -> 404", code == 404, (code, env))
    code, env = call_route(mb.v1_seal_cartridge, "POST", "/v1/cartridges/http1/seal",
                           "http1", {"confirm": "http1"})
    check("W5f SIBLING: key set, writable, confirmed -> 200 sealed", code == 200
          and env.get("state") == "sealed" and env.get("sealed_by") == "Test Principal",
          (code, env))
    check("W5g the reply carries the spec's fields",
          all(k in env for k in ("cartridge_id", "sealed_hash", "sealed_at", "sealed_by",
                                 "prior_draft_hashes", "sealed_draft_no")), sorted(env))
    check("W5f2 a seal request that does not say otherwise is fully read-only",
          env.get("after_seal") == "nothing", env.get("after_seal"))
    check("W5h no filesystem path leaks into the reply",
          CARTS not in json.dumps(env) and "seal_path" not in env)
    code, env = call_route(mb.v1_seal_cartridge, "POST", "/v1/cartridges/http1/seal",
                           "http1", {"confirm": "http1"})
    check("W5i sealing again -> 409 already_sealed", code == 409
          and env.get("reason") == "already_sealed", (code, env))

    # ------------------------------------------------------------------ W6
    print("W6 -- GET /v1/cartridges/{name}/verify, and the MCP verify tool")
    code, env = call_route(mb.v1_verify_cartridge, "GET", "/v1/cartridges/http1/verify",
                           "http1")
    check("W6a an intact seal: 200, seal_intact true, the spec's two answers present",
          code == 200 and env.get("seal_intact") is True and "evidence" in env
          and "annotations" in env, (code, env))
    code, env = call_route(mb.v1_verify_cartridge, "GET", "/v1/cartridges/plain2/verify",
                           "plain2")
    check("W6b SIBLING: an unsealed cart: 200, sealed false",
          code == 200 and env.get("sealed") is False, (code, env))
    code, env = call_route(mb.v1_verify_cartridge, "GET", "/v1/cartridges/broken1/verify",
                           "broken1")
    check("W6c a broken seal: 200 with seal_intact false and the problem named",
          code == 200 and env.get("seal_intact") is False
          and "evidence_changed" in env.get("problems", []), (code, env))
    text = tool("verify_cartridge")("broken1")
    check("W6d the MCP tool leads with a MEMBOT-META line saying BROKEN",
          text.startswith("MEMBOT-META") and '"verdict": "BROKEN"' in text, text[:200])
    check("W6e there is NO MCP tool that seals", not hasattr(mb, "seal_cartridge"))

finally:
    mb.BASE_DIR, mb.CARTRIDGE_DIRS, cart_io.CARTRIDGE_DIRS, cart_io.DATA_DIR, cfg = _saved
    mb._server_config.clear()
    mb._server_config.update(cfg)
    for k, v in _saved_env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    for sid in list(mb._sessions):
        if sid.startswith(SID):
            mb._sessions.pop(sid, None)
    shutil.rmtree(ROOT, ignore_errors=True)

print()
print("%d passed, %d failed" % (_passes, len(_fails)))
if _fails:
    print("FAILED: %s" % ", ".join(_fails))
sys.exit(1 if _fails else 0)
