"""Agent-facing cart creation: every security rule, in BOTH states.

Andy Grossberg and Claude, Waving Cat Learning Systems, 2026-12-13.

WHAT SETS THE BAR. A gate is only tested if the test can watch it both CLOSE and OPEN,
and a confinement is only tested if it is checked in the direction the promise is about.
So every refusal below has a sibling arm where the same call, with the rule satisfied,
succeeds -- and the write-confinement arms keep the code folder, the data folder and the
import folder DISJOINT, because a fixture that points two of them at the same place makes
a wrong destination indistinguishable from the right one (the 2026-12-07 lesson in
tests/test_save_confinement.py).

No server and no embedding model: cart_create takes an embed function, and these tests
pass a deterministic one. The live mount of a created cart is checked through the same
loader the server uses.

Run from membot/:  python tests/test_create_cartridge.py > <log> 2>&1
⛔ NO MARKER GLYPHS IN OUTPUT. This prints to a cp1252 console.
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import cart_create as cc  # noqa: E402
import cart_generation  # noqa: E402
import cart_io  # noqa: E402
import journal  # noqa: E402

_fails = []
_passes = 0


def check(name, ok, detail=""):
    global _passes
    if ok:
        _passes += 1
        print("  PASS  %s" % name)
    else:
        _fails.append(name)
        print("  FAIL  %s   %s" % (name, detail))


def fake_embed(text):
    """Deterministic 768-dim vector from the text, so no model is needed."""
    seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
    return np.random.default_rng(seed).standard_normal(768).astype(np.float32)


ENV_KEYS = ("MEMBOT_ALLOW_CREATE", "MEMBOT_PRINCIPAL", "MEMBOT_IMPORT_DIR",
            "MEMBOT_CREATE_MAX_PER_SESSION", "MEMBOT_CREATE_MAX_PER_PRINCIPAL",
            "MEMBOT_CREATE_MAX_CART_MB", "MEMBOT_CREATE_MAX_PER_HOUR",
            "MEMBOT_KEEP_ALL_DRAFTS", "MEMBOT_INGEST_REDACT")
_saved_env = {k: os.environ.get(k) for k in ENV_KEYS}
_saved_dirs = (list(cart_io.CARTRIDGE_DIRS), cart_io.DATA_DIR)

REAL_CART_DIR = os.path.join(HERE, "cartridges")


def snapshot(d):
    return sorted(os.listdir(d)) if os.path.isdir(d) else []


real_before = snapshot(REAL_CART_DIR)

real_code_before = snapshot(HERE)

ROOT = tempfile.mkdtemp(prefix="cc-test-")
# ⛔ DATA and CARTS are DISJOINT ON PURPOSE. The first version nested CARTS inside DATA, so
#   "the registry went to DATA_DIR" and "the registry went beside the carts" were
#   indistinguishable -- and the registry WAS going to DATA_DIR, which defaults to the CODE
#   folder. Caught 2026-12-13 while wiring the Antigravity testbed, not by this file. The
#   12-07 lesson, repeated: a fixture that points two destinations at one place cannot fail.
DATA = os.path.join(ROOT, "data")            # must stay EMPTY: nothing may be written here
CARTS = os.path.join(ROOT, "carts")          # carts, their journals, the registry, drafts
IMPORT = os.path.join(ROOT, "import")        # the only place file sources may come from
OUTSIDE = os.path.join(ROOT, "outside")      # beside the import root, NOT under it
for d in (DATA, CARTS, IMPORT, OUTSIDE):
    os.makedirs(d, exist_ok=True)


def reset(**env):
    for k in ENV_KEYS:
        os.environ.pop(k, None)
    os.environ["MEMBOT_IMPORT_DIR"] = IMPORT
    for k, v in env.items():
        os.environ[k] = str(v)
    cart_io.CARTRIDGE_DIRS = [CARTS]
    cart_io.DATA_DIR = DATA


def fresh_world():
    """Empty carts (and so an empty registry), so limits count from zero."""
    shutil.rmtree(CARTS, ignore_errors=True)
    os.makedirs(CARTS, exist_ok=True)
    os.makedirs(DATA, exist_ok=True)


ON = dict(MEMBOT_ALLOW_CREATE=1, MEMBOT_PRINCIPAL="Test Principal")


def run(op_fn, *args, **kw):
    kw.setdefault("embed_fn", fake_embed)
    kw.setdefault("writer", "agent-under-test")
    kw.setdefault("session_id", "s1")
    try:
        return "ok", op_fn(*args, **kw)
    except cc.Refusal as r:
        return r.reason, r


try:
    # ---------------------------------------------------------------- C0
    print("C0 -- the fixture can fail")
    check("C0a data, import and code folders are disjoint",
          len({os.path.realpath(p) for p in (CARTS, IMPORT, HERE)}) == 3)
    check("C0b the carts folder is not the real one",
          os.path.realpath(CARTS) != os.path.realpath(REAL_CART_DIR))
    check("C0c the carts folder is not inside the data folder, nor the reverse",
          os.path.commonpath([os.path.realpath(CARTS), os.path.realpath(DATA)])
          not in (os.path.realpath(CARTS), os.path.realpath(DATA)))

    # ---------------------------------------------------------------- C1
    print("C1 -- off by default, each switch refused by name")
    fresh_world()
    reset()
    st, _ = run(cc.create_cartridge, "a1", writable=False)
    check("C1a not writable -> read_only", st == "read_only", st)
    st, _ = run(cc.create_cartridge, "a1", writable=True)
    check("C1b no MEMBOT_ALLOW_CREATE -> creation_disabled", st == "creation_disabled", st)
    reset(MEMBOT_ALLOW_CREATE=1)
    st, _ = run(cc.create_cartridge, "a1", writable=True)
    check("C1c no MEMBOT_PRINCIPAL -> no_principal", st == "no_principal", st)
    check("C1d nothing written while refused", snapshot(CARTS) == [], snapshot(CARTS))
    reset(**ON)
    st, res = run(cc.create_cartridge, "a1", writable=True)
    check("C1e all three on -> created", st == "ok", st)

    # ---------------------------------------------------------------- C2
    print("C2 -- an empty create is draft 1, owned by the principal, verifiable")
    final, man_path = cc.cart_paths("a1")
    check("C2a file landed in the confined carts folder",
          os.path.dirname(final) == CARTS and os.path.exists(final))
    man = json.load(open(man_path, encoding="utf-8"))
    check("C2b owner is the PRINCIPAL", man.get("owner_id") == "Test Principal", man.get("owner_id"))
    check("C2c writer is the AGENT", man.get("writer") == "agent-under-test")
    check("C2d draft 1, draft_hash == 'sha256-members-v3:' + fingerprint of the file on disk",
          man.get("draft_no") == 1 and man.get("draft_hash")
          == "sha256-members-v3:" + cart_io.fingerprint_cart_file(final), man.get("draft_hash"))
    check("C2g the draft hash IS the mount check: label == fingerprint_algo, value == fingerprint",
          man.get("draft_hash") == "%s:%s" % (man.get("fingerprint_algo"), man.get("fingerprint")))
    created = cc.cartridge_drafts("a1")
    plain = "sha256:" + hashlib.sha256(open(final, "rb").read()).hexdigest()
    check("C2h file_sha256 is a PLAIN sha256 of the file's bytes, labeled 'sha256:'",
          created["drafts"][0]["file_sha256"] == plain,
          (created["drafts"][0]["file_sha256"], plain))
    check("C2e no permission fields claimed (local perms are not enforced)",
          not any(k in man for k in ("owner_perms", "group_perms", "world_perms")))
    loaded = cart_io.load_cartridge_safe(final)
    check("C2f the server's loader digest matches the manifest (integrity gate passes)",
          loaded.get(cart_io.LOADED_FP_KEY) == man.get("fingerprint"),
          (loaded.get(cart_io.LOADED_FP_KEY), man.get("fingerprint")))

    # ---------------------------------------------------------------- C3
    print("C3 -- a create from inline text and a file")
    with open(os.path.join(IMPORT, "notes.md"), "w", encoding="utf-8") as fh:
        fh.write("Quarterly access review for the payroll system. " * 40)
    inline = "Control ID ITGC-07 requires two approvers for every vendor master change."
    st, res = run(cc.create_cartridge, "b1", texts=[inline], files=["notes.md"], writable=True)
    check("C3a created", st == "ok", st)
    final_b, man_b = cc.cart_paths("b1")
    with np.load(final_b, allow_pickle=True) as z:
        sh = [json.loads(s) for s in z["source_hashes"]]
        n_pass = len(z["passages"])
        passages_before_add = [str(t) for t in z["passages"]]
        n_meta = len(z["per_pattern_meta"])
        emb_shape = z["embeddings"].shape
    check("C3b one source record per source", [s["origin"] for s in sh] == ["inline:0", "file:notes.md"],
          [s["origin"] for s in sh])
    check("C3c raw_sha256 is the sha256 of the bytes given",
          sh[0]["raw_sha256"] == hashlib.sha256(inline.encode()).hexdigest()
          and sh[1]["raw_sha256"] == hashlib.sha256(
              open(os.path.join(IMPORT, "notes.md"), "rb").read()).hexdigest())
    check("C3d passage ranges tile the passages exactly",
          sh[0]["passages"][0] == 0 and sh[0]["passages"][1] == sh[1]["passages"][0]
          and sh[1]["passages"][1] == n_pass)
    check("C3e per_pattern_meta parallel to passages", n_meta == n_pass and emb_shape == (n_pass, 768))
    check("C3f the cart mounts through the server loader",
          len(cart_io.load_cartridge_safe(final_b).get("texts", [])) == n_pass)

    # ---------------------------------------------------------------- C4
    print("C4 -- never overwrite")
    before = cart_io.fingerprint_cart_file(final_b)
    st, _ = run(cc.create_cartridge, "b1", texts=["replacement"], writable=True)
    check("C4a an existing name is refused", st == "name_taken", st)
    check("C4b and the file is untouched", cart_io.fingerprint_cart_file(final_b) == before)

    # ---------------------------------------------------------------- C5
    print("C5 -- add makes the next draft and the chain links")
    h1 = json.load(open(man_b, encoding="utf-8"))["draft_hash"]
    gen_before = cart_generation.read_generation(final_b)["generation"]
    st, res = run(cc.add_to_cartridge, "b1", texts=["A second memo about segregation of duties."],
                  writable=True)
    check("C5a added", st == "ok", st)
    check("C5b draft 2, prev_draft_hash == draft 1's hash",
          st == "ok" and res["draft_no"] == 2 and res["prev_draft_hash"] == h1)
    check("C5c draft_hash == fingerprint of the file now on disk",
          st == "ok" and res["draft_hash"]
          == "sha256-members-v3:" + cart_io.fingerprint_cart_file(final_b))
    check("C5g the reply carries file_sha256, and it matches the bytes now on disk",
          st == "ok" and res["file_sha256"]
          == "sha256:" + hashlib.sha256(open(final_b, "rb").read()).hexdigest())
    with np.load(final_b, allow_pickle=True) as z:
        # ⛔ Compared against what was captured BEFORE the add. Comparing the new file to
        #   itself (the first draft of this arm) could never fail.
        check("C5d the earlier passages are kept, in order, and new ones follow",
              [str(t) for t in z["passages"]][:n_pass] == passages_before_add
              and len(z["passages"]) > n_pass)
    check("C5e the generation was bumped, so mounted views go stale",
          cart_generation.read_generation(final_b)["generation"] == gen_before + 1)
    hist = cc.cartridge_drafts("b1")
    check("C5f cartridge_drafts reports both drafts, owner = principal",
          [d["draft_no"] for d in hist["drafts"]] == [1, 2] and hist["owner"] == "Test Principal")

    # ---------------------------------------------------------------- C6
    print("C6 -- a file changed outside the tool is refused BEFORE it is parsed")
    with open(final_b, "ab") as fh:
        fh.write(b"\x00")
    st, _ = run(cc.add_to_cartridge, "b1", texts=["more"], writable=True)
    check("C6a modified_outside", st == "modified_outside", st)
    st, _ = run(cc.add_to_cartridge, "never-made", texts=["x"], writable=True)
    check("C6b a cart this tool did not create is refused", st == "not_created_here", st)

    # ---------------------------------------------------------------- C7
    print("C7 -- the import root, in both directions")
    fresh_world()
    reset(**ON)
    with open(os.path.join(IMPORT, "in.txt"), "w") as fh:
        fh.write("inside the root")
    with open(os.path.join(OUTSIDE, "secret.txt"), "w") as fh:
        fh.write("outside the root")
    st, _ = run(cc.create_cartridge, "c-in", files=["in.txt"], writable=True)
    check("C7a a file under the root is accepted", st == "ok", st)
    st, _ = run(cc.create_cartridge, "c-dotdot", files=["../outside/secret.txt"], writable=True)
    check("C7b ../ out of the root is refused", st == "outside_import_root", st)
    st, _ = run(cc.create_cartridge, "c-abs", files=[os.path.join(OUTSIDE, "secret.txt")],
                writable=True)
    check("C7c an absolute path outside is refused", st == "outside_import_root", st)
    link = os.path.join(IMPORT, "link-out")
    try:
        os.symlink(OUTSIDE, link, target_is_directory=True)
        made_link = True
    except (OSError, NotImplementedError) as e:
        made_link = False
        print("  SKIP  C7d symlink out (cannot create a symlink here: %s)" % e)
    if made_link:
        st, _ = run(cc.create_cartridge, "c-link", files=["link-out/secret.txt"], writable=True)
        check("C7d a symlink pointing out is refused", st == "outside_import_root", st)
    if os.name == "nt":
        junction = os.path.join(IMPORT, "junction-out")
        rc = os.system('mklink /J "%s" "%s" >NUL 2>&1' % (junction, OUTSIDE))
        if rc == 0 and os.path.isdir(junction):
            st, _ = run(cc.create_cartridge, "c-junc", files=["junction-out/secret.txt"],
                        writable=True)
            check("C7e a Windows junction pointing out is refused", st == "outside_import_root", st)
        else:
            print("  SKIP  C7e junction (mklink /J failed, rc=%s)" % rc)
    np.savez(os.path.join(IMPORT, "evil.npz"), a=np.zeros(2))
    st, _ = run(cc.create_cartridge, "c-npz", files=["evil.npz"], writable=True)
    check("C7f an .npz source is refused by type", st == "file_type", st)
    saved_max = cc.MAX_SOURCE_BYTES
    cc.MAX_SOURCE_BYTES = 10
    st, _ = run(cc.create_cartridge, "c-big", texts=["x" * 11], writable=True)
    check("C7g a source over the size cap is refused", st == "source_too_large", st)
    st, _ = run(cc.create_cartridge, "c-small", texts=["x" * 10], writable=True)
    check("C7h a source at the cap is accepted", st == "ok", st)
    cc.MAX_SOURCE_BYTES = saved_max
    check("C7i nothing from OUTSIDE reached any cart",
          all("outside the root" not in str(t)
              for f in os.listdir(CARTS) if f.endswith(".cart.npz")
              for t in cart_io.load_cartridge_safe(os.path.join(CARTS, f))["texts"]))

    # ---------------------------------------------------------------- C8
    print("C8 -- limits refuse at the ceiling, by name, and allow below it")
    fresh_world()
    reset(MEMBOT_CREATE_MAX_PER_SESSION=2, **ON)
    st1, _ = run(cc.create_cartridge, "l1", writable=True)
    st2, _ = run(cc.create_cartridge, "l2", writable=True)
    st3, r3 = run(cc.create_cartridge, "l3", writable=True)
    check("C8a below the session ceiling, allowed", st1 == "ok" and st2 == "ok", (st1, st2))
    check("C8b at the ceiling, refused naming per_session 2 of 2",
          st3 == "limit" and r3.fields.get("limit") == "per_session"
          and r3.fields.get("current") == 2 and r3.fields.get("max") == 2,
          getattr(r3, "fields", r3))
    st4, _ = run(cc.create_cartridge, "l4", writable=True, session_id="s2")
    check("C8c another session is not blocked by the first one's count", st4 == "ok", st4)
    fresh_world()
    reset(MEMBOT_CREATE_MAX_PER_HOUR=1, **ON)
    run(cc.create_cartridge, "h1", writable=True)
    st, r = run(cc.create_cartridge, "h2", writable=True, session_id="s9")
    check("C8d per_hour refuses by name", st == "limit" and r.fields.get("limit") == "per_hour",
          getattr(r, "fields", r))
    fresh_world()
    reset(MEMBOT_CREATE_MAX_PER_PRINCIPAL=1, **ON)
    run(cc.create_cartridge, "p1", writable=True)
    st, r = run(cc.create_cartridge, "p2", writable=True, session_id="s8")
    check("C8e per_principal refuses by name",
          st == "limit" and r.fields.get("limit") == "per_principal", getattr(r, "fields", r))
    reset(MEMBOT_CREATE_MAX_PER_SESSION="five", **ON)
    st, _ = run(cc.create_cartridge, "bad", writable=True)
    check("C8f a malformed limit refuses rather than defaulting", st == "bad_config", st)
    fresh_world()
    reset(MEMBOT_CREATE_MAX_CART_MB=0, **ON)
    st, r = run(cc.create_cartridge, "mb", texts=["tiny"], writable=True)
    check("C8g max_cart_mb refuses by name, and nothing lands",
          st == "limit" and r.fields.get("limit") == "max_cart_mb"
          and not os.path.exists(cc.cart_paths("mb")[0]), getattr(r, "fields", r))

    # ---------------------------------------------------------------- C9
    print("C9 -- redaction fails closed on inline text")
    fresh_world()
    reset(**ON)
    secret = "sk-ant-api03-" + "A" * 40
    st, _ = run(cc.create_cartridge, "r1", texts=["the key is %s ok" % secret], writable=True)
    check("C9a an inline secret is refused in the default mode", st == "redaction", st)
    check("C9b and no cart landed", not os.path.exists(cc.cart_paths("r1")[0]))
    st, _ = run(cc.create_cartridge, "r2", texts=["the key is in the vault"], writable=True)
    check("C9c clean text passes", st == "ok", st)

    # ---------------------------------------------------------------- C10
    print("C10 -- the journals verify")
    run(cc.add_to_cartridge, "r2", texts=["second draft"], writable=True)
    v_reg = journal.verify(cc.registry_path())
    v_cart = journal.verify(journal.journal_path_for(cc.cart_paths("r2")[0]))
    check("C10a registry verifies", v_reg.get("ok") is True, v_reg.get("first_break"))
    check("C10b the cart's own journal verifies", v_cart.get("ok") is True, v_cart.get("first_break"))
    ops = [e["op"] for e in journal.replay(cc.registry_path())]
    check("C10c registry holds create then draft", ops == ["create", "draft"], ops)

    # ---------------------------------------------------------------- C11
    print("C11 -- a failure at the replace says INCOMPLETE, never ok")
    real_replace = cc.os.replace

    def boom(src, dst):
        if dst.endswith(".cart.npz"):
            raise OSError("simulated")
        return real_replace(src, dst)
    cc.os.replace = boom
    try:
        text, env, code = cc.reply("create_cartridge", cc.create_cartridge, "inc",
                                   writable=True, writer="w", embed_fn=fake_embed)
    finally:
        cc.os.replace = real_replace
    check("C11a status incomplete, HTTP 500",
          env.get("status") == "incomplete" and code == 500, (env.get("status"), code))
    check("C11b the reply text says INCOMPLETE", "INCOMPLETE" in text)
    check("C11c the first line is a parseable MEMBOT-META",
          text.startswith("MEMBOT-META ") and json.loads(text.split("\n", 1)[0][12:])["status"]
          == "incomplete")

    # ---------------------------------------------------------------- C12
    print("C12 -- write confinement: nothing outside the sandbox changed")
    check("C12a the real cartridges folder is unchanged", snapshot(REAL_CART_DIR) == real_before,
          sorted(set(snapshot(REAL_CART_DIR)) ^ set(real_before)))
    check("C12b no temp build folder was left behind",
          not [f for f in os.listdir(CARTS) if f.startswith(".creating-")])
    check("C12c the data folder received NOTHING (registry and drafts follow the carts)",
          os.listdir(DATA) == [], os.listdir(DATA))
    check("C12d the membot code folder is unchanged at the top level",
          snapshot(HERE) == real_code_before,
          sorted(set(snapshot(HERE)) ^ set(real_code_before)))
    check("C12e the registry sits beside the carts",
          os.path.dirname(cc.registry_path()) == CARTS)

    # ---------------------------------------------------------------- C13
    print("C13 -- retained drafts stay inside the carts folder and are never listed")
    fresh_world()
    reset(MEMBOT_KEEP_ALL_DRAFTS=1, **ON)
    run(cc.create_cartridge, "keep", texts=["one"], writable=True)
    run(cc.add_to_cartridge, "keep", texts=["two"], writable=True)
    kept = os.path.join(cc.drafts_dir("keep"), "keep.draft-1.cart.npz")
    check("C13a draft 1's file was kept, under the carts folder",
          os.path.exists(kept) and os.path.realpath(kept).startswith(os.path.realpath(CARTS)))
    top_level_carts = sorted(f for f in os.listdir(CARTS)
                             if f.endswith(".npz") or f.endswith(".pkl"))
    check("C13b only the live cart is at the top level, where find_cartridges looks",
          top_level_carts == ["keep.cart.npz"], top_level_carts)

    # ---------------------------------------------------------------- C14
    # ⭐⭐ THE THIRD-PARTY FINDING, REPRODUCED. On 2026-12-13 an outside agent created
    #   carts with create_cartridge and then wrote to them through Membox. The Membox
    #   write rebuilt each manifest from scratch (owner, writer and draft fields gone)
    #   and rewrote the file, so the next add_to_cartridge was refused as "modified
    #   outside this tool". ⇒ This arm runs the REAL Membox write path
    #   (multi_cart.imprint_with_meta), only with the embedding model replaced.
    print("C14 -- another Membot door writes a created cart: owner kept, draft recorded")
    fresh_world()
    reset(**ON)
    import embed as _embed
    import multi_cart as _mc
    _real_embed_text = _embed.embed_text
    _embed.embed_text = lambda text, prefix="search_query": fake_embed(text)
    try:
        st, r1 = run(cc.create_cartridge, "mbx", texts=["first note"],
                     briefing="what this cart is for", writable=True)
        path_mbx, man_mbx = cc.cart_paths("mbx")
        _mc.mount(path_mbx, "mbx")
        try:
            _mc.imprint_with_meta("mbx", "an agent's finding", {"agent_id": "agent-x"},
                                  writer="agent-x")
        finally:
            _mc.unmount("mbx")
    finally:
        _embed.embed_text = _real_embed_text
    man = json.load(open(man_mbx, encoding="utf-8"))
    check("C14a the Membox write kept the OWNER and how the cart was made",
          man.get("owner_id") == "Test Principal" and man.get("created_via") == "create_cartridge",
          {k: man.get(k) for k in ("owner_id", "created_via")})
    check("C14b and kept the briefing (save paths used to erase it)",
          man.get("briefing") == "what this cart is for", man.get("briefing"))
    hist = cc.cartridge_drafts("mbx")["drafts"]
    check("C14c the Membox write is recorded as draft 2, by its writer, through its door",
          len(hist) == 2 and hist[1]["draft_no"] == 2 and hist[1]["via"] == "membox_imprint"
          and hist[1]["writer"] == "agent-x"
          and hist[1]["prev_draft_hash"] == hist[0]["draft_hash"],
          [(d["draft_no"], d["via"], d["writer"]) for d in hist])
    check("C14d the manifest's draft_hash is the file's current fingerprint",
          man.get("draft_no") == 2
          and man.get("draft_hash") == "sha256-members-v3:" + cart_io.fingerprint_cart_file(path_mbx))
    st, r = run(cc.add_to_cartridge, "mbx", texts=["added after the agent wrote"], writable=True)
    check("C14e add_to_cartridge is NOT refused after a legitimate Membot write (draft 3)",
          st == "ok" and r["draft_no"] == 3, st if st != "ok" else r["draft_no"])
    v = journal.verify(cc.registry_path())
    check("C14f the registry still verifies after a write from another door",
          v.get("ok") is True, v.get("first_break"))
    check("C14g a cart NOT made by create_cartridge is ignored, not adopted",
          cc.record_external_write(os.path.join(CARTS, "stranger.cart.npz"), "w", "x") is None)
    with np.load(path_mbx, allow_pickle=True) as z:
        sh_after = [json.loads(s) for s in z["source_hashes"]] if "source_hashes" in z.files else []
        ppm_after = cart_io.decode_per_pattern_meta(z["per_pattern_meta"]) or []
        n_after = len(z["passages"])
    check("C14h source_hashes SURVIVED the Membox write (it used to be dropped)",
          [s["origin"] for s in sh_after] == ["inline:0", "inline:0"],
          [s["origin"] for s in sh_after])
    check("C14i per-passage provenance SURVIVED too: the first passage still names its source",
          len(ppm_after) == n_after and ppm_after[0].get("source") == "inline:0",
          (len(ppm_after), n_after, ppm_after[:1]))

    # ---------------------------------------------------------------- C15
    print("C15 -- one decoder for every per_pattern_meta encoding in the wild")
    recs = [{"source": "a"}, {"source": "b"}]
    enc = {
        "1-d of dicts (builder)": np.array(recs, dtype=object),
        "0-d JSON string (Membox)": np.array(json.dumps(recs), dtype=object),
        "0-d wrapping a list": np.array(None, dtype=object),
        "elements as JSON strings": np.array([json.dumps(r) for r in recs], dtype=object),
    }
    enc["0-d wrapping a list"] = np.empty((), dtype=object)
    enc["0-d wrapping a list"][()] = recs
    for label, arr in enc.items():
        check("C15 %s decodes to the same records" % label,
              cart_io.decode_per_pattern_meta(arr) == recs, cart_io.decode_per_pattern_meta(arr))
    check("C15 0-d wrapping None is 'no list', not an empty one",
          cart_io.decode_per_pattern_meta(np.array(None, dtype=object)) is None)

finally:
    for k, v in _saved_env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    cart_io.CARTRIDGE_DIRS, cart_io.DATA_DIR = _saved_dirs
    shutil.rmtree(ROOT, ignore_errors=True)

print()
print("%d passed, %d failed" % (_passes, len(_fails)))
if _fails:
    print("FAILED: %s" % ", ".join(_fails))
sys.exit(1 if _fails else 0)
