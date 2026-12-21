"""Sealed cartridges (seal.py): every rule, in BOTH states.

Andy Grossberg and Claude, Waving Cat Learning Systems, 2026-12-20.

WHAT SETS THE BAR. Every refusal has a sibling arm where the same check, with the rule
satisfied, passes -- otherwise a gate that refuses everything would score the same as a
working one. And the attacks are the realistic ones: an attacker who changes a cart also
rebuilds its manifest, and an attacker who changes a seal also re-signs it with a key of
their own. A test that only flips a byte and leaves the manifest stale tests the manifest,
not the seal.

No server and no embedding model. Keys go to a temp folder; the test asserts the real
~/.membot was not touched.

Run from membot/:  python tests/test_seal.py > <log> 2>&1
NO MARKER GLYPHS IN OUTPUT. This prints to a cp1252 console.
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

import cart_io  # noqa: E402
import cartridge_builder as cb  # noqa: E402
import journal  # noqa: E402
import seal  # noqa: E402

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
    seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
    return np.random.default_rng(seed).standard_normal(768).astype(np.float32)


ENV_KEYS = ("MEMBOT_PRINCIPAL", "MEMBOT_SEAL_KEY_FILE", "MEMBOT_SEAL_TRUSTED_KEYS",
            "MEMBOT_REQUIRE_SEAL")
_saved_env = {k: os.environ.get(k) for k in ENV_KEYS}
_saved_default_key = seal.DEFAULT_KEY_PATH
REAL_DEFAULT_KEY = seal.DEFAULT_KEY_PATH
real_key_existed = os.path.exists(REAL_DEFAULT_KEY)

ROOT = tempfile.mkdtemp(prefix="seal-test-")
CARTS = os.path.join(ROOT, "carts")
KEYS = os.path.join(ROOT, "keys")
for d in (CARTS, KEYS):
    os.makedirs(d, exist_ok=True)
KEY_A = os.path.join(KEYS, "a.pem")
KEY_B = os.path.join(KEYS, "b.pem")


def env(**kv):
    for k in ENV_KEYS:
        os.environ.pop(k, None)
    os.environ["MEMBOT_PRINCIPAL"] = "Test Principal"
    os.environ["MEMBOT_SEAL_KEY_FILE"] = KEY_A
    for k, v in kv.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = str(v)


def make_cart(name, texts):
    emb = np.stack([fake_embed(t) for t in texts]).astype(np.float32)
    path, _mb, _fp = cb.save_cartridge(CARTS, name, emb, texts)
    return path


def attacker_rebuild(name, texts):
    """Membot's own builder refuses to overwrite a sealed cart, so the attacker builds the
    altered cart ELSEWHERE, with a manifest that matches it, and copies both over."""
    side = tempfile.mkdtemp(dir=ROOT)
    emb = np.stack([fake_embed(t) for t in texts]).astype(np.float32)
    src, _mb, _fp = cb.save_cartridge(side, name, emb, texts)
    shutil.copy(src, os.path.join(CARTS, os.path.basename(src)))
    man = src.rsplit(".", 1)[0] + "_manifest.json"
    shutil.copy(man, os.path.join(CARTS, os.path.basename(man)))
    return os.path.join(CARTS, os.path.basename(src))


def do_seal(path, **kw):
    kw.setdefault("principal", os.environ.get("MEMBOT_PRINCIPAL", ""))
    kw.setdefault("requested_by", "tester")
    try:
        return "ok", seal.seal_cartridge(path, **kw)
    except seal.SealRefusal as r:
        return r.reason, r


def add_entry(path, op, writer="someone"):
    return journal.append_to_cart(path, writer, "CLI", op, {"cart": seal.cart_name_of(path)},
                                  {"t": op})


def rewrite_seal(path, mutate, resign_with=None):
    """Edit the seal payload; optionally re-sign it with another key (the attacker's)."""
    sp = seal.seal_path_for(path)
    doc = json.loads(sp.read_text(encoding="utf-8"))
    mutate(doc["payload"])
    if resign_with is not None:
        from cryptography.hazmat.primitives import serialization
        with open(resign_with, "rb") as fh:
            k = serialization.load_pem_private_key(fh.read(), password=None)
        pub = seal._public_raw(k)
        doc["payload"]["public_key"] = seal._b64(pub)
        doc["payload"]["key_id"] = seal.key_id_for(pub)
        doc["signature"] = seal._b64(k.sign(seal._canonical(doc["payload"])))
    sp.write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")


try:
    seal.generate_key_file(KEY_A)
    seal.generate_key_file(KEY_B)

    # ------------------------------------------------------------------ S0
    print("S0 -- the fixture can fail")
    env()
    check("S0a keys and carts are different folders",
          os.path.realpath(KEYS) != os.path.realpath(CARTS))
    check("S0b the configured key is the temp one, not the real default",
          seal.configured_key_path() == (KEY_A, True))
    ka = seal.own_key_id()
    env(MEMBOT_SEAL_KEY_FILE=KEY_B)
    kb = seal.own_key_id()
    check("S0c the two test keys are different keys", ka and kb and ka != kb, (ka, kb))
    env()

    # ------------------------------------------------------------------ S1
    print("S1 -- an unsealed cart behaves exactly as before")
    plain = make_cart("plain", ["alpha one", "beta two"])
    rep = seal.verify_cartridge(plain)
    check("S1a verify says NOT_SEALED", rep["verdict"] == seal.NOT_SEALED, rep["verdict"])
    check("S1b is_sealed is False", not seal.is_sealed(plain))
    ok, why, _ = seal.mount_gate(plain, None)
    check("S1c the mount gate lets it through when nothing is required", ok, why)
    try:
        seal.refuse_if_sealed(plain, "save")
        check("S1d a write guard does not fire on an unsealed cart", True)
    except seal.SealRefusal as r:
        check("S1d a write guard does not fire on an unsealed cart", False, r.message)

    # ------------------------------------------------------------------ S2
    print("S2 -- seal refuses by name, and each refusal leaves nothing behind")
    r2 = make_cart("refusals", ["gamma", "delta"])
    st, _ = do_seal(r2, principal="")
    check("S2a no principal -> no_principal", st == "no_principal", st)
    st, _ = do_seal(r2, after_seal="sometimes")
    check("S2b an after_seal that is neither notes_only nor nothing -> bad_after_seal", st == "bad_after_seal", st)
    st, _ = do_seal(os.path.join(CARTS, "nope.cart.npz"))
    check("S2c a missing cart -> missing", st == "missing", st)
    man = r2.rsplit(".", 1)[0] + "_manifest.json"
    shutil.copy(man, man + ".bak")
    os.remove(man)
    st, _ = do_seal(r2)
    check("S2d no manifest -> no_manifest", st == "no_manifest", st)
    m = json.load(open(man + ".bak", encoding="utf-8"))
    m["fingerprint_algo"] = cart_io.V2_ALGO
    json.dump(m, open(man, "w", encoding="utf-8"))
    st, _ = do_seal(r2)
    check("S2e a v2 manifest -> legacy_manifest", st == "legacy_manifest", st)
    m["fingerprint_algo"] = cart_io.FINGERPRINT_ALGO
    m["fingerprint"] = "0" * 64
    json.dump(m, open(man, "w", encoding="utf-8"))
    st, _ = do_seal(r2)
    check("S2f a cart that no longer matches its manifest -> manifest_mismatch",
          st == "manifest_mismatch", st)
    env(MEMBOT_SEAL_KEY_FILE=os.path.join(KEYS, "not-there.pem"))
    shutil.copy(man + ".bak", man)
    st, _ = do_seal(r2)
    check("S2g a configured key file that is missing -> key_missing", st == "key_missing", st)
    check("S2h ...and no key was generated at the configured path",
          not os.path.exists(os.path.join(KEYS, "not-there.pem")))
    check("S2i after every refusal the cart is still unsealed (no seal file, no journal seal)",
          not seal.is_sealed(r2))
    env()
    st, _ = do_seal(r2)
    check("S2j SIBLING: the same cart, every rule satisfied, seals", st == "ok", st)

    # ------------------------------------------------------------------ S3
    print("S3 -- a clean seal verifies, and says what it vouches for")
    c = make_cart("evidence", ["the control was tested", "the reviewer signed"])
    add_entry(c, "store", writer="builder")
    st, out = do_seal(c, after_seal=seal.AFTER_NOTES_ONLY)   # S5 adds notes to this one
    check("S3a seal succeeds", st == "ok", st)
    check("S3b the seal file sits BESIDE the cart",
          seal.seal_path_for(c).exists() and os.path.dirname(str(seal.seal_path_for(c))) == CARTS)
    rep = seal.verify_cartridge(c)
    check("S3c verify: INTACT", rep["verdict"] == seal.INTACT, rep.get("problems"))
    check("S3d signature valid, by this server's own key",
          rep["signature"]["valid"] and rep["signature"]["trust"] == "this_server",
          rep["signature"])
    check("S3e evidence unchanged, and the plain file sha256 matches",
          rep["evidence"]["unchanged"] and rep["evidence"]["file_sha256_matches"])
    check("S3f the seal recorded the journal head as it was (seq 1)",
          rep["annotations"]["entries_at_seal"] == 1, rep["annotations"])
    check("S3g nothing appended since sealing",
          rep["annotations"]["appended_since_seal"] == 0, rep["annotations"])
    check("S3h sealed_by is the PRINCIPAL; requested_by is the caller",
          out["sealed_by"] == "Test Principal" and out["requested_by"] == "tester")
    check("S3i the journal recorded the seal as its own event",
          (seal.journal_seal_entry(c) or {}).get("op") == "seal")
    ok, why, _ = seal.mount_gate(c, None)
    check("S3j the mount gate lets an intact sealed cart through", ok and "SEAL_INTACT" in why,
          why)
    check("S3k the plain file sha256 in the seal is what sha256sum would print",
          out["file_sha256"] == "sha256:" + hashlib.sha256(open(c, "rb").read()).hexdigest())

    # ------------------------------------------------------------------ S4
    print("S4 -- one-way")
    st, _ = do_seal(c)
    check("S4a sealing twice -> already_sealed", st == "already_sealed", st)
    try:
        seal.refuse_if_sealed(c, "save_cartridge")
        check("S4b a write guard fires on a sealed cart", False)
    except seal.SealRefusal as r:
        check("S4b a write guard fires on a sealed cart, naming the op",
              r.reason == "sealed" and "save_cartridge" in r.message, r.message)

    # ------------------------------------------------------------------ S5
    print("S5 -- after_seal=notes_only: notes may land, evidence writes may not")
    add_entry(c, "note")
    add_entry(c, "perm_change")
    rep = seal.verify_cartridge(c)
    check("S5a two annotations after sealing: still INTACT",
          rep["verdict"] == seal.INTACT, rep.get("problems"))
    check("S5b ...and reported, by kind", rep["annotations"]["appended_since_seal"] == 2
          and rep["annotations"]["appended_by_op"] == {"note": 1, "perm_change": 1},
          rep["annotations"])
    try:
        seal.refuse_note_if_nothing_allowed(c, "note_add")
        check("S5c notes are NOT refused on a notes_only seal", True)
    except seal.SealRefusal as r:
        check("S5c notes are NOT refused on a notes_only seal", False, r.message)
    add_entry(c, "store")
    rep = seal.verify_cartridge(c)
    check("S5d a STORE after sealing breaks the seal (writes_after_seal)",
          rep["verdict"] == seal.BROKEN and "writes_after_seal" in rep["problems"],
          rep.get("problems"))
    ok, why, _ = seal.mount_gate(c, None)
    check("S5e ...and the mount gate refuses it", not ok and "SEAL_BROKEN" in why, why)

    # ------------------------------------------------------------------ S6
    print("S6 -- after_seal=nothing: fully read-only, the sealer's choice, signed in")
    f = make_cart("frozen", ["final answer"])
    st, out = do_seal(f, after_seal=seal.AFTER_NOTHING)
    check("S6a seal with nothing allowed after", st == "ok" and out["after_seal"] == "nothing", st)
    check("S6b read-only and nothing appended: INTACT",
          seal.verify_cartridge(f)["verdict"] == seal.INTACT)
    try:
        seal.refuse_note_if_nothing_allowed(f, "note_add")
        check("S6c a note is refused on a read-only seal", False)
    except seal.SealRefusal as r:
        check("S6c a note is refused on a read-only seal", r.reason == "nothing_after_seal", r.reason)
    add_entry(f, "note")
    rep = seal.verify_cartridge(f)
    check("S6d a note slipped in anyway breaks a read-only seal",
          rep["verdict"] == seal.BROKEN and "writes_after_seal" in rep["problems"],
          rep.get("problems"))
    rewrite_seal(f, lambda p: p.__setitem__("after_seal", "notes_only"))
    rep = seal.verify_cartridge(f)
    check("S6e editing the seal from nothing to notes_only breaks the SIGNATURE",
          "bad_signature" in rep["problems"], rep.get("problems"))
    f2 = make_cart("whosealed", ["w"])
    do_seal(f2)
    check("S6f baseline: a fresh seal's signature is valid",
          seal.verify_cartridge(f2)["signature"]["valid"])
    rewrite_seal(f2, lambda p: p.__setitem__("sealed_by", "Somebody Else"))
    rep = seal.verify_cartridge(f2)
    # Two independent detections: the signature, and the journal's hash of the seal file.
    check("S6g editing WHO sealed it breaks the signature AND the journal's record of the seal",
          sorted(rep["problems"]) == ["bad_signature", "seal_file_replaced"],
          rep.get("problems"))

    # ------------------------------------------------------------------ S7
    print("S7 -- the evidence changes, and the attacker rebuilds the manifest too")
    e = make_cart("tamper", ["revenue was 100", "approved by the controller"])
    do_seal(e)
    check("S7a baseline INTACT", seal.verify_cartridge(e)["verdict"] == seal.INTACT)
    try:
        make_cart("tamper", ["revenue was 900", "approved by the controller"])
        check("S7a2 Membot's own builder refuses to rebuild a sealed cart", False)
    except seal.SealRefusal:
        check("S7a2 Membot's own builder refuses to rebuild a sealed cart", True)
    attacker_rebuild("tamper", ["revenue was 900", "approved by the controller"])
    fp, man_fp = (cart_io.fingerprint_cart_file(e),
                  json.load(open(e.rsplit(".", 1)[0] + "_manifest.json"))["fingerprint"])
    check("S7b precondition: the rebuilt manifest MATCHES the tampered cart", fp == man_fp)
    rep = seal.verify_cartridge(e)
    check("S7c the seal catches it anyway (evidence_changed, file_bytes_changed)",
          rep["verdict"] == seal.BROKEN and "evidence_changed" in rep["problems"]
          and "file_bytes_changed" in rep["problems"], rep.get("problems"))
    ok, why, _ = seal.mount_gate(e, cart_io.fingerprint_cart_file(e))
    check("S7d the mount gate refuses it, using the LOADER's digest", not ok, why)

    # ------------------------------------------------------------------ S8
    print("S8 -- the attacker re-signs the seal with a key of their own")
    a = make_cart("resign", ["one", "two"])
    do_seal(a)
    attacker_rebuild("resign", ["one", "TWO CHANGED"])
    new_fp = cart_io.fingerprint_cart_file(a)
    new_sha = seal.file_sha256(a)

    def forge(p):
        p["fingerprint"] = new_fp
        p["sealed_hash"] = "%s:%s" % (cart_io.FINGERPRINT_ALGO, new_fp)
        p["file_sha256"] = new_sha
    rewrite_seal(a, forge, resign_with=KEY_B)
    rep = seal.verify_cartridge(a)
    check("S8a precondition: the forged signature itself is VALID", rep["signature"]["valid"],
          rep["signature"])
    check("S8b ...by a key this server does not trust", rep["signature"]["trust"] == "unknown",
          rep["signature"])
    check("S8c ...and the journal's record of the seal no longer matches the seal file",
          "seal_file_replaced" in rep["problems"], rep.get("problems"))
    check("S8d verdict BROKEN", rep["verdict"] == seal.BROKEN)

    # ------------------------------------------------------------------ S9
    print("S9 -- deleting the seal does not unseal the cart")
    d = make_cart("stripped", ["x", "y"])
    do_seal(d)
    os.remove(str(seal.seal_path_for(d)))
    check("S9a is_sealed is still True (the journal says so)", seal.is_sealed(d))
    rep = seal.verify_cartridge(d)
    check("S9b verify: BROKEN, seal_missing",
          rep["verdict"] == seal.BROKEN and rep["problems"] == ["seal_missing"], rep)
    ok, why, _ = seal.mount_gate(d, None)
    check("S9c the mount gate refuses it", not ok, why)
    try:
        seal.refuse_if_sealed(d, "save_cartridge")
        check("S9d writes are still refused", False)
    except seal.SealRefusal:
        check("S9d writes are still refused", True)

    # ------------------------------------------------------------------ S10
    print("S10 -- the history before the seal is rewritten")
    h = make_cart("history", ["p", "q"])
    add_entry(h, "store", writer="original-writer")
    do_seal(h)
    jp = journal.journal_path_for(h)
    lines = jp.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first["writer"] = "someone-else"
    lines[0] = json.dumps(first, sort_keys=True)
    jp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rep = seal.verify_cartridge(h)
    check("S10a a rewritten pre-seal entry breaks the chain and the seal",
          rep["verdict"] == seal.BROKEN and "journal_broken" in rep["problems"],
          rep.get("problems"))

    # ------------------------------------------------------------------ S11
    print("S11 -- an annotation removed from the end is caught by the mark")
    t = make_cart("trailing", ["m", "n"])
    do_seal(t, after_seal=seal.AFTER_NOTES_ONLY)
    add_entry(t, "note")
    check("S11a baseline INTACT with one note", seal.verify_cartridge(t)["verdict"] == seal.INTACT)
    jp = journal.journal_path_for(t)
    lines = jp.read_text(encoding="utf-8").splitlines()
    jp.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    rep = seal.verify_cartridge(t)
    check("S11b the deleted note is caught (high_water_mark mismatch)",
          rep["verdict"] == seal.BROKEN and rep["annotations"]["high_water_mark"] == "mismatch",
          rep.get("annotations"))

    # ------------------------------------------------------------------ S12
    print("S12 -- MEMBOT_REQUIRE_SEAL, both states of every value")
    good = make_cart("good", ["fine"])
    do_seal(good)
    env(MEMBOT_REQUIRE_SEAL="sealed")
    check("S12a required=sealed: an unsealed cart is refused", not seal.mount_gate(plain, None)[0])
    check("S12b required=sealed: an intact sealed cart loads", seal.mount_gate(good, None)[0])
    env(MEMBOT_REQUIRE_SEAL="trusted", MEMBOT_SEAL_KEY_FILE=KEY_B)
    ok, why, _ = seal.mount_gate(good, None)
    check("S12c required=trusted: sealed by a key this server does not know -> refused",
          not ok and "SEAL_UNTRUSTED" in why, why)
    env(MEMBOT_REQUIRE_SEAL="trusted", MEMBOT_SEAL_KEY_FILE=KEY_B,
        MEMBOT_SEAL_TRUSTED_KEYS=ka)
    check("S12d ...SIBLING: the same cart once its key is listed -> loads",
          seal.mount_gate(good, None)[0])
    env(MEMBOT_REQUIRE_SEAL="maybe")
    check("S12e a misspelt requirement refuses rather than switching itself off",
          not seal.mount_gate(good, None)[0] and not seal.mount_gate(plain, None)[0])
    env(MEMBOT_REQUIRE_SEAL="off")
    check("S12f SIBLING: required=off loads the unsealed cart", seal.mount_gate(plain, None)[0])
    env()

    # ------------------------------------------------------------------ S13
    print("S13 -- zero config: a key is made on first seal, once, outside the carts")
    seal.DEFAULT_KEY_PATH = os.path.join(KEYS, "home", ".membot", "seal_ed25519.pem")
    env(MEMBOT_SEAL_KEY_FILE=None)
    check("S13a precondition: no default key yet", not os.path.exists(seal.DEFAULT_KEY_PATH))
    z1 = make_cart("zero1", ["a"])
    st, o1 = do_seal(z1)
    check("S13b first seal with nothing configured succeeds and makes a key",
          st == "ok" and o1["key_generated"] and os.path.exists(seal.DEFAULT_KEY_PATH), st)
    z2 = make_cart("zero2", ["b"])
    st, o2 = do_seal(z2)
    check("S13e the DEFAULT is fully read-only (after_seal=nothing)",
          st == "ok" and o1["after_seal"] == "nothing" and o2["after_seal"] == "nothing",
          (o1.get("after_seal"), o2.get("after_seal")))
    check("S13c the second seal REUSES that key",
          st == "ok" and not o2["key_generated"] and o2["key_id"] == o1["key_id"])
    check("S13d the key is not in the carts folder",
          os.path.commonpath([os.path.realpath(seal.DEFAULT_KEY_PATH), os.path.realpath(CARTS)])
          != os.path.realpath(CARTS))
    seal.DEFAULT_KEY_PATH = _saved_default_key
    env()

    # ------------------------------------------------------------------ S14
    print("S14 -- the CLI needs the name typed again, and does nothing without it")
    cl = make_cart("clicart", ["c"])
    rc = seal._main(["seal", cl])
    check("S14a no --confirm: exit 2 and NOT sealed", rc == 2 and not seal.is_sealed(cl), rc)
    rc = seal._main(["seal", cl, "--confirm", "wrong-name"])
    check("S14b the wrong name: exit 2 and NOT sealed", rc == 2 and not seal.is_sealed(cl), rc)
    rc = seal._main(["seal", cl, "--confirm", "clicart", "--after-seal", "nothing"])
    check("S14c SIBLING: the right name seals",
          rc == 0 and seal.after_seal_of(cl) == "nothing", rc)
    check("S14d verify via the CLI exits 0 on an intact seal",
          seal._main(["verify", cl]) == 0)
    cl2 = make_cart("clicart2", ["c2"])
    rc = seal._main(["seal", cl2, "--confirm", "clicart2"])
    check("S14e the CLI's default is fully read-only too",
          rc == 0 and seal.after_seal_of(cl2) == "nothing", rc)
    cl3 = make_cart("clicart3", ["c3"])
    rc = seal._main(["seal", cl3, "--confirm", "clicart3", "--after-seal", "notes_only"])
    check("S14f SIBLING: --after-seal notes_only is honored",
          rc == 0 and seal.after_seal_of(cl3) == "notes_only", rc)

    # ------------------------------------------------------------------ S15
    print("S15 -- the real home folder was never touched")
    check("S15a ~/.membot/seal_ed25519.pem exists now only if it existed before",
          os.path.exists(REAL_DEFAULT_KEY) == real_key_existed)

finally:
    seal.DEFAULT_KEY_PATH = _saved_default_key
    for k, v in _saved_env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    shutil.rmtree(ROOT, ignore_errors=True)

print()
print("%d passed, %d failed" % (_passes, len(_fails)))
if _fails:
    print("FAILED: %s" % ", ".join(_fails))
sys.exit(1 if _fails else 0)
