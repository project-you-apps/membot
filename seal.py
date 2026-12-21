"""Sealed cartridges: a one-way, signed promise that a cart's evidence will not change.

All of the logic lives here, so the HTTP routes, the MCP tool and the CLI are thin
wrappers and the tests reach every rule without a server or an embedding model.
Same shape as cart_create.py.

WHAT WAS DECIDED (read this before changing a rule)
---------------------------------------------------
- The published API contract for /v1 sealing (2026-11-11): sealing is ONE-WAY. A sealed
  cart is APPEND-ONLY, NOT READ-ONLY: notes and journal entries keep working, because a seal
  that freezes annotation makes the artifact less useful at the moment it matters most.
  Sealing forbids the destructive operations: edit in place, hard delete, garbage
  collection. The seal records the cart hash, the journal head hash and the high-water mark,
  so `verify` can say "the evidence is unchanged, and 4 annotations were added since".
- 2026-11-07: one-way IS the guarantee (a reversible integrity flag is worth nothing).
  Owner only, journalled, with real friction because there is no undo. "A sealed cart
  promises append-only, and the chain tells you whether the promise was kept."
- 2026-11-13: a seal is a SIGNATURE over the sha256-members-v3 fingerprint. Self-signed at
  build, zero config. An accountable PRINCIPAL seals, never an agent.
- Andy, 2026-12-20: Ed25519 (small and standard); the key is a file the server reads,
  mountable read-only like the Docker API key; and what may still change after sealing is the
  SEALER's choice, made at seal time. Named by what may change ("notes_only" / "nothing"),
  so no one reads "append-only" as "the documents can grow": they cannot, in either mode.

THE RULES THIS IMPLEMENTS
-------------------------
1. A SEAL IS A SIGNATURE, NOT A HASH. A hash proves the bytes did not change; only a
   signature says who vouched for them. Without it the seal is an unsigned sidecar that
   anyone who can rewrite the cart can rewrite too: integrity without authenticity.

2. THE SEAL LIVES BESIDE THE CART, NEVER INSIDE IT. A seal stored in the .npz would change
   the fingerprint it signs. `<cart>.seal.json` sits next to the cart, like the journal.

3. ONE-WAY. A cart is sealed once. There is no unseal. A fix is a new cart with a new seal.

4. THE DOCUMENTS NEVER CHANGE; THE SEALER DECIDES ABOUT NOTES. `after_seal="notes_only"`
   lets notes -- commentary kept OUTSIDE the cart, which changes no passage and no score --
   keep landing; `verify` reports how many arrived since sealing and of what kind.
   `after_seal="nothing"` makes the cart fully read-only: ANY journal event after the seal is
   a violation. The choice is signed into the seal, so it cannot be changed afterwards
   without breaking the signature.
   ⭐ DEFAULT: "nothing" (Andy, 2026-12-20). The 11-11 contract described notes staying open;
   both are built, and the default is the stricter one because "nothing has changed since
   sealing" needs no explaining to an auditor and an added note can read as an attempt.
   "notes_only" is the switch for whoever wants it.

5. A SEALED CART THAT FAILS VERIFICATION IS NOT LOADED (gate 2). That includes a cart whose
   seal file is missing while its journal says it was sealed: deleting the seal must not
   turn a tampered sealed cart back into an ordinary one.

6. TRUST IS REPORTED, NEVER ASSUMED. A valid signature by an unknown key proves only that
   the cart agrees with itself. `verify` says which key signed and whether this server was
   told to trust it (its own key, or one listed in MEMBOT_SEAL_TRUSTED_KEYS).

7. ⛔ TAMPER-EVIDENT, NOT TAMPER-PROOF. Whoever owns the disk can do anything to it. A seal
   is a declaration plus the evidence to check it. Never describe it as "tamper-proof".
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from pathlib import Path

import cart_io
import journal

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------

FORMAT = "membot-seal"
VERSION = 1
SEAL_SUFFIX = ".seal.json"
SIGNATURE_ALGO = "ed25519"

AFTER_NOTES_ONLY = "notes_only"
AFTER_NOTHING = "nothing"
AFTER_SEAL_CHOICES = (AFTER_NOTES_ONLY, AFTER_NOTHING)

# Journal verbs that annotate a cart without changing its evidence. ⭐ A CLOSED list, for the
# same reason journal.VALID_OPS is closed: a verb added later is a violation after a seal
# until someone decides, here, that it is commentary.
#   note         a note was written (note_add)
#   perm_change  a note was shared (note_share)
#   supersede    a note was corrected
#   flag         a passage was flagged for a person's attention
ANNOTATION_OPS = ("note", "perm_change", "supersede", "flag")

# Configuration, read at CALL time so tests and embedders can rebind the environment.
ENV_KEY_FILE = "MEMBOT_SEAL_KEY_FILE"
ENV_TRUSTED = "MEMBOT_SEAL_TRUSTED_KEYS"
ENV_REQUIRE = "MEMBOT_REQUIRE_SEAL"
REQUIRE_VALUES = ("", "0", "off", "sealed", "trusted")

DEFAULT_KEY_PATH = os.path.join(os.path.expanduser("~"), ".membot", "seal_ed25519.pem")

# Verdicts. ⛔ Only INTACT is a pass for a sealed cart.
INTACT = "INTACT"
NOT_SEALED = "NOT_SEALED"
BROKEN = "BROKEN"


class SealRefusal(ValueError):
    """A refused seal operation. `fields` ride on the MEMBOT-META line.

    ⭐ A ValueError on purpose: every write door in the server already turns a ValueError
      into "Refused: <message>", so a seal refusal reaches the caller as a refusal with its
      reason, not as "could not write: SealRefusal".
    """

    def __init__(self, reason: str, message: str, **fields):
        super().__init__(message)
        self.reason = reason
        self.message = message
        self.fields = fields


# ---------------------------------------------------------------------------
# paths and small helpers
# ---------------------------------------------------------------------------

def seal_path_for(cart_path) -> Path:
    """`<cart>.seal.json`, beside the cart, named the way the journal sidecar is."""
    cart = Path(cart_path)
    return cart.with_name(cart.name + SEAL_SUFFIX)


def cart_name_of(cart_path) -> str:
    base = os.path.basename(str(cart_path))
    for ext in (".cart.npz", ".npz"):
        if base.endswith(ext):
            return base[: -len(ext)]
    return base


def _canonical(obj: dict) -> bytes:
    """The exact bytes that get signed. Same rules as the journal's canonical form."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")


def _unb64(s: str) -> bytes:
    return base64.b64decode(s.encode("ascii"), validate=True)


def key_id_for(public_raw: bytes) -> str:
    """`ed25519:<sha256 of the raw 32-byte public key>`. Safe to print: it is public."""
    return f"{SIGNATURE_ALGO}:{hashlib.sha256(public_raw).hexdigest()}"


def file_sha256(path) -> str:
    """A PLAIN sha256 of the file's bytes: the one an auditor reproduces with
    `sha256sum` or `Get-FileHash`, with no Membot code at all."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return "sha256:" + h.hexdigest()


def _iso(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


# ---------------------------------------------------------------------------
# keys
# ---------------------------------------------------------------------------
#
# ⭐ WHERE THE PRIVATE KEY LIVES (Andy, 2026-12-20: "if it works like Docker that seems to
#   make the most sense"). One setting, a FILE PATH:
#
#   MEMBOT_SEAL_KEY_FILE set    -> read that file. ⛔ If it does not exist, REFUSE. The
#                                  operator named a place; generating a key there would
#                                  hide a missing secret mount behind a key nobody backed
#                                  up. In Docker this is a secret mounted read-only, the
#                                  same pattern as the API key. On Google Cloud, Secret
#                                  Manager mounts a secret as a file, so the same setting
#                                  works there unchanged.
#   not set                     -> ~/.membot/seal_ed25519.pem, created on first seal.
#                                  "Self-signed at build, zero config" (decided 11-13).
#
# ⛔ NEVER IN THE CART DIRECTORY. Carts are what get copied, shared and archived; a key
#   beside them travels with them. The default lives in the user's home for that reason.

def _crypto():
    """Import lazily, so a server that never seals does not need the library loaded."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (Ed25519PrivateKey,
                                                                   Ed25519PublicKey)
    return serialization, Ed25519PrivateKey, Ed25519PublicKey


def _public_raw(private_key) -> bytes:
    serialization, _, _ = _crypto()
    return private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw)


def configured_key_path() -> tuple[str, bool]:
    """(path, explicitly_configured)."""
    p = os.environ.get(ENV_KEY_FILE, "").strip()
    return (p, True) if p else (DEFAULT_KEY_PATH, False)


def generate_key_file(path: str) -> str:
    """Write a new Ed25519 private key (PKCS8 PEM). Refuses to overwrite. Returns key_id.

    ⓘ Mode 0600 on POSIX. On Windows the file inherits the folder's permissions, which for
      a profile folder already excludes other users.
    """
    serialization, Ed25519PrivateKey, _ = _crypto()
    key = Ed25519PrivateKey.generate()
    pem = key.private_bytes(encoding=serialization.Encoding.PEM,
                            format=serialization.PrivateFormat.PKCS8,
                            encryption_algorithm=serialization.NoEncryption())
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    # O_EXCL: two first seals racing must not each write a key and leave one seal
    # signed by a key that no longer exists.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0),
                 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(pem)
    return key_id_for(_public_raw(key))


def load_signing_key(create_if_missing: bool = True):
    """(private_key, public_raw, key_id, key_path, generated). Raises SealRefusal."""
    serialization, Ed25519PrivateKey, _ = _crypto()
    path, explicit = configured_key_path()
    generated = False
    if not os.path.exists(path):
        if explicit:
            raise SealRefusal(
                "key_missing",
                f"{ENV_KEY_FILE} points at {path}, and there is no file there. Nothing was "
                f"sealed. If this runs in Docker, check that the secret is mounted. A key is "
                f"never generated at a configured path, because that would hide a missing "
                f"secret behind a key nobody has backed up.", setting=ENV_KEY_FILE)
        if not create_if_missing:
            raise SealRefusal("key_missing", f"No signing key yet at {path}.")
        try:
            generate_key_file(path)
            generated = True
        except FileExistsError:
            pass                    # another first seal won the race; use its key
    try:
        with open(path, "rb") as fh:
            key = serialization.load_pem_private_key(fh.read(), password=None)
    except Exception as e:                                          # noqa: BLE001
        raise SealRefusal("key_unreadable",
                          f"The signing key at {path} could not be read: "
                          f"{type(e).__name__}. Nothing was sealed.", setting=ENV_KEY_FILE)
    if not isinstance(key, Ed25519PrivateKey):
        raise SealRefusal("key_wrong_type",
                          f"The key at {path} is not an Ed25519 key. Nothing was sealed.",
                          setting=ENV_KEY_FILE)
    pub = _public_raw(key)
    return key, pub, key_id_for(pub), path, generated


def own_key_id() -> str | None:
    """This server's key id, if it has a key. Never creates one."""
    try:
        return load_signing_key(create_if_missing=False)[2]
    except SealRefusal:
        return None


def trusted_key_ids() -> set[str]:
    """Key ids this server was told to trust, plus its own. Ids are public; listing them
    in configuration discloses nothing."""
    raw = os.environ.get(ENV_TRUSTED, "").strip()
    ids = {k.strip() for k in raw.replace(";", ",").split(",") if k.strip()}
    mine = own_key_id()
    if mine:
        ids.add(mine)
    return ids


def require_mode() -> str:
    """'' (off), 'sealed' or 'trusted'. ⛔ A typo REFUSES rather than defaulting to off:
    a misspelt requirement must not quietly become no requirement."""
    raw = os.environ.get(ENV_REQUIRE, "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        raw = "sealed"
    if raw not in REQUIRE_VALUES:
        raise SealRefusal("bad_config",
                          f"{ENV_REQUIRE}={raw!r} is not one of: sealed, trusted, off. "
                          f"Refusing to load carts until it is fixed.", setting=ENV_REQUIRE)
    return "" if raw in ("", "0", "off") else raw


# ---------------------------------------------------------------------------
# reading the journal
# ---------------------------------------------------------------------------

def _entries(cart_path) -> list[dict]:
    jp = journal.journal_path_for(cart_path)
    if not jp.exists():
        return []
    return [e for _, _, e, _ in journal._walk(jp) if isinstance(e, dict)]


def journal_seal_entry(cart_path) -> dict | None:
    """The journal's record of a seal, if the journal says this cart was sealed."""
    for e in _entries(cart_path):
        if e.get("op") == "seal":
            return e
    return None


def is_sealed(cart_path) -> bool:
    """True if a seal file exists OR the journal records a seal. ⭐ Either is enough:
    deleting the seal file does not unseal a cart."""
    if not cart_path:
        return False
    if seal_path_for(cart_path).exists():
        return True
    return journal_seal_entry(cart_path) is not None


def read_seal(cart_path) -> dict | None:
    p = seal_path_for(cart_path)
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def after_seal_of(cart_path) -> str | None:
    """What the sealer allowed after sealing, or None if the cart is not sealed. A sealed cart
    whose seal cannot be read is treated as "nothing": when in doubt, refuse the write."""
    if not is_sealed(cart_path):
        return None
    try:
        seal = read_seal(cart_path)
        policy = (seal or {}).get("payload", {}).get("after_seal")
    except Exception:                                               # noqa: BLE001
        policy = None
    return policy if policy in AFTER_SEAL_CHOICES else AFTER_NOTHING


# ---------------------------------------------------------------------------
# write guards -- called by every door that writes a cart or its notes
# ---------------------------------------------------------------------------

def refuse_if_sealed(cart_path, op: str) -> None:
    """Raise SealRefusal if `cart_path` is sealed. For anything that changes the EVIDENCE:
    storing, saving, adding a draft, tombstoning, rebuilding, repacking."""
    if cart_path and is_sealed(cart_path):
        name = cart_name_of(cart_path)
        raise SealRefusal(
            "sealed",
            f"{name!r} is sealed, so {op} is refused. Sealing is one-way: the evidence in a "
            f"sealed cart never changes. To correct something, write a note on it"
            f"{'' if after_seal_of(cart_path) == AFTER_NOTES_ONLY else ' (⛔ this cart was sealed with nothing allowed after sealing, not even notes)'}"
            f", or build a new cart and seal that one.",
            cartridge=name, op=op)


def refuse_note_if_nothing_allowed(cart_path, op: str) -> None:
    """Raise SealRefusal if the cart was sealed with nothing allowed after sealing."""
    if cart_path and after_seal_of(cart_path) == AFTER_NOTHING:
        name = cart_name_of(cart_path)
        raise SealRefusal(
            "nothing_after_seal",
            f"{name!r} was sealed with nothing allowed after sealing, so {op} is refused. The "
            f"person who sealed it chose that not even a note would be added.",
            cartridge=name, op=op)


# ---------------------------------------------------------------------------
# seal
# ---------------------------------------------------------------------------

def _manifest_path(cart_path: str) -> str:
    return str(cart_path).rsplit(".", 1)[0] + "_manifest.json"


def seal_cartridge(cart_path: str, *, principal: str, requested_by: str,
                   identity_source: str = "default", surface: str = "CLI",
                   after_seal: str = AFTER_NOTHING, drafts: list[dict] | None = None,
                   now: float | None = None) -> dict:
    """Seal one cart. Returns the seal payload plus where it was written.

    ⛔ The caller decides WHO may call this (CLI = the person at the keyboard; HTTP = a
      holder of the API key). This function enforces everything else.
    """
    cart_path = str(cart_path)
    name = cart_name_of(cart_path)
    principal = (principal or "").strip()
    if not principal:
        raise SealRefusal("no_principal",
                          "No accountable principal is configured, so nobody could answer for "
                          "this seal. The person who runs this server sets MEMBOT_PRINCIPAL. "
                          "⛔ An agent is never the principal.", needs="MEMBOT_PRINCIPAL")
    if after_seal not in AFTER_SEAL_CHOICES:
        raise SealRefusal("bad_after_seal", f"after_seal must be 'notes_only' or 'nothing', "
                          f"not {after_seal!r}.")
    if not os.path.exists(cart_path):
        raise SealRefusal("missing", f"No cartridge file for {name!r}.", cartridge=name)
    if is_sealed(cart_path):
        raise SealRefusal("already_sealed",
                          f"{name!r} is already sealed. Sealing is one-way and happens once.",
                          cartridge=name)

    # ⭐ The manifest must agree with the bytes BEFORE we vouch for them. Sealing a cart that
    #   has already drifted from its manifest would certify the drift.
    try:
        with open(_manifest_path(cart_path), "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
    except FileNotFoundError:
        raise SealRefusal("no_manifest", f"{name!r} has no manifest. Build one with "
                          f"scripts/rebuild_manifests.py, check it, then seal.", cartridge=name)
    except Exception as e:                                          # noqa: BLE001
        raise SealRefusal("no_manifest", f"{name!r}'s manifest is unreadable: {e}",
                          cartridge=name)
    if manifest.get("fingerprint_algo") != cart_io.FINGERPRINT_ALGO:
        raise SealRefusal("legacy_manifest",
                          f"{name!r}'s manifest uses {manifest.get('fingerprint_algo')!r}, not "
                          f"{cart_io.FINGERPRINT_ALGO}, which is the only fingerprint that "
                          f"covers every member of the file. Rebuild the manifest first.",
                          cartridge=name)
    fp = cart_io.fingerprint_cart_file(cart_path)
    if fp != manifest.get("fingerprint"):
        raise SealRefusal("manifest_mismatch",
                          f"{name!r} no longer matches its own manifest, so it has changed "
                          f"since the manifest was written. Nothing was sealed. A person should "
                          f"find out why before anyone vouches for this file.", cartridge=name)

    # ⭐ Sealing over a broken history would certify the break.
    jp = journal.journal_path_for(cart_path)
    if jp.exists():
        jv = journal.verify(jp)
        if not jv.get("ok"):
            raise SealRefusal("journal_broken",
                              f"{name!r}'s journal fails its own check "
                              f"({(jv.get('first_break') or {}).get('reasons')}). Nothing was "
                              f"sealed.", cartridge=name)
    entries = _entries(cart_path)
    head_seq = int(entries[-1]["seq"]) if entries else 0
    head_hash = entries[-1]["hash"] if entries else journal.GENESIS_PREV_HASH

    key, pub, kid, _key_path, generated = load_signing_key()

    now = time.time() if now is None else float(now)
    draft = None
    if drafts:
        last = drafts[-1].get("payload", {})
        draft = {"draft_no": last.get("draft_no"), "draft_hash": last.get("draft_hash"),
                 "prior_draft_hashes": [d.get("payload", {}).get("draft_hash")
                                        for d in drafts[:-1]]}
    payload = {
        "format": FORMAT, "version": VERSION,
        "cartridge": name,
        "fingerprint_algo": cart_io.FINGERPRINT_ALGO,
        "fingerprint": fp,
        "sealed_hash": f"{cart_io.FINGERPRINT_ALGO}:{fp}",
        "file_sha256": file_sha256(cart_path),
        "passages": manifest.get("count"),
        "journal": {"seq": head_seq, "head_hash": head_hash},
        "after_seal": after_seal,
        "sealed_by": principal,
        "requested_by": requested_by or "unknown",
        "identity_source": identity_source,
        "surface": surface,
        "sealed_at": _iso(now),
        "sealed_at_epoch": now,
        "draft": draft,
        "signature_algo": SIGNATURE_ALGO,
        "public_key": _b64(pub),
        "key_id": kid,
    }
    doc = {"payload": payload, "signature": _b64(key.sign(_canonical(payload)))}
    blob = json.dumps(doc, indent=2, sort_keys=True).encode("utf-8")

    # Write without clobbering: a temp file LINKED into place fails if a seal appeared
    # meanwhile, where a replace would silently overwrite it.
    sp = seal_path_for(cart_path)
    tmp = sp.with_name(sp.name + ".tmp-writing")
    with open(tmp, "wb") as fh:
        fh.write(blob)
        fh.flush()
        os.fsync(fh.fileno())
    try:
        os.link(tmp, sp)
    except FileExistsError:
        tmp.unlink(missing_ok=True)
        raise SealRefusal("already_sealed", f"{name!r} was sealed by someone else just now.",
                          cartridge=name)
    finally:
        tmp.unlink(missing_ok=True)

    # ⭐ The act of sealing is itself an event. If it cannot be journalled, undo the seal
    #   file: a seal the history does not record is worse than no seal.
    seal_sha = "sha256:" + hashlib.sha256(blob).hexdigest()
    try:
        entry = journal.append_to_cart(
            cart_path, requested_by or "unknown", surface, "seal", {"cart": name},
            {"seal_sha256": seal_sha, "sealed_hash": payload["sealed_hash"],
             "sealed_by": principal, "after_seal": after_seal, "key_id": kid,
             "identity_source": identity_source, "journal_seq_at_seal": head_seq},
            event_ts=now)
    except Exception as e:                                          # noqa: BLE001
        sp.unlink(missing_ok=True)
        raise SealRefusal("journal_failed",
                          f"The seal could not be recorded in {name!r}'s journal "
                          f"({type(e).__name__}: {e}), so it was withdrawn. Nothing is sealed.",
                          cartridge=name)

    return {**payload, "signature": doc["signature"], "seal_sha256": seal_sha,
            "journal_seal_seq": entry["seq"], "key_generated": generated,
            "seal_path": str(sp)}


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------

def verify_cartridge(cart_path: str, *, loaded_fingerprint: str | None = None,
                     check_file_bytes: bool = True) -> dict:
    """The full report: evidence, annotations, signature, trust. Never raises.

    `loaded_fingerprint`: the v3 digest the LOADER computed (cart_io.LOADED_FP_KEY). ⭐ Pass
    it at mount, so the bytes attested are the bytes being served. Without it the file is
    re-read, which is right for a cart nobody has open.
    `check_file_bytes`: also compare the plain file sha256. Skipped at mount (it would read
    the whole file a second time); done for an explicit verify.
    """
    cart_path = str(cart_path)
    name = cart_name_of(cart_path)
    report = {"cartridge": name, "checked_at": _iso(time.time()), "sealed": False,
              "seal_intact": False, "verdict": NOT_SEALED, "problems": []}
    problems = report["problems"]

    jentry = journal_seal_entry(cart_path)
    sp = seal_path_for(cart_path)
    if not sp.exists():
        if jentry is None:
            report["message"] = f"{name!r} is not sealed."
            return report
        report["sealed"] = True
        report["verdict"] = BROKEN
        problems.append("seal_missing")
        report["message"] = (f"{name!r}'s journal records a seal (entry {jentry.get('seq')}), "
                             f"but the seal file is gone. A sealed cart cannot be unsealed by "
                             f"deleting its seal; treat this cart as tampered with.")
        return report

    report["sealed"] = True
    try:
        doc = json.loads(sp.read_bytes().decode("utf-8"))
        payload, sig = doc["payload"], doc["signature"]
        if payload.get("format") != FORMAT or payload.get("version") != VERSION:
            raise ValueError(f"unknown seal format {payload.get('format')!r} "
                             f"v{payload.get('version')!r}")
    except Exception as e:                                          # noqa: BLE001
        report["verdict"] = BROKEN
        problems.append("seal_unreadable")
        report["message"] = f"{name!r}'s seal file cannot be read: {e}"
        return report

    report.update({k: payload.get(k) for k in ("sealed_by", "requested_by", "sealed_at",
                                               "after_seal", "identity_source", "draft")})

    # -- signature
    sig_ok = False
    try:
        _, _, Ed25519PublicKey = _crypto()
        pub = _unb64(payload["public_key"])
        if key_id_for(pub) != payload.get("key_id"):
            problems.append("key_id_mismatch")
        Ed25519PublicKey.from_public_bytes(pub).verify(_unb64(sig), _canonical(payload))
        sig_ok = payload.get("signature_algo") == SIGNATURE_ALGO
        if not sig_ok:
            problems.append("unknown_signature_algo")
    except Exception as e:                                          # noqa: BLE001
        problems.append("bad_signature")
        report["signature_error"] = type(e).__name__
    trusted = trusted_key_ids()
    mine = own_key_id()
    kid = payload.get("key_id")
    report["signature"] = {
        "algo": payload.get("signature_algo"), "valid": sig_ok, "key_id": kid,
        "trust": ("this_server" if kid and kid == mine else
                  "listed" if kid in trusted else "unknown"),
    }

    # -- evidence
    try:
        actual = loaded_fingerprint or cart_io.fingerprint_cart_file(cart_path)
    except Exception as e:                                          # noqa: BLE001
        actual = None
        problems.append("cart_unreadable")
        report["cart_error"] = f"{type(e).__name__}: {e}"
    algo = payload.get("fingerprint_algo")
    unchanged = bool(actual) and algo == cart_io.FINGERPRINT_ALGO \
        and actual == payload.get("fingerprint")
    evidence = {"sealed_hash": payload.get("sealed_hash"),
                "recomputed_hash": f"{cart_io.FINGERPRINT_ALGO}:{actual}" if actual else None,
                "unchanged": unchanged,
                "attested": "loaded_bytes" if loaded_fingerprint else "file_on_disk"}
    if check_file_bytes and os.path.exists(cart_path):
        fsha = file_sha256(cart_path)
        evidence["file_sha256"] = fsha
        evidence["file_sha256_matches"] = fsha == payload.get("file_sha256")
        if not evidence["file_sha256_matches"]:
            problems.append("file_bytes_changed")
    if not unchanged and "cart_unreadable" not in problems:
        problems.append("evidence_changed")
    report["evidence"] = evidence

    # -- annotations: the journal since the seal
    jp = journal.journal_path_for(cart_path)
    jv = journal.verify(jp) if jp.exists() else {"ok": False, "first_break":
                                                {"reason": "no_journal"}}
    chain_ok = bool(jv.get("ok"))
    if not chain_ok:
        problems.append("journal_broken")
    # The mark is the only thing that catches entries removed from the END (a chain alone
    # cannot). journal.verify reports a mark that disagrees with the file as a break.
    fb_reasons = set((jv.get("first_break") or {}).get("reasons") or [])
    hwm_state = ("missing" if not jv.get("hwm_present") else
                 "mismatch" if fb_reasons & {"entries_deleted_from_tail",
                                             "tail_entry_rewritten"} else
                 "stale" if jv.get("hwm_stale") else "ok")
    entries = _entries(cart_path)
    at = payload.get("journal", {}) or {}
    seq_at, head_at = int(at.get("seq", 0)), at.get("head_hash")
    if seq_at:
        match = next((e for e in entries if e.get("seq") == seq_at), None)
        if match is None or match.get("hash") != head_at:
            problems.append("history_before_seal_changed")
    seal_sha = "sha256:" + hashlib.sha256(sp.read_bytes()).hexdigest()
    seal_entries = [e for e in entries if e.get("op") == "seal"]
    if not seal_entries:
        problems.append("seal_not_journalled")
    elif len(seal_entries) > 1:
        problems.append("sealed_twice")
    elif seal_entries[0].get("payload", {}).get("seal_sha256") != seal_sha:
        problems.append("seal_file_replaced")
    after = [e for e in entries if e.get("seq", 0) > seq_at and e.get("op") != "seal"]
    policy = payload.get("after_seal")
    allowed = ANNOTATION_OPS if policy == AFTER_NOTES_ONLY else ()
    violations = [{"seq": e.get("seq"), "op": e.get("op"), "writer": e.get("writer")}
                  for e in after if e.get("op") not in allowed]
    if violations:
        problems.append("writes_after_seal")
    by_op: dict[str, int] = {}
    for e in after:
        by_op[e.get("op")] = by_op.get(e.get("op"), 0) + 1
    # ⭐ "Append-only" covers the notes too. The journal witnesses every note's EXISTENCE
    #   (note_integrity.py), so a note the chain recorded and the notes file no longer holds
    #   was removed, and removal is not appending. ⚠ It witnesses existence, not TEXT: an
    #   edited note body is not caught here (KNOWN-ISSUES.md, "Sealed carts").
    removed_notes: list = []
    try:
        import note_integrity
        rec = note_integrity.reconcile(cart_path)
        removed_notes = list(rec.get("orphaned_in_journal") or [])
    except Exception as e:                                          # noqa: BLE001
        report["notes_check_error"] = f"{type(e).__name__}: {e}"
    if removed_notes:
        problems.append("notes_removed")
    report["annotations"] = {
        "chain_verified": chain_ok, "high_water_mark": hwm_state,
        "entries_total": len(entries), "entries_at_seal": seq_at,
        "appended_since_seal": len(after), "appended_by_op": by_op,
        "after_seal": policy, "violations": violations,
        "notes_removed": removed_notes,
    }

    report["seal_intact"] = sig_ok and not problems
    report["verdict"] = INTACT if report["seal_intact"] else BROKEN
    if report["seal_intact"]:
        n = len(after)
        report["message"] = (
            f"{name!r} is sealed and intact: the evidence is unchanged since "
            f"{payload.get('sealed_at')}, sealed by {payload.get('sealed_by')}"
            + (f", and {n} annotation{'s' if n != 1 else ''} "
               f"{'have' if n != 1 else 'has'} been added since, each chained"
               if n else ", and nothing has been added since")
            + f". Signing key: {report['signature']['trust'].replace('_', ' ')}.")
    else:
        report["message"] = (f"{name!r} is sealed and its seal does NOT hold: "
                             f"{', '.join(problems)}.")
    return report


def mount_gate(cart_path: str, loaded_fingerprint: str | None) -> tuple[bool, str, dict | None]:
    """Gate 2, run before a cart is served. Returns (allowed, why, report).

    - not sealed, no requirement   -> allowed (today's behaviour, unchanged)
    - not sealed, requirement on   -> refused
    - sealed and intact            -> allowed, unless 'trusted' is required and the key is not
    - sealed and broken            -> ⛔ refused. No bypass: the per-cart override for a
                                      manifest mismatch does not reach this.
    """
    try:
        mode = require_mode()
    except SealRefusal as r:
        return False, r.message, None
    if not is_sealed(cart_path):
        if mode:
            return False, (f"[SEAL_REQUIRED] this server only loads sealed carts "
                           f"({ENV_REQUIRE}={mode}) and {cart_name_of(cart_path)!r} is not "
                           f"sealed."), None
        return True, "", None
    rep = verify_cartridge(cart_path, loaded_fingerprint=loaded_fingerprint,
                           check_file_bytes=False)
    if not rep["seal_intact"]:
        return False, f"[SEAL_BROKEN] {rep['message']}", rep
    if mode == "trusted" and rep["signature"]["trust"] == "unknown":
        return False, (f"[SEAL_UNTRUSTED] {cart_name_of(cart_path)!r} is sealed and intact, but "
                       f"by key {rep['signature']['key_id'][:24]}..., which this server was not "
                       f"told to trust ({ENV_TRUSTED})."), rep
    return True, f"[SEAL_INTACT] {rep['message']}", rep


# ---------------------------------------------------------------------------
# CLI -- how a PERSON seals: the principal at the keyboard, not an agent
# ---------------------------------------------------------------------------

def _main(argv) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="seal.py", description=(
        "Seal a cartridge (one-way), verify one, or manage the signing key."))
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seal", help="seal a cart. ⛔ There is no undo.")
    s.add_argument("cart", help="path to the .cart.npz")
    s.add_argument("--after-seal", dest="after_seal", choices=AFTER_SEAL_CHOICES,
                   default=AFTER_NOTHING,
                   help="what may still change after sealing. The documents never change. "
                        "nothing (default): fully read-only. "
                        "notes_only: notes may still be added.")
    s.add_argument("--confirm", default="",
                   help="the cart's name, typed again. Required: sealing cannot be undone.")
    v = sub.add_parser("verify", help="verify a cart's seal")
    v.add_argument("cart")
    k = sub.add_parser("keygen", help="write a new private key file (for a Docker secret)")
    k.add_argument("--out", required=True)
    sub.add_parser("key-id", help="print this server's public key id (safe to share)")
    a = ap.parse_args(argv)

    if a.cmd == "keygen":
        try:
            print(generate_key_file(a.out))
        except FileExistsError:
            print(f"refused: {a.out} already exists; a key file is never overwritten.")
            return 2
        return 0
    if a.cmd == "key-id":
        kid = own_key_id()
        print(kid or f"no key yet at {configured_key_path()[0]}")
        return 0 if kid else 1
    if a.cmd == "verify":
        rep = verify_cartridge(a.cart)
        print(json.dumps(rep, indent=2, default=str))
        return 0 if rep["verdict"] in (INTACT, NOT_SEALED) else 3
    name = cart_name_of(a.cart)
    if a.confirm != name:
        print(f"Sealing {name!r} is one-way: its evidence can never change again, and notes "
              f"{'can still be added' if a.after_seal == AFTER_NOTES_ONLY else 'cannot be added either'}.\n"
              f"To go ahead, run again with --confirm {name}")
        return 2
    try:
        import cart_create
        drafts = cart_create.drafts_for(name) if cart_create.CART_NAME_RE.match(name) else []
        out = seal_cartridge(a.cart, principal=os.environ.get("MEMBOT_PRINCIPAL", ""),
                             requested_by=os.environ.get("USERNAME")
                             or os.environ.get("USER") or "cli",
                             identity_source="claimed", surface="CLI", after_seal=a.after_seal,
                             drafts=drafts)
    except SealRefusal as r:
        print(f"refused ({r.reason}): {r.message}")
        return 2
    print(f"SEALED {out['cartridge']}  {out['sealed_hash'][:40]}...  by {out['sealed_by']}  "
          f"after_seal={out['after_seal']}  key={out['key_id'][:24]}..."
          + ("  (new signing key created)" if out["key_generated"] else ""))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(_main(sys.argv[1:]))
