"""Agent-facing cart creation, drafts and a local registry.

An agent with no hosted account can create a cartridge, add to it, and read its draft
history. This module holds ALL of the logic and every security check, so the MCP tools and
HTTP routes in membot_server.py are thin wrappers and the tests can reach every rule
without starting a server or loading an embedding model.

THE RULES THIS IMPLEMENTS, and why each one exists
--------------------------------------------------
1. OFF BY DEFAULT. Creation needs `--writable` AND MEMBOT_ALLOW_CREATE AND
   MEMBOT_PRINCIPAL. Each missing one is refused by name. A server that upgrades must not
   start creating carts because the code arrived.

2. OWNERSHIP RESOLVES TO AN ACCOUNTABLE PRINCIPAL, NEVER TO AN AGENT. The principal is
   whoever runs the server, from configuration. The agent is recorded as the WRITER. No
   caller-supplied value can set or change the principal.

3. CONFINEMENT IS THE BOUNDARY; THE QUOTA IS A COURTESY. Writes go only to
   `cart_io.default_save_dir()`. File sources come only from one import root, resolved
   with realpath so a symlink or a Windows junction cannot point outside it. The limits
   below constrain the polite path only: a local agent with file access can write an .npz
   directly. What stops that cart is the integrity gate and the trusted directories, not
   this module, and the docs say so.

4. A REFUSAL NAMES THE LIMIT. Which limit, the current count, the maximum, and what to do.
   An agent told only "no" routes around it.

5. A DRAFT IS A HASH, AND THE CHAIN IS CHECKABLE. Draft 1 is the create. Each add makes
   draft N+1. `draft_hash` is "sha256-members-v3:<the v3 fingerprint>". Every draft is
   journaled with the previous draft's hash, in the cart's own journal and in the registry.

6. NEVER UNPICKLE A FILE WE CANNOT VOUCH FOR. Before an add opens the existing cart, the
   sha256 of its raw bytes must equal what the registry recorded for its last draft. That
   check reads bytes and parses nothing.

7. A FAILURE NEVER LIES. Build in a temp file, hash it, journal it, then replace. A failure
   before the replace changes nothing on disk; a failure at the replace is reported as
   INCOMPLETE, naming the journal entry that describes a draft which did not land.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time

import numpy as np

import cart_generation
import cart_io
import journal

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------

CART_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

# ⛔ No .npz / .pkl: nothing on this path is ever unpickled from a caller's file.
ALLOWED_EXTENSIONS = (".txt", ".md", ".pdf", ".docx", ".csv", ".xlsx")

MAX_SOURCE_BYTES = 20 * 1024 * 1024
MAX_CALL_BYTES = 50 * 1024 * 1024
EMBED_DIM = 768

REGISTRY_FILENAME = "cartridge_registry.journal.jsonl"
DRAFTS_DIRNAME = "cart-drafts"
CREATED_VIA = "create_cartridge"

# The import root when MEMBOT_IMPORT_DIR is not set: the server's working directory AT
# STARTUP. Under stdio MCP the launching agent sets that, so it is the agent's project
# folder. ⚠ Captured at import, deliberately: an os.chdir later in the process must not
# silently move the boundary.
_IMPORT_ROOT_AT_START = os.path.realpath(os.getcwd())

DEFAULTS = {
    "MEMBOT_CREATE_MAX_PER_SESSION": 5,
    "MEMBOT_CREATE_MAX_PER_PRINCIPAL": 50,
    "MEMBOT_CREATE_MAX_CART_MB": 200,
    "MEMBOT_CREATE_MAX_PER_HOUR": 10,
}


class Refusal(Exception):
    """A refused operation. `fields` is what the MEMBOT-META line carries."""

    def __init__(self, reason: str, message: str, **fields):
        super().__init__(message)
        self.reason = reason
        self.message = message
        self.fields = fields


# ---------------------------------------------------------------------------
# configuration, read at CALL time (tests and embedders rebind the environment)
# ---------------------------------------------------------------------------

def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _limit(name: str) -> int:
    """A positive integer limit. ⛔ A malformed value REFUSES rather than defaulting:
    a typo in a ceiling must not quietly become a different ceiling."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return DEFAULTS[name]
    try:
        value = int(raw)
    except ValueError:
        raise Refusal("bad_config", f"{name}={raw!r} is not a whole number. Ask the person "
                      f"who runs this server to fix it; creation is refused until then.",
                      setting=name)
    if value < 0:
        raise Refusal("bad_config", f"{name}={value} is negative.", setting=name)
    return value


def settings() -> dict:
    import_dir = os.environ.get("MEMBOT_IMPORT_DIR", "").strip()
    return {
        "allow": _flag("MEMBOT_ALLOW_CREATE"),
        "principal": os.environ.get("MEMBOT_PRINCIPAL", "").strip(),
        "import_root": os.path.realpath(import_dir) if import_dir else _IMPORT_ROOT_AT_START,
        "max_per_session": _limit("MEMBOT_CREATE_MAX_PER_SESSION"),
        "max_per_principal": _limit("MEMBOT_CREATE_MAX_PER_PRINCIPAL"),
        "max_cart_mb": _limit("MEMBOT_CREATE_MAX_CART_MB"),
        "max_per_hour": _limit("MEMBOT_CREATE_MAX_PER_HOUR"),
        "keep_all_drafts": _flag("MEMBOT_KEEP_ALL_DRAFTS"),
    }


def check_enabled(writable: bool) -> dict:
    """Refuse, by name, unless all three switches are on. Returns the settings."""
    cfg = settings()
    if not writable:
        raise Refusal("read_only", "This server is read-only. Cart creation needs it started "
                      "with --writable, by the person who runs it.", needs="--writable")
    if not cfg["allow"]:
        raise Refusal("creation_disabled", "Cart creation is turned off on this server. The "
                      "person who runs it can enable it with MEMBOT_ALLOW_CREATE=1.",
                      needs="MEMBOT_ALLOW_CREATE")
    if not cfg["principal"]:
        raise Refusal("no_principal", "No accountable principal is configured, so no cart can "
                      "be given an owner. The person who runs this server sets "
                      "MEMBOT_PRINCIPAL (their name or their organization's).",
                      needs="MEMBOT_PRINCIPAL")
    return cfg


# ---------------------------------------------------------------------------
# names and paths
# ---------------------------------------------------------------------------

def check_name(name: str) -> str:
    name = (name or "").strip()
    if not CART_NAME_RE.match(name):
        raise Refusal("bad_name", f"{name!r} is not a usable cartridge name. Use letters, "
                      "digits, '.', '_' or '-', starting with a letter or digit, up to 128 "
                      "characters.")
    return name


def cart_paths(name: str) -> tuple[str, str]:
    target = cart_io.default_save_dir()
    return (os.path.join(target, f"{name}.cart.npz"),
            os.path.join(target, f"{name}.cart_manifest.json"))


def _norm(p: str) -> str:
    return os.path.normcase(os.path.realpath(p))


def resolve_import_file(path: str, import_root: str) -> str:
    """The real path of a file source, or a Refusal.

    ⛔ realpath BEFORE the containment check, on both sides. A naive prefix check passes a
      symlink or a Windows directory junction that points outside the root, because the
      unresolved path still starts with the root's text.
    """
    if not path or not isinstance(path, str):
        raise Refusal("bad_source", "A file source must be a path string.")
    candidate = path if os.path.isabs(path) else os.path.join(import_root, path)
    real = _norm(candidate)
    root = _norm(import_root)
    try:
        inside = os.path.commonpath([real, root]) == root
    except ValueError:           # different drives on Windows
        inside = False
    if not inside:
        raise Refusal("outside_import_root",
                      f"{path!r} is outside the import folder this server allows. Only files "
                      f"under {import_root} can be read. The person who runs the server can "
                      f"change that with MEMBOT_IMPORT_DIR.", import_root=import_root)
    if not os.path.isfile(real):
        raise Refusal("not_a_file", f"{path!r} is not a file under the import folder.")
    ext = os.path.splitext(real)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise Refusal("file_type", f"{path!r}: {ext or 'no extension'} is not an accepted type. "
                      f"Accepted: {', '.join(ALLOWED_EXTENSIONS)}.",
                      allowed=list(ALLOWED_EXTENSIONS))
    size = os.path.getsize(real)
    if size > MAX_SOURCE_BYTES:
        raise Refusal("source_too_large", f"{path!r} is {size} bytes; the limit per source is "
                      f"{MAX_SOURCE_BYTES}.", current=size, max=MAX_SOURCE_BYTES)
    return real


# ---------------------------------------------------------------------------
# sources: read, redact, hash
# ---------------------------------------------------------------------------

def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def collect_sources(texts, files, import_root: str) -> list[dict]:
    """Each source as {origin, raw_sha256, text_sha256, text}. Redaction applies to both.

    ⛔ Redaction runs through the cart builder's own reader, keyed on the origin, and FAILS
      CLOSED in its default mode. Inline text gets the same treatment as a file.
    """
    import cartridge_builder as cb

    texts = list(texts or [])
    files = list(files or [])
    total = 0
    out = []
    for i, t in enumerate(texts):
        if not isinstance(t, str):
            raise Refusal("bad_source", f"inline source {i} is not text.")
        raw = t.encode("utf-8", "surrogatepass")
        total += len(raw)
        if len(raw) > MAX_SOURCE_BYTES:
            raise Refusal("source_too_large", f"inline source {i} is {len(raw)} bytes; the "
                          f"limit per source is {MAX_SOURCE_BYTES}.",
                          current=len(raw), max=MAX_SOURCE_BYTES)
        origin = f"inline:{i}"
        try:
            clean = cb._redact_on_read(origin, t)
        except Exception as e:  # IngestRefused, or the fail-closed import refusal
            raise Refusal("redaction", f"{origin} was refused by the ingest redaction filter: "
                          f"{e}", origin=origin)
        out.append({"origin": origin, "raw_sha256": _sha256(raw),
                    "text_sha256": _sha256(clean.encode("utf-8", "surrogatepass")),
                    "text": clean})
    root_norm = _norm(import_root)
    for f in files:
        real = resolve_import_file(f, import_root)
        with open(real, "rb") as fh:
            raw = fh.read()
        total += len(raw)
        rel = os.path.relpath(os.path.normcase(real), root_norm).replace(os.sep, "/")
        origin = f"file:{rel}"
        try:
            clean = cb.read_file(real)
        except Exception as e:
            raise Refusal("redaction", f"{origin} was refused by the ingest redaction filter or "
                          f"could not be read: {e}", origin=origin)
        if not (clean or "").strip():
            raise Refusal("no_text", f"{origin} produced no text. For a PDF or Word file this "
                          "usually means the reader library is not installed, or the file has "
                          "no text layer.", origin=origin)
        out.append({"origin": origin, "raw_sha256": _sha256(raw),
                    "text_sha256": _sha256(clean.encode("utf-8", "surrogatepass")),
                    "text": clean})
    if total > MAX_CALL_BYTES:
        raise Refusal("call_too_large", f"These sources total {total} bytes; the limit per "
                      f"call is {MAX_CALL_BYTES}. Split them across several adds.",
                      current=total, max=MAX_CALL_BYTES)
    return out


def _default_embed(text: str) -> np.ndarray:
    from embed import embed_text
    return embed_text(text, prefix="search_document")


def build_passages(sources: list[dict], embed_fn=None, created_at: float | None = None,
                   passage_offset: int = 0):
    """Chunk and embed. Returns (embeddings, texts, per_pattern_meta, source_records)."""
    import cartridge_builder as cb

    embed_fn = embed_fn or _default_embed
    texts, doc_map, records = [], [], []
    for s in sources:
        chunks = [c for c in cb.chunk_text(s["text"]) if c.strip()]
        start = passage_offset + len(texts)
        for j, c in enumerate(chunks):
            texts.append(c)
            doc_map.append((s["origin"], j, len(chunks)))
        records.append({"origin": s["origin"], "raw_sha256": s["raw_sha256"],
                        "text_sha256": s["text_sha256"],
                        "passages": [start, passage_offset + len(texts)]})
    if texts:
        emb = np.vstack([np.asarray(embed_fn(t), dtype=np.float32).reshape(1, -1)
                         for t in texts])
    else:
        emb = np.zeros((0, EMBED_DIM), dtype=np.float32)
    meta = cb.build_per_pattern_meta(doc_map, source_detail="relative", created_at=created_at)
    return emb, texts, meta, records


# ---------------------------------------------------------------------------
# the registry
# ---------------------------------------------------------------------------

def registry_path() -> str:
    """The registry lives BESIDE THE CARTS, in default_save_dir().

    ⛔ It used to be cart_io.DATA_DIR, which defaults to the CODE folder. An instance confined
      with MEMBOT_CARTRIDGE_DIRS alone then wrote its carts into the sandbox and its registry
      outside it -- the 2026-12-07 lesson again: every write destination must derive from the
      confinement, not from a second setting someone has to remember. Caught 2026-12-13
      while wiring the Antigravity testbed, before it shipped.
    ⓘ find_cartridges lists only top-level .npz/.pkl files, so this .jsonl is never mistaken
      for a cart; each cart's own journal already lives in the same folder.
    """
    return os.path.join(cart_io.default_save_dir(), REGISTRY_FILENAME)


def drafts_dir(name: str) -> str:
    """Retained draft files: a SUBFOLDER of the cart folder, which find_cartridges never lists."""
    return os.path.join(cart_io.default_save_dir(), DRAFTS_DIRNAME, name)


def registry_entries() -> list[dict]:
    path = registry_path()
    if not os.path.exists(path):
        return []
    return journal.replay(path, strict=True)


def drafts_for(name: str, entries=None) -> list[dict]:
    entries = registry_entries() if entries is None else entries
    return [e for e in entries
            if e.get("op") in ("create", "draft") and e.get("target", {}).get("cart") == name]


def check_limits(cfg: dict, session_id: str, now: float | None = None) -> None:
    """Refuse at a ceiling, naming it. Counted from the registry, never from memory."""
    now = time.time() if now is None else now
    creates = [e for e in registry_entries() if e.get("op") == "create"
               and e.get("payload", {}).get("principal") == cfg["principal"]]
    live = [e for e in creates
            if os.path.exists(cart_paths(e["target"]["cart"])[0])]
    in_session = [e for e in creates if e.get("payload", {}).get("session_id") == session_id]
    last_hour = [e for e in creates if now - float(e.get("event_ts", 0)) < 3600]
    raise_how = ("Reuse an existing cart with add_to_cartridge, or ask the person who runs this "
                 "server to raise {setting}. ⛔ An agent cannot raise it.")
    for count, cap, limit, setting in (
            (len(in_session), cfg["max_per_session"], "per_session",
             "MEMBOT_CREATE_MAX_PER_SESSION"),
            (len(live), cfg["max_per_principal"], "per_principal",
             "MEMBOT_CREATE_MAX_PER_PRINCIPAL"),
            (len(last_hour), cfg["max_per_hour"], "per_hour", "MEMBOT_CREATE_MAX_PER_HOUR")):
        if count >= cap:
            raise Refusal("limit", f"Limit reached: {limit} is {count} of {cap}. "
                          + raise_how.format(setting=setting),
                          limit=limit, current=count, max=cap, setting=setting)


# ---------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------

# ⭐ EVERY HASH WE HAND OUT NAMES ITS ALGORITHM, AND THE NAME IS TRUE. Decided 2026-12-13.
#   - draft_hash  = "sha256-members-v3:<hex>": the integrity fingerprint, which hashes every
#     member of the cart in a fixed order. ⛔ NOT labeled plain "sha256:" -- a reader would
#     run sha256 over the file, get a different number, and conclude it had been tampered with.
#     The part after the colon is exactly the manifest's `fingerprint`, and the label is its
#     `fingerprint_algo`, so the draft hash and the mount check are visibly one number.
#   - file_sha256 = "sha256:<hex>": a PLAIN sha256 of the file's bytes. The one an auditor
#     with nothing but a command line can reproduce.
def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return "sha256:" + h.hexdigest()


def _draft_hash(path: str) -> str:
    return f"{cart_io.FINGERPRINT_ALGO}:{cart_io.fingerprint_cart_file(path)}"


def _write_json_atomic(path: str, obj: dict) -> None:
    tmp = path + ".tmp-writing"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)
    os.replace(tmp, path)


def _build_file(tmpdir: str, name: str, emb, texts, meta, source_records) -> tuple[str, dict]:
    """Write the cart into tmpdir through the builder's own writer, plus `source_hashes`."""
    import cartridge_builder as cb

    sh = np.array([json.dumps(r, sort_keys=True) for r in source_records], dtype=str)
    cart_path, _size_mb, _fp = cb.save_cartridge(
        tmpdir, name, emb, texts, per_pattern_meta=meta if texts else None,
        extra_members={"source_hashes": sh})
    with open(os.path.join(tmpdir, f"{name}.cart_manifest.json"), encoding="utf-8") as fh:
        manifest = json.load(fh)
    return cart_path, manifest


def _meta_line(op: str, status: str, **fields) -> str:
    body = {"v": 1, "op": op, "status": status}
    body.update(fields)
    return "MEMBOT-META " + json.dumps(body, sort_keys=True, default=str)


def _commit_draft(op: str, name: str, cfg: dict, writer: str, identity_source: str,
                  session_id: str, surface: str, tmpdir: str, tmp_cart: str, manifest: dict,
                  draft_no: int, prev_draft_hash: str | None, source_records: list[dict],
                  briefing: str = "") -> dict:
    """Steps 2-5 of the write order: hash, journal, replace, manifest, generation."""
    final_cart, final_manifest = cart_paths(name)
    size = os.path.getsize(tmp_cart)
    cap = cfg["max_cart_mb"] * 1024 * 1024
    if size > cap:
        raise Refusal("limit", f"Limit reached: the cart would be {size} bytes against "
                      f"max_cart_mb {cfg['max_cart_mb']}. Start a new cart, or ask the person "
                      f"who runs this server to raise MEMBOT_CREATE_MAX_CART_MB.",
                      limit="max_cart_mb", current=size, max=cap,
                      setting="MEMBOT_CREATE_MAX_CART_MB")

    draft_hash = _draft_hash(tmp_cart)
    file_sha = _file_sha256(tmp_cart)
    now = time.time()
    payload = {
        "principal": cfg["principal"], "session_id": session_id,
        "identity_source": identity_source, "draft_no": draft_no,
        "draft_hash": draft_hash, "prev_draft_hash": prev_draft_hash,
        "file_sha256": file_sha, "passages": int(manifest.get("count", 0)),
        "sources": [{k: r[k] for k in ("origin", "raw_sha256", "text_sha256", "passages")}
                    for r in source_records],
    }
    jop = "create" if op == "create_cartridge" else "draft"

    # ⭐ Journal BEFORE the replace. A failure here leaves the disk untouched.
    journal.append(registry_path(), writer, surface, jop, {"cart": name}, payload,
                   event_ts=now)
    journal.append_to_cart(final_cart, writer, surface, jop, {"cart": name}, payload,
                           event_ts=now)

    try:
        if os.path.exists(final_cart) and cfg["keep_all_drafts"]:
            keep_dir = drafts_dir(name)
            os.makedirs(keep_dir, exist_ok=True)
            shutil.copy2(final_cart, os.path.join(keep_dir,
                                                  f"{name}.draft-{draft_no - 1}.cart.npz"))
        os.replace(tmp_cart, final_cart)
        manifest.update({
            "owner_id": cfg["principal"],
            "writer": writer,
            "identity_source": identity_source,
            "created_via": CREATED_VIA,
            "draft_no": draft_no,
            "draft_hash": draft_hash,
            "cart_type": "knowledge",
        })
        if op == "create_cartridge":
            manifest["created_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))
        if briefing:
            manifest["briefing"] = briefing
        _write_json_atomic(final_manifest, manifest)
        cart_generation.bump_generation(final_cart, seat=session_id or writer)
    except Exception as e:
        raise Refusal("incomplete",
                      f"INCOMPLETE: draft {draft_no} of {name!r} is recorded in the journal "
                      f"(draft_hash {draft_hash[:34]}…) but the file did not finish landing: "
                      f"{type(e).__name__}: {e}. A person should check {final_cart}.",
                      draft_no=draft_no, draft_hash=draft_hash)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    return {"cartridge": name, "draft_no": draft_no, "draft_hash": draft_hash,
            "file_sha256": file_sha,
            "prev_draft_hash": prev_draft_hash, "passages": int(manifest.get("count", 0)),
            "owner": cfg["principal"], "writer": writer, "path": final_cart}


# ---------------------------------------------------------------------------
# the operations
# ---------------------------------------------------------------------------

def create_cartridge(name: str, texts=None, files=None, briefing: str = "", *,
                     writable: bool, writer: str, identity_source: str = "default",
                     session_id: str = "", surface: str = "MCP", embed_fn=None) -> dict:
    cfg = check_enabled(writable)
    name = check_name(name)
    final_cart, final_manifest = cart_paths(name)
    if os.path.exists(final_cart) or os.path.exists(final_manifest) or drafts_for(name):
        raise Refusal("name_taken", f"A cartridge named {name!r} already exists. Creation never "
                      "overwrites; choose another name, or use add_to_cartridge if it is yours.",
                      cartridge=name)
    check_limits(cfg, session_id)
    sources = collect_sources(texts, files, cfg["import_root"])
    emb, ptexts, meta, records = build_passages(sources, embed_fn)

    target = cart_io.default_save_dir()
    os.makedirs(target, exist_ok=True)
    # ⭐ Inside the target directory, so os.replace stays on one filesystem. A SUBDIRECTORY,
    #   and find_cartridges lists only the top level, so a half-written cart is never listed.
    tmpdir = tempfile.mkdtemp(prefix=f".creating-{name}-", dir=target)
    try:
        tmp_cart, manifest = _build_file(tmpdir, name, emb, ptexts, meta, records)
    except Exception:
        shutil.rmtree(tmpdir, ignore_errors=True)
        raise
    return _commit_draft("create_cartridge", name, cfg, writer, identity_source, session_id,
                         surface, tmpdir, tmp_cart, manifest, 1, None, records, briefing)


def add_to_cartridge(name: str, texts=None, files=None, *, writable: bool, writer: str,
                     identity_source: str = "default", session_id: str = "",
                     surface: str = "MCP", embed_fn=None) -> dict:
    cfg = check_enabled(writable)
    name = check_name(name)
    final_cart, _ = cart_paths(name)
    history = drafts_for(name)
    if not history:
        raise Refusal("not_created_here", f"{name!r} was not created with create_cartridge, so "
                      "it has no draft history to extend. ⛔ This tool never writes to a cart it "
                      "did not create.", cartridge=name)
    last = history[-1]
    if last.get("payload", {}).get("principal") != cfg["principal"]:
        raise Refusal("not_owner", f"{name!r} belongs to a different principal.",
                      cartridge=name)
    if not os.path.exists(final_cart):
        raise Refusal("missing", f"{name!r} is in the registry but its file is gone.",
                      cartridge=name)
    # ⛔ A sealed cart has no next draft. Checked before anything is journalled or built.
    import seal
    try:
        seal.refuse_if_sealed(final_cart, "add_to_cartridge")
    except seal.SealRefusal as r:
        raise Refusal("sealed", r.message, cartridge=name)
    # ⛔ Bytes first, parsing second. If the file is not exactly what we last wrote, refuse
    #   before anything is unpickled.
    if _file_sha256(final_cart) != last["payload"].get("file_sha256"):
        raise Refusal("modified_outside", f"{name!r} has changed on disk since draft "
                      f"{last['payload'].get('draft_no')}, outside this tool. Refusing to build "
                      "on it. A person should look at the file and its journal.",
                      cartridge=name)
    if not texts and not files:
        raise Refusal("no_sources", "Nothing to add: pass texts or files.")

    sources = collect_sources(texts, files, cfg["import_root"])
    with np.load(final_cart, allow_pickle=True) as old:
        old_emb = np.asarray(old["embeddings"], dtype=np.float32)
        old_texts = [str(t) for t in old["passages"]]
        # ⭐ Any encoding in the wild: Membox writes a JSON string in a 0-d array, the
        #   builder a 1-d list. Assuming one crashed on the other (found 2026-12-13).
        old_meta = cart_io.decode_per_pattern_meta(old["per_pattern_meta"]) \
            if "per_pattern_meta" in old.files else None
        old_sh = [json.loads(s) for s in old["source_hashes"]] \
            if "source_hashes" in old.files else []
    emb, ptexts, meta, records = build_passages(sources, embed_fn,
                                                passage_offset=len(old_texts))
    all_emb = np.vstack([old_emb.reshape(-1, EMBED_DIM), emb]) if len(old_texts) else emb
    all_texts = old_texts + ptexts
    # ⭐ Positional: one record per passage. Pad (or trim) what came off disk to the
    #   passage count, so an undecodable or short array never drops ALL provenance and
    #   never misattributes a passage to its neighbour's source.
    old_meta = list(old_meta or [])[:len(old_texts)]
    old_meta += [{}] * (len(old_texts) - len(old_meta))
    all_meta = old_meta + meta
    all_records = old_sh + records

    tmpdir = tempfile.mkdtemp(prefix=f".creating-{name}-", dir=cart_io.default_save_dir())
    try:
        tmp_cart, manifest = _build_file(tmpdir, name, all_emb, all_texts, all_meta,
                                         all_records)
        # Carry the create-time fields forward; _commit_draft refreshes the rest.
        with open(cart_paths(name)[1], encoding="utf-8") as fh:
            prev_manifest = json.load(fh)
        for k in ("created_at", "briefing"):
            if k in prev_manifest:
                manifest[k] = prev_manifest[k]
    except Exception:
        shutil.rmtree(tmpdir, ignore_errors=True)
        raise
    draft_no = int(last["payload"]["draft_no"]) + 1
    return _commit_draft("add_to_cartridge", name, cfg, writer, identity_source, session_id,
                         surface, tmpdir, tmp_cart, manifest, draft_no,
                         last["payload"]["draft_hash"], records)


def record_external_write(cart_path: str, writer: str, via: str, *,
                          surface: str = "MCP", identity_source: str = "default") -> dict | None:
    """Record a draft when ANOTHER Membot door rewrote a registered cart.

    ⛔⛔ THE GAP THIS CLOSES, found by a third-party test 2026-12-13. create_cartridge
      assumed it was the only door that writes to its carts. A Membox imprint (and
      equally a save_cartridge or /api/copy) rewrote the file, so its bytes no longer
      matched the last recorded draft, and the next add_to_cartridge was refused as
      "modified outside this tool" -- our tamper check firing on a legitimate Membot
      write. ⇒ The journal's own rule: one record per mutation, no bypass. Every door
      that writes a registered cart calls this, and the draft chain stays complete.

    Returns the new draft, or None when the cart is not one create_cartridge made
    (nothing to record). ⛔ Never raises into the caller: the caller's write has already
    happened and must not be reported as failed. A failure is RETURNED as
    {"error": ...} so the caller can say "INCOMPLETE" rather than "ok".
    """
    try:
        base = os.path.basename(cart_path or "")
        if not base.endswith(".cart.npz"):
            return None
        name = base[: -len(".cart.npz")]
        if not CART_NAME_RE.match(name):
            return None
        registered_path, manifest_path = cart_paths(name)
        if _norm(registered_path) != _norm(cart_path):
            return None                      # a same-named cart somewhere else
        history = drafts_for(name)
        if not history:
            return None                      # not made by create_cartridge
        last = history[-1]["payload"]
        draft_hash = _draft_hash(cart_path)
        file_sha = _file_sha256(cart_path)
        if file_sha == last.get("file_sha256"):
            return None                      # bytes unchanged: nothing happened
        try:
            with open(manifest_path, encoding="utf-8") as fh:
                manifest = json.load(fh)
        except (OSError, ValueError):
            manifest = {}
        draft_no = int(last["draft_no"]) + 1
        payload = {
            "principal": last.get("principal"), "session_id": "",
            "identity_source": identity_source, "draft_no": draft_no,
            "draft_hash": draft_hash, "prev_draft_hash": last.get("draft_hash"),
            "file_sha256": file_sha, "passages": int(manifest.get("count", 0) or 0),
            "sources": [], "via": via,
        }
        now = time.time()
        journal.append(registry_path(), writer or "unknown", surface, "draft",
                       {"cart": name}, payload, event_ts=now)
        journal.append_to_cart(cart_path, writer or "unknown", surface, "draft",
                               {"cart": name}, payload, event_ts=now)
        manifest.update({"draft_no": draft_no, "draft_hash": draft_hash})
        if last.get("principal") and not manifest.get("owner_id"):
            manifest["owner_id"] = last["principal"]
        _write_json_atomic(manifest_path, manifest)
        return {"cartridge": name, "draft_no": draft_no, "draft_hash": draft_hash,
                "file_sha256": file_sha, "via": via}
    except Exception as e:                                          # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def cartridge_drafts(name: str) -> dict:
    """Read-only: the draft history from the registry. Needs no switch to be on."""
    name = check_name(name)
    history = drafts_for(name)
    if not history:
        raise Refusal("not_created_here", f"{name!r} has no draft history: it was not created "
                      "with create_cartridge.", cartridge=name)
    first = history[0]["payload"]
    return {
        "cartridge": name,
        "owner": first.get("principal"),
        "drafts": [{"draft_no": e["payload"]["draft_no"],
                    "draft_hash": e["payload"]["draft_hash"],
                    "file_sha256": e["payload"].get("file_sha256"),
                    # Which door made this draft. Drafts made by this module carry no
                    # `via`; the op tells them apart.
                    "via": e["payload"].get("via") or (
                        "create_cartridge" if e.get("op") == "create" else "add_to_cartridge"),
                    "prev_draft_hash": e["payload"].get("prev_draft_hash"),
                    "writer": e.get("writer"),
                    "identity_source": e["payload"].get("identity_source"),
                    "at": e.get("event_ts"),
                    "passages": e["payload"].get("passages"),
                    "sources": e["payload"].get("sources", [])} for e in history],
    }


def reply(op: str, fn, *args, **kwargs) -> tuple[str, dict, int]:
    """Run an operation and render it: (text with MEMBOT-META first, envelope, HTTP status)."""
    try:
        result = fn(*args, **kwargs)
    except Refusal as r:
        code = 500 if r.reason == "incomplete" else (
            409 if r.reason in ("name_taken", "modified_outside", "limit", "sealed") else 403
            if r.reason in ("read_only", "creation_disabled", "no_principal", "not_owner",
                            "outside_import_root") else 400)
        env = {"status": "refused" if r.reason != "incomplete" else "incomplete",
               "reason": r.reason, "error": r.message, **r.fields}
        return _meta_line(op, env["status"], reason=r.reason, **r.fields) + "\n" + r.message, \
            env, code
    except journal.JournalIntegrityError as e:
        # ⛔ A registry that does not verify is a reason to STOP, not to count from zero:
        #   counting limits from a damaged ledger would let a truncation reset them.
        msg = (f"The cart registry failed its integrity check, so nothing was created or "
               f"changed: {e}. A person should run `python journal.py verify` on it.")
        return _meta_line(op, "error", reason="registry_integrity") + "\n" + msg, \
            {"status": "error", "reason": "registry_integrity", "error": msg}, 500
    except Exception as e:                                          # noqa: BLE001
        msg = f"{op} failed: {type(e).__name__}: {e}"
        return _meta_line(op, "error", reason="exception") + "\n" + msg, \
            {"status": "error", "reason": "exception", "error": msg}, 500
    env = {"status": "ok", **result}
    summary = {k: result[k] for k in ("cartridge", "draft_no", "draft_hash", "file_sha256")
               if k in result}
    lines = [_meta_line(op, "ok", **summary)]
    if op == "cartridge_drafts":
        lines.append(f"{result['cartridge']}: {len(result['drafts'])} draft(s), owner "
                     f"{result['owner']}.")
        for d in result["drafts"]:
            lines.append(f"  draft {d['draft_no']}  {d['draft_hash'][:34]}…  "
                         f"{d['passages']} passages  by {d['writer']}")
    else:
        lines.append(f"{op}: {result['cartridge']} is at draft {result['draft_no']} "
                     f"({result['passages']} passages), owner {result['owner']}, written by "
                     f"{result['writer']}. Mount it with mount_cartridge to search it.")
    return "\n".join(lines), env, 200
