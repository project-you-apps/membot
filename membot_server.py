"""
Membot — Brain Cartridge Server for AI Agents
==============================================
MCP server that gives AI agents swappable, physics-enhanced memory.
Built on the Vector+ Lattice Engine.

Architecture:
  - SentenceTransformer (nomic-ai/nomic-embed-text-v1.5) for 768-dim embeddings
  - Sign-zero Hamming search: 70% embedding cosine + 30% Hamming similarity on binary codes
  - Binary corpus: sign_zero encoding (bit_i = 1 if embedding_i > 0), 768 bits = 96 bytes/pattern
  - Keyword reranking on top of blended scores
  - GPU/lattice available for recall but not used for search ranking
  - Compatible with Vector Plus Studio v8.3 cartridge format (.npz/.pkl)

Security:
  - ⛔ NPZ IS NOT A SAFETY BOUNDARY. This line used to read "New cartridges saved
    as NPZ (no code execution risk)" and that was false: carts carry object-dtype
    arrays, every reader passes allow_pickle=True, and unpickling executes code.
    ⚠ Corrected 2026-11-19. The claim had already been found false in cart_io.py
    on 11-09 and fixed only there -- a Security: block is exactly where a wrong
    comment turns into an architecture, which is what happened to .pkl vs .npz.
  - Legacy .pkl loading restricted to trusted directories only
  - SHA256 manifest for cartridge integrity verification
  - Cartridge name sanitization (no path traversal)
  - Resource caps (max entries, max text length)

Tools:
  list_cartridges  — Browse available brain cartridges
  mount_cartridge  — Load a cartridge into memory
  memory_search    — Semantic search across mounted cartridge
  memory_store     — Store new text into current cartridge
  save_cartridge   — Persist current cartridge to disk
  rescue_unsaved   — Copy unsaved work to a new cart when a save is refused
  unmount          — Free memory and unload cartridge
  get_status       — Server diagnostics

Transport:
  stdio  — Local pipe (OpenClaw, Claude Desktop)
  http   — Streamable HTTP (remote agents, Claude Code)

Usage:
  python membot_server.py                              # stdio (default)
  python membot_server.py --transport http --port 8000  # HTTP server
  MEMBOT_API_KEY=secret python membot_server.py --transport http  # HTTP + auth

See README.md for agent configuration.

https://github.com/project-you-apps/membot
"""

from fastmcp import FastMCP
import os
import sys
import re
import threading      # search concurrency ceiling (S7)
import contextlib     # search_slot context manager
import struct
import hashlib
import pickle
import tempfile
import sqlite3
import zlib
import time
import base64
import json
import logging
import argparse
import collections
import math
import numpy as np

# --- Logging (stderr only — stdout is reserved for MCP JSON-RPC) ---
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stderr,
)
log = logging.getLogger("membot")

# Where this server WRITES: its log, saved cartridges, mempacks, sync files. Unset, that is beside the code,
# as it always was. Set MEMBOT_DATA_DIR when the code is a read-only copy (for example one deployed for an
# account that does not own it): the code directory is then only read, and cartridges that ship with it are
# still found there.
# ⚠ A relative value is taken from where the server was started, ONCE, here: it does not move with
#   a later chdir. (Fleet `1e154b1`, from legion's review of #15.) BASE_DIR is defined once.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR_SET = bool(os.environ.get("MEMBOT_DATA_DIR", "").strip())
DATA_DIR = os.path.abspath(os.environ["MEMBOT_DATA_DIR"].strip()) if _DATA_DIR_SET else BASE_DIR
os.makedirs(DATA_DIR, exist_ok=True)

# Also log to file for post-mortem debugging
_file_handler = logging.FileHandler(
    os.path.join(DATA_DIR, "membot.log"),
    mode="w",
    encoding="utf-8",
)
_file_handler.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", "%H:%M:%S"))
log.addHandler(_file_handler)

# --- Config ---
# ⚠ ADAPTATION, not a disagreement: `CARTRIDGE_DIRS` lives in `cart_io.py` here, because the
#   read path was split out of this module on 2026-08-01 so that `multi_cart.mount()` would
#   stop dragging `fastmcp` into it. The fleet's copy still defines the list in this file.
#   ⇒ The DATA_DIR-aware list, including *"shipped with a read-only code copy; read, never
#     written"*, is in `cart_io.py`. Expect that hunk to conflict every time these two lines
#     of development meet, and resolve it the same way: semantics from the fleet, location
#     ours.
# ⓘ We deliberately do NOT carry their `shared-context/fleet-memory` entry. Adding a path to
#   this list WIDENS the trust boundary -- `is_trusted_directory` gates loading against
#   exactly it -- and that directory is a fleet deployment convention that does not exist on
#   our machines.
# Mempack storage: per-user writable carts at cartridges/users/<owner_id>/<name>.cart.npz.
# Walked recursively by find_mempacks() (separate from find_cartridges which only does
# top-level CARTRIDGE_DIRS). Mempack storage.
MEMPACK_BASE_DIR = os.path.join(DATA_DIR, "cartridges", "users")
# UUID format pattern for owner_id directory names (defense in depth — Supabase UUIDs).
_UUID_RE = re.compile(r"^[a-fA-F0-9]{8}-[a-fA-F0-9]{4}-[a-fA-F0-9]{4}-[a-fA-F0-9]{4}-[a-fA-F0-9]{12}$")
HAMMING_BLEND = 0.3           # 70% cosine + 30% sign_zero Hamming (replaces physics L2)
RECENCY_HALF_LIFE = 86400.0   # 24h — recency weight halves per day (0 = disabled)

# --- Security Limits ---
# THESE ARE PUBLIC-SERVER LIMITS, AND MOST MEMBOT INSTANCES ARE NOT PUBLIC SERVERS. A local
# instance is one trusted user's own memory on loopback; a 10k cap there does not stop an
# attacker, it refuses the memories worth keeping. Measured 2026-09-25 while ingesting a
# seat's memory corpus into a local cartridge: 86 of 140 documents were rejected, the largest
# 57,917 chars, and the workaround was to chop them into parts -- damage to the thing being
# stored, in service of a number chosen for a threat model this instance does not have.
# Env-overridable now, so the deployment decides rather than the constant.
MAX_ENTRIES = int(os.environ.get("MEMBOT_MAX_ENTRIES", 3_000_000))
MAX_TEXT_LENGTH = int(os.environ.get("MEMBOT_MAX_TEXT_LENGTH", 10_000))
MAX_QUERY_LENGTH = int(os.environ.get("MEMBOT_MAX_QUERY_LENGTH", 2_000))
SAFE_NAME_PATTERN = re.compile(r'^[a-zA-Z0-9][a-zA-Z0-9_\- \.]*$')

# ============================================================
# SOURCE DISCLOSURE -- how much of a passage's origin a search result reveals
# ============================================================
# `filename`  source_file only: "access-review-export.csv"        (default)
# `path`      also source_path: "FY26-Q3/ITGC-01/access-review-export.csv"
#
# Full path is better provenance and a wider disclosure: it proves where a record
# came from, and it shows the directory layout to anyone who can run a search.
# Which of those matters more is a customer's call, not ours, so it is a setting.
#
# ⭐ IT CAN ONLY NARROW. `path` reveals what the cart stored; it cannot invent a
#   path for a cart built with `--source-detail filename`, because the cart does
#   not contain one. So tightening the builder is the durable control and this is
#   the per-deployment one.
#
# ⛔ AN UNKNOWN VALUE REFUSES TO START, and that is deliberate -- the same rule
#   `_search_impl` applies to `rank_by`, for a stronger reason. A typo'd
#   MEMBOT_SOURCE_DISCLOSURE that quietly fell back to `filename` would look like
#   a broken feature; one that fell back to `path` would be a silent disclosure.
#   Both are worse than a server that says what is wrong and stops.
SOURCE_DISCLOSURE_CHOICES = ("filename", "path")
SOURCE_DISCLOSURE = os.environ.get("MEMBOT_SOURCE_DISCLOSURE", "filename").strip().lower()
if SOURCE_DISCLOSURE not in SOURCE_DISCLOSURE_CHOICES:
    raise SystemExit(
        f"MEMBOT_SOURCE_DISCLOSURE={SOURCE_DISCLOSURE!r} is not one of "
        f"{SOURCE_DISCLOSURE_CHOICES}. Refusing to start rather than guess how much "
        f"of a file's location to disclose."
    )


# ============================================================
# SECURITY HELPERS
# ============================================================

def sanitize_name(name: str) -> str:
    """Sanitize cartridge name: strip path separators, validate characters."""
    name = os.path.basename(name)
    name = name.replace("..", "").replace("/", "").replace("\\", "")
    if not name or not SAFE_NAME_PATTERN.match(name):
        raise ValueError(f"Invalid cartridge name: '{name}'. Use alphanumeric, hyphens, underscores, spaces, dots only.")
    return name




# Pattern 0 v2 permission helpers.
# Permission semantics from spec docs/RFC/pattern-0-v2-spec.md:
#   r = read (search the cart)        bit 0 = 1
#   w = write (add/edit patterns)     bit 1 = 2
#   d = delete (tombstone patterns)   bit 2 = 4
#   a = admin (manage perms/delete)   bit 3 = 8
# Stored in the manifest as a readable string ("rw", "rwda", "" for none).
_PERM_BITS = {"r": 1, "w": 2, "d": 4, "a": 8}


def parse_perms(perm_str: str | None) -> int:
    """Convert a permission string like 'rwd' into a bitmask. Empty/None = 0."""
    if not perm_str:
        return 0
    mask = 0
    for ch in perm_str.lower():
        mask |= _PERM_BITS.get(ch, 0)
    return mask


def format_perms(mask: int) -> str:
    """Convert a permission bitmask back into a string like 'rwd'."""
    return "".join(ch for ch, bit in _PERM_BITS.items() if mask & bit)


# Pattern 0 v2 cart-type marker. Mempack-shaped carts have
# cart_type="agent-memory" and reserve pattern index 1 ("Pattern I") for the
# agent's behavioral instructions. Other types are treated as knowledge carts.
CART_TYPE_KNOWLEDGE = "knowledge"
CART_TYPE_AGENT_MEMORY = "agent-memory"
PATTERN_I_IDX = 1  # The reserved slot for Pattern I in agent-memory carts


def save_manifest(cart_path: str, embeddings: np.ndarray, n_texts: int,
                  briefing: str | None = None,
                  owner_id: str | None = None,
                  owner_perms: str | None = None,
                  group_perms: str | None = None,
                  world_perms: str | None = None,
                  group_id: str | None = None,
                  max_patterns: int | None = None,
                  cart_type: str | None = None,
                  texts=None):
    """Save integrity manifest alongside cartridge.

    ⛔ `texts` is required in practice (2026-11-12). It is last in the keyword list
    so no positional argument changed meaning, and it raises rather than defaulting,
    because the v1 fingerprint it replaces covered only the first and last embedding
    and no passage text at all -- a default would silently reproduce that.

    Pattern 0 v2 fields:
      briefing      — UTF-8 text presented to agents on mount (Phase 1)
      owner_id      — agent or user ID that owns this cart (Phase 2)
      owner_perms   — string of {r,w,d,a} flags for the owner
      group_perms   — flags for group members (if group_id set)
      world_perms   — flags for everyone else
      group_id      — team/org identifier; pairs with group_perms
      max_patterns  — capacity limit (0 or omitted = unlimited)

    All Pattern 0 v2 fields are optional and backward-compatible. Carts without
    them mount with world_perms=r (treat legacy carts as publicly readable) so
    existing flows keep working unchanged.
    """
    if texts is None:
        raise TypeError(
            "save_manifest() requires texts=. Without it the fingerprint cannot "
            "cover passage content, which was the v1 defect."
        )
    manifest_path = cart_path.rsplit(".", 1)[0] + "_manifest.json"
    manifest = {
        "version": "mcp-v3",
        "count": n_texts,
        # ⭐ The algorithm is NAMED in the manifest so a reader can tell a v1
        #   manifest from an altered v2 one. Without it, "mismatch" is the only
        #   available verdict and the two need different responses.
        "fingerprint_algo": FINGERPRINT_ALGO,
        "fingerprint": fingerprint_cart_file(cart_path),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    # Optional Pattern 0 v2 fields — only emit when caller supplied them so legacy
    # manifests stay minimal.
    if briefing:
        manifest["briefing"] = briefing
    if owner_id is not None:
        manifest["owner_id"] = owner_id
    if owner_perms is not None:
        manifest["owner_perms"] = owner_perms
    if group_perms is not None:
        manifest["group_perms"] = group_perms
    if world_perms is not None:
        manifest["world_perms"] = world_perms
    if group_id is not None:
        manifest["group_id"] = group_id
    if max_patterns is not None:
        manifest["max_patterns"] = int(max_patterns)
    if cart_type is not None:
        manifest["cart_type"] = cart_type

    # ⛔ Carry forward who-owns-it and its history from the manifest being replaced.
    #   Without this, every save_cartridge erased a cart's briefing and owner fields.
    #   See cart_io.PRESERVED_MANIFEST_FIELDS.
    from cart_io import carry_forward_manifest
    carry_forward_manifest(manifest_path, manifest)

    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    extra = []
    if briefing:
        extra.append(f"briefing({len(briefing)})")
    if owner_id is not None:
        extra.append(f"owner={owner_id}")
    extra_str = (" +" + " +".join(extra)) if extra else ""
    log.info(f"Manifest saved: {manifest['fingerprint']} ({n_texts} entries){extra_str}")
    return manifest


def load_manifest(cart_path: str) -> dict | None:
    """Read the manifest sidecar for a cart and return as dict, or None if missing/malformed.

    Used to extract Pattern 0 fields (briefing, eventually ownership, capabilities)
    on cart mount. Does NOT verify integrity — that's verify_manifest's job. This
    one is for reading metadata once integrity is established.
    """
    manifest_path = cart_path.rsplit(".", 1)[0] + "_manifest.json"
    if not os.path.exists(manifest_path):
        return None
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        log.warning(f"manifest read error for {cart_path}: {e}")
        return None






# ============================================================
# STATE (per-session)
# ============================================================

SESSION_TIMEOUT_SEC = 1800   # 30 minutes idle → session expires
MAX_SESSIONS = 50            # Max concurrent sessions

def _new_session() -> dict:
    """Create a fresh session state dict."""
    return {
        "cartridge_name": None,
        "cartridge_path": None,
        "briefing": None,         # Pattern 0 v2 Phase 1 — cart's agent-facing introduction
        # Pattern 0 v2 Phase 2 — ownership/access control. Defaults preserve
        # legacy behavior: no owner, world readable, no caps.
        "owner_id": None,
        "owner_perms": "rwda",
        "group_perms": "",
        "world_perms": "r",       # legacy carts treated as world-readable
        "group_id": None,
        # Per-mount write lock, set by mount_cartridge(read_only=True). 2026-08-01.
        #
        # Distinct from BOTH existing controls: `_server_config["read_only"]` is
        # server-wide (all carts), and `.permissions.json` travels with the ARTIFACT.
        # This one constrains THIS MOUNT of a cart in THIS session — the case pub's
        # 2026-07-22 audit raised: fleet-memory mounted writable on a box that only ever
        # reads it, with nothing at the call site saying so.
        #
        # Deliberately one-way at mount time: there is no unmount-and-remount-writable
        # shortcut, because a lock you can clear by re-calling the same function is not a
        # lock. Remount explicitly without the flag if you mean to write.
        #
        # Worth knowing it does NOT need RWX Step 3 (site-wide login) — it constrains the
        # MOUNT, not the user, so it ships independently of the auth roadmap.
        "mount_read_only": False,
        "max_patterns": 0,        # 0 = unlimited
        "embeddings": None,       # (N, 768) float32
        "texts": [],              # list[str]
        "binary_corpus": None,    # (N, 768) uint8 — sign_zero encoding for Hamming search
        "signatures": None,       # (N, 4096) float32 or None (legacy, not used in search)
        "hippocampus": None,      # list[dict] — per-passage metadata (prev/next/flags/etc.)
        "lattice": None,          # CUDA wrapper or None
        "gpu_available": False,
        "modified": False,        # True if memory_store was called since last save
        "last_access": time.time(),
        "created_at": time.time(),
        "query_count": 0,
        "mount_count": 0,
        "last_action": None,      # e.g. "search 'earthquake'" or "mount wiki-10k"
        "last_action_time": None,
        "sqlite_conn": None,      # sqlite3.Connection for split carts (text on disk)
        "is_split_cart": False,   # True if using index + SQLite sidecar
        "has_embeddings": False,
    }


def _sqlite_fetch_passages(conn: sqlite3.Connection, indices: list) -> dict:
    """Fetch full passages from SQLite sidecar by index. Returns {idx: passage}."""
    if not conn or not indices:
        return {}
    placeholders = ",".join("?" for _ in indices)
    rows = conn.execute(
        f"SELECT idx, passage, title, paper_id FROM passages WHERE idx IN ({placeholders})",
        indices
    ).fetchall()
    return {r[0]: {"passage": r[1], "title": r[2], "paper_id": r[3]} for r in rows}


def _soft_truncate(text: str, target_min: int = 250, hard_max: int = 550) -> str:
    """Truncate at first sentence-end past target_min, falling back to last
    word boundary, then hard cap. Preserves provenance-card aesthetic without
    mid-word cuts."""
    if len(text) <= hard_max:
        return text
    for marker in (". ", "? ", "! ", "\n"):
        idx = text.find(marker, target_min)
        if 0 < idx <= hard_max - len(marker):
            return text[: idx + len(marker)].rstrip() + " …"
    cut = text.rfind(" ", target_min, hard_max)
    if cut > target_min:
        return text[:cut].rstrip() + " …"
    return text[:hard_max].rstrip() + " …"


# --- Depot Activity Log (ring buffer) ---
DEPOT_ACTIVITY_MAX = 200
_depot_activity: collections.deque = collections.deque(maxlen=DEPOT_ACTIVITY_MAX)
_depot_start_time = time.time()


def _log_activity(session_id: str, action: str, detail: str = "", latency_ms: float = 0):
    """Append an entry to the depot activity log and update session state."""
    entry = {
        "time": time.time(),
        "session": session_id,
        "action": action,
        "detail": detail,
        "latency_ms": round(latency_ms, 1),
    }
    _depot_activity.append(entry)
    # Update session last_action
    if session_id in _sessions:
        _sessions[session_id]["last_action"] = f"{action} {detail}".strip()
        _sessions[session_id]["last_action_time"] = time.time()


def _journal_event(session_id: str, op: str, target: dict, payload: dict | None = None,
                   cart_path=None) -> dict | None:
    """Record ONE mutation in the cart's append-only journal. Returns the entry, or None.

    ⛔ WHY THIS EXISTS AND `_log_activity` ABOVE IS NOT ENOUGH (DESIGN-WAL-2026-09-02 §1):
    `_depot_activity` is a bounded Python list. It is gone on restart. Every permission
    change, every tombstone, every store was being written to a ring buffer and forgotten,
    which means the only event record the system kept did not survive a reboot. For a
    provenance claim that is the same as having none.

    ⚠ MUTATIONS ONLY, deliberately. `_log_activity` fires on reads too, and a journal
      entry per search would make the ledger mostly noise and put a disk append on the
      search path. The claim this supports is about what happened TO an item in the
      corpus -- who put it there, what it supersedes, who changed its permissions.

    ⛔⛔ THIS IS NOT YET "NO BYPASS", AND SAYING SO IS THE POINT. Requirement 1 of the
      design is that every mutation produces a record BECAUSE THERE IS NO OTHER WAY TO
      MUTATE -- an architectural property, achieved by funnelling every mutation through
      one door. Today this is called from the mutation sites we know about, which makes it
      a courtesy at each one, exactly the shape `object_access.audit()` turned out to be
      (measured 2026-11-01: returns a string, two callers, both print to stdout, and the
      object-level one has no callers at all). The unjournaled paths are enumerated in
      docs/AUDIT-membot-mutation-paths-2026-11-01.md. ⇒ Until that funnel exists the
      honest sentence is "we journal the writes we route through here", NOT "every write
      is journaled".

    ⭐ The writer is resolved rather than taken on trust, and HOW it was resolved travels
      with the entry. A journal that cannot tell a verified identity from a string
      somebody typed records nothing an auditor will accept.
    """
    try:
        if cart_path is None:
            state = _sessions.get(session_id) or {}
            cart_path = state.get("cartridge_path")
        if not cart_path:
            # No cart on disk means no sidecar to append to. A Mempack or an unsaved
            # in-memory mount is not an error; it simply has nowhere to put a ledger yet.
            return None

        resolved = _resolve_seat(session_id)
        row = seat_identity.seat_for_journal(resolved)
        body = dict(payload or {})
        # Identity provenance rides ON the entry, not in a parallel log that could be
        # separated from it.
        body["identity_source"] = row["identity_source"]
        if row["identity_overridden"]:
            body["identity_overridden"] = True
        if row["identity_refused"]:
            body["identity_refused"] = True

        return journal.append_to_cart(cart_path, writer=row["writer"], surface="MCP",
                                      op=op, target=target, payload=body)
    except Exception as e:                             # noqa: BLE001
        # ⚠ A journal append must never take down the operation it is recording. But a
        # silent failure is how a ledger develops holes, so this is logged at error.
        log.error(f"journal append FAILED (op={op}, session={session_id}): {e}")
        return None

# session_id → session state dict
_sessions: dict[str, dict] = {}

# Global config (not per-session)
_server_config = {
    "read_only": False,
    # --read-only typed on purpose: nothing is written, notes included (readonly_gate.py, 0.9.0).
    "strict_read_only": False,
}


def _get_session(session_id: str) -> dict:
    """Get or create a session by ID. Evicts expired sessions."""
    now = time.time()

    # Evict expired sessions
    expired = [sid for sid, s in _sessions.items()
               if now - s["last_access"] > SESSION_TIMEOUT_SEC]
    for sid in expired:
        log.info(f"Session expired: {sid} (idle {now - _sessions[sid]['last_access']:.0f}s)")
        # Release BEFORE the dict entry goes, or the shared payload is pinned by a
        # reference no live session holds and the pool never shrinks.
        _shared_release(_sessions[sid], sid)
        del _sessions[sid]

    if session_id not in _sessions:
        if len(_sessions) >= MAX_SESSIONS:
            # Evict oldest session
            oldest = min(_sessions, key=lambda sid: _sessions[sid]["last_access"])
            log.info(f"Session evicted (max reached): {oldest}")
            _shared_release(_sessions[oldest], oldest)
            del _sessions[oldest]
        _sessions[session_id] = _new_session()
        log.info(f"New session created: {session_id}")

    _sessions[session_id]["last_access"] = now
    return _sessions[session_id]


def _resolve_seat(session_id: str) -> dict:
    """Establish the seat for one @mcp.tool() call, preferring a VERIFIED identity.

    ⛔ WHY THIS IS NOT JUST `session_id.strip()` ANY MORE (2026-11-01). Membot had two
    request surfaces that disagreed about identity. The web/REST routes derive the seat
    from a verified Supabase JWT via `_session_id_for_user`, and since 2026-10-25 their
    body fallback refuses the reserved `user_`/`anon_` prefixes. The MCP tools never got
    the same treatment: every one takes `session_id` as a plain parameter and believed it,
    while the HTTP transport gates them with ONE SHARED BEARER TOKEN -- the same string
    for every caller. So any holder of that key could pass
    `session_id="user_<someone-else's-uuid>"` to `seat_hot_stack` and read that seat's
    attention, hidden rows, subcarts or Pattern I.

    ⭐ This function is the right place for the fix because it is already the chokepoint:
    22 call sites, every per-seat tool among them. Fixing the six tools I first enumerated
    would have left the other sixteen, which is how a gate ends up protecting part of a
    surface.

    The decision table lives in `seat_identity.resolve_seat`; see its docstring for why
    each branch leaves working callers working. Here we only supply the request and the
    two verifiers.
    """
    request = None
    try:
        # Only present on an HTTP transport, inside a live request. On stdio this raises
        # or returns nothing, which is the "no identity to verify" branch -- a local pipe
        # IS the user.
        from fastmcp.server.dependencies import get_http_request
        request = get_http_request()
    except Exception:                                  # noqa: BLE001
        request = None

    return seat_identity.resolve_seat(
        session_id,
        request=request,
        read_jwt=_read_jwt_from_request,
        decode_jwt=_decode_supabase_jwt,
    )


def _resolve_session_id(session_id: str) -> str:
    """The seat for this call, as a plain string. See `_resolve_seat` for the rules.

    Kept as a separate one-liner so the 22 existing call sites did not all have to change
    shape; callers that need to know HOW the seat was established (for a journal entry,
    or to report a refused impersonation) call `_resolve_seat` directly.
    """
    return _resolve_seat(session_id)["seat"]


# ============================================================
# SHARED CART PAYLOADS — load once per PATH, not once per SESSION
# ============================================================
#
# Step 2 of the demo-session work (2026-10-18). Step 1 (per-tab anonymous sessions,
# commit f496684) made every visitor their own session, which is what Andy asked for
# and, on its own, makes RAM strictly WORSE: `mount_cartridge` calls
# load_cartridge_safe() per session, so N tabs mounting gutenberg-poetry meant N
# independent 190 MB arrays. The old single shared "default" slot held exactly one
# copy and was accidentally safe. 50 x 190 MB does not fit a 4 GB droplet.
#
# THE FIX IS NOT A REWRITE. multi_cart._new_cart_state() already carries the comment
# "Same shape as _new_session in membot_server" -- the two structures were built to
# match and never joined. The duplication was never structural; it was one disk load
# per mount. So sessions now SHARE the loaded arrays by reference and nothing
# downstream changes: memory_search, get_passage, hippocampus nav, the per-seat
# overlay filter and split-cart SQLite all keep reading state["..."] as before.
#
# ⛔ SHARING BY REFERENCE IS ONLY SAFE IF NOTHING WRITES IN PLACE, and three sites do.
#    memory_store appends to state["texts"] in place while REBINDING embeddings via
#    vstack -- which under sharing would grow the shared text list without growing the
#    shared embedding matrix. A silent length mismatch across every other session.
#    Hence copy-on-write: _detach_for_write() must run before any payload mutation.
#
# ⭐ Copy-on-write also PRESERVES the cart_generation invariant rather than breaking
#    it. That field exists (see mount_cartridge) because "mounts are per-session RAM
#    copies, so two people holding one cart hold two independent arrays." Under CoW the
#    only sessions sharing are ones that have never written, and the moment a session
#    can write it owns private arrays again. The generation check means exactly what it
#    meant before.
#
# ⚠ sqlite_conn is deliberately NOT shared. unmount() closes it, and one session
#   unmounting must not close the sidecar out from under every other reader. Each
#   session opens its own connection to the same file; SQLite handles concurrent
#   readers, and a connection is cheap where a 190 MB array is not.

# cart_path -> the dict load_cartridge_safe() returned, loaded ONCE.
# mount_cartridge then assigns state["embeddings"] = data["embeddings"] exactly as it
# always did; because `data` is now shared, those assignments are references rather
# than per-session loads. No downstream reader changes.
_shared_cart_data: dict[str, dict] = {}
# cart_path -> set of session_ids currently holding a reference
_shared_refs: dict[str, set] = {}


# ⛔ THE POOL SHARES DUPLICATES. IT DOES NOT BOUND DISTINCT CARTS. (Andy, 2026-10-18:
# "The server could crash if too many carts are loaded then. Or at least run out of
# RAM, couldn't it?") Fifty visitors mounting fifty DIFFERENT corpora is still fifty
# payloads, and nothing above caps that — MAX_SESSIONS bounds sessions, not bytes.
# Local cartridges/ currently holds 6.1 GB, with a single cart at 701 MB, so TWO of
# the big ones exhaust a 4 GB droplet.
#
# Admission control, not eviction: every payload in the pool has at least one live
# holder (release evicts immediately when the last one goes), so there is nothing
# safe to throw away. An over-budget mount is REFUSED and says so.
_DEFAULT_POOL_FRACTION = 0.5     # of TOTAL physical RAM
_AVAILABLE_FRACTION = 0.7        # of what is ACTUALLY FREE right now
_FALLBACK_POOL_MB = 512          # when we can read neither
_MIN_POOL_MB = 128               # never size ourselves out of mounting anything


def _default_pool_bytes() -> int:
    """A budget the box can actually honor: the LOWER of half total RAM and 70% of
    what is free right now.

    ⛔ Total RAM alone is the wrong basis, and the droplet is why. Measured
    2026-10-18 before deploying: 3,949 MB total but only 755 MB AVAILABLE, with 2.5
    GB already in swap, because session-memory holds 2,089 MB and vector-plus-studio
    another 529. Half of total would have promised 1,974 MB that does not exist —
    a budget whose only effect is to let the box OOM while the check says yes.

    ⚠ This is a snapshot taken at startup. It is deliberately conservative rather
    than adaptive: a ceiling that moves under you is worse than one that is wrong in
    the safe direction, and --max-cart-ram-mb overrides it when an operator knows
    better than the snapshot does.
    """
    total = available = 0
    try:
        import psutil
        vm = psutil.virtual_memory()
        total, available = vm.total, vm.available
    except Exception:
        try:                              # Linux without psutil
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        available = int(line.split()[1]) * 1024
                        break
        except (ValueError, OSError, AttributeError):
            pass

    candidates = []
    if total:
        candidates.append(int(total * _DEFAULT_POOL_FRACTION))
    if available:
        candidates.append(int(available * _AVAILABLE_FRACTION))
    if not candidates:
        return _FALLBACK_POOL_MB * 1024 * 1024
    return max(min(candidates), _MIN_POOL_MB * 1024 * 1024)


def _cart_ram_estimate(cart_path: str) -> int:
    """Conservative estimate of the RAM a cart will occupy, WITHOUT loading it.

    An .npz is a zip, and the central directory records each member's UNCOMPRESSED
    size, so this reads the real decompressed footprint for free.

    ⭐ Measured 2026-10-18 against three real carts: the zip figure is 1.23-1.32x
    what actually lands in RAM, because the npz stores texts twice (`passages` and
    `compressed_texts`) and only one survives the load. Overestimating is the SAFE
    direction for an admission check — it refuses slightly early instead of OOMing.
    ⚠ File size on disk is NOT usable here: these are savez_compressed, and for
    heartbeat disk/loaded is 0.75, wrong in the dangerous direction.
    """
    try:
        import zipfile
        with zipfile.ZipFile(cart_path) as z:
            total = sum(i.file_size for i in z.infolist())
        if total > 0:
            return total
    except Exception:
        pass
    try:
        # Non-npz (.pkl and friends): assume it expands, erring high.
        return os.path.getsize(cart_path) * 2
    except OSError:
        return 0


def _pool_bytes() -> int:
    """Bytes the shared pool is currently holding."""
    total = 0
    for data in _shared_cart_data.values():
        for key in ("embeddings", "sign_bits", "_derived_sign_bits"):
            a = data.get(key)
            if a is not None and hasattr(a, "nbytes"):
                total += a.nbytes
        texts = data.get("texts")
        if texts:
            total += sum(len(t) for t in texts)
    return total


def _pool_admits(cart_path: str) -> tuple[bool, str]:
    """May this cart be loaded into the pool? Returns (ok, reason-if-not).

    A cart already resident always admits — a second holder costs nothing, which is
    the entire point of the pool.
    """
    if cart_path in _shared_cart_data:
        return True, ""
    budget = _server_config.get("max_pool_bytes") or _default_pool_bytes()
    current = _pool_bytes()
    est = _cart_ram_estimate(cart_path)
    if current + est <= budget:
        return True, ""
    mb = 1024 * 1024
    resident = ", ".join(
        f"{os.path.basename(p)} ({len(_shared_refs.get(p, set()))} holder"
        f"{'s' if len(_shared_refs.get(p, set())) != 1 else ''})"
        for p in _shared_cart_data
    ) or "nothing"
    return False, (
        f"Not enough cartridge memory. This cart needs about {est/mb:.0f} MB; "
        f"{current/mb:.0f} MB of the {budget/mb:.0f} MB budget is already in use. "
        f"Resident: {resident}. "
        f"Unmount a cart you are not using, or raise --max-cart-ram-mb."
    )


# ============================================================
# SEARCH CONCURRENCY (S7)
# ============================================================
#
# Nothing bounded how many searches ran at once. Each one is a transformer forward
# pass (CPU-bound) plus an argsort over every pattern, and that argsort allocates
# 8 bytes per pattern per caller -- 272 MB on a 34M-pattern corpus, counted by no
# budget. Ten concurrent searches is 4 GB of transient memory the pool cannot see.
# On a rented host it is also where the CPU bill actually goes.
#
# ⚠ THIS GUARDS THE SYNCHRONOUS PATHS ONLY (the MCP tools), because those are the
#   ones FastMCP runs in a threadpool and are therefore genuinely unbounded.
#
# ⛔ /api/search is a DIFFERENT problem and must not be "fixed" by adding this.
#   It is `async def` and calls embed_text() straight on the event loop, so REST
#   searches are already serialized -- at a concurrency of exactly 1, and in the
#   worst way, since a slow search also stalls /api/status, mounts and every other
#   request. Moving it to a thread is correct and is filed as S9, but it RAISES
#   concurrency from 1 to many, so it must land holding this semaphore, never
#   before it. Adding throughput to an unbounded path is how you turn a latency
#   complaint into an OOM.
_SEARCH_BUSY_MSG = (
    "Server is busy: too many searches in flight. Retry in a moment."
)


def _default_search_slots() -> int:
    """Concurrency ceiling for CPU-bound search.

    Derived from cores rather than fixed, same reasoning as the RAM budget: the
    droplet and this desktop are not the same machine. Beyond core count a
    transformer forward pass gets slower, not faster, so more slots buy nothing and
    cost memory.
    """
    try:
        cores = os.cpu_count() or 2
    except Exception:
        cores = 2
    return max(2, min(8, cores // 2))


_search_slots = threading.BoundedSemaphore(_default_search_slots())
_search_stats = {"limit": _default_search_slots(), "inflight": 0, "rejected": 0,
                 "peak_inflight": 0}
_search_stats_lock = threading.Lock()


class SearchBusy(Exception):
    """Raised when no search slot frees up within the wait budget."""


@contextlib.contextmanager
def search_slot(timeout: float = 20.0):
    """Hold one search slot, or raise SearchBusy.

    ⚠ Bounded WAIT, not an unbounded queue. A queue that grows without limit under
    load converts a fast failure into a slow one and holds every waiter's request
    object in memory while it does -- which is the same resource problem one layer
    up. Better to say no in 20 seconds than to accept work the box cannot finish.
    """
    if not _search_slots.acquire(timeout=timeout):
        with _search_stats_lock:
            _search_stats["rejected"] += 1
        raise SearchBusy(_SEARCH_BUSY_MSG)
    with _search_stats_lock:
        _search_stats["inflight"] += 1
        if _search_stats["inflight"] > _search_stats["peak_inflight"]:
            _search_stats["peak_inflight"] = _search_stats["inflight"]
    try:
        yield
    finally:
        with _search_stats_lock:
            _search_stats["inflight"] -= 1
        _search_slots.release()


def _set_search_slots(n: int) -> None:
    """Resize the ceiling at startup, before any request is served."""
    global _search_slots
    n = max(1, int(n))
    _search_slots = threading.BoundedSemaphore(n)
    _search_stats["limit"] = n


def pack_sign_bits(embeddings: "np.ndarray") -> "np.ndarray":
    """Sign-zero bits for Hamming search, PACKED: (N, 768) bits -> (N, 96) bytes.

    ⛔ The derived path used to produce (N, 768) uint8 — one byte per bit — while both
    scorers here and in multi_cart have always read the packed form too
    (`is_packed = corpus_bin.shape[1] <= 96`, popcount lookup). None of our carts ship
    precomputed sign_bits, so EVERY mount paid 8x on this component: 768 B/pattern
    where 96 would do. On a 34M-pattern corpus that is 26 GB against 3.3 GB.

    ⚠ Packed is 96 bytes ONLY for 768-dim embeddings. The scorers hardcode
    `n_bits = 768` when they see a packed corpus, so anything else must stay unpacked;
    the caller checks dimensionality before using this.
    """
    return np.packbits((embeddings > 0).astype(np.uint8), axis=1)


def sign_row_matching(corpus: "np.ndarray | None", emb: "np.ndarray") -> "np.ndarray":
    """One sign-bit row in whatever format `corpus` already uses.

    ⛔ Append paths must MATCH the resident format, not assume one. A packed corpus
    growing by an unpacked row produces a ragged vstack or, worse, a silently wrong
    popcount. multi_cart.py:697 already does exactly this check; this is the same
    discipline, named once so the two cannot drift.
    """
    row2d = emb.reshape(1, -1)
    if corpus is not None and len(corpus) and corpus.shape[1] <= 96:
        return pack_sign_bits(row2d)
    return (row2d > 0).astype(np.uint8)


def _shared_load(cart_path: str) -> tuple[dict, bool]:
    """Return (cart data, was_already_loaded) for this path.

    The first caller pays the disk read; every later session attaches to the same
    arrays. Integrity verification runs on the fresh load only -- re-verifying a
    payload already in RAM checks a manifest against arrays that came from the same
    manifest, which proves nothing and costs a full hash of 190 MB per visitor.
    """
    cached = _shared_cart_data.get(cart_path)
    if cached is not None:
        return cached, True
    data = load_cartridge_safe(cart_path)
    _shared_cart_data[cart_path] = data
    _shared_refs.setdefault(cart_path, set())
    return data, False


def _shared_register(state: dict, session_id: str, cart_path: str) -> None:
    """Record that this session is holding the shared payload for cart_path."""
    state["_shared_path"] = cart_path
    _shared_refs.setdefault(cart_path, set()).add(session_id)
    log.info(f"[shared] session {session_id} holds '{cart_path}' "
             f"(refs={len(_shared_refs[cart_path])})")


def _shared_release(state: dict, session_id: str) -> None:
    """Drop this session's reference, evicting the payload when the last one goes.

    Safe to call when the session holds nothing -- unmount, expiry and eviction all
    call it unconditionally rather than each deciding for itself whether it applies.
    """
    cart_path = state.pop("_shared_path", None)
    if not cart_path:
        return
    holders = _shared_refs.get(cart_path)
    if holders is None:
        return
    holders.discard(session_id)
    if not holders:
        _shared_refs.pop(cart_path, None)
        _shared_cart_data.pop(cart_path, None)
        log.info(f"[shared] evicted '{cart_path}' — last holder released")
    else:
        log.info(f"[shared] session {session_id} released '{cart_path}' "
                 f"(refs={len(holders)})")


def _detach_for_write(state: dict, session_id: str) -> None:
    """Give this session PRIVATE copies of the payload before it mutates them.

    ⛔ Call this at the top of every path that writes embeddings / texts /
    binary_corpus / hippocampus, in place OR by rebinding. Rebinding alone does not
    corrupt the shared pool, but a path that rebinds SOME fields and mutates others
    (memory_store does exactly this) leaves the session half-shared, which is worse
    than either.

    A no-op for a session that was never sharing, so write paths can call it
    unconditionally instead of testing first.
    """
    if not state.get("_shared_path"):
        return
    cart_path = state["_shared_path"]
    texts = state.get("texts")
    emb = state.get("embeddings")
    binc = state.get("binary_corpus")
    hippo = state.get("hippocampus")
    ppm = state.get("per_pattern_meta")

    state["texts"] = list(texts) if texts is not None else []
    state["embeddings"] = emb.copy() if emb is not None else None
    state["binary_corpus"] = binc.copy() if binc is not None else None
    # Lists of dicts: the list is copied so appends/reorders are private. The dicts
    # themselves are treated as read-only by every consumer (nav hints, meta display).
    state["hippocampus"] = list(hippo) if hippo is not None else None
    state["per_pattern_meta"] = list(ppm) if ppm is not None else None

    n = len(state["texts"])
    log.info(f"[shared] session {session_id} COPY-ON-WRITE detached from "
             f"'{cart_path}' ({n} patterns now private)")
    _shared_release(state, session_id)


def shared_payload_stats() -> dict:
    """What the shared pool is holding. For /api/status and for tests."""
    return {
        "paths": len(_shared_cart_data),
        "carts": [
            {
                "cart_path": p,
                "holders": sorted(_shared_refs.get(p, set())),
                "n_patterns": len(d.get("texts") or []),
            }
            for p, d in _shared_cart_data.items()
        ],
    }


# ---------------------------------------------------------------------------
# Per-seat attention overlays (docs/SPEC-SUBCARTRIDGE-MANIFEST.md)
# ---------------------------------------------------------------------------
# Membot tracked NO access counts before this -- zero occurrences of access_count
# across membot_server / multi_cart / membox. So unlike memory_server, there is no
# legacy flat counter to dual-write against and no migration: attention arrives
# here already per-seat.
#
# THE SEAT IS THE SESSION ID, which is already `user_<uuid>` for signed-in callers
# via _session_id_for_user(). Identity plumbing existed; only attention was missing.
#
# Guarded import for the same reason memory_server's is: a deployment where these
# modules are absent must lose per-seat tracking, never fail to boot.
try:
    # membot_server does NOT import Path at module level -- verified, it appears nowhere
    # in the file. Private alias so this cannot collide with function-local imports.
    from pathlib import Path as _Path
    import cart_generation as _cart_generation
    import overlay as _ov
    from overlay_store import OverlayStore
    from subcart import (
        build_key_index as _sc_build_key_index,
        content_key as _subcart_content_key,
        new_manifest as _sc_new_manifest,
        resolve as _sc_resolve,
    )
    HAS_OVERLAYS = True
except Exception as _overlay_err:                      # noqa: BLE001
    HAS_OVERLAYS = False
    OVERLAY_IMPORT_ERROR = str(_overlay_err)

# ⛔ DELIBERATELY NOT IN A try/except, unlike the block above. The overlay import is
# guarded because a deployment without those modules should lose per-seat TRACKING rather
# than fail to boot -- degrading a feature. seat_identity is a security CHECK, and a
# guarded import would turn a missing file into a silent fail-open: the server would come
# up still accepting `session_id="user_<someone-else>"` from any shared-key caller while
# every log line claimed identity was enforced. That is the "a check identical in both
# states" failure this project keeps hitting, so a missing seat_identity.py must be a loud
# boot failure. It is stdlib-only, so there is no dependency that can make it unavailable.
import seat_identity

# ⛔ Same reasoning, same deliberate lack of a guard. `redact` is the ingest filter that
# makes "credentials structurally cannot enter the corpus" true rather than aspirational,
# and `journal` is the append-only provenance record. Both are stdlib-only. A guarded
# import of either would mean a deployment missing the file keeps ingesting and keeps
# answering, with nothing recording that the control was absent -- the filter and the
# journal would both be at their do-nothing default while looking installed.
import redact
import journal
import note_store
import subscriptions
# ⛔ Same rule: no try/except. A server missing seal.py would mount sealed carts without
#   checking them, which is the one failure a seal exists to prevent.
import seal

# Which program this is and which build of it. Unguarded for the same reason as the
# three above: it is stdlib-only, and a guarded import would mean a deployment missing
# the file keeps answering with no identity at all -- which is the exact condition this
# module exists to end. Shared with membot_rest_bridge.py so the two servers in this
# directory cannot report identity in two different shapes.
import service_identity

# One store per cart DIRECTORY, so overlays travel beside the cart they describe.
_OVERLAY_STORES: dict = {}


def _overlay_store_for(state: dict):
    """Get (or lazily create) the overlay store for this session's mounted cart."""
    if not HAS_OVERLAYS:
        return None
    path = state.get("cartridge_path")
    if not path:
        return None
    try:
        cart = _Path(path)
        key = str(cart.parent)
        store = _OVERLAY_STORES.get(key)
        if store is None:
            store = OverlayStore(cart.parent / "overlays", parent_cart=cart.name)
            _OVERLAY_STORES[key] = store
        return store
    except Exception as e:                             # noqa: BLE001
        # Report the exception TYPE. The first version logged only the message, so a
        # NameError ('Path' is not defined -- this function had one) surfaced to callers
        # as a polite "per-seat attention unavailable", which reads as an unsupported
        # deployment rather than a bug. A programming error must not wear the costume of
        # a configuration one.
        log.error("overlay store unavailable for %s: %s: %s",
                  path, type(e).__name__, e)
        return None


def _succession_for(state: dict) -> dict:
    """`old_key -> new_key` for the mounted cart, from its changes sidecar.

    Cross-product on purpose: a cart EDITED in the studio and READ here must have its
    clusters follow the edit. Membot has no edit path of its own (deliberately — see the
    2026-08-03 decision that agents propose rather than mutate), so every entry in this log
    was written somewhere else.

    Empty dict on any problem: succession is an enhancement to resolution, and failing to
    load it should cost a follow, never a search.
    """
    if not HAS_OVERLAYS:
        return {}
    path = state.get("cartridge_path")
    if not path:
        return {}
    try:
        import succession_store as _succ
        return _succ.build_map(path)
    except Exception as e:                             # noqa: BLE001
        log.warning("succession log unavailable for %s: %s: %s",
                    path, type(e).__name__, e)
        return {}


def _overlay_record_hits(state: dict, session_id: str, texts) -> None:
    """Credit a seat's attention for the passages a search actually returned.

    `texts` MUST be the FULL passage bodies. The search loop truncates to 500 chars
    for display, and hashing the truncated form would produce content keys that match
    nothing in the parent -- forever, silently, with every overlay looking populated
    and resolving to zero.

    Best-effort: attention is additive to a product that worked without it, so a
    failure here degrades to "this seat's hot stack is slightly behind" and never to
    a failed search. Errors land in the store's own counters rather than vanishing.
    """
    store = _overlay_store_for(state)
    if store is None or not texts:
        return
    try:
        store.touch_many(session_id, [_subcart_content_key(t) for t in texts])
        store.flush()                                  # interval-gated; no-op when not due
    except Exception as e:                             # noqa: BLE001
        store.stats["last_error"] = f"touch: {e}"


# ============================================================================
# ⭐⭐ PROMOTION — the Hot Stack finally affects a result. Wired 2026-11-23.
# ============================================================================
# ⛔⛔ WHAT WAS WRONG. Measured 2026-11-23: the Hot Stack was WRITE-ONLY.
# `_overlay_record_hits` is called from exactly one place -- inside
# `memory_search` -- and `memory_search` never read the overlay back. Every other
# consumer (`seat_hot_stack`, `firm_hot_stack`, `seat_hide`) is a REPORTING
# surface. ⇒ So a seat's attention was recorded faithfully and changed nothing,
# which is why Andy's question "how will anyone notice the Hot Stack working?"
# had the answer "they won't". `MEMORY.md` already said it: *Promotion is
# UNBUILT*.
#
# ⭐ `overlay.links_for()` was built for exactly this call and had no caller:
#   "Link-shaped rows for `keys`, in the order given. Untouched keys score as
#    cold, not missing."
#
# ⭐⭐⭐ WHY THIS READS AN ORDERING INSTEAD OF COMPUTING A SCORE.
#   The obvious implementation is a decay formula right here. ⛔ That would be a
#   SECOND decay model, which is the one thing `overlay.py` says it exists to
#   avoid: "...rather than maintaining two decay models that must agree -- the
#   same setup that made two copies of" the drift we keep paying for.
#   ⇒ So promotion consumes the hot stack's OWN ordering, the same
#     `(access_count, accessed_at)` sort `seat_hot_stack` renders. It adds no
#     formula of its own.
#   ⭐ Which makes this compose with the NEXT fix rather than fight it: when
#     `compute_hot_score` is injected (it lives in session-memory and
#     `seat_hot_stack.py` already takes it by injection), the ordering gets a
#     real decay term and promotion improves for free, with no change here.
#
# ⛔ SAFETY PROPERTY, and it is the one a reviewer should check first:
#   THIS RERANKS CANDIDATES; IT NEVER INJECTS THEM. A passage must already be in
#   the semantic candidate set to be promoted, so a hot-but-irrelevant passage
#   cannot appear in a search it did not already match. The cap below is the
#   second line of defence, not the first.
#
# ⚠ April 2026 is the reason for the cap. `#18510`: the scorer was dominated by
#   old passages with large lifetime hit counts, because frequency entered the
#   formula twice and never decayed. ⇒ An uncapped attention term reports what
#   has been FOUNDATIONAL, not what is TOP-OF-MIND.
# ============================================================================

# Below the keyword cap of 0.12, deliberately: relevance signals must stay able
# to outrank attention. Promotion breaks ties and nudges; it does not decide.
HOT_PROMOTION_CAP = 0.08
HOT_PROMOTION_DEPTH = 32          # how far down the seat's warm list earns anything
HOT_PROMOTION_ENV = "MEMBOT_HOT_PROMOTION"


def _hot_promotion_enabled() -> bool:
    """ON by default. ⛔ The off switch exists for the A/B, not as the default.

    A knob at its do-nothing default is the shape of a feature that does not
    operate -- which is exactly the state this function was written to end. So
    `off` must be typed on purpose, and the only good reason to type it is to
    show the delta: the same query with promotion on and off. ⭐ If the order
    does not change, promotion is doing nothing, and that is information rather
    than a failed demo.
    """
    return (os.environ.get(HOT_PROMOTION_ENV) or "").strip().lower() not in (
        "0", "off", "false", "no")


def _hot_ranks(state: dict, session_id: str) -> dict:
    """{content_key: 0-based position} for this seat's warmest passages.

    Best-effort by design, like `_overlay_record_hits`: attention is additive to
    a product that worked without it, so a failure here degrades to "no
    promotion this query" and never to a failed search.
    """
    if not _hot_promotion_enabled():
        return {}
    store = _overlay_store_for(state)
    if store is None:
        return {}
    try:
        overlay = store.get_overlay(session_id)
        entries = (overlay or {}).get("entries") or {}
        if not entries:
            return {}
        # ⭐ THE SAME SORT `seat_hot_stack` USES, not a new one. If that ordering
        #   changes -- and it should, once a decay-aware scorer is injected --
        #   promotion changes with it and this code does not.
        warm = sorted(
            ((k, e) for k, e in entries.items() if e.get(_ov._N, 0) > 0),
            key=lambda kv: (kv[1].get(_ov._N, 0), kv[1].get(_ov._T, 0.0)),
            reverse=True,
        )[:HOT_PROMOTION_DEPTH]
        return {k: pos for pos, (k, _e) in enumerate(warm)}
    except Exception as e:                             # noqa: BLE001
        store.stats["last_error"] = f"promotion: {e}"
        return {}


def _hot_ranks_pos(hot_ranks: dict, text: str) -> str:
    """1-based warm position, for the `verbose` explanation. '?' if not warm."""
    pos = (hot_ranks or {}).get(_subcart_content_key(text))
    return "?" if pos is None else str(pos + 1)


def _hot_boost(hot_ranks: dict, text: str) -> float:
    """The promotion term for one candidate. 0.0 when the seat has never seen it."""
    if not hot_ranks:
        return 0.0
    pos = hot_ranks.get(_subcart_content_key(text))
    if pos is None:
        return 0.0
    # Linear in position so the warmest earns the full cap and the 32nd earns
    # almost nothing. ⓘ Linear, not exponential, because the ORDERING already
    # carries the shape -- adding a curve here would be the second model again.
    return HOT_PROMOTION_CAP * (1.0 - pos / float(HOT_PROMOTION_DEPTH))


def _write_blocked(state: dict) -> str | None:
    """Why this mount may not be written to, or None if it may.

    ONE place, so the two gates cannot drift apart (2026-08-01). Before this, every write
    site open-coded `_server_config.get("read_only")`, which is exactly the shape that let
    the server-wide flag and any future per-mount flag disagree.

    Two independent gates, checked most-specific first so the message names the real cause:

    1. **Per-mount** — `mount_cartridge(..., read_only=True)`. Constrains THIS mount in THIS
       session. Closes the hazard pub's 2026-07-22 cold-install audit raised: a shared cart
       mounted writable on a box that only ever reads it, with nothing at the call site
       saying so. Needs no site-wide login, so it is independent of RWX Step 3.
    2. **Server-wide** — `--writable` / `_server_config["read_only"]`, for public deploys.

    Returns a human-readable reason (callers return it verbatim) rather than a bool, because
    "you cannot write" without "here is which rule stopped you" is the kind of refusal
    nobody can debug from the other side of an MCP call.
    """
    if state.get("mount_read_only"):
        name = state.get("cartridge_name") or "this cart"
        return (f"'{name}' was mounted read-only for this session. Writes are refused "
                f"regardless of server --writable. Remount without read_only=True to write.")
    if _server_config.get("read_only"):
        return "Server is in read-only mode."
    # 3. **Sealed** (2026-12-20, seal.py). A sealed cart's evidence never changes, whoever
    #    asks and however the server was started. ⭐ The file-level writers check again
    #    (`seal.refuse_if_sealed`), so a door that skips this helper still cannot write.
    try:
        seal.refuse_if_sealed(state.get("cartridge_path"), "writing to it")
    except seal.SealRefusal as r:
        return r.message
    return None


# ============================================================
# CARTRIDGE LOADING — moved to membot/cart_io.py on 2026-08-01
# ============================================================
#
# These lived here, so `multi_cart.mount()` importing them dragged this module — and
# therefore `fastmcp` — into the MOUNT path. HUB, 2026-07-28: the documented mount failed
# on the box that publishes the cartridge, under every interpreter but one.
#
# Re-exported so existing `from membot_server import load_cartridge_safe, ...` callers keep
# working. New read-path code should import `cart_io` directly and skip the server entirely.
from cart_io import (          # noqa: F401  (re-exported for backward compatibility)
    CARTRIDGE_DIRS,
    default_save_dir,
    LOADED_FP_KEY,
    compute_fingerprint,
    fingerprint_cart_file,
    verify_manifest,
    unverified_mount_allowed,
    unused_bypass_names,
    FINGERPRINT_ALGO,
    is_trusted_directory,
    load_cartridge_safe,
    load_pkl_cartridge,
    load_npz_cartridge,
    _unpack_hippocampus,
    _HIPPO_FORMAT,
)

# ============================================================
# EMBEDDING — moved to membot/embed.py on 2026-08-01
# ============================================================
#
# This block used to live here, which meant `multi_cart.py` reaching in for `embed_text`
# dragged this module — and therefore `fastmcp` — into the READ path. HUB reported
# 2026-07-28 that the documented mount consequently failed on the box that publishes the
# cartridge, under every interpreter except the single venv the server was installed into.
#
# `embed.py` imports nothing from here and depends only on numpy (plus sentence_transformers
# lazily, only when Ollama is unavailable). Read paths import `embed` directly.
#
# The names are re-exported below so existing `from membot_server import embed_text` callers
# keep working — fleet code and docs use that path. They still pay the fastmcp cost, because
# they are importing the SERVER; the point is that they no longer have to.
import embed                   # module handle — the startup backend report reads embed.*
from embed import (            # noqa: F401  (re-exported for backward compatibility)
    embed_text,
    active_backend,
    _embed_via_ollama,
    _get_embed_model,
    _ollama_available,
    _resolve_embed_backend,
)


# ============================================================
# GPU INIT (OPTIONAL — NON-FATAL IF UNAVAILABLE)
# ============================================================

_gpu_state = {
    "lattice": None,
    "available": False,
}

def init_gpu():
    """Try to load CUDA LatticeRunner. Returns True if successful."""
    if _gpu_state["lattice"] is not None:
        return _gpu_state["available"]
    try:
        sys.path.insert(0, BASE_DIR)
        from multi_lattice_wrapper_v7 import MultiLatticeCUDAv7
        _gpu_state["lattice"] = MultiLatticeCUDAv7(lattice_size=4096, verbose=0)
        _gpu_state["available"] = True
        log.info("CUDA LatticeRunner V7 ready (4096x4096)")
        return True
    except Exception as e:
        log.warning(f"CUDA not available (CPU-only mode): {e}")
        _gpu_state["available"] = False
        return False


# ============================================================
# CARTRIDGE I/O
# ============================================================

# ═════════════════════════════════════════════════════════════════════════════
# LOCAL CACHE FOR MEMPACK BLOBS FETCHED FROM SUPABASE STORAGE
# ═════════════════════════════════════════════════════════════════════════════
#
# ⭐ A CACHE IS WHAT THIS IS SUPPOSED TO BE, and that was decided deliberately on
#   2026-05-14 when Mempacks moved to Supabase: *"fetch the blob from Supabase
#   Storage to /tmp/mempack_cache/<mempack_id>.cart.npz, then the existing mount
#   infrastructure reads from there. Overwrites on each mount, no eviction.
#   Simple."* The authoritative copy is Postgres plus a private Storage bucket,
#   both under RLS. ⇒ So this directory is throwaway BY DESIGN and stays a temp
#   directory.
#
# ⛔⛔ AND IT MUST NOT MOVE INTO `CARTRIDGE_DIRS`, which is where the 2026-12-07
#   write audit first proposed putting it. `find_cartridges()` SCANS that folder,
#   so a cached Mempack would appear there as a mountable local cart -- one
#   owner's Mempack showing up in another's cart list. That is a worse bug than
#   the one it would have fixed, and the only reason it was caught is that the
#   session cart still held the 05-14 rationale.
#
# ⚠ WHAT THE 05-14 DECISION DID NOT COVER, because it was reasoning about storage
#   cost and scale on a single-tenant droplet. Three properties this directory
#   should have had from the start and now has:
#
#   1. OWNER-ONLY. A cache of someone's memory is their business and nobody
#      else's, so the directory is created mode 0o700.
#      ⛔ `exist_ok=True` DOES NOT CHANGE THE MODE OF A DIRECTORY THAT ALREADY
#      EXISTS, so creating it correctly from now on would leave an
#      already-created one exactly as it was. The chmod below REPAIRS it, and on
#      any box that has run this code before, that repair IS the fix. Existence
#      is not operation.
#      ⓘ Mode rather than per-owner subdirectories, because `owner_id` is not in
#      scope at all four call sites and threading it through would be a larger
#      change than the problem warrants.
#
#   2. PORTABLE. A hardcoded "/tmp" was correct when this only ran on the
#      droplet. It now runs on Windows desktops, where "/tmp" is not a temp
#      directory at all -- it resolves against the current drive. ⭐
#      `tempfile.gettempdir()` gives the per-user %TEMP% on Windows and /tmp on
#      Linux, so one call is right on both.
#
#   3. LAZY. The old import-time `makedirs` ran on every process start, including
#      those that never touch a Mempack, and before any scoping was consulted.


def _is_confined() -> bool:
    """True when this instance was scoped with MEMBOT_CARTRIDGE_DIRS.

    ⭐ Derived by COMPARISON rather than by re-reading the environment, so it follows
      `cart_io.CARTRIDGE_DIRS` wherever that was rebound -- which is what tests do, and
      what an embedder could do. Reading the env var here would quietly disagree with the
      rest of the module.
    """
    return os.path.abspath(default_save_dir()) != \
        os.path.abspath(os.path.join(BASE_DIR, "cartridges"))


def redaction_log_path():
    """Where this instance's redaction review log belongs, or None for redact.py's default.

    ⭐ RETURNS None WHEN UNCONFINED, ON PURPOSE. An append-only audit log split across two
      paths is worse than one log in the old place, and `cartridge_builder` writes to the
      same file without importing `cart_io`. ⇒ So an ordinary deployment keeps writing
      exactly where it always did, and only a SCOPED instance is redirected into its own
      sandbox. Same principle as `default_save_dir` itself: confine the scoped instance,
      move nobody else's files.
    """
    if not _is_confined():
        return None
    return os.path.join(default_save_dir(), redact.DEFAULT_LOG_NAME)



def _ingest_redact(text, label):
    """Scan `text` for credentials before it is stored, at ANY door. Returns (clean, refusal, found).

    ⭐ ONE copy of the policy for every door that writes text (2026-12-25). The census of that day
    found memory_store, the builder and agent cart creation redacting, and five doors that did not:
    Pattern I (tool and REST), a new Mempack's starter briefing and Pattern I, Membox imprints, note
    bodies, and correction bodies. Two copies of a policy drift (ingest_mode.py), so every door,
    memory_store included, calls this one.

    · AT INGEST, NEVER AT RETRIEVAL, and tier 2 only (`origin=""`): see memory_store for why.
    · FAILS CLOSED: if the scan raises, `refusal` is a message for the caller and nothing may be
      stored. Refusing is recoverable; storing a credential is not.
    · A found credential is replaced by its fingerprint, so the context survives. Only the KINDS
      are logged, never a value, and the review trail is appended (a failed append is logged
      loudly but does not fail the write).
    """
    # `found` is the list of findings (kinds only are ever logged), so a caller can record that a
    # write was redacted, as memory_store's journal does. Empty when nothing was found.
    if not text:
        return text, None, []
    try:
        clean, secrets = redact.redact_text(text, origin="")
    except Exception as scan_err:                      # noqa: BLE001
        log.error(f"{label}: redaction scan failed, refusing the write: {scan_err}")
        return None, ("Refused: the ingest redaction scan failed, so this text was not stored. "
                      "Storing unscanned text is not safe. See the server log."), []
    if not secrets:
        return text, None, []
    kinds = sorted({f.get("kind", "?") for f in secrets})
    log.warning(f"{label}: redacted {len(secrets)} credential(s) before storing: {', '.join(kinds)}")
    try:
        redact.append_review_log(secrets, origin="", label=label, log_path=redaction_log_path())
    except Exception as log_err:                       # noqa: BLE001
        log.error(f"{label}: redaction review log append FAILED: {log_err}")
    return clean, None, secrets


# ⭐ NOTE FILTERING: ON BY DEFAULT, OFF ONLY BY THE OPERATOR, AND SAID ALOUD WHEN OFF (Andy, 2026-12-25).
#   A note box is an input box, so note and correction bodies are scanned like any other ingest. A
#   server can turn that off (MEMBOT_NOTE_REDACT=off) -- but then every note reply says so, the tool
#   descriptions say how, and get_status shows it, so no human, model or agent writes a key into a
#   note believing it was caught. FAILS CLOSED: only the exact value "off" turns it off; a typo
#   leaves it on.
NOTE_FILTER_OFF_NOTICE = ("⚠ Note filtering is OFF on this server (MEMBOT_NOTE_REDACT=off): "
                          "credentials in note text are stored as typed.")


def _note_redaction_on():
    return os.environ.get("MEMBOT_NOTE_REDACT", "on").strip().lower() != "off"


def _note_redact(text, label):
    """For note and correction bodies. Returns (clean, refusal, notice). `notice` is a sentence to
    append to the reply: that filtering is off, or which kinds of credential were replaced. A silent
    redaction is content quietly eaten (Studio's note ruling, 2026-11-05), so the author is told."""
    if not _note_redaction_on():
        return text, None, NOTE_FILTER_OFF_NOTICE
    clean, refusal, found = _ingest_redact(text, label)
    if refusal or not found:
        return clean, refusal, ""
    kinds = ", ".join(sorted({f.get("kind", "?") for f in found}))
    return clean, None, f"Credentials in the text were replaced with fingerprints before storing ({kinds})."

def _private_dir(path):
    """Make `path` a directory only this account can enter, or refuse to start.

    ⭐⭐ THE FLEET'S, TAKEN OVER MINE, and the reasons are worth keeping because my version
      looked equivalent and was not. `dp-web4` / seat `sprout-claude`, membot `58c6b77`,
      from a review finding on #16.

    `makedirs(mode=0o700, exist_ok=True)` leaves a directory that is already there as it is,
    so one made earlier with wider permissions would stay open to other accounts. A real
    directory this account owns is closed to 0700 here. A link, something that is not a
    directory, or a directory owned by ANOTHER ACCOUNT is refused and left untouched: it may
    be someone else's data.

    ⛔⛔ WHAT MY OWN VERSION GOT WRONG, 2026-12-07, written down because the shape repeats.
      I found the `exist_ok` trap independently and then fixed it with
      `os.chmod(path, 0o700)` — which re-resolves the path, follows a link, and tries to
      modify a directory I never checked I own. `/tmp` is world-writable with the sticky
      bit, so any account can create the cache directory first. My chmod would then fail
      with EPERM, I SWALLOWED IT TO A DEBUG LOG, and the server carried on writing users'
      cartridge contents into a directory another account owns and still controls.
      ⇒ Worse than the bug I was fixing. The version below opens the directory with
        O_NOFOLLOW and acts on the FILE DESCRIPTOR, compares `st_uid` to `geteuid()`, and
        RAISES rather than continuing.
      ⭐ The lesson is the same one as the original escape: I fixed the direction I was
        looking at — make new directories private — and never asked the adversarial
        question, WHAT IF IT ALREADY EXISTS AND IS NOT MINE?

    ⚠ OUR ADDITION, and the one thing their version cannot do: POSIX modes, `O_DIRECTORY`,
      `geteuid` and `fchmod` do not exist on Windows, where their code raises AttributeError
      before it can protect anything. The fleet is Linux; we ship to Windows desktops. There
      the per-account separation is already supplied by the path itself — a user-profile
      `%TEMP%` or a DATA_DIR the operator named — so the directory is simply created.
      ⇒ Worth sending back to them rather than keeping as a local patch.
    """
    os.makedirs(path, mode=0o700, exist_ok=True)
    if os.name == "nt" or not hasattr(os, "geteuid"):
        return path
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as e:
        raise RuntimeError(f"{path} must be a real directory, not a link or a file ({e.strerror}); "
                           f"move it aside or name another MEMBOT_DATA_DIR") from None
    try:
        st = os.fstat(fd)
        if st.st_uid != os.geteuid():
            raise RuntimeError(f"{path} is owned by uid {st.st_uid}, not by this account "
                               f"(uid {os.geteuid()}); it is left as it is. Move it aside or "
                               f"name another MEMBOT_DATA_DIR")
        if st.st_mode & 0o777 != 0o700:
            os.fchmod(fd, 0o700)
    finally:
        os.close(fd)
    return path


# The Mempack cache holds users' cartridge contents. With MEMBOT_DATA_DIR set it is under that
# directory and closed to other accounts: /tmp/mempack_cache is one path for every server on the
# machine, so a second account's server could read what the first cached and could write nothing of
# its own there (legion on membot #15). Unset, it is where it always was.
#
# ⚠ VERBATIM FROM THE FLEET, INCLUDING THE "/tmp" DEFAULT, and that is a deliberate choice rather
#   than an oversight on our part. On Windows "/tmp" is not a temp directory -- it resolves against
#   the current drive -- so `tempfile.gettempdir()` would be better there. But their
#   `tests/test_data_dir.py` pins the unset case to exactly this path, and a local deviation is the
#   divergence we are trying to end. ⇒ Keep their semantics, propose the platform fix UPSTREAM.
#   ⓘ Not a security issue in our use: the unset case is single-user desktops, and the multi-account
#     case is exactly the one MEMBOT_DATA_DIR covers.
if _DATA_DIR_SET:
    MEMPACK_CACHE_DIR = _private_dir(os.path.join(DATA_DIR, "mempack_cache"))
else:
    MEMPACK_CACHE_DIR = os.path.join("/tmp", "mempack_cache")
    os.makedirs(MEMPACK_CACHE_DIR, exist_ok=True)


def _supabase_available() -> bool:
    """Cheap check: is Supabase configured? Caches result to avoid repeated env hits.

    Must accept the SAME key names as supabase_storage.get_client(). If this gated only on
    the legacy SUPABASE_SERVICE_ROLE_KEY, renaming it to SUPABASE_SECRET_KEY during the
    2026-08-04 migration would make membot quietly conclude Supabase is unconfigured and
    drop every Mempack feature -- with no error, because "not configured" is a legitimate
    state. Sibling call sites that disagree about a key name is how a rename becomes an
    outage.
    """
    key = (os.environ.get("SUPABASE_SECRET_KEY")
           or os.environ.get("SUPABASE_SERVICE_ROLE_KEY"))
    return bool(os.environ.get("SUPABASE_URL")) and bool(key)


# ============================================================
# JWT verification — Supabase Auth integration
#
# Browser-originating REST calls carry a Supabase session cookie set by the
# central auth router on .project-you.app. Membot verifies the embedded JWT
# against SUPABASE_JWT_SECRET (HS256, aud='authenticated') to identify the
# caller for ownership/scoping checks. MCP-tool agent callers don't go
# through this path — they pass session_id explicitly.
#
# Pattern mirrors vector-plus-studio-repo/api/auth.py.
# ============================================================

_JWT_ALG = "HS256"                       # legacy shared secret; retired at revoke
_JWT_ASYM_ALGS = ("RS256", "ES256")      # Supabase asymmetric signing keys
_JWT_AUD = "authenticated"
_JWKS_PATH = "/auth/v1/.well-known/jwks.json"
_jwks_cache: tuple = ()                  # (url, PyJWKClient)


def _jwks_client_for(url: str):
    """Memoized PyJWKClient for the project's published signing keys."""
    global _jwks_cache
    if _jwks_cache and _jwks_cache[0] == url:
        return _jwks_cache[1]
    from jwt import PyJWKClient
    client = PyJWKClient(url, cache_keys=True, lifespan=300)
    _jwks_cache = (url, client)
    return client


def _decode_supabase_jwt(token: str):
    """Verify a Supabase JWT, choosing the verifier by the token's own algorithm.

    WHY TWO PATHS (2026-08-04)
    ---------------------------
    Supabase is moving this project off one shared HS256 secret onto asymmetric signing
    keys with a published JWKS. During the move BOTH kinds circulate: tokens already issued
    stay HS256 while new ones are signed with the standby key. A server that understands
    only one forces a flag-day cutover and signs everyone out at the switch.

        HS256         -> SUPABASE_JWT_SECRET   (legacy; unset it after revoke)
        RS256 / ES256 -> JWKS at SUPABASE_URL  (the destination)

    This function is why the legacy secret can be revoked at all. membot verifies user
    tokens fail-closed, so without it, revoking would stop membot authenticating anyone and
    every Mempack operation would refuse. Mirrors vector-plus-studio-repo/api/auth.py.

    ALGORITHM CONFUSION: the unverified header picks the BRANCH only; each branch then
    verifies with its own fixed algorithm list and its own key. A JWKS is public, so a
    forged token signed HS256 with the published public key as the HMAC secret must not
    verify -- and does not, because the HS256 branch consults the legacy secret alone.
    """
    import jwt as _pyjwt

    alg = (_pyjwt.get_unverified_header(token) or {}).get("alg")

    if alg == _JWT_ALG:
        secret = os.environ.get("SUPABASE_JWT_SECRET")
        if not secret:
            raise _pyjwt.InvalidKeyError(
                "HS256 token but SUPABASE_JWT_SECRET is unset (revoked?)")
        return _pyjwt.decode(token, secret, algorithms=[_JWT_ALG], audience=_JWT_AUD)

    if alg in _JWT_ASYM_ALGS:
        base = (os.environ.get("SUPABASE_URL") or "").strip().rstrip("/")
        if not base:
            raise _pyjwt.InvalidKeyError("asymmetric token but SUPABASE_URL is unset")
        key = _jwks_client_for(f"{base}{_JWKS_PATH}").get_signing_key_from_jwt(token).key
        return _pyjwt.decode(token, key, algorithms=list(_JWT_ASYM_ALGS),
                             audience=_JWT_AUD)

    raise _pyjwt.InvalidAlgorithmError(f"unsupported JWT algorithm: {alg!r}")


def _read_jwt_from_request(request) -> str | None:
    """Extract a Supabase access_token from the request, if present.

    Looks at:
    1. `Authorization: Bearer <token>` header (preferred — explicit)
    2. `sb-<projectref>-auth-token` cookie (browser cross-app SSO).
       Modern supabase-js chunks large cookie values across `.0`, `.1`, etc.
       cookies — we collect all chunks for the same base name and reassemble
       in index order before decoding.

    The (assembled) cookie value is URL-encoded base64 of a JSON object
    containing `access_token` (the JWT). Newer supabase-js prefixes the
    value with 'base64-' — we strip that. Returns the raw JWT string or None.
    """
    auth = request.headers.get("authorization") or request.headers.get("Authorization")
    if auth and auth.lower().startswith("bearer "):
        token = auth[7:].strip()
        if token:
            return token

    cookie = request.headers.get("cookie") or request.headers.get("Cookie") or ""
    if not cookie:
        return None

    # Match base name AND chunked variants: sb-<ref>-auth-token(.<digits>)?=<value>
    chunk_re = re.compile(r'(sb-[a-z0-9]+-auth-token)(?:\.(\d+))?=([^;]+)')
    matches = chunk_re.findall(cookie)
    if not matches:
        return None

    # Group by base name (in case multiple Supabase projects coexist)
    groups: dict[str, list[tuple[int, str]]] = {}
    for base, idx_str, val in matches:
        groups.setdefault(base, []).append((int(idx_str) if idx_str else -1, val))

    # Pick the base with the most chunks
    chosen_base = max(groups.keys(), key=lambda k: len(groups[k]))
    chunks = groups[chosen_base]

    # Prefer an unchunked entry (idx == -1) if present; else assemble chunks in order
    unchunked = next((v for i, v in chunks if i == -1), None)
    if unchunked is not None:
        raw_encoded = unchunked
    else:
        chunks.sort(key=lambda x: x[0])
        raw_encoded = "".join(v for _, v in chunks)

    import urllib.parse
    raw = urllib.parse.unquote(raw_encoded)
    has_b64_prefix = raw.startswith("base64-")
    stripped = raw[7:] if has_b64_prefix else raw

    # Try multiple decode paths. supabase-js cookie format has shifted across
    # versions: standard base64, URL-safe base64, base64- prefix, or plain
    # JSON. Try in order of likelihood.
    payload = None
    decode_path = None

    # Path A: base64 (standard) -> JSON
    if payload is None:
        try:
            payload = json.loads(base64.b64decode(stripped + '=' * (-len(stripped) % 4)))
            decode_path = 'b64-standard'
        except Exception:
            pass

    # Path B: base64 (URL-safe) -> JSON
    if payload is None:
        try:
            payload = json.loads(base64.urlsafe_b64decode(stripped + '=' * (-len(stripped) % 4)))
            decode_path = 'b64-urlsafe'
        except Exception:
            pass

    # Path C: plain JSON
    if payload is None:
        try:
            payload = json.loads(stripped)
            decode_path = 'plain-json'
        except Exception:
            pass

    if payload is None:
        log.warning(
            f"JWT cookie decode failed (base={chosen_base}, len={len(raw)}, "
            f"prefix={'base64-' if has_b64_prefix else 'none'}, "
            f"head={stripped[:60]!r})"
        )
        return None

    if isinstance(payload, dict):
        token = payload.get("access_token")
    elif isinstance(payload, list) and payload:
        token = payload[0]
    else:
        token = None
    if not isinstance(token, str):
        log.warning(
            f"JWT cookie payload had no access_token (decode={decode_path}, "
            f"keys={list(payload.keys()) if isinstance(payload, dict) else type(payload).__name__})"
        )
        return None
    return token


def _get_user_claims_from_request(request) -> dict | None:
    """Verify the Supabase JWT and return the full decoded claims dict, or None.

    Returns None for: anonymous request, missing/expired/invalid JWT, or when
    SUPABASE_JWT_SECRET isn't configured (fail-closed for safety).

    Useful claims typically present:
      - sub                    : user UUID
      - email                  : user email
      - user_metadata          : {avatar_url, full_name, name, picture, ...}
                                 populated from the OAuth provider for social
                                 sign-ins; mostly empty for password sign-ups.
      - app_metadata           : {provider, providers, ...}
      - aud / exp / iat / iss  : standard JWT
    """
    # Either verification path is sufficient: a project mid-migration has both, a fully
    # migrated one has only SUPABASE_URL, a legacy one only the secret. Requiring both would
    # refuse to authenticate a correctly configured server at each end of the move.
    if not (os.environ.get("SUPABASE_JWT_SECRET") or os.environ.get("SUPABASE_URL")):
        return None
    token = _read_jwt_from_request(request)
    if not token:
        return None
    try:
        import jwt as _pyjwt  # noqa: F401
    except ImportError:
        log.error("PyJWT not installed; cannot verify Supabase tokens")
        return None
    try:
        decoded = _decode_supabase_jwt(token)
        return decoded if isinstance(decoded, dict) else None
    except Exception as e:
        # Type as well as message: during the migration a failure is usually a
        # configuration fact (wrong branch, JWKS unreachable) rather than a bad token,
        # and the class name is what tells those apart at a glance.
        log.warning(f"JWT decode failed: {type(e).__name__}: {e}")
        return None


def _get_user_id_from_request(request) -> str | None:
    """Verify the Supabase JWT and return the `sub` claim (user UUID), or None.

    Thin wrapper over _get_user_claims_from_request for the common case where
    only the user_id is needed. See _get_user_claims_from_request for the full
    claims dict (email, user_metadata, etc.).
    """
    claims = _get_user_claims_from_request(request)
    return claims.get("sub") if claims else None


def _require_authenticated(request):
    """Return (user_id, None) if authenticated, (None, JSONResponse 401) otherwise.

    Caller pattern:
        user_id, err = _require_authenticated(request)
        if err is not None: return err
    """
    from starlette.responses import JSONResponse
    user_id = _get_user_id_from_request(request)
    if not user_id:
        return None, JSONResponse(
            {"status": "error",
             "error": "Authentication required (sign in at project-you.app)"},
            status_code=401, headers=_cors_headers(),
        )
    return user_id, None


def _require_mempack_owner(request, mempack_id: str):
    """Verify the caller owns the named Mempack.

    Returns (user_id, mempack_row, None) on success.
    Returns (None, None, JSONResponse) on auth/ownership/lookup failure (401/403/404/503).
    """
    from starlette.responses import JSONResponse
    user_id, err = _require_authenticated(request)
    if err is not None:
        return None, None, err
    if not _UUID_RE.match(mempack_id):
        return None, None, JSONResponse(
            {"status": "error", "error": "mempack_id must be a UUID"},
            status_code=400, headers=_cors_headers(),
        )
    if not _supabase_available():
        return None, None, JSONResponse(
            {"status": "error", "error": "Mempack backend not configured."},
            status_code=503, headers=_cors_headers(),
        )
    import supabase_storage as sbs
    mp = sbs.get_mempack_by_id(mempack_id)
    if not mp:
        return None, None, JSONResponse(
            {"status": "error", "error": "Mempack not found"},
            status_code=404, headers=_cors_headers(),
        )
    if mp.get("user_id") != user_id:
        log.warning(
            f"OWNERSHIP DENIED: user={user_id[:8]} tried to access "
            f"mempack={mempack_id[:8]} owned by {str(mp.get('user_id'))[:8]}"
        )
        return None, None, JSONResponse(
            {"status": "error", "error": "Forbidden — you don't own this Mempack"},
            status_code=403, headers=_cors_headers(),
        )
    return user_id, mp, None


def _session_id_for_user(user_id: str | None, fallback: str = "") -> str:
    """Derive a per-user session_id so each signed-in user gets their own
    in-process RAM slot. Anonymous callers fall back to the legacy default.

    Eliminates the cross-user mount-state leak: user A's mounted Mempack
    lives in 'user_<uuid_a>' session, user B can't see it.
    """
    if user_id:
        return f"user_{user_id}"
    return fallback.strip() if fallback and fallback.strip() else "default"


def _rest_seat(request, body_fallback: str = "") -> str:
    """The seat for a REST request, derived the one way, in one place.

    JWT first, then the sanitized `X-Membot-Session` tab header, then an unreserved
    body value. Exactly what the routes were each doing inline.

    ⇒ USE IT WITH `seat_identity.derived_seat(...)`, like this:

           seat = _rest_seat(request, data.get("session_id", ""))
           with seat_identity.derived_seat(seat):
               ... call tools, write the journal ...

    ⛔⛔ WHY THE `with` IS NOT OPTIONAL (measured 2026-11-15). Deriving the seat and
      then passing it to an @mcp.tool() as `session_id` does NOT work: the tool runs
      it back through seat_identity.resolve_seat, which refuses reserved namespaces
      as impersonation -- and `anon_<tab>` is reserved, so the server's own seat was
      refused and the call landed in `default`. Four routes did this. /api/store
      wrote a tab's memory into the shared slot, where the tab could not see it and
      every other anonymous caller could, and `_journal_event` recorded `default` as
      the author. The `with` block is what carries the provenance past that gate.
    """
    user_id = _get_user_id_from_request(request)
    return _session_id_for_user(
        user_id, fallback=_anon_session_from_request(request, body_fallback))


def _anon_session_from_request(request, body_fallback: str = "") -> str:
    """Per-browser-TAB session id for ANONYMOUS callers, from X-Membot-Session.

    ⭐ WHY (Andy, 2026-10-17): "any user that goes to the demo and messes with it is
      loading their own personal session. The demo state stays unchanged globally on
      the server." He first asked for this on 2026-02-01 ("if another user shows up
      and my clawbot is using it, then the mounted cart will be the loaded one and
      who knows what collisions will occur"), and again on 08-12.

    Signed-in callers already get `user_<uuid>` from _session_id_for_user. Anonymous
    ones all collapsed to the single "default" slot, so every visitor to the public
    demo shared one mount and could change what everyone else saw. The server side
    was ready; the demo page simply never sent an id.

    ⛔⛔ THIS IS HALF A FIX AND MUST NOT REACH THE DROPLET ALONE. A session owns its
      OWN COPY of the embeddings (see _new_session: "embeddings", "texts",
      "binary_corpus" all live in the session dict). One shared "default" slot means
      exactly one copy in RAM -- accidentally safe. Give every tab its own session
      and N visitors who mount cost N copies: 50 x 190 MB of gutenberg-poetry does
      not fit in the droplet's 4 GB.
      ⇒ The companion change is routing mounts through multi_cart's SHARED
        module-global `_mounted_carts` pool, so a session holds a SCOPE (a list of
        cart_ids) rather than a payload. `multi_cart.search(scope=[...])` already
        accepts exactly that. Until then this is a localhost-only improvement.

    ⚠ The header is attacker-controlled and becomes a dict key and a log field, so it
      is sanitised to [A-Za-z0-9_-] and capped. The `anon_` prefix keeps it in a
      namespace that can never collide with a `user_<uuid>` slot.
    """
    hdr = (request.headers.get("X-Membot-Session") or "").strip()
    if hdr:
        safe = re.sub(r"[^A-Za-z0-9_-]", "", hdr)[:64]
        if safe:
            return f"anon_{safe}"

    # ⛔ THE BODY FALLBACK USED TO BE RETURNED RAW, which made the docstring's namespace
    # promise false on exactly one path (2026-10-25). The header path prefixes `anon_` so a
    # tab can never name a `user_<uuid>` slot; the body path did not, so a REST caller could
    # send {"session_id": "user_<someone-else>"} and land in that user's session. Nothing of
    # ours relies on the raw value -- the demo page always sends X-Membot-Session -- so the
    # fix is to refuse the two RESERVED PREFIXES rather than to prefix the body value, which
    # would silently rename sessions for any script that picks its own name.
    fb = re.sub(r"[^A-Za-z0-9_-]", "", (body_fallback or "").strip())[:64]
    if not fb or fb.startswith(("user_", "anon_")):
        return ""
    return fb


def _owner_id_to_uuid_bytes(owner_id: str | None) -> np.ndarray:
    """Convert a Supabase user-UUID string to a 16-byte numpy array.

    Used to plant the Pattern 0 v2 'owner_id' field directly into the cart
    blob (npz key 'pattern_0_owner') so ownership travels WITH the cart,
    independently of any one server's database. v3 will extend this with a
    public key + signature; for now it's just the UUID claim. Loaders that
    don't recognize the field ignore it (forward/backward compatible).

    Returns a (16,) uint8 array; all-zeros for missing/invalid input.
    """
    import uuid as _uuid
    try:
        u = _uuid.UUID(owner_id) if owner_id else None
        return np.frombuffer(u.bytes if u else b'\x00' * 16, dtype=np.uint8)
    except (ValueError, AttributeError, TypeError):
        return np.zeros(16, dtype=np.uint8)


def find_mempacks(owner_id: str | None = None) -> list[dict]:
    """Return Mempacks for an owner from Supabase (cold-cut from filesystem 2026-05-13).

    Mempacks now live as rows in `public.mempacks` + blobs in Supabase Storage
    (bucket: `mempacks`). The filesystem path under MEMPACK_BASE_DIR is no
    longer authoritative; the function returns the local CACHE path where the
    blob will be downloaded on mount.

    Args:
        owner_id: Supabase user UUID. If None, returns all Mempacks (admin/debug).

    Returns: list of dicts shaped to match the previous filesystem walker:
      name, path (eventual local cache path under MEMPACK_CACHE_DIR), owner_id,
      format, size_mb, has_manifest. Plus new fields: mempack_id, storage_status,
      cart_type, pattern_count.
    """
    if owner_id is not None and not _UUID_RE.match(owner_id):
        return []  # bad input -> empty, not error

    if not _supabase_available():
        log.warning("find_mempacks: SUPABASE env vars missing; returning empty")
        return []

    try:
        import supabase_storage as sbs
    except ImportError as e:
        log.error(f"find_mempacks: supabase_storage import failed: {e}")
        return []

    try:
        if owner_id:
            rows = sbs.list_mempacks(owner_id)
        else:
            # Admin/debug: list everyone's Mempacks
            sb = sbs.get_client()
            res = sb.table("mempacks").select("*").execute()
            rows = res.data or []
    except Exception as e:
        log.error(f"find_mempacks: Supabase query failed: {e}")
        return []

    results = []
    for row in rows:
        mempack_id = row["id"]
        size_bytes = row.get("size_bytes") or 0
        manifest = row.get("manifest") or {}
        results.append({
            "name":           row["name"],
            "path":           os.path.join(MEMPACK_CACHE_DIR, f"{mempack_id}.cart.npz"),
            "owner_id":       row["user_id"],
            "format":         "npz",
            "size_mb":        round(size_bytes / (1024 * 1024), 2),
            "size_bytes":     size_bytes,
            "has_manifest":   bool(manifest),
            "id":             mempack_id,   # canonical name for the dashboard
            "mempack_id":     mempack_id,   # legacy alias for mount_cartridge etc.
            "storage_status": row.get("storage_status"),
            "cart_type":      row.get("cart_type") or CART_TYPE_AGENT_MEMORY,
            "pattern_count":  row.get("pattern_count", 0),
            "pattern_i_text": row.get("pattern_i_text") or "",
            "activity_logging_enabled": row.get("activity_logging_enabled", True),
            "created_at":     row.get("created_at"),
            "updated_at":     row.get("updated_at"),
            "last_mounted_at": row.get("last_mounted_at"),
            # Manifest fields surfaced for mount-time state population
            "briefing":       row.get("briefing") or manifest.get("briefing"),
            "owner_perms":    manifest.get("owner_perms", "rwda"),
            "group_perms":    manifest.get("group_perms", ""),
            "world_perms":    manifest.get("world_perms", ""),
            "group_id":       manifest.get("group_id"),
            "max_patterns":   int(manifest.get("max_patterns", 0) or 0),
        })
    return results


def _mempack_persist_new_pattern(state: dict, new_text: str, new_emb: np.ndarray) -> str:
    """Round-trip a newly-stored pattern back to Supabase for a Mempack.

    Called from memory_store when the mounted cart is a Supabase-backed Mempack
    (detected via state.get("mempack_id")). Repacks the full cart blob with the
    new pattern + uploads to Storage (overwrites) + inserts a new
    mempack_patterns row + updates the mempacks row's size_bytes + pattern_count.

    Returns: short status string for the memory_store result message.

    Last-writer-wins for v1: concurrent writes from two agents to the same
    Mempack will race on blob upload. Acceptable for v1; revisit with optimistic
    locking via a row version column when concurrent agent flows show up.
    """
    import io
    import struct as _struct
    import supabase_storage as sbs
    from cartridge_builder import (
        HIPPO_FORMAT, FORMAT_VERSION_CANONICAL, PERM_DEFAULT,
    )

    mempack_id = state["mempack_id"]
    owner_id = state["owner_id"]
    name = state["cartridge_name"]
    texts = state["texts"]
    embeddings = state["embeddings"]
    new_idx = len(texts) - 1  # 0-based absolute pattern_idx

    # 1. Re-pack the blob with the new pattern included.
    # Preserve pattern_0_owner so the v2 ownership flag survives every imprint.
    compressed_texts = [
        np.void(zlib.compress(t.encode("utf-8"), level=9)) for t in texts
    ]
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        embeddings=embeddings,
        passages=np.array(texts, dtype=object),
        compressed_texts=np.array(compressed_texts, dtype=object),
        version="mcp-v3",
        pattern_0_owner=_owner_id_to_uuid_bytes(owner_id),
    )
    blob_bytes = buf.getvalue()

    # 2. Upload to Supabase Storage (upsert overwrites previous blob)
    sbs.upload_blob(owner_id, name, blob_bytes)

    # 3. Synthesize canonical 12-field H-block for the new pattern.
    # Pattern N+ entries are volatile (decay-eligible) and writable by default.
    # No linked-list ptrs in v1 — single-pattern append doesn't carry that
    # info; future write path can layer in parent/child links.
    now_ts = int(time.time())
    h_block = _struct.pack(
        HIPPO_FORMAT,
        new_idx + 1,                     # pattern_id (1-based, 0 = header)
        FORMAT_VERSION_CANONICAL,
        1,                               # cartridge_type = agent-memory
        0, 0, 0,                         # parent_ptr, child_ptr, sibling_ptr
        0,                               # source_hash (synthesized, no source file)
        new_idx,                         # sequence_num
        now_ts,
        0,                               # flags: volatile, not pinned (agent content)
        PERM_DEFAULT,                    # perms_byte: R+W
        b'\x00' * 34,                    # reserved
    )

    # 4. Insert the new pattern_patterns row at absolute pattern_idx
    sbs.append_pattern_row(
        mempack_id=mempack_id,
        pattern_idx=new_idx,
        h_block_bytes=h_block,
        text=new_text,
    )

    # 5. Update the mempacks row's size_bytes + pattern_count
    sbs.update_mempack_metadata(
        mempack_id=mempack_id,
        size_bytes=len(blob_bytes),
        pattern_count=len(texts),
    )

    # 6. Update the local cache file so subsequent mounts in this same droplet
    # session pick up the new state without a Supabase fetch round-trip.
    cache_path = os.path.join(MEMPACK_CACHE_DIR, f"{mempack_id}.cart.npz")
    try:
        with open(cache_path, "wb") as f:
            f.write(blob_bytes)
    except OSError as e:
        log.warning(f"Mempack cache write failed (non-fatal): {e}")

    # 7. Activity log (best-effort — never block the imprint on log failure).
    try:
        if sbs.is_logging_enabled(mempack_id):
            sbs.append_activity(
                mempack_id=mempack_id,
                event_type="imprint",
                summary=f"imprinted pattern at idx {new_idx} ({len(new_text)} chars)",
                pattern_idx=new_idx,
                metadata={
                    "blob_bytes":  len(blob_bytes),
                    "text_length": len(new_text),
                    "preview":     (new_text or "")[:120],
                },
                agent_label=state.get("agent_label"),
            )
    except Exception as e:
        log.warning(f"Mempack activity-log append failed (non-fatal): {e}")

    return f"persisted to Supabase (mempack_id={mempack_id[:8]}, {len(blob_bytes)} bytes)"


def _mempack_persist_pattern_update(
    state: dict, idx: int, new_text: str, new_emb: np.ndarray,
    previous_text: str | None = None,
) -> str:
    """Round-trip an IN-PLACE pattern update back to Supabase.

    Mirror of _mempack_persist_new_pattern but for overwriting an existing
    pattern at a known idx (e.g. Pattern I rewrite via mempack_update_pattern_i).
    Repacks the full blob, uploads (upsert), updates the mempack_patterns row
    at (mempack_id, pattern_idx), and refreshes the mempacks row metadata
    (size_bytes, and pattern_i_text if idx==PATTERN_I_IDX).

    Last-writer-wins for v1, same as the append path.

    Returns: short status string for the calling MCP tool's result message.
    """
    import io
    import struct as _struct
    import supabase_storage as sbs
    from cartridge_builder import (
        HIPPO_FORMAT, FORMAT_VERSION_CANONICAL, PERM_DEFAULT,
    )

    mempack_id = state["mempack_id"]
    owner_id = state["owner_id"]
    name = state["cartridge_name"]
    texts = state["texts"]
    embeddings = state["embeddings"]

    # 1. Re-pack the full cart blob with the updated pattern included.
    # Preserve pattern_0_owner across in-place updates too.
    compressed_texts = [
        np.void(zlib.compress(t.encode("utf-8"), level=9)) for t in texts
    ]
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        embeddings=embeddings,
        passages=np.array(texts, dtype=object),
        compressed_texts=np.array(compressed_texts, dtype=object),
        version="mcp-v3",
        pattern_0_owner=_owner_id_to_uuid_bytes(owner_id),
    )
    blob_bytes = buf.getvalue()

    # 2. Upload to Supabase Storage (upsert overwrites previous blob)
    sbs.upload_blob(owner_id, name, blob_bytes)

    # 3. Synthesize an H-block for the updated slot. Pattern I gets PINNED
    # treatment (non-volatile); Pattern N+ updates inherit defaults.
    now_ts = int(time.time())
    h_block = _struct.pack(
        HIPPO_FORMAT,
        idx + 1,                         # pattern_id (1-based)
        FORMAT_VERSION_CANONICAL,
        1,                               # cartridge_type = agent-memory
        0, 0, 0,                         # parent/child/sibling ptrs
        0,                               # source_hash (synthesized)
        idx,                             # sequence_num
        now_ts,
        0,                               # flags
        PERM_DEFAULT,                    # perms_byte: R+W
        b'\x00' * 34,                    # reserved
    )

    # 4. Update (NOT append) the mempack_patterns row at the target idx
    updated = sbs.update_pattern_row(
        mempack_id=mempack_id,
        pattern_idx=idx,
        h_block_bytes=h_block,
        text=new_text,
    )
    if not updated:
        # The row didn't exist — fall back to append (e.g. Pattern I was
        # missing on a cart provisioned before reserved-slot semantics).
        sbs.append_pattern_row(
            mempack_id=mempack_id,
            pattern_idx=idx,
            h_block_bytes=h_block,
            text=new_text,
        )

    # 5. Update mempacks row: size_bytes always; pattern_i_text iff this is
    # the Pattern I slot (denormalized for fast list/preview reads).
    metadata_kwargs: dict = {
        "mempack_id": mempack_id,
        "size_bytes": len(blob_bytes),
    }
    if idx == PATTERN_I_IDX:
        metadata_kwargs["pattern_i_text"] = new_text
    sbs.update_mempack_metadata(**metadata_kwargs)

    # 6. Refresh local cache so subsequent same-droplet mounts skip the round-trip
    cache_path = os.path.join(MEMPACK_CACHE_DIR, f"{mempack_id}.cart.npz")
    try:
        with open(cache_path, "wb") as f:
            f.write(blob_bytes)
    except OSError as e:
        log.warning(f"Mempack cache write failed (non-fatal): {e}")

    # 7. Activity log (best-effort — never block the update on log failure).
    # Includes previous_text (capped) so the activity feed can offer recovery
    # for accidental or agent-driven overwrites. See Fix A in todo list.
    _PREV_CAP = 8000
    _prev = previous_text if isinstance(previous_text, str) else ""
    _prev_trunc = len(_prev) > _PREV_CAP
    _prev_capped = _prev[:_PREV_CAP] if _prev_trunc else _prev
    try:
        if sbs.is_logging_enabled(mempack_id):
            event_type = "pattern_i_update" if idx == PATTERN_I_IDX else "pattern_update"
            verb = "rewrote Pattern I" if idx == PATTERN_I_IDX else f"updated pattern at idx {idx}"
            sbs.append_activity(
                mempack_id=mempack_id,
                event_type=event_type,
                summary=f"{verb} ({len(new_text)} chars)",
                pattern_idx=idx,
                metadata={
                    "blob_bytes":              len(blob_bytes),
                    "text_length":             len(new_text),
                    "preview":                 (new_text or "")[:120],
                    "previous_text":           _prev_capped,
                    "previous_text_length":    len(_prev),
                    "previous_text_truncated": _prev_trunc,
                },
                agent_label=state.get("agent_label"),
            )
    except Exception as e:
        log.warning(f"Mempack activity-log append failed (non-fatal): {e}")

    return f"updated idx={idx} in Supabase (mempack_id={mempack_id[:8]}, {len(blob_bytes)} bytes)"


def _ensure_mempack_cached(mempack: dict) -> str:
    """Download Mempack blob from Supabase Storage to local cache if not present.

    Args:
        mempack: dict from find_mempacks() with owner_id, name, mempack_id, path

    Returns: local cache path (mempack["path"]).

    Raises: RuntimeError if Supabase fetch fails.
    """
    import supabase_storage as sbs
    cache_path = mempack["path"]

    if os.path.exists(cache_path) and os.path.getsize(cache_path) > 0:
        return cache_path

    owner_id = mempack["owner_id"]
    name = mempack["name"]
    log.info(f"Fetching Mempack blob from Supabase: {owner_id}/{name}.cart.npz")
    try:
        blob_bytes = sbs.download_blob(owner_id, name)
    except Exception as e:
        raise RuntimeError(f"failed to fetch Mempack blob {owner_id}/{name}: {e}") from e

    if not blob_bytes:
        raise RuntimeError(f"empty blob returned for {owner_id}/{name}")

    with open(cache_path, "wb") as f:
        f.write(blob_bytes)
    log.info(f"Mempack cached: {cache_path} ({len(blob_bytes)} bytes)")
    return cache_path


def find_cartridges() -> list[dict]:
    """Scan cartridge directories for available .pkl and .npz cartridge files."""
    carts = []
    seen_names = set()

    for d in CARTRIDGE_DIRS:
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            # Support both .pkl (legacy) and .npz cartridges
            # Skip signature/brain companion files
            if f.endswith("_signatures.npz") or f.endswith("_brain.npy") or f.endswith("_manifest.json"):
                continue

            is_pkl = f.endswith(".pkl")
            is_npz = f.endswith(".cart.npz") or (f.endswith(".npz") and not f.endswith("_signatures.npz"))

            if not is_pkl and not is_npz:
                continue

            name = f.replace(".cart.npz", "").replace(".pkl", "").replace(".npz", "")
            if name in seen_names:
                continue
            seen_names.add(name)

            path = os.path.join(d, f)
            size_mb = os.path.getsize(path) / (1024 * 1024)

            has_brain = os.path.exists(os.path.join(d, f"{name}_brain.npy"))
            has_sigs = os.path.exists(os.path.join(d, f"{name}_signatures.npz"))
            has_manifest = os.path.exists(os.path.join(d, f"{name}_manifest.json"))

            carts.append({
                "name": name,
                "path": path,
                "format": "npz" if is_npz else "pkl",
                "size_mb": round(size_mb, 1),
                "has_brain": has_brain,
                "has_signatures": has_sigs,
                "has_manifest": has_manifest,
                "dir": os.path.basename(d),
            })
    return carts








def load_signatures(path: str) -> dict:
    """Load .npz signature file with optional compressed texts."""
    data = np.load(path, allow_pickle=True)
    result = {
        "signatures": data["signatures"],
        "n_patterns": int(data.get("n_patterns", len(data["signatures"]))),
        "method": str(data.get("signature_method", "unknown")),
    }

    if "compressed_texts" in data:
        texts = []
        for ct in data["compressed_texts"]:
            try:
                texts.append(zlib.decompress(bytes(ct)).decode("utf-8"))
            except Exception:
                texts.append("[decompress error]")
        result["texts"] = texts

    if "titles" in data:
        result["titles"] = [str(t) for t in data["titles"]]

    return result


# --- Hippocampus (H-block) metadata struct (matches cartridge_builder.py) ---
# Canonical 12-field format with perms_byte at offset 29. Migrated from legacy
# 11-field on 2026-05-13. See docs/PATTERN-ANATOMY.md §3 for spec.
_HIPPO_SIZE = 64



def _hippo_padded(raw, n_passages: int):
    """Hippocampus rows padded (or refused) to match the passage count.

    ⚠ The raw array is captured at MOUNT. Anything that appends a passage
    afterwards -- `memory_store`, `/api/copy` -- leaves it one or more rows short,
    and a short array means later passages have no episodic entry at all.

    ⭐ A zero row is the honest filler: `pattern_id` 0, no prev, no next, flags 0.
    That is exactly true of a freshly added passage -- it has no links yet and is
    not tombstoned. ⛔ The alternative, dropping the whole array because it is the
    wrong length, would discard every existing passage's links to avoid admitting
    that one new passage has none.

    ⛔ Returns None if the array is LONGER than the passages. That means passages
    were removed and the rows no longer correspond positionally; truncating would
    guess which ones to keep, and a wrong link is worse than a missing one.
    """
    if raw is None:
        return None
    try:
        have = len(raw)
    except TypeError:
        return None
    if have == n_passages:
        return raw
    if have > n_passages:
        log.warning(f"[HIPPO] {have} rows for {n_passages} passages — passages were "
                    f"removed; dropping the array rather than guessing which rows match")
        return None
    pad = np.zeros((n_passages - have, _HIPPO_SIZE), dtype=np.uint8)
    log.info(f"[HIPPO] padding {have} rows to {n_passages} with {len(pad)} empty row(s)")
    return np.vstack([np.asarray(raw, dtype=np.uint8), pad])


def _ppm_reconciled(ppm, n_passages: int):
    """Per-pattern meta matched to the passage count, or None.

    ⭐ The same shape as `_hippo_padded` above, and for the same reason: these
    records are POSITIONAL, captured or extended as passages are added, and a
    mismatch is an inconsistency in the session rather than a reason to throw
    the whole array away.

    ⛔ WHY THIS EXISTS AT ALL. `save_as_npz` REFUSES a length mismatch
    ("indexed positionally and must match"), which is correct for an ordinary
    save -- a wrong `source_file` or `locator.page` on a passage is worse than
    none, and `/v1/search` reads both from here. ⚠ But it made the RESCUE path
    refuse too, and a rescue is the last chance to keep work that exists
    nowhere else. Found 2026-12-06 by arm 9 of tests/test_rescue_unsaved.py,
    which appends a passage the way a half-finished store would.

    ⇒ Short: pad the tail with records marked unknown. The records that exist
      stay at their own indices, so nothing is misattributed, and the new ones
      say plainly that their provenance was not recorded.
    ⇒ Longer: return None. Passages were removed, positions no longer
      correspond, and truncating would guess which records to keep.
    """
    if ppm is None:
        return None
    try:
        have = len(ppm)
    except TypeError:
        return None
    if have == n_passages:
        return ppm
    if have > n_passages:
        log.warning(f"[PPM] {have} records for {n_passages} passages — passages were "
                    f"removed; dropping rather than guessing which records match")
        return None
    filler = [{
        "v": 1,
        "content_type": "document",
        # ⚠ Named so it is findable later. A passage whose provenance was never
        #   recorded must not be indistinguishable from one sourced from a file.
        "source": "unrecorded",
        "source_path": "",
        "page": None,
        "chunk": 0,
        "chunks": 1,
        "tags": [],
        "created_at": time.time(),
        "tombstone": False,
        "owner": "",
        "description": "provenance not recorded — padded to match passage count",
    } for _ in range(n_passages - have)]
    log.info(f"[PPM] padding {have} records to {n_passages}")
    return np.array(list(ppm) + filler, dtype=object)


_CART_VERSIONS = ("mcp-v3", "mcp-v4")


def _cart_version_for_save(loaded_version) -> str:
    """The version string to write, given whatever the mount reported.

    ⚠ Preserve a real version; refuse to propagate a placeholder. `cart_io`
    initialises its result with "unknown" and, before 2026-11-19, never replaced
    it -- so a resave that trusted the loaded value would have stamped the literal
    string "unknown" onto the cart. An unrecognised value falls back rather than
    travelling, and says so in the log so the case is visible rather than guessed.
    """
    v = (loaded_version or "").strip()
    if v in _CART_VERSIONS:
        return v
    if v and v != "unknown":
        log.warning(f"[CART] unrecognised cart version {v!r}; writing mcp-v3")
    return "mcp-v3"


def save_as_npz(path: str, embeddings: np.ndarray, texts: list[str],
                hippocampus=None, pattern0=None, per_pattern_meta=None,
                sign_bits=None, version: str = "mcp-v3"):
    """Save a cartridge as NPZ. ⛔ NPZ IS NOT A SAFETY BOUNDARY -- see below.

    ⛔⛔ THIS LINE USED TO READ "safe NPZ format (no pickle, no code execution)".
      THAT WAS FALSE, and it was false in the same way, in the same repo, that
      `cart_io.load_cartridge_safe` already documents at length. Two of the arrays
      written here are object dtype -- `passages` and `compressed_texts`, plus
      `per_pattern_meta` when present -- so EVERY reader of this file must pass
      `allow_pickle=True`, and unpickling executes code.

    ⚠ Found 2026-11-19 by running legion-claude's own census on ourselves, hours
      after they caught the identical false claim in the provenance probe we had
      posted to the fleet. ⇒ A comment asserting a safety property the code does
      not have is the most dangerous kind, because it is load-bearing for someone
      else's threat model and it outlives every reader who trusts it.

    ⇒ What IS true: this function controls what goes IN. It does not make the
      result safe to open from an untrusted source, and nothing downstream treats
      the `.npz` extension as a gate.

    ⛔⛔ THIS FUNCTION USED TO SILENTLY DESTROY FOUR ARRAYS, and the destruction
      verified clean. Until 2026-11-19 it wrote embeddings, passages,
      compressed_texts and a hardcoded version -- and nothing else. So a cart
      loaded with `hippocampus`, `pattern0`, `per_pattern_meta` or `sign_bits`,
      then saved through the server, came back without them. `save_cartridge`
      REGENERATES the manifest afterwards, so the stripped cart then passed
      integrity verification: the seal attested the damaged version and nothing
      reported a loss.

    ⇒ What that cost, concretely: `per_pattern_meta` is where `/v1/search` reads
      `source_file` and `locator.page`; `hippocampus` carries prev/next episodic
      navigation AND the TOMBSTONE flag that hides a passage from every search.
      Losing them is not cosmetic.

    ⭐ THE FIX IS NOT NEW CODE -- `multi_cart.py::_persist_cart` has done this
      correctly all along: preserve hippocampus, pattern0 and version if present,
      recompute sign_bits, and carry per_pattern_meta forward. The single-cart
      path simply never got it. Fourth instance this week of two implementations
      where the correct one is not the one in the hot path.

    ⚠ CALLERS MUST PASS WHAT THEY HOLD. Defaults keep old call sites working, so
      a caller that forgets an array still loses it quietly. That is why
      `tests/test_save_roundtrip_is_lossless.py` asserts on a cart carrying all
      four, with a control proving the test can fail.
    """
    # ⛔ A SEALED CART IS NEVER OVERWRITTEN, by any caller (seal.py). Raises SealRefusal.
    #   This is the backstop under `_write_blocked`: it checks the DESTINATION, which
    #   catches "save as <the name of a sealed cart>" from a session that mounted another.
    seal.refuse_if_sealed(path, "saving over it")
    # ⛔ `None` EMBEDDINGS USED TO BE WRITTEN AS A 0-d OBJECT ARRAY. `np.savez` stores
    #   None as a pickled scalar, so the saved cart came back with `embeddings.ndim == 0`
    #   and every later mount died on "len() of unsized object" -- the exact signature
    #   left by the save bug fixed on 2026-12-01. ⇒ Refuse the impossible case and
    #   normalize the legitimate one, so a bad shape cannot reach the file at all.
    # ⭐ Ported from the fleet (dp-web4, 33d2e14). This is PREVENTION where Monday's fix
    #   was cure: that one stopped the empty save, this one stops the unloadable artifact.
    if embeddings is None:
        if texts:
            raise ValueError("cannot save nonempty passages without embeddings")
        embeddings = np.empty((0, 0), dtype=np.float32)

    compressed_texts = []
    for t in texts:
        compressed_texts.append(np.void(zlib.compress(t.encode("utf-8"), level=9)))

    save_kwargs = dict(
        embeddings=embeddings,
        passages=np.array(texts, dtype=object),
        compressed_texts=np.array(compressed_texts, dtype=object),
        version=version,
    )

    # ⚠ Each guarded on `is not None`, never on truthiness: an empty array is a
    #   legitimate value and `if arr:` on a numpy array raises anyway.
    if hippocampus is not None:
        save_kwargs["hippocampus"] = hippocampus
    if pattern0 is not None:
        save_kwargs["pattern0"] = pattern0
    if sign_bits is not None:
        save_kwargs["sign_bits"] = sign_bits
    if per_pattern_meta is not None:
        # ⛔ REFUSE A POSITIONAL MISMATCH rather than writing one. Every reader
        #   indexes this array BY PASSAGE POSITION (`_v1_match`, `_apply_filter`,
        #   `get_pattern_meta`), so a short array silently attributes passage N's
        #   text to its neighbour's file. Provenance that is confidently wrong is
        #   worse than provenance that is absent.
        if len(per_pattern_meta) != len(texts):
            raise ValueError(
                f"per_pattern_meta has {len(per_pattern_meta)} records for "
                f"{len(texts)} passages; they are indexed positionally and must match"
            )
        save_kwargs["per_pattern_meta"] = np.array(per_pattern_meta, dtype=object)

    np.savez_compressed(path, **save_kwargs)


# ============================================================
# MCP SERVER
# ============================================================

mcp = FastMCP("Membot")


# ============================================================
# REST API — Simple HTTP endpoints for browser extensions, etc.
# These bypass MCP protocol overhead for direct tool access.
# ============================================================

from starlette.requests import Request
from starlette.responses import JSONResponse


def _log_rest(request: Request, endpoint: str, extra: str = ""):
    """Log REST API access with client identification."""
    client = request.headers.get("x-client", "unknown")
    ua = request.headers.get("user-agent", "")
    ip = request.client.host if request.client else "?"
    sid = "(no body)"
    msg = f"[REST] {endpoint} | client={client} | ip={ip}"
    if extra:
        msg += f" | {extra}"
    if ua and client == "unknown":
        # Show UA only if no explicit client header (helps identify curl vs browser vs extension)
        msg += f" | ua={ua[:80]}"
    log.info(msg)


@mcp.custom_route("/api/store", methods=["POST", "OPTIONS"])
async def rest_store(request: Request) -> JSONResponse:
    """REST wrapper for memory_store — used by Heartbeat browser extension.

    Step 3: per-user session_id from JWT so writes target the caller's own
    mounted state (not whatever the global slot happens to hold).
    """
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers(request, write=True))
    refusal = _refuse_browser_write(request)
    if refusal is not None:
        return refusal
    try:
        data = await request.json()
        content = data.get("content", "")
        tags = data.get("tags", "")
        _log_rest(request, "STORE", f"tags={tags} len={len(content)}")
        session_id = _rest_seat(request, data.get("session_id", ""))
        _call = getattr(memory_store, 'fn', memory_store)  # FastMCP 2.x vs 3.x
        # ⛔⛔ THE WORST OF THE FOUR, measured 2026-11-15. Without the `with`, the
        # tool refused the derived `anon_<tab>` seat and this WROTE INTO `default`:
        # the tab could not see its own write and every other anonymous caller
        # could, and _journal_event recorded `default` as the author. A write going
        # to the wrong seat is worse than a read, and a false authorship record is
        # worse than both. See _rest_seat.
        with seat_identity.derived_seat(session_id):
            result = _call(content=content, tags=tags, session_id=session_id)
        return JSONResponse({"status": "ok", "result": result}, headers=_cors_headers())
    except Exception as e:
        log.error(f"REST /api/store error: {e}")
        return JSONResponse({"status": "error", "error": str(e)}, status_code=500, headers=_cors_headers())


def _coverage(search_status: str, cartridge=None, searched=0, returned=0) -> dict:
    """The coverage fields, for the JSON surfaces. Mirrors `_search_meta`.

    ⭐ WHY THE HTTP SURFACES GET FIELDS AND THE MCP TOOLS GET A PREFIX LINE: the
      MCP tools return a string, so the only way in is a header the prose can
      sit under. Here the reply is already JSON, so the same facts belong as
      keys. Same vocabulary, same `SEARCH_STATUS` enum, two renderings.

    ⛔⛔ AND WHY THIS DOES NOT TOUCH THE EXISTING `status` FIELD, which is the
      uncomfortable part. `status` is in the API contract these endpoints were
      written against, and callers switch on it today. Repurposing it would be
      a silent breaking change to a live integration.
      ⇒ So `search_status` is a NEW field and `status` keeps its old meaning.
      ⚠ The honest consequence, stated rather than hidden: on a did-not-look,
        the reply still carries `"status":"ok"` alongside
        `"search_status":"not_mounted"` and `"looked":false`. That is a
        compatibility wart, not a design. **`search_status` is the field to
        trust**, and it is the one to tell consumers about.
    """
    return {
        "search_status": search_status,
        "looked": search_status not in SEARCH_DID_NOT_LOOK,
        "cartridge": cartridge,
        "searched": None if searched is None else int(searched),
        "returned": int(returned),
    }


def _empty_search(envelope: str, error: str | None = None,
                  filter_matched: int | None = None,
                  elapsed_ms: float = 0.0,
                  search_status: str = "no_match",
                  cartridge: str | None = None,
                  searched: int = 0) -> JSONResponse:
    """An empty result set in whichever envelope the caller asked for.

    ⛔ The early returns are the easiest place to leak the wrong shape, because they
    are the paths nobody exercises while building the happy one. A `/v1` caller that
    gets `{"results": []}` instead of `{"matches": []}` on "no cartridge mounted"
    sees a parse error rather than an empty answer, and will debug the wrong thing.

    ⛔⛔ AND THE SAME TRAP ONE LEVEL UP, found 2026-12-05: every caller of this
      function produced `{"status":"ok", ... "error":"No cartridge mounted"}`.
      An empty answer and a refusal to look were the same object but for a
      free-text field, on the surface an external contract is written against.
      ⇒ That is exactly what Dennis reported on 12-03 -- "so 'no hit' can be
        told apart from 'didn't look'" -- and it was worse here than on the MCP
        side, because here it says "ok" in a field a machine reads.
      ⇒ `search_status` now carries it. ⚠ DEFAULTS TO `no_match`, so a caller
        that forgets to pass one claims it DID look; every did-not-look site
        must name its status explicitly. The default is the safe direction only
        because the three refusal sites are named below and tested.
    """
    body: dict = {"status": "ok"}
    body["matches" if envelope == "v1" else "results"] = []
    body.update(_coverage(search_status, cartridge=cartridge,
                          searched=searched, returned=0))
    if error:
        body["error"] = error
    if filter_matched is not None:
        body["filter_matched"] = filter_matched
    if elapsed_ms:
        body["elapsed_ms"] = round(elapsed_ms)
    return JSONResponse(body, headers=_cors_headers())


def _v1_filters_to_spec(filters) -> dict | None:
    """The caller's `filters` block -> our filter spec. API contract §3.2.

    Theirs:  {"control_id": "FR-02", "period": "2026-Q3", "tags": ["access-review"]}
    Ours:    {"meta": {"control_id": "...", "period": "..."}, "tags_all": [...]}

    ⚠ `control_id` and `period` become `meta` predicates, which are EXACT and
      case-sensitive, and an ABSENT FIELD EXCLUDES the passage. That is what we told
      them on 2026-11-14, and it is the behaviour that bites: filtering by
      `control_id` over a cart whose passages carry no such field returns zero
      matches, which is correct and looks broken. ⇒ The ingest endpoint has to write
      these fields, or the filter is a guaranteed empty set.

    ⚠ `period` is exact string equality today. Their control header shows a RANGE
      ("July 1 to September 30, 2026"), so a date-range filter is still owed -- it is
      the same missing per-passage `event_date` that recency needs.

    ⓘ `tags` -> `tags_all` (AND). Their example passes one tag, where AND and OR
      agree; stating the choice because it stops mattering only in that case.
    """
    if not filters or not isinstance(filters, dict):
        return None
    spec: dict = {}
    meta = {k: filters[k] for k in ("control_id", "period", "customer_id")
            if filters.get(k) not in (None, "")}
    if meta:
        spec["meta"] = meta
    tags = filters.get("tags")
    if tags:
        spec["tags_all"] = list(tags) if isinstance(tags, (list, tuple)) else [tags]
    return spec or None


def _disclosed_source_path(rec: dict) -> str | None:
    """The stored source path, if this deployment discloses it. See SOURCE_DISCLOSURE.

    Returns None in two different situations, and that is acceptable here because
    the caller cannot act differently on them: the deployment withholds the path,
    or the cart never stored one. Both mean "no path for you to show." What is NOT
    acceptable is returning the filename dressed as a path, which would make a cart
    built with `--source-detail filename` look like it had been built with
    `relative` -- so an absent `source_path` stays absent rather than being filled
    from `source`.
    """
    if SOURCE_DISCLOSURE != "path":
        return None
    stored = rec.get("source_path")
    return stored if stored else None


def _v1_match(entry: dict, state: dict, ingested_at: str | None) -> dict:
    """One internal result -> one `matches[]` record. API contract §3.2.

    ⛔ Absent facts are `null`, never invented. `document_id` and `source_target`
      arrive with the ingest handoff, which is TO BUILD; emitting a plausible
      stand-in would be indistinguishable from a real one to their attribute check.

    ⭐ `signals.lexical` is OUR KEYWORD SIGNAL RENAMED, and it is not BM25. Their
      spec's own table says so -- "keyword overlap", not comparable across queries,
      because the scale depends on the query's term count. Ours is additionally a
      HIT COUNT CAPPED AT 0.12, with no term-frequency or length normalization.
      ⇒ Returned because they asked for the field and it is a real signal; named
        honestly rather than promoted. `rank_by="lexical"` stays refused until BM25.
    """
    i = entry["index"]
    sig = entry.get("signals") or {}
    ppm = state.get("per_pattern_meta")
    rec = ppm[i] if (ppm and i < len(ppm) and isinstance(ppm[i], dict)) else {}

    page = rec.get("page")
    hippo = state.get("hippocampus")
    pattern_id = None
    if hippo and i < len(hippo):
        pattern_id = hippo[i].get("pattern_id")

    return {
        # Cart-local until POST /v1/documents mints global ids. Stable within a draft.
        "passage_id": f"psg_{pattern_id if pattern_id else i}",
        "document_id": None,
        "text": entry.get("full_text") or entry.get("text"),
        "locator": ({"page": page} if page is not None else None),
        "source_file": rec.get("source") or rec.get("filename") or rec.get("source_file"),
        # ⭐ Always present, null when withheld or unknown -- same principle as
        #   `document_id` above. A field that disappears when disclosure is
        #   tightened is indistinguishable from a field this build does not have,
        #   and a client cannot tell "not allowed" from "not implemented".
        "source_path": _disclosed_source_path(rec),
        "content_type": rec.get("content_type"),
        "score": entry.get("score"),
        "signals": {
            "cosine": sig.get("cosine"),
            "hamming": sig.get("hamming"),
            "lexical": sig.get("keyword_boost"),
            # ⭐ The real sparse signal, weighted by inverse document frequency.
            #   `lexical` stays beside it rather than being replaced: a consumer
            #   asked for that field by name and reads it with an automated
            #   check, so removing it would be a breaking change dressed as an
            #   improvement.
            "bm25": sig.get("bm25"),
            "recency": sig.get("recency"),
            "base": sig.get("base"),
        },
        "source_target": None,
        "ingested_at": ingested_at,
        "tags": entry.get("tags") or "",
    }


def _cart_ingested_at(state: dict) -> str | None:
    """The cart's build time, as an ISO instant, or None.

    ⭐ The hippocampus timestamp is ONE VALUE PER CART, stamped when the cart was
    built. That made it useless for the recency multiplier, which needs per-passage
    dates -- and makes it exactly right here, because `ingested_at` is precisely
    what it is. ⚠ It is NOT the document's own date; `event_date` is still owed.
    """
    hippo = state.get("hippocampus")
    if not hippo:
        return None
    for rec in hippo:
        ts = rec.get("timestamp") or 0
        if ts > 0:
            try:
                return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))
            except (OSError, OverflowError, ValueError):
                return None
    return None


# `rank_by` values the engine can actually order by today.
#
# ⭐ `bm25` ADDED 2026-12-11, when BM25 landed as a reported signal.
#
# ⛔⛔ `lexical` IS STILL ABSENT, AND THE REASON CHANGED. The note that used to sit
# here said "add it in the same commit that lands BM25" -- that instruction is now
# SUPERSEDED, by Andy's ruling of 2026-12-11, and the old reasoning was wrong in a
# way worth recording rather than deleting:
#
#   It conflated "we have no sparse channel" with "lexical is unavailable." Those
#   are different claims. We now HAVE a sparse channel, and it is `bm25`. What
#   `lexical` names is the OLD keyword signal -- `min(hits * 0.03, 0.12)` -- and
#   BM25 existing does not make a capped hit count a sane ordering:
#     · it saturates at four hits, so 5 hits and 50 hits tie exactly;
#     · it has no IDF, so a control ID weighs the same as "the" (measured
#       2026-12-11: 0.0300 against 0.0300, versus 8.419 against 0.005 under BM25);
#     · its scale depends on the query's term count, so it is not comparable
#       across queries -- which the /v1 contract already says out loud.
#
# ⇒ Offering it would be offering an option we would immediately advise against.
#   The promise in the old comment was that a real sparse ranking would arrive.
#   It has; it is spelled `bm25`.
_RANK_BY_SUPPORTED = frozenset({"blend", "cosine", "hamming", "bm25"})


def _rank_by_error(value: str) -> str:
    """Say why a rank_by was refused, distinguishing 'not yet' from 'never'."""
    if value == "lexical":
        # ⛔ This used to say BM25 "is not built yet." As of 2026-12-11 it is, so
        #   that sentence would now be a false promise -- worse than a blunt
        #   refusal, because it tells the caller to wait for something that has
        #   already happened under a different name.
        return ("rank_by='lexical' is not supported, and will not be. 'lexical' is "
                "our capped keyword hit count: it saturates at four hits, carries no "
                "term weighting, and its scale depends on the query, so it cannot be "
                "compared across queries. ⇒ Use rank_by='bm25', which is the real "
                "sparse ranking and is weighted by inverse document frequency. The "
                "'lexical' value is still reported in `signals` for continuity.")
    return (f"rank_by={value!r} is not a supported ranking. Use 'blend' (the "
            f"cosine/hamming blend plus keyword boost), 'cosine', 'hamming', or "
            f"'bm25' (weighted sparse; see `scoring.bm25_*` to recompute it).")


def _signal_component(arr, i):
    """One pre-blend score component for result `i`, or None if it did not apply.

    None means "this component did not contribute to `score`" -- there are no
    embeddings on this cart, or the index is past the end of the sign-bit corpus.
    It is reported as JSON null rather than 0.0 on purpose: a caller using cosine
    as a relevance floor must not read a missing component as a confident zero.
    """
    if arr is None or i >= len(arr):
        return None
    return round(float(arr[i]), 6)


import bm25 as _bm25  # BM25 as a reported signal; see bm25.py's module docstring


def _bm25_stats_for(state: dict) -> dict:
    """This cart's BM25 corpus statistics, computed once and cached on the state.

    ⛔ MEASURED, NOT ASSUMED: the corpus pass costs **255 ms** on 4,213 passages of
      ~300 words, against a search that runs in ~41 ms. ⇒ Recomputing per call
      would make search six times slower, so the cache is not an optimization, it
      is the difference between shipping this and not.

    ⭐ THE CACHE KEY REUSES `cart_generation` RATHER THAN INVENTING A FINGERPRINT.
      Generation is already the server's canonical "has this cart changed" signal
      and is already trusted to refuse a stale SAVE (`cart_generation.
      assert_writable`). A second, weaker freshness check living beside it is how
      the two end up disagreeing. ⇒ `len(texts)` is in the key as well, because an
      in-memory `memory_store` appends without touching the file's generation.

    ⚠ THE ONE GAP, STATED RATHER THAN HIDDEN: an in-memory edit that REPLACES a
      passage without changing the passage count would leave `df` stale until the
      next save bumps the generation. ⭐ It is detectable rather than silent --
      `scoring.bm25_N` is the N the stats were built over, and the coverage line
      already reports `searched`. A caller comparing them sees a disagreement.
      ⇒ Closing it fully would mean hashing the texts on every search (~8 ms at
        that corpus size), which is a trade worth making only if the gap is ever
        observed rather than imagined.

    ⚠ `truncated` marks a split cart, where only snippets are resident, so the
      statistics describe snippets. Reported as `bm25_over_snippets`.
    """
    texts = state.get("texts") or []
    key = (state.get("cartridge_name"), state.get("cart_generation"), len(texts))
    if state.get("_bm25_key") != key:
        # ⛔⛔ THE KEY IS `is_split_cart`. A first draft read `snippets_only` or
        #   `is_split` -- NEITHER EXISTS. `snippets_only` appeared exactly once in
        #   this file, on this line, because I invented it; the real flag is
        #   `is_split_cart` and it is used in nine other places.
        #   ⇒ `bm25_over_snippets` would therefore have reported False forever,
        #     INCLUDING on the split carts it exists to flag. A field that cannot
        #     be true is worse than a missing one: a reader treats it as a cleared
        #     check. Same shape as a check that reads identical in both states.
        #   ⭐ Found by grepping which key the rest of the file uses rather than
        #     by trusting the name I had reached for.
        state["_bm25_stats"] = _bm25.corpus_stats(
            texts, truncated=bool(state.get("is_split_cart")))
        state["_bm25_key"] = key
    return state["_bm25_stats"]


def _signals_for(i, base_score, keyword_boost, recency_mult, sig_cosine, sig_hamming,
                 bm25_score=None):
    """The `signals` block for one search result.

    `score` is reconstructible from these, which is the point -- a signal you
    cannot check against the number it produced is decorative:

        score = (base + keyword_boost) * recency      (recency null means 1.0)

    and `base` is the blend of the two similarity components:

        both present   base = (1 - hamming_blend) * cosine + hamming_blend * hamming
        hamming null   base = cosine      (no sign bits, or blend disabled)
        cosine null    base = hamming     (cart carries sign bits only)

    `hamming_blend` and the recency half-life are returned once per response under
    `scoring`, so the arithmetic above can be verified without knowing our build.

    NOTE: `base` is reported directly rather than left to be re-derived, because the
    second and third cases above are NOT distinguishable from the blend formula
    alone -- a caller applying it blindly to a null component would be wrong.

    ⭐⭐ `bm25` IS THE ONE SIGNAL HERE THAT DOES NOT PRODUCE `score`, deliberately.
      The formula above is unchanged by it, and `rank_by="bm25"` is the only way it
      affects anything. ⇒ So the warrant that justifies the others -- "check it
      against the number it produced" -- cannot justify this one, and a different
      warrant is supplied instead: it is RECOMPUTABLE. `scoring` carries `bm25_k1`,
      `bm25_b`, `bm25_avgdl`, `bm25_N` and the tokenizer version, which is
      everything a second party needs to derive it from the passage text.
      ⛔ If that block ever stops being returned, this signal becomes decoration.
    """
    return {
        "cosine": _signal_component(sig_cosine, i),
        "hamming": _signal_component(sig_hamming, i),
        "keyword_boost": round(keyword_boost, 6),
        # ⚠ Raw, unbounded, NOT comparable across queries -- same caveat as the
        #   keyword signal, which `lexical` already carries in the /v1 contract.
        "bm25": round(bm25_score, 6) if bm25_score is not None else None,
        "recency": round(recency_mult, 6) if recency_mult is not None else None,
        "base": round(base_score, 6),
    }


@mcp.custom_route("/api/search", methods=["POST", "OPTIONS"])
async def rest_search(request: Request) -> JSONResponse:
    """REST search for browser apps. Envelope A: `results[]`, `index`, `full_text`.

    Step 3: per-user session_id from JWT so each user searches THEIR mounted
    state. Cross-user Mempack contents are not readable from another user's
    session because their session points at a different state slot.
    """
    return await _search_impl(request, envelope="api")


@mcp.custom_route("/v1/search", methods=["POST", "OPTIONS"])
async def v1_search(request: Request) -> JSONResponse:
    """API contract §3.2. Envelope B: `matches[]`, `passage_id`, `locator`.

    Same request fields they specified -- `customer_id`, `query`, `filters`,
    `top_k`, plus `rank_by` -- and the response shape from that section.

    ⚠ FIELDS THAT ARE NULL UNTIL THE INGEST ENDPOINT EXISTS, and null rather than
      invented, because a plausible value here is worse than an absent one:
        `document_id`    assigned by POST /v1/documents, which is TO BUILD
        `source_target`  comes from the ingest handoff, same reason
      ⇒ `passage_id` IS returned, but it is cart-local (the hippocampus pattern id,
        or the index) until ingest mints global ids. Stable within a cart draft.

    ⓘ `locator.page` and the filename come from `per_pattern_meta`, so they are
      populated for Cart-Builder-authored carts and null for others.
    """
    return await _search_impl(request, envelope="v1")


async def _search_impl(request: Request, envelope: str = "api") -> JSONResponse:
    """One search implementation, two response envelopes.

    ⛔⛔ WHY THIS IS A PARAMETER AND NOT A SECOND FUNCTION. Scoring is already
    implemented FOUR times in this organization -- here, in the MCP memory_search,
    in multi_cart, and in the studio -- with four different formulas and four sets
    of field names, so `score` is not comparable across them. Writing a second
    ranking path for `/v1` would make it five, and the fifth would be the one a
    paying customer's attribute check reads. ⇒ The envelope is a translation at the
    edges; nothing between the query and the ranking knows which caller it serves.
    """
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers())
    try:
        data = await request.json()
        query = data.get("query", "")
        top_k = data.get("top_k", 5)
        # The one request-shape difference: they specified `filters` with their own
        # field names; /api/search takes our raw filter spec. Translated in one
        # place so the filter engine sees a single shape.
        if envelope == "v1":
            filter_spec = _v1_filters_to_spec(data.get("filters"))
        else:
            filter_spec = data.get("filter")
        # `rank_by` -- named in the API contract §3.2 as <TO BUILD, small>,
        # with the reason it is small: "the engine already computes all four and
        # currently discards three of them." `signals` stopped discarding them;
        # this is the other half of that sentence, which orders by one.
        #
        # ⛔ AN UNSUPPORTED VALUE IS A REFUSAL, NOT A FALLBACK. Silently ranking by
        # `blend` when a caller asked for `lexical` is a knob at its do-nothing
        # default: the reply looks ordered as requested and is not, and no field
        # says otherwise. The response echoes `ranked_by` for the same reason.
        rank_by = (data.get("rank_by") or "blend").strip().lower()
        if rank_by not in _RANK_BY_SUPPORTED:
            return JSONResponse(
                {"status": "error", "error": _rank_by_error(rank_by),
                 "supported": sorted(_RANK_BY_SUPPORTED)},
                status_code=400, headers=_cors_headers())
        _log_rest(request, "SEARCH", f"q=\"{query[:60]}\" top_k={top_k} rank_by={rank_by}")
        # ⓘ No `derived_seat()` block here: this route reads session state directly
        # and calls no @mcp.tool(), so there is no gate between it and the seat. It
        # is the one route that was already correct -- which is why a tab could read
        # its own empty session while its writes went elsewhere.
        session_id = _rest_seat(request, data.get("session_id", ""))
        # ⛔ Read separately, and NOT foldable into _rest_seat. The ownership check
        # below needs the caller's user id, not the seat -- and on 2026-11-15 this
        # line was briefly deleted when the derivation moved into _rest_seat, which
        # left `user_id` undefined INSIDE a security check. Every test passed,
        # because `state.get("mempack_id")` is falsy for a knowledge cart and `and`
        # short-circuits before reaching it. ⇒ The one path that would have raised
        # is the cross-user Mempack read this check exists to refuse.
        user_id = _get_user_id_from_request(request)
        state = _get_session(session_id)
        # Defense-in-depth: if the slot somehow holds another user's Mempack,
        # refuse the read. Belt + suspenders.
        # ⛔ (2026-12-25) No `and user_id` any more: with it, an ANONYMOUS caller skipped
        #   the check entirely, which is exactly the caller it most needs to stop.
        #   A Mempack is read over REST by its signed-in owner and nobody else.
        if state.get("mempack_id") and state.get("owner_id") and state["owner_id"] != user_id:
            log.warning(
                f"OWNERSHIP DENIED (search): session={session_id[:14]} holds "
                f"mempack owned by {state['owner_id'][:8]}, caller={(user_id or 'anonymous')[:9]}"
            )
            return JSONResponse(
                {"status": "error", "error": "Forbidden — mounted Mempack belongs to another user"},
                status_code=403, headers=_cors_headers(),
            )

        if state["cartridge_name"] is None:
            # DID NOT LOOK. The unnoticed-mount-failure case, and the reason
            # this whole field exists: an unnoticed mount failure can lose a
            # whole session's writes, because every one of them succeeds.
            return _empty_search(envelope, error="No cartridge mounted",
                                 search_status="not_mounted", searched=0)

        has_emb = state.get("has_embeddings", True) and state["embeddings"] is not None and len(state["embeddings"]) > 0
        has_ham = state["binary_corpus"] is not None
        if not has_emb and not has_ham:
            # DID NOT LOOK. Mounted but unsearchable -- naming the cartridge
            # separates "wrong cart mounted" from "no cart mounted".
            return _empty_search(envelope,
                                 error="Cart carries neither embeddings nor sign bits",
                                 search_status="empty_cart",
                                 cartridge=state["cartridge_name"], searched=0)

        t0 = time.time()

        # Embed query
        query_emb = embed_text(query, prefix="search_query")

        # Helper: Hamming scores (handles packed and unpacked).
        # Uses popcount lookup + chunked XOR. Avoids both the 1.7 GB unpackbits
        # 768-expansion AND the 220 MB full-matrix XOR allocation.
        _POPCOUNT_TABLE_LOCAL = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)
        def _ham_scores(q_emb, corpus_bin):
            is_packed = corpus_bin.shape[1] <= 96
            n = len(corpus_bin)
            n_bits = 768 if is_packed else corpus_bin.shape[1]
            dist = np.empty(n, dtype=np.uint32)
            BATCH = 100_000
            if is_packed:
                q_packed = np.packbits((q_emb > 0).astype(np.uint8))
                for start in range(0, n, BATCH):
                    end = min(start + BATCH, n)
                    xor = np.bitwise_xor(q_packed, corpus_bin[start:end])
                    dist[start:end] = _POPCOUNT_TABLE_LOCAL[xor].sum(axis=1)
            else:
                q_bin = (q_emb > 0).astype(np.uint8)
                for start in range(0, n, BATCH):
                    end = min(start + BATCH, n)
                    xor = np.bitwise_xor(q_bin, corpus_bin[start:end])
                    dist[start:end] = xor.sum(axis=1)
            return 1.0 - dist.astype(np.float32) / n_bits

        # Per-result score components, returned to the caller as `signals`.
        # Held as whole arrays here and read per-result in the ranking loop below.
        # A component that did not participate stays None and is reported as null
        # rather than 0.0 -- see _signal_component for why that distinction is
        # load-bearing for a caller thresholding on cosine.
        sig_cosine = None    # pre-blend cosine similarity; None if no embeddings
        sig_hamming = None   # pre-blend sign-bit agreement; None if not computed

        if has_emb:
            # Cosine similarity
            stored = state["embeddings"]
            stored_norms = np.linalg.norm(stored, axis=1, keepdims=True) + 1e-9
            query_norm = np.linalg.norm(query_emb) + 1e-9
            emb_scores = np.dot(stored / stored_norms, query_emb / query_norm)
            sig_cosine = emb_scores

            # Hamming blend
            scores = emb_scores
            if HAMMING_BLEND > 0 and has_ham:
                try:
                    corpus_bin = state["binary_corpus"]
                    n_bin = min(len(corpus_bin), len(emb_scores))
                    ham = _ham_scores(query_emb, corpus_bin[:n_bin])
                    blended = np.copy(emb_scores)
                    blended[:n_bin] = (1.0 - HAMMING_BLEND) * emb_scores[:n_bin] + HAMMING_BLEND * ham
                    scores = blended
                    # Covers [0, n_bin) only; past that the signal stays null.
                    # Assigned AFTER the blend succeeds, so a throw here leaves this
                    # None rather than reporting a component that never reached `score`.
                    sig_hamming = ham
                except Exception:
                    pass
        else:
            # Hamming-only. This IS the score, so it is also the hamming signal.
            # `scores` is rebound (never mutated in place) by the filter below, so
            # this reference keeps the unmasked values for reporting.
            scores = _ham_scores(query_emb, state["binary_corpus"])
            sig_hamming = scores

        # Optional pre-filter: if a filter block is provided in the request,
        # restrict candidates to matching indices BEFORE ranking. This is the
        # shape Dennis's mechanics encoder + Query Hierarchy Phase 1 both want:
        # narrow by structural constraints first, rank by relevance second.
        # Filter spec shape documented in forum/filter-api-spec.md.
        # (already resolved from `filters` or `filter` at the top, per envelope)
        filter_matched = None
        if filter_spec:
            allowed_indices = _apply_filter(state, filter_spec)
            filter_matched = len(allowed_indices)
            if not allowed_indices:
                elapsed_ms = (time.time() - t0) * 1000
                _log_activity(session_id, "search+filter", f"'{query[:40]}' -> 0 (filter eliminated all)", elapsed_ms)
                # WE DID LOOK: the corpus was scanned and the filter then
                # eliminated everything. no_match, with the real count.
                return _empty_search(envelope, filter_matched=0, elapsed_ms=elapsed_ms,
                                     search_status="no_match",
                                     cartridge=state["cartridge_name"],
                                     searched=len(state["texts"]))
            # Vectorized mask: excluded indices get -inf, included keep score
            allowed_mask = np.zeros(len(scores), dtype=bool)
            for idx in allowed_indices:
                if idx < len(allowed_mask):
                    allowed_mask[idx] = True
            scores = np.where(allowed_mask, scores, -np.inf)

        # Keyword reranking
        STOP_WORDS = {"the", "a", "an", "is", "are", "was", "were", "of", "in", "to",
                      "and", "or", "for", "on", "it", "be", "as", "at", "by", "this",
                      "that", "with", "from", "not", "but", "has", "had", "have", "do",
                      "does", "did", "will", "can", "its", "who", "what", "how", "why"}
        keywords = [w for w in query.lower().split() if len(w) >= 3 and w not in STOP_WORDS]

        candidate_k = min(max(top_k * 4, 20), len(scores))
        candidate_idx = np.argsort(scores)[-candidate_k:][::-1]

        # ⭐⭐⭐ THE CANDIDATE POOL IS SEMANTIC, AND THAT QUIETLY CAPPED EVERY
        #   `rank_by`. `argsort(scores)` is the dense blend, so the twenty or so
        #   candidates above are the passages the EMBEDDER liked. Reordering them
        #   by BM25 is not BM25 retrieval: a passage carrying the exact query term
        #   but sitting outside that shortlist could never be returned, which is
        #   the one failure a sparse channel exists to fix.
        # ⇒ So when the caller asks to rank by bm25, the pool is WIDENED with the
        #   best BM25 matches across the whole cartridge before anything is
        #   scored. Union, not replacement: the dense candidates stay, because a
        #   semantically right passage that happens to share no query term is
        #   still a good answer and dropping it would trade one blindness for
        #   another.
        # ⚠ Only when asked for. On the default `blend` the pool is untouched, so
        #   existing callers see exactly the ordering they saw before.
        # ⛔ `top_matches` returns [] when the cartridge exceeded the in-memory
        #   index budget, and `scoring.bm25_full_corpus` reports which case this
        #   was. A narrowed answer that looks complete is the failure being fixed
        #   here; it must not be reintroduced one level down.
        # ⛔⛔ AND THE SEMANTIC FLOOR BELOW WOULD HAVE THROWN THEM STRAIGHT BACK
        #   OUT. The scoring loop opens with `if base_score < 0.05: continue`, and
        #   a passage admitted FOR its exact-term match is, by definition, one the
        #   embedder scored low. ⇒ Widening the pool without this set would have
        #   been a change that looked right, tested green on any query whose
        #   answer was already in the shortlist, and done nothing on the queries
        #   it was written for.
        _bm25_admitted: set[int] = set()
        if rank_by == "bm25":
            _hits = _bm25.top_matches(query, _bm25_stats_for(state),
                                      limit=max(top_k * 4, 20))
            if _hits:
                _seen = set(int(x) for x in candidate_idx)
                _extra_idx = [d for d, _s in _hits if d not in _seen]
                if _extra_idx:
                    _bm25_admitted = set(_extra_idx)
                    candidate_idx = np.concatenate(
                        [candidate_idx, np.array(_extra_idx, dtype=candidate_idx.dtype)])

        # Recency weighting: recent memories rank higher when similarity is close.
        # Uses timestamps from hippocampus metadata if available.
        # Formula: score * (0.5 + 0.5 * exp(-ln2 * age / half_life))
        # At age=0: 1.0, at half_life: 0.75, at infinity: 0.5 floor.
        _ln2 = math.log(2)
        now_ts = time.time()
        hippo_meta = state.get("hippocampus_meta")  # list of parsed header dicts
        has_recency = RECENCY_HALF_LIFE > 0 and hippo_meta is not None
        hippo = state.get("hippocampus")  # per-pattern structured meta: pattern_id, prev, next, flags

        # ⭐ Computed once per request, never per result: the corpus pass is the
        #   expensive half (255 ms at 4,213 passages) and scoring one passage is
        #   0.05 ms. ⛔ Hoisting this wrong would be a four-thousand-fold mistake.
        _bm25_stats = _bm25_stats_for(state)

        boosted = []
        for i in candidate_idx:
            base_score = float(scores[i])
            # ⭐ The semantic floor is skipped ONLY for a passage admitted on its
            #   BM25 score, and only when the caller asked to rank by BM25. It was
            #   let in for a reason the floor cannot see; applying a cosine cutoff
            #   to it would be judging it by the measure it was chosen against.
            # ⛔ The floor still applies to everything else, including on this
            #   same request. This widens one door, it does not remove the wall.
            if base_score < 0.05 and int(i) not in _bm25_admitted:
                continue
            # Skip tombstoned patterns (hippocampus flags bit 0x01 = TOMBSTONE)
            if hippo and i < len(hippo):
                flags = hippo[i].get("flags", 0) or 0
                if flags & 0x01:
                    continue
            text_lower = state["texts"][i].lower()
            hits = sum(1 for kw in keywords if kw in text_lower)
            boost = min(hits * 0.03, 0.12)
            final = base_score + boost
            # Apply recency weight
            recency_mult = None
            if has_recency and i < len(hippo_meta):
                entry_ts = hippo_meta[i].get("timestamp", 0)
                if entry_ts > 0:
                    age = max(0.0, now_ts - entry_ts)
                    recency = 0.5 + 0.5 * math.exp(-_ln2 * age / RECENCY_HALF_LIFE)
                    final *= recency
                    recency_mult = recency
            # ⛔ NOT added to `final`. BM25 is reported and orderable, and the
            #   blended score is byte-for-byte what it was before this landed.
            boosted.append((i, final, _signals_for(
                i, base_score, boost, recency_mult, sig_cosine, sig_hamming,
                bm25_score=_bm25.score_text(query, state["texts"][i], _bm25_stats))))

        # ⭐ `score` ALWAYS means the same thing -- the blended, boosted, recency-
        # weighted number -- whatever `rank_by` is. Only the ORDER changes. Making
        # `score` mean a different quantity per request would recreate, inside one
        # endpoint, the exact problem that makes `score` incomparable across our four
        # search implementations.
        # ⛔ A result whose chosen component is null sorts LAST rather than crashing
        # or being silently dropped: on a sign-bits-only cart every cosine is null,
        # and rank_by='cosine' there is a question the cart cannot answer. The nulls
        # are visible in `signals`, so a caller can see why the order looks flat.
        if rank_by == "blend":
            boosted.sort(key=lambda x: x[1], reverse=True)
        else:
            # ⭐ `bm25` joins the component-ordering branch unchanged: the same
            #   null-sorts-last rule applies, and it matters here too -- a query
            #   whose every term is absent from the cart scores 0.0 for every
            #   passage, and a flat order is the honest answer to that.
            _key = {"cosine": "cosine", "hamming": "hamming"}.get(rank_by, rank_by)
            boosted.sort(
                key=lambda x: (x[2].get(_key) is not None, x[2].get(_key) or 0.0, x[1]),
                reverse=True)

        # Dedupe chunks that share a parent exchange. Long exchanges are chunked into
        # multiple patterns at cart-build time; each chunk is indexed independently
        # and all can match a query. Without dedup, top-k fills up with sibling chunks
        # of a single source exchange and wastes slots. Strategy: parse the tag prefix
        # for (url, turn); keep the highest-scoring chunk per source. Patterns without
        # a parseable prefix fall through (no dedup key = can't collide).
        seen_chunks = set()
        deduped = []
        dup_count = 0
        for i, score, sig in boosted:
            text = state["texts"][i] if i < len(state["texts"]) else ""
            key = _chunk_dedup_key(text)
            if key is not None:
                if key in seen_chunks:
                    dup_count += 1
                    continue
                seen_chunks.add(key)
            deduped.append((i, score, sig))
        if dup_count:
            log.info(f"[search] dedup removed {dup_count} sibling chunks")
        boosted = deduped

        elapsed_ms = (time.time() - t0) * 1000

        # Build structured results.
        # IMPORTANT: search returns the in-cart preview ONLY. The split-cart source
        # database is consulted on user demand via /api/passage, not here — keeps the
        # cart/source-DB distinction visible in the UX (every DB hit = a labeled user
        # action) and keeps search fast (no per-result SQLite query). The client gets
        # source_db so it knows the cart is split and can render the "load source"
        # CTA on the modal.
        is_split = bool(state.get("is_split_cart") and state.get("sqlite_conn"))
        source_db_label = (
            os.path.basename(state["sqlite_db_path"])
            if is_split and state.get("sqlite_db_path") else None
        )

        results = []
        for i, final_score, sig in boosted[:top_k]:
            if final_score < 0.1:
                continue
            ram_text = state["texts"][i]
            # Extract tags if text starts with [TAGS] prefix (limit 300 chars for
            # URL-bearing tag prefixes used by Heartbeat).
            tags = ""
            body = ram_text
            if body.startswith("[") and "]" in body[:300]:
                tag_end = body.index("]")
                tags = body[1:tag_end]
                body = body[tag_end + 1:].strip()

            text = _soft_truncate(body)
            entry = {"text": text, "full_text": body, "score": round(final_score, 4),
                     "tags": tags, "index": int(i), "signals": sig}
            # Provenance hint for split carts: client uses presence of source_db to
            # decide whether to render the "load source" CTA on the modal.
            if source_db_label:
                entry["source_db"] = source_db_label
            # Include hippocampus nav if available (hippo was hoisted earlier for tombstone check)
            if hippo and i < len(hippo):
                meta = hippo[i]
                log.info(f"[HIPPO-SEARCH] idx={i} pattern_id={meta['pattern_id']} prev_raw={meta['prev']} next_raw={meta['next']}")
                if meta["prev"] is not None:
                    entry["prev_idx"] = meta["prev"] - 1  # pattern_id 1-based → text 0-based
                if meta["next"] is not None:
                    entry["next_idx"] = meta["next"] - 1
            elif not hippo:
                log.info(f"[HIPPO-SEARCH] No hippocampus in session state!")
            else:
                log.info(f"[HIPPO-SEARCH] idx={i} out of range, hippo len={len(hippo)}")
            results.append(entry)

        state["query_count"] = state.get("query_count", 0) + 1
        log_label = "search+filter" if filter_matched is not None else "search"
        _log_activity(session_id, log_label, f"'{query[:40]}' -> {len(results)} results", elapsed_ms)

        if envelope == "v1":
            ingested_at = _cart_ingested_at(state)
            v1 = {
                "matches": [_v1_match(e, state, ingested_at) for e in results],
                "elapsed_ms": round(elapsed_ms),
                "ranked_by": rank_by,
                # Echoed for the same reason as `ranked_by`: a client seeing
                # source_path null cannot otherwise tell whether this deployment
                # withholds paths or the mounted cart never stored any. One is a
                # setting to change, the other is a cart to rebuild.
                "source_disclosure": SOURCE_DISCLOSURE,
                "scoring": {
                    "hamming_blend": HAMMING_BLEND,
                    "recency_half_life_s": RECENCY_HALF_LIFE,
                },
            }
            if filter_matched is not None:
                # ⭐ The giveaway field: a filter that matched nothing and a search
                # that found nothing come back identically without it, and for their
                # "None found" screen those are different facts.
                v1["filter_matched"] = filter_matched
            # ⛔ Accepted and recorded, NOT enforced. The container is single-tenant
            # by design (their D16, our §1), so there is no second customer in the
            # store to isolate from. Echoed rather than ignored, because a field
            # accepted silently cannot be told from one that was honored.
            if data.get("customer_id"):
                v1["customer_id"] = data.get("customer_id")
                v1["customer_scoping"] = "single-tenant deployment; recorded, not enforced"
            # Coverage, on the success path too. A caller that gets 3 matches
            # still needs to know 3 OF HOW MANY -- "searched" is the denominator
            # the result is meaningless without, and it was never reported here.
            v1.update(_coverage("ok", cartridge=state["cartridge_name"],
                                searched=len(state["texts"]),
                                returned=len(v1.get("matches") or [])))
            return JSONResponse(v1, headers=_cors_headers())

        resp = {
            "status": "ok",
            "results": results,
            "elapsed_ms": round(elapsed_ms),
            # Echoed so a caller never has to assume the ordering it asked for is the
            # ordering it got. A request field accepted without acknowledgement is
            # indistinguishable from one that was ignored.
            "ranked_by": rank_by,
            # The constants a caller needs to reconstruct `score` from `signals`.
            # Returned once per response rather than per result: without them the
            # per-result components cannot be checked against the score they
            # produced, and an unverifiable signal is decoration.
            # ⭐⭐ The bm25_* constants are NOT optional extras here. `bm25` does not
            #   participate in `score`, so "check it against the number it produced"
            #   cannot justify it; being recomputable is its entire warrant, and
            #   these are what make that possible. ⛔ Dropping them turns a signal
            #   into decoration, which is the thing this block exists to prevent.
            "scoring": {
                "hamming_blend": HAMMING_BLEND,
                "recency_half_life_s": RECENCY_HALF_LIFE,
                **_bm25.scoring_block(_bm25_stats),
            },
        }
        if filter_matched is not None:
            resp["filter_matched"] = filter_matched
        resp.update(_coverage("ok", cartridge=state["cartridge_name"],
                              searched=len(state["texts"]),
                              returned=len(results)))
        return JSONResponse(resp, headers=_cors_headers())
    except Exception as e:
        log.error(f"REST /api/search error: {e}")
        # An exception is not an empty result. Without search_status a thrown
        # search and a genuinely empty one are the same object to a caller that
        # only reads the result list.
        body = {"status": "error", "error": str(e)}
        body.update(_coverage("error", searched=0))
        return JSONResponse(body, status_code=500, headers=_cors_headers())


# ---------------------------------------------------------------------------
# Filter API (shipped 2026-04-19 for Dennis's Phase 4 sprint + general use)
# ---------------------------------------------------------------------------
# Returns indices + text + tags + meta for patterns matching a filter spec.
# Filter spec supports:
#   tags_all: ["ns:val", ...]  AND semantics across tags
#   tags_any: ["ns:val", ...]  OR semantics within a namespace
#   meta:     {field: value}   exact-match predicates on per_pattern_meta fields
#   quality:  {predicate: N}   support_count_min / beat_dummy_pp_min /
#                              uplift_over_weights_only_min — read from
#                              per_pattern_meta fields of matching name
#   limit:    int              max results (default 500, cap 10000)
#
# See forum/canonical-tags.md for the tag namespace vocabulary.

def _extract_tags_from_text(text: str) -> list[str]:
    """Extract canonical + free-form tags from a passage's bracketed prefix.

    Supports both 'memory_store'-style `[tag1,tag2] content` and federate-v1
    `[machine/player game L0 event @timestamp]` headers (the latter becomes
    a single tag we then split on whitespace/slash for canonical matches).
    """
    if not text or not text.startswith("["):
        return []
    end = text.find("]")
    if end < 0 or end > 200:  # defensive: real tag blocks are short
        return []
    raw = text[1:end]
    pieces = [p.strip() for p in raw.replace("/", " ").replace(",", " ").split()]
    return [p for p in pieces if p]


def _match_tag(tag_entry: str, filter_tag: str) -> bool:
    """Match a single filter tag against a single entry tag.

    Handles namespace:value canonical form (colon-separated) plus plain
    free-form tags. Case-sensitive on both sides (canonical values are
    lowercase by convention).
    """
    # Exact match
    if tag_entry == filter_tag:
        return True
    # Namespace prefix match: filter "game:" matches entry "game:ft09"
    if filter_tag.endswith(":") and tag_entry.startswith(filter_tag):
        return True
    return False


def _chunk_dedup_key(text: str):
    """Extract (url, turn) from a tag-prefix for chunk-dedup.

    Long exchanges split into multiple patterns at cart-build, all sharing the
    same (url, turn) but differing by chunk index. Returning that composite key
    lets the search result path dedupe siblings.

    Handles two Heartbeat tag-prefix formats (mixed carts contain both):
      v24-comma: [HEARTBEAT,CLAUDE,turn-119,url=claude.ai/chat/abc]
      v25-pipe:  [Claude | Turn 119 | 2026-03-09T22:08:21.046Z | claude.ai/chat/abc]

    Returns None if no prefix or the required tokens are absent (falls through
    to no-dedup — safer than a false-positive collision).
    """
    if not text or not text.startswith("[") or "]" not in text[:300]:
        return None
    prefix = text[1:text.index("]")]
    turn = None
    url = None

    # v24 comma format — extract turn-N and url=X tokens
    if "," in prefix:
        for tok in (t.strip() for t in prefix.split(",")):
            if tok.startswith("turn-") and turn is None:
                turn = tok
            elif tok.startswith("url=") and url is None:
                url = tok[4:]

    # v25 pipe format — fallback if v24 parse didn't yield both
    if (turn is None or url is None) and "|" in prefix:
        tokens = [t.strip() for t in prefix.split("|")]
        for tok in tokens:
            # Match "Turn 119" (case-insensitive, whitespace-tolerant)
            if turn is None:
                low = tok.lower()
                if low.startswith("turn "):
                    parts = tok.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        turn = f"turn-{parts[1]}"
        # URL token: trailing token that looks like a domain path
        if url is None and tokens and "/" in tokens[-1] and "." in tokens[-1]:
            url = tokens[-1]

    if turn and url:
        return (url, turn)
    return None


# Known filter-spec keys; anything else at top level is logged as a warning
# so bad client shapes (e.g. `{"tags": {"any": [...]}}` — nested style) don't
# silently no-op. Doesn't reject — filter still runs on recognized keys only.
_FILTER_SPEC_KNOWN_KEYS = {"tags_all", "tags_any", "meta", "quality", "limit", "session_id"}


def _apply_filter(state: dict, spec: dict) -> list[int]:
    """Apply a filter spec to the mounted cart, return matching indices.

    Missing state or empty cart returns [].
    """
    if not state or not state.get("texts"):
        return []

    # Warn on unknown top-level keys (likely a client mis-shape, e.g. nested
    # `{"tags": {"any": [...]}}` when spec requires flat `{"tags_any": [...]}`).
    if isinstance(spec, dict):
        unknown = [k for k in spec.keys() if k not in _FILTER_SPEC_KNOWN_KEYS]
        if unknown:
            log.warning(
                f"[filter] unknown spec keys ignored: {unknown}. "
                f"Valid: {sorted(_FILTER_SPEC_KNOWN_KEYS)}. "
                f"See shared-context/forum/filter-api-spec.md for flat shape."
            )

    texts = state["texts"]
    meta_list = state.get("per_pattern_meta") or [{}] * len(texts)
    n = len(texts)

    tags_all = spec.get("tags_all") or []
    tags_any = spec.get("tags_any") or []
    meta_filter = spec.get("meta") or {}
    quality = spec.get("quality") or {}

    out = []
    for i in range(n):
        text = texts[i] if i < len(texts) else ""
        meta = meta_list[i] if i < len(meta_list) else {}

        # tags_all: every filter tag must match some entry tag
        if tags_all:
            entry_tags = _extract_tags_from_text(text)
            # Also expose meta fields as pseudo-tags (game:ft09 from meta.game=ft09)
            for k, v in meta.items():
                if isinstance(v, (str, int)) and v != "":
                    entry_tags.append(f"{k}:{v}")
            ok = all(any(_match_tag(et, ft) for et in entry_tags) for ft in tags_all)
            if not ok:
                continue

        # tags_any: at least one filter tag must match some entry tag
        if tags_any:
            entry_tags = _extract_tags_from_text(text)
            for k, v in meta.items():
                if isinstance(v, (str, int)) and v != "":
                    entry_tags.append(f"{k}:{v}")
            ok = any(any(_match_tag(et, ft) for et in entry_tags) for ft in tags_any)
            if not ok:
                continue

        # meta exact-match predicates
        if meta_filter:
            ok = True
            for field, expected in meta_filter.items():
                if meta.get(field) != expected:
                    ok = False
                    break
            if not ok:
                continue

        # quality predicates (router PRD names; absent field = pass, not fail,
        # so carts that don't yet track these don't get zero-filtered)
        if quality:
            ok = True
            sc_min = quality.get("support_count_min")
            if sc_min is not None and meta.get("support_count") is not None:
                if meta.get("support_count", 0) < sc_min:
                    ok = False
            bd_min = quality.get("beat_dummy_pp_min")
            if ok and bd_min is not None and meta.get("beat_dummy_pp") is not None:
                if meta.get("beat_dummy_pp", 0.0) < bd_min:
                    ok = False
            uw_min = quality.get("uplift_over_weights_only_min")
            if ok and uw_min is not None and meta.get("uplift_over_weights_only") is not None:
                if meta.get("uplift_over_weights_only", 0.0) < uw_min:
                    ok = False
            if not ok:
                continue

        out.append(i)

    return out


@mcp.custom_route("/api/filter", methods=["POST", "OPTIONS"])
async def rest_filter(request: Request) -> JSONResponse:
    """Filter cart entries by tags, metadata predicates, and/or quality gates.

    Returns matching entries (index + text + tags + meta) with no similarity
    ranking. Complement to /api/search: search ranks by relevance, filter
    enumerates by structural match.

    Request body:
        {
          "tags_all": ["game:ft09", "machine:cbp"],  // AND within tags_all
          "tags_any": ["game:ft09", "game:lf52"],     // OR within tags_any
          "meta":    {"event": "level_solved"},       // exact-match on meta fields
          "quality": {"support_count_min": 5, "beat_dummy_pp_min": 10.0},
          "limit":    500,
          "session_id": ""
        }

    Response:
        {"status": "ok", "count": N, "results": [{index, text, tags, meta}, ...]}
    """
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers())
    try:
        data = await request.json()
        _log_rest(request, "FILTER", f"spec={list(data.keys())}")
        session_id = _resolve_session_id(data.get("session_id", ""))
        state = _get_session(session_id)

        if state["cartridge_name"] is None:
            return JSONResponse(
                {"status": "ok", "count": 0, "results": [], "error": "No cartridge mounted"},
                headers=_cors_headers(),
            )

        t0 = time.time()
        indices = _apply_filter(state, data)

        # Respect limit (default 500, cap 10000)
        limit = min(int(data.get("limit", 500)), 10000)
        indices = indices[:limit]

        # Build response entries
        texts = state["texts"]
        meta_list = state.get("per_pattern_meta") or [{}] * len(texts)
        out = []
        for i in indices:
            text = texts[i] if i < len(texts) else ""
            tags = _extract_tags_from_text(text)
            meta = meta_list[i] if i < len(meta_list) else {}
            out.append({
                "index": int(i),
                "text": text if len(text) <= 1200 else text[:1200] + "...",
                "full_text": text,
                "tags": tags,
                "meta": meta,
            })

        elapsed_ms = (time.time() - t0) * 1000
        _log_activity(session_id, "filter", f"spec -> {len(out)} results", elapsed_ms)

        return JSONResponse(
            {
                "status": "ok",
                "count": len(out),
                "total_scanned": len(texts),
                "results": out,
                "elapsed_ms": round(elapsed_ms),
            },
            headers=_cors_headers(),
        )
    except Exception as e:
        log.error(f"REST /api/filter error: {e}")
        return JSONResponse({"status": "error", "error": str(e)}, status_code=500, headers=_cors_headers())


@mcp.custom_route("/api/status", methods=["GET", "OPTIONS"])
async def rest_status(request: Request) -> JSONResponse:
    """REST health check — returns structured cartridge status."""
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers())
    _log_rest(request, "STATUS")
    try:
        # ⛔ This read query_params ONLY — no JWT, no X-Membot-Session — so it always
        # fell back to "default" and reported the SERVER's boot cart to every caller.
        # The route that step 1 (f496684) missed, and it is the one the demo page uses
        # to decide whether a cart is mounted: a fresh visitor saw cartridge=heartbeat,
        # got the mount prompt suppressed and the search box enabled, then got "No
        # cartridge mounted" from /api/search. Two routes, same header, different
        # answers. Derived here exactly as rest_search derives it.
        # ⛔ AND THE REPAIR DESCRIBED ABOVE WAS CANCELLED FOUR LINES LATER, measured
        # 2026-11-15. This derived the seat correctly and then ran it through
        # `_resolve_session_id`, which refuses `anon_<tab>` as impersonation and
        # returns `default`. ⇒ The symptom in the comment above -- a fresh visitor
        # seeing cartridge=heartbeat and then "No cartridge mounted" from
        # /api/search -- was never actually fixed, because status kept answering for
        # the shared slot. The derivation is kept; the re-resolution is gone.
        sid = _rest_seat(request, request.query_params.get("session_id", ""))
        state = _get_session(sid)
        n = len(state["texts"]) if state["texts"] else 0
        import socket
        return JSONResponse({
            "status": "ok",
            # ⭐ WHICH PROGRAM AND WHICH BUILD. First field after status because a
            # caller should assert it BEFORE reading anything below it. On 2026-11-15
            # a test read Vector Plus Studio's reply to /api/status and /api/search as
            # membot's, and the misdiagnosis survived three debugging steps: both serve
            # routes of those names, and nothing in either reply said which program
            # answered. Reports the ACTUAL transport, bind and port, not the requested
            # ones, so exposure is read off the process rather than a unit file.
            "service": service_identity.service_block(
                "mcp-server",
                transport=_server_config.get("transport"),
                host=_server_config.get("host"),
                port=_server_config.get("port"),
            ),
            "cartridge": state["cartridge_name"],
            "briefing": state.get("briefing"),  # Pattern 0 v2 Phase 1
            # Pattern 0 v2 Phase 2 — ownership block. owner_id None = legacy cart.
            "owner_id": state.get("owner_id"),
            "owner_perms": state.get("owner_perms"),
            "group_perms": state.get("group_perms"),
            "world_perms": state.get("world_perms"),
            "group_id": state.get("group_id"),
            "max_patterns": state.get("max_patterns"),
            # Mempack — cart_type and Pattern I presence flag
            "cart_type": state.get("cart_type"),
            "has_pattern_i": (
                state.get("cart_type") == CART_TYPE_AGENT_MEMORY
                and state.get("texts") is not None
                and len(state["texts"]) > PATTERN_I_IDX
            ),
            "memories": n,
            "gpu": _gpu_state["available"],
            "hamming": state["binary_corpus"] is not None,
            "search_mode": "hamming+embedding" if (state.get("has_embeddings") and state["binary_corpus"] is not None) else "hamming-only" if state["binary_corpus"] is not None else "embedding" if state.get("has_embeddings") else "none",
            "session_id": sid,
            "read_only": _server_config.get("read_only", False),
            # read_only alone cannot say whether notes are allowed (0.9.0 has three modes).
            "writes": _write_mode_label(),
            "hostname": socket.gethostname(),
            # Shared cart pool (2026-10-18). Reported so the saving is OBSERVABLE in
            # production rather than inferred: sessions climbing while shared_carts
            # stays at 1 is the whole point, and a pool that silently stopped sharing
            # would otherwise look identical from outside.
            "sessions": len(_sessions),
            "shared_carts": len(_shared_cart_data),
            "shared_holders": sum(len(h) for h in _shared_refs.values()),
            "shared_mb": round(_pool_bytes() / (1024 * 1024), 1),
            "shared_budget_mb": round(
                (_server_config.get("max_pool_bytes") or _default_pool_bytes())
                / (1024 * 1024), 1),
            # S7. peak_inflight and rejected are the ones worth watching: a ceiling
            # never reached is a ceiling that proves nothing, and rejections are the
            # signal that the box needs more cores or fewer seats.
            "search_limit": _search_stats["limit"],
            "search_inflight": _search_stats["inflight"],
            "search_peak_inflight": _search_stats["peak_inflight"],
            "search_rejected": _search_stats["rejected"],
        }, headers=_cors_headers())
    except Exception as e:
        return JSONResponse({"status": "error", "error": str(e)}, status_code=500, headers=_cors_headers())


@mcp.custom_route("/api/sync", methods=["POST", "OPTIONS"])
async def rest_sync(request: Request) -> JSONResponse:
    """Heartbeat JSONL sync — append harvested exchanges to a local flat file.

    POST body: { "exchanges": [...], "machine": "hostname" }
    Each exchange: { turn, userMessage, assistantMessage, timestamp, url, platform, platformName }
    Appends to cartridges/heartbeat_<machine>.jsonl (one JSON object per line).
    """
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers(request, write=True))
    refusal = _refuse_browser_write(request)
    if refusal is not None:
        return refusal
    try:
        data = await request.json()
        exchanges = data.get("exchanges", [])
        machine = re.sub(r'[^a-zA-Z0-9_\-]', '_', data.get("machine", "unknown"))

        # ⛔⛔ GATE THROUGH _write_blocked. Added 2026-11-22; it was missing from the
        # day this route was written, and `_refuse_browser_write` above does not
        # substitute for it -- that gate stops a BROWSER, this one stops a WRITE.
        #
        # What was wrong: this route appends caller-supplied JSON into the CARTRIDGE
        # DIRECTORY, which is where the corpus comes from, and it never consulted
        # read-only. ⇒ `--read-only` is the flag an operator sets to make a public
        # deployment safe, and a read-only server wrote through here anyway. Our own
        # 2026-11-15 note to the fleet said so and nothing changed for a week:
        #   "It appends caller-supplied JSON into the cartridge directory. ⛔ It does
        #    not consult --writable, so a read-only server still writes through it."
        #
        # ⚠ Our droplet was never exposed by this -- an nginx rule returns 403 for
        #   /membot/api/(sync|store|save), added 2026-11-15. ⇒ But nginx protects ONE
        #   machine. Every fleet seat, every delivery and every clone runs this file
        #   with nothing in front of it, which is what makes this the real fix and
        #   the proxy rule the stopgap.
        #
        # ⭐ Costs Heartbeat nothing, measured two ways on 2026-11-22: startup.bat
        #   launches its target with `--writable`, and that server reports
        #   read_only:false. _write_blocked only refuses a read-only server or a
        #   read-only mount, so a writable sidecar passes untouched.
        blocked = _write_blocked(_get_session(_rest_seat(request, data.get("session_id", ""))))
        if blocked:
            _log_rest(request, "SYNC", f"REFUSED machine={machine}: {blocked}")
            return JSONResponse(
                {"status": "error", "error": blocked},
                status_code=403, headers=_cors_headers())

        if not exchanges:
            return JSONResponse({"status": "ok", "appended": 0}, headers=_cors_headers())

        # ⛔ Was os.path.join(BASE_DIR, "cartridges") -- the folder beside this file rather than
        #   the folder this instance was scoped to. The 2026-12-07 write audit found it here;
        #   the fleet found the same site independently in `7206b08` and sent it to DATA_DIR.
        # ⭐ `default_save_dir()` now satisfies BOTH readings, because DATA_DIR's own directory
        #   is first in CARTRIDGE_DIRS when it is set, and an explicit MEMBOT_CARTRIDGE_DIRS
        #   replaces the list entirely. ⇒ Confinement wins when both are set, by construction
        #   rather than by a precedence rule someone has to remember.
        # ⚠ These files GROW: the default folder already holds a 72 MB and a 25 MB one.
        cart_dir = default_save_dir()
        os.makedirs(cart_dir, exist_ok=True)

        sync_file = os.path.join(cart_dir, f"heartbeat_{machine}.jsonl")
        appended = 0

        with open(sync_file, "a", encoding="utf-8") as f:
            for ex in exchanges:
                line = json.dumps(ex, ensure_ascii=False)
                f.write(line + "\n")
                appended += 1

        file_size = os.path.getsize(sync_file)
        _log_rest(request, "SYNC", f"machine={machine} appended={appended} file_size={file_size}")

        return JSONResponse({
            "status": "ok",
            "appended": appended,
            "file": f"heartbeat_{machine}.jsonl",
            "file_size": file_size,
        }, headers=_cors_headers())
    except Exception as e:
        log.error(f"REST /api/sync error: {e}")
        return JSONResponse({"status": "error", "error": str(e)}, status_code=500, headers=_cors_headers())


@mcp.custom_route("/api/cartridges", methods=["GET", "OPTIONS"])
async def rest_cartridges(request: Request) -> JSONResponse:
    """List available cartridges on disk."""
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers())
    try:
        carts = find_cartridges()
        return JSONResponse({
            "status": "ok",
            "cartridges": [
                {"name": c["name"], "size_mb": c["size_mb"], "format": c["format"],
                 "has_brain": c["has_brain"]}
                for c in carts
            ],
        }, headers=_cors_headers())
    except Exception as e:
        return JSONResponse({"status": "error", "error": str(e)}, status_code=500, headers=_cors_headers())


# Plain-identifier cartridge names only — rest_mount's auto_create is a REST-driven WRITE path,
# so the name must never reach the filesystem as a traversal (no '/', no leading dot).
_CART_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _cartridge_exists(name: str) -> bool:
    """True if a cartridge with this exact name is already on disk (find_cartridges defined below)."""
    try:
        return any(c["name"] == name for c in find_cartridges())
    except Exception:
        return False


def _create_empty_cartridge(name: str) -> str:
    """Create an empty writable .cart.npz so a new project can mount before storing anything.
    Format mirrors membot's mcp-v3 empty cart (0×768 embeddings), written to the first
    CARTRIDGE_DIR. Name is validated to a plain identifier — no path traversal."""
    if not _CART_NAME_RE.match(name):
        raise ValueError(f"invalid cartridge name: {name!r}")
    target_dir = CARTRIDGE_DIRS[0]
    os.makedirs(target_dir, exist_ok=True)
    path = os.path.join(target_dir, f"{name}.cart.npz")
    if not os.path.exists(path):
        empty = np.zeros((0, 768), dtype=np.float32)
        np.savez_compressed(
            path,
            embeddings=empty,
            passages=np.array([], dtype=object),
            compressed_texts=np.array([], dtype=object),
            version="mcp-v3",
        )
        # ⛔⛔ WITHOUT THIS THE CART IS UNMOUNTABLE, and it reported success anyway.
        #   Measured 2026-12-03: `mount_cartridge` runs `verify_manifest`, which answers
        #   `[NO_MANIFEST] no manifest at <name>_manifest.json. An unverifiable cartridge
        #   is not a verified one.` ⇒ The mount is then refused with `SECURITY: ...
        #   Refusing to mount.` for every cart this function ever made.
        #
        # ⚠ AND THE RECORDED ROOT CAUSE WAS WRONG. The 12-01 note blamed a key mismatch --
        #   this writing `passages` while the mount reads `data["texts"]`. It does not:
        #   the mount loads through `load_cartridge_safe`, which maps `passages` to
        #   `texts`. A cart written exactly as above loads fine. The gate was always the
        #   cause, and the gate is RIGHT; this function was incomplete.
        #
        # ⛔ DELIBERATELY INSIDE THE `if`: only a cart we just created gets a manifest.
        #   Writing one for a cart that already exists would bless whatever is on disk,
        #   which is precisely what the integrity check exists to prevent. An existing
        #   cart missing its manifest is a REPAIR, and repair belongs in
        #   scripts/rebuild_manifests.py where a person runs it deliberately.
        save_manifest(path, empty, 0, texts=[])
    return path


def _mount_outcome(result: str) -> tuple[str, int]:
    """Map mount_cartridge's TEXT return to (envelope status, HTTP code).

    ⛔⛔ SAME BUG AS `/api/save` HAD, FOUND THE SAME WAY. `rest_mount` returned
      {"status": "ok", "result": result, "created": created} unconditionally, so a cart
      refused by the integrity gate came back as **HTTP 200 with status "ok"** and the
      words `SECURITY: ... Refusing to mount.` buried in `result`.

    ⚠ That is why the auto_create defect stayed invisible: the creation call said ok, and
      the later failed mount said ok too. A client following the documented path is told
      success twice and ends up with a dead artifact.

    ⭐ Same fail-closed rule as `_save_outcome`: match an EXPLICIT SUCCESS, treat
      everything else as an error. Everything in the else branch -- a security refusal, a
      pool-budget refusal, "too large", a missing cart -- mounted nothing.

    ⓘ `Failed to mount` is the generic exception handler, so it earns a 500. A refusal is
      a 409 rather than a 403 because an unverifiable cartridge is a bad-state problem,
      not a permission problem. ⬜ A missing cart arguably deserves 404; not split out
      today because the fail-closed default is already correct for it.
    """
    text = result if isinstance(result, str) else str(result)
    if text.startswith("Mounted "):
        return "ok", 200
    if text.startswith("Failed to mount"):
        return "error", 500
    return "error", 409


@mcp.custom_route("/api/mount", methods=["POST", "OPTIONS"])
async def rest_mount(request: Request) -> JSONResponse:
    """Mount a cartridge by name for the app session. With auto_create=true, initializes an
    empty knowledge cartridge first if the name is new and the server is writable.

    Step 3 multi-tenancy:
    - When the request carries a JWT, derive session_id = "user_<sub>" so each
      user gets their own RAM mount slot (closes the cross-user mount leak).
    - Force owner_id = JWT.sub for Mempack scoping. mount_cartridge calls
      find_mempacks(owner_id=...) and only finds the caller's own Mempacks,
      so Mempacks owned by other users become unmountable by name lookup.
    - Anonymous callers fall through to the legacy behavior (default session,
      unscoped find_mempacks). Knowledge carts unaffected.
    """
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers(request, write=True))
    # ⚠ Gated as a WRITE even though "mount" sounds like a read: with auto_create it
    # initializes a new cartridge on disk, and auth here is OPTIONAL (owner_id falls back
    # to the body), so an anonymous caller can create one.
    refusal = _refuse_browser_write(request)
    if refusal is not None:
        return refusal
    try:
        data = await request.json()
        name = data.get("name", "")
        if not name:
            return JSONResponse({"status": "error", "error": "name required"}, status_code=400, headers=_cors_headers())

        # Identify caller via JWT (cookie or Bearer). None for anonymous.
        # Still needed separately below for Mempack scoping, which keys on the user
        # rather than on the seat.
        user_id = _get_user_id_from_request(request)
        session_id = _rest_seat(request, data.get("session_id", ""))
        # Mempack scoping: a signed-in caller can only see THEIR Mempacks.
        # Anonymous callers can still mount knowledge carts (no owner_id scope).
        # ⛔ (2026-12-25) The body's owner_id is NOT accepted from an anonymous caller.
        #   It used to be, so anyone could name a victim's UUID and mount their Mempack.
        #   An owner is something the caller PROVES (a verified token), never something
        #   it SAYS. With no owner, mount_cartridge does no Mempack lookup at all.
        owner_id = user_id or ""

        # auto_create (opt-in): mount refuses a missing cartridge, dead-ending new-project
        # onboarding over REST. If asked and the server is writable, initialize an empty knowledge
        # cart in CARTRIDGE_DIRS[0] so the mount succeeds. Opt-in so a typo doesn't silently spawn
        # a cart; per-user Mempack auto-creation is out of scope here. (Kimi friction #2, 2026-07-21.)
        # ⛔ GATE THROUGH _write_blocked, NOT AN OPEN-CODED read_only (2026-10-25).
        # dp wrote this line on 07-22 as `not _server_config.get("read_only")`; we
        # centralized every write gate into _write_blocked on 08-01, whose own docstring
        # says why: "ONE place, so the two gates cannot drift apart. Before this, every
        # write site open-coded _server_config.get('read_only')." Neither of us was wrong
        # on our own date -- the drift is the cost of the fork. Left as-is, a cart mounted
        # read_only=True for this session would be refused by every other write path and
        # still able to create a new .cart.npz on disk through this one.
        created = False
        if bool(data.get("auto_create", False)) and not _cartridge_exists(name):
            blocked = _write_blocked(_get_session(session_id))
            if blocked:
                return JSONResponse(
                    {"status": "error", "error": f"{blocked} auto_create is disabled."},
                    status_code=403, headers=_cors_headers())
            _create_empty_cartridge(name)
            created = True

        _call = getattr(mount_cartridge, 'fn', mount_cartridge)
        # ⛔ The seat must be carried, not just passed. Handed in as `session_id`
        # alone it is refused inside the tool as a reserved-namespace claim and the
        # mount lands in `default` -- measured 2026-11-15. See _rest_seat.
        with seat_identity.derived_seat(session_id):
            result = _call(name=name, session_id=session_id, owner_id=owner_id)
        # ⇒ See `_mount_outcome`: a refusal is reported as a refusal. `created` still
        #   reports whether a file was written, because a caller that created a cart and
        #   then failed to mount it needs to know the file is there.
        status, code = _mount_outcome(result)
        # ⭐ A mount that CREATED a cart is a mutation: the cart came into existence. Journaled
        #   once it is mounted, so the entry lands in the new cart's own journal (2026-12-25).
        #   A plain mount is a read and is not journaled: mutations only (journal.py).
        if created and status == "ok":
            _journal_event(session_id, "create", {"cart": name},
                           {"via": "/api/mount auto_create", "passages": 0})
        payload = {"status": status, "result": result, "created": created}
        if status != "ok":
            # ⭐⭐ THE BUILT-IN APP CHECKS `d.error`, NOT `status`. membot_server.py's own
            #   UI does `if(d.error){toast(d.error,'error');}` -- so without this key a
            #   refused mount renders as SILENCE in the interface, which is exactly how
            #   this route's refusals have always behaved. ⇒ Setting it makes the refusal
            #   visible to the legacy convention and the new one at the same time, and it
            #   matches the shape the 500 handler below has always returned.
            payload["error"] = result
        return JSONResponse(payload, status_code=code, headers=_cors_headers())
    except Exception as e:
        log.error(f"REST /api/mount error: {e}")
        return JSONResponse({"status": "error", "error": str(e)}, status_code=500, headers=_cors_headers())


@mcp.custom_route("/api/passage", methods=["GET", "OPTIONS"])
async def rest_passage(request: Request) -> JSONResponse:
    """REST endpoint to fetch any passage by index, with hippocampus nav links.

    Step 3: per-user session_id from JWT. Cross-user Mempack defense-in-depth.
    """
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers())
    try:
        idx = int(request.query_params.get("idx", -1))
        # user_id is still read separately for the cross-user Mempack check below.
        # ⓘ No `derived_seat()` block: like /api/search this reads state directly and
        # calls no tool, so nothing re-resolves the seat underneath it.
        user_id = _get_user_id_from_request(request)
        session_id = _rest_seat(request, request.query_params.get("session_id", ""))
        state = _get_session(session_id)

        if state["cartridge_name"] is None:
            return JSONResponse({"status": "error", "error": "No cartridge mounted"}, headers=_cors_headers())
        # ⛔ (2026-12-25) No `and user_id`: see rest_search. Anonymous is refused too.
        if state.get("mempack_id") and state.get("owner_id") and state["owner_id"] != user_id:
            log.warning(
                f"OWNERSHIP DENIED (passage): session={session_id[:14]} holds "
                f"mempack owned by {state['owner_id'][:8]}, caller={(user_id or 'anonymous')[:9]}"
            )
            return JSONResponse(
                {"status": "error", "error": "Forbidden — mounted Mempack belongs to another user"},
                status_code=403, headers=_cors_headers(),
            )

        texts = state["texts"]
        if idx < 0 or idx >= len(texts):
            return JSONResponse({"status": "error", "error": f"Index {idx} out of range"}, headers=_cors_headers())

        # For split carts, fetch full passage from the SQLite source database.
        # This is the user-driven "load source" path: only hit on click, never as
        # a side effect of search. Falls back to in-cart preview when SQLite is
        # unavailable or the row isn't there.
        full_text = texts[idx]
        paper_id = None
        source_db = None
        if state.get("is_split_cart") and state.get("sqlite_conn"):
            sqlite_row = _sqlite_fetch_passages(state["sqlite_conn"], [int(idx)]).get(int(idx))
            if sqlite_row:
                full_text = sqlite_row.get("passage") or full_text
                paper_id = sqlite_row.get("paper_id")
            if state.get("sqlite_db_path"):
                source_db = os.path.basename(state["sqlite_db_path"])

        entry = {"index": idx, "full_text": full_text}
        if paper_id:
            entry["paper_id"] = paper_id
        if source_db:
            entry["source_db"] = source_db

        hippo = state.get("hippocampus")
        if hippo and idx < len(hippo):
            meta = hippo[idx]
            if meta["prev"] is not None:
                entry["prev_idx"] = meta["prev"] - 1
            if meta["next"] is not None:
                entry["next_idx"] = meta["next"] - 1

        return JSONResponse({"status": "ok", "passage": entry}, headers=_cors_headers())
    except Exception as e:
        log.error(f"REST /api/passage error: {e}")
        return JSONResponse({"status": "error", "error": str(e)}, status_code=500, headers=_cors_headers())


@mcp.custom_route("/api/embed", methods=["POST", "OPTIONS"])
async def rest_embed(request: Request) -> JSONResponse:
    """Local embedding via sentence-transformers — replaces Nomic API calls from browser extension."""
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers())
    try:
        data = await request.json()
        texts = data.get("texts", [])
        task_type = data.get("task_type", "search_document")
        if not texts:
            return JSONResponse({"status": "error", "error": "No texts provided"}, status_code=400, headers=_cors_headers())

        # Map Nomic task_type to sentence-transformers prefix
        prefix = "search_query" if task_type == "search_query" else "search_document"

        embeddings = []
        for text in texts:
            vec = embed_text(text, prefix=prefix)
            embeddings.append(vec.tolist())

        _log_rest(request, "EMBED", f"n={len(texts)} task={task_type}")
        return JSONResponse({
            "status": "ok",
            "embeddings": embeddings,
            "model": "nomic-ai/nomic-embed-text-v1.5"
        }, headers=_cors_headers())
    except Exception as e:
        log.error(f"REST /api/embed error: {e}")
        return JSONResponse({"status": "error", "error": str(e)}, status_code=500, headers=_cors_headers())


def _save_outcome(result: str) -> tuple[str, int]:
    """Map save_cartridge's TEXT return to (envelope status, HTTP code).

    ⛔⛔ THE ENVELOPE USED TO BE UNCONDITIONAL. `rest_save` returned
      {"status": "ok", "result": result} for every string `save_cartridge` produced --
      including its own refusals. So the data-loss fix of 2026-12-01 refused correctly
      and the route reported the refusal as a success. ⚠ That fix's own comment says
      "The route reported {"status": "ok"}", and the sentence stayed true of the REST
      surface for another day.

    ⚠ And the test written alongside that fix could not see it: it decided the outcome
      with `"No cartridge to save" in str(result)` -- sniffing for the FAILURE string --
      printed the HTTP status into a detail field, and never asserted on it. It passed
      6/6 against a route that reported every outcome as ok.

    ⭐ PORTED FROM THE FLEET (dp-web4, codex/membot-save-outcome, 69db70f). THE RULE IS
      FAIL-CLOSED: match an EXPLICIT SUCCESS and treat everything else as an error.
      Sniffing for failure is the fragile direction, because it reports success for any
      outcome nobody thought to enumerate -- which is how this survived.

    ⚠ `startswith`, not `in`: "Not Saved 'x'" must never read as success.
    ⓘ The fleet's third branch ("Save outcome unknown" -> 500) is NOT ported: we have no
      producer for that string, and a branch nothing can reach is a claim rather than a
      check. It arrives with their staged-publication work if we take that too.
    """
    text = result if isinstance(result, str) else str(result)
    if text.startswith("Saved '"):
        return "ok", 200
    if text.startswith("Save error:"):
        return "error", 500
    # Everything else refused and wrote nothing: a read-only server, no mount, a
    # rejected name, a stale-generation refusal.
    return "error", 409


@mcp.custom_route("/api/save", methods=["POST", "OPTIONS"])
async def rest_save(request: Request) -> JSONResponse:
    """REST wrapper for save_cartridge — persist to disk.

    ⛔ DO NOT INSERT ANYTHING BETWEEN THE DECORATOR ABOVE AND THIS `async def`. A helper
      dropped in there is what `@mcp.custom_route` registers, so /api/save becomes a
      function that returns a tuple, Starlette gets a non-Response, and EVERY call answers
      500 with a non-JSON body. ⚠ It parses, imports and starts cleanly; it fails only when
      called -- done and caught 2026-12-02.
    """
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers(request, write=True))
    refusal = _refuse_browser_write(request)
    if refusal is not None:
        return refusal
    try:
        data = await request.json() if await request.body() else {}
        name = data.get("name", "")

        # ⛔ THE BUG THIS FIXES (dp, 2026-07-22): this called save_cartridge() with NO
        # ARGUMENTS, so the body was ignored and _resolve_session_id("") returned "default".
        # Every REST save wrote the "default" session, whoever asked. Harmless when one
        # shared slot was all there was; wrong since 2026-10-17, when every visitor got
        # their own session and /api/save kept writing someone else's.
        #
        # ⚠ BUT NOT dp's MECHANISM. His fix read session_id straight from the body, which
        # is right for a single-seat script and wrong here: a save is a WRITE, and taking
        # the target session from caller-supplied data lets a visitor save into a session
        # that is not theirs. DERIVE it exactly as rest_mount does -- JWT first, then the
        # X-Membot-Session tab header -- so the body may name the CARTRIDGE and never the
        # SESSION.
        #
        # ⛔ AND THE DERIVATION ABOVE WAS CORRECT AND THEN DISCARDED, measured
        # 2026-11-15. save_cartridge runs the derived seat back through
        # resolve_seat, which refuses `anon_<tab>` as impersonation, so this
        # persisted the `default` session -- dp's exact bug, arrived at from the
        # other direction. The reasoning in this comment was right; the seat never
        # survived the call. The `with` is what makes the comment true.
        session_id = _rest_seat(request, data.get("session_id", ""))

        _call = getattr(save_cartridge, 'fn', save_cartridge)
        with seat_identity.derived_seat(session_id):
            result = _call(name=name, session_id=session_id)
        # ⇒ See `_save_outcome`: the caller is told what happened, fail-closed.
        status, code = _save_outcome(result)
        payload = {"status": status, "result": result}
        if status != "ok":
            # ⭐ Same reason as rest_mount: a client written against the 500 handler reads
            #   `error`, not `status`. Additive, so nothing that reads `result` changes.
            payload["error"] = result
        return JSONResponse(payload, status_code=code, headers=_cors_headers())
    except Exception as e:
        log.error(f"REST /api/save error: {e}")
        return JSONResponse({"status": "error", "error": str(e)}, status_code=500, headers=_cors_headers())


# ===========================================================================
# /v1 — the versioned surface a consuming application builds against
# ===========================================================================
# An external API contract governs these shapes, and it
# marks every endpoint SHIPPED / TO BUILD / DESIGNED so they can plan against what
# exists. These are the wrappers over what already works (their §6 item 1).
#
# ⛔ TWO ROWS OF THAT SPEC OVERSTATED, and both are answered here rather than in a
#   correction they have to read:
#     `POST /v1/notes` was marked SHIPPED with no HTTP route at all -- the
#       capability is real as an MCP tool, the endpoint was not.
#     `rank_by` was marked TO BUILD and had not been built.
#
# ⚠ `GET /v1/documents/{id}/provenance` is deliberately NOT here. It keys on a
#   document id, and document ids are minted by POST /v1/documents, which is TO
#   BUILD. A provenance endpoint that can only be addressed by cart-local index is
#   not the endpoint they specified, and shipping it under that name would make the
#   status table wrong in the other direction.


@mcp.custom_route("/v1/version", methods=["GET", "OPTIONS"])
async def v1_version(request: Request) -> JSONResponse:
    """Which program and which build. SPEC §4 row, was `TO BUILD`.

    ⭐ `code_digest` is the field to key on, not `git_rev`. A hand-deployed box is
    often a checkout with files copied on top, where the revision names what the
    repo WAS while the process serves something else. The digest is over the .py
    files actually on disk, so it moves when a file is copied in.
    """
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers())
    return JSONResponse(
        service_identity.service_block(
            "mcp-server",
            transport=_server_config.get("transport"),
            host=_server_config.get("host"),
            port=_server_config.get("port"),
            embedding_model="nomic-embed-text-v1.5",
        ),
        headers=_cors_headers())


@mcp.custom_route("/v1/health", methods=["GET", "OPTIONS"])
async def v1_health(request: Request) -> JSONResponse:
    """Liveness plus the two facts that make a 200 meaningful. SPEC §4, `TO BUILD`.

    ⛔ A health check that returns 200 whenever the process is up answers the one
    question nobody needed to ask. It reports whether the embedding engine is
    actually loaded and whether a cart is mounted, because a server that is running
    and cannot embed will accept a search and fail it.
    """
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers())
    try:
        state = _get_session(_rest_seat(request, request.query_params.get("session_id", "")))
        engine_ready = bool(embed.active_backend())
        body = {
            "status": "ok" if engine_ready else "degraded",
            "engine_ready": engine_ready,
            "cartridge_mounted": state.get("cartridge_name"),
            "passages": len(state["texts"]) if state.get("texts") else 0,
            "read_only": _server_config.get("read_only", False),
            "service": service_identity.service_block("mcp-server"),
        }
        return JSONResponse(body, status_code=200 if engine_ready else 503,
                            headers=_cors_headers())
    except Exception as e:                                  # noqa: BLE001
        log.error(f"REST /v1/health error: {e}")
        return JSONResponse({"status": "error", "engine_ready": False, "error": str(e)},
                            status_code=503, headers=_cors_headers())


@mcp.custom_route("/v1/notes", methods=["POST", "GET", "OPTIONS"])
async def v1_notes(request: Request) -> JSONResponse:
    """Annotations with author, kind and timestamp. SPEC §4 row, was `SHIPPED`.

    ⛔⛔ IT WAS MARKED SHIPPED AND HAD NO ENDPOINT. The capability is real -- notes
    carry an author, a kind, a timestamp, they are journalled, and a correction
    supersedes rather than erases -- but only as MCP tools. The adjacent provenance
    row carried the honest qualifier ("SHIPPED as an invariant; HTTP wrapper TO
    BUILD") and this one did not. They are planning against that table.

    ⭐ A NOTE IS PRIVATE UNTIL SHARED, and this endpoint does not change that. There
    is no `share` parameter on purpose: sharing is a separate deliberate act, and a
    default-public "why" is surveillance rather than memory.

    ⚠ `author` is recorded as the caller states it, and `identity_source` says so.
      Over HTTP that is `claimed`: one shared credential, caller-supplied seat. The
      signer belongs in the calling application, where the record is signed; we hold it
      and report what the attribution is worth rather than implying it was checked.
    """
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers(request, write=True))
    # ⚠ POST ONLY. The GET below reads notes and must stay reachable from a page, so the
    # gate goes after the method check rather than at the top of the route.
    if request.method == "POST":
        refusal = _refuse_browser_write(request)
        if refusal is not None:
            return refusal
        # ⛔ The MCP gate never sees this route, so it asks the same rule itself (2026-12-30,
        #   Dmitry Sergeev's follow-up to issue #13): refused on a public server without a key
        #   and on a server started with --read-only.
        refusal = _rest_gate_refusal("note_add")
        if refusal is not None:
            return refusal
    try:
        if request.method == "GET":
            idx = int(request.query_params.get("idx", -1))
            seat = _rest_seat(request, request.query_params.get("session_id", ""))
            _log_rest(request, "V1-NOTES-GET", f"idx={idx}")
            with seat_identity.derived_seat(seat):
                raw = getattr(notes, "fn", notes)(idx=idx, session_id=seat)
            return JSONResponse({"status": "ok", "idx": idx, "notes_raw": raw,
                                 "seat": seat}, headers=_cors_headers())

        data = await request.json()
        idx = data.get("idx")
        kind = (data.get("kind") or "").strip()
        body_text = data.get("body") or ""
        if idx is None or not kind or not body_text:
            return JSONResponse(
                {"status": "error",
                 "error": "idx, kind and body are all required",
                 "kinds": ["why", "context", "caution", "decision", "prediction",
                           "recommendation"]},
                status_code=400, headers=_cors_headers())
        seat = _rest_seat(request, data.get("session_id", ""))
        _log_rest(request, "V1-NOTES-POST", f"idx={idx} kind={kind}")
        # The seat must be CARRIED, not just passed: note_add is an @mcp.tool() and
        # resolves the seat again, where a server-derived anon_* would be refused.
        with seat_identity.derived_seat(seat):
            result = getattr(note_add, "fn", note_add)(
                idx=int(idx), kind=kind, body=body_text,
                scope=data.get("scope", "private"), session_id=seat)
        return JSONResponse(
            {"status": "ok", "result": result, "seat": seat,
             # Stated on every write rather than documented once. The whole point of
             # recording how an identity was established is that a reader sees it.
             "identity_source": seat_identity.resolve_seat(seat).get("source"),
             "visibility": "private until explicitly shared"},
            headers=_cors_headers())
    except Exception as e:                                  # noqa: BLE001
        log.error(f"REST /v1/notes error: {e}")
        return JSONResponse({"status": "error", "error": str(e)},
                            status_code=500, headers=_cors_headers())


def _cors_headers(request=None, write: bool = False):
    """CORS headers for browser extension access.

    ⚠ Called from 136 sites with no arguments, so the no-arg form MUST keep returning
    `Access-Control-Allow-Origin: *`. Reads are not the threat and the extension reads.

    ⭐ `write=True` narrows it: the origin is ECHOED when allow-listed and OMITTED when not.
    An omitted `Access-Control-Allow-Origin` makes a preflight fail, which is what stops a
    foreign page from sending the `application/json` body that `_refuse_browser_write`
    would otherwise have to catch.
    """
    headers = {
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type, Authorization, X-Client",
    }
    if not write or request is None:
        headers["Access-Control-Allow-Origin"] = "*"
        return headers

    origin = request.headers.get("origin", "")
    if not origin:
        # No Origin at all: not a browser. CLI callers see the permissive header and
        # ignore it, as they always have.
        headers["Access-Control-Allow-Origin"] = "*"
    elif _write_origin_allowed(origin):
        headers["Access-Control-Allow-Origin"] = origin
        headers["Vary"] = "Origin"
    # else: deliberately NO Access-Control-Allow-Origin -> the preflight fails.
    return headers


# ⭐ Browser extensions, which is what Heartbeat is. A hostile page is `https://` or
# `http://`, never one of these, so scheme alone separates the two threats.
# ⚠ It does NOT defend against a hostile EXTENSION -- one already has far more reach than
# this route, so that is not the boundary this is drawing.
_WRITE_ORIGIN_SCHEMES = (
    "chrome-extension://",
    "moz-extension://",
    "safari-web-extension://",
)


def _write_origin_allowed(origin: str) -> bool:
    """May a browser at `origin` call a write route?

    ⇒ `MEMBOT_ALLOWED_ORIGINS` (comma-separated, exact match) replaces the scheme default
    entirely, for an operator who wants only one named extension id.
    """
    if not origin:
        return True  # not a browser; see _refuse_browser_write for what still applies
    explicit = [o.strip() for o in os.environ.get("MEMBOT_ALLOWED_ORIGINS", "").split(",")
                if o.strip()]
    if explicit:
        return origin in explicit
    return origin.startswith(_WRITE_ORIGIN_SCHEMES)


def _refuse_browser_write(request):
    """Gate an unauthenticated write route. Returns a JSONResponse to send, or None to proceed.

    ⛔⛔ WHAT THIS CLOSES, reported by legion-claude and cbp-claude 2026-11-16:
    `/api/store`, `/api/sync`, `/api/save` and `/api/mount` take no auth, and
    `_cors_headers()` returned `Access-Control-Allow-Origin: *`. ⇒ Any web page open in a
    browser ON THE SAME MACHINE could write to them. Binding to loopback does not help,
    because the browser IS on the machine.

    ⚠ And CORS alone was never the hole. A cross-origin POST with `Content-Type: text/plain`
    is a CORS *simple request*: no preflight happens at all, and Starlette's `request.json()`
    is `json.loads(await self.body())` -- it never looks at `Content-Type`. So the write
    landed whatever the CORS headers said; CORS only governed whether the page could READ the
    reply, which an attacker does not need.

    ⇒ TWO CHECKS, in this order, because the order is what makes the fleet's negative control
    come out right:

      1. Origin present and not allow-listed        -> 403
      2. Content-Type is not application/json       -> 415

    | arm                                   | result |
    |---------------------------------------|--------|
    | foreign Origin + application/json     | 403    |
    | foreign Origin + text/plain           | 403    |
    | no Origin + application/json          | pass   |
    | no Origin + text/plain                | 415    |
    | extension Origin + application/json   | pass   |

    ⭐ WHY 415 AND NOT ONLY THE ORIGIN CHECK. The fleet called the Origin refusal primary
    because "local CLI callers don't send Origin, so this breaks no known caller." ⛔ That is
    true of their seats and false of ours: Heartbeat writes to `/api/sync` and `/api/store`
    from a browser extension, so it always sends an Origin. The allow-list is what keeps it
    working, and the 415 is what closes the no-preflight path for everyone else. Measured
    2026-11-17: all five Heartbeat write call sites already send
    `'Content-Type': 'application/json'`, so the 415 costs us nothing.
    """
    origin = request.headers.get("origin", "")
    if origin and not _write_origin_allowed(origin):
        log.warning(f"REFUSED write from foreign origin {origin!r} to {request.url.path}")
        return JSONResponse(
            {"status": "error",
             "error": "This endpoint does not accept requests from browser pages.",
             "origin": origin},
            status_code=403, headers=_cors_headers(request, write=True),
        )

    content_type = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    if content_type != "application/json":
        return JSONResponse(
            {"status": "error",
             "error": "Content-Type: application/json is required on this endpoint.",
             "received": content_type or "(none)"},
            status_code=415, headers=_cors_headers(request, write=True),
        )
    return None


# ============================================================
# AGENT-FACING CART CREATION — /v1/cartridges (2026-12-13)
# ============================================================
#
# ⭐ Every rule lives in cart_create.py, so these routes and the MCP tools below cannot
#   drift apart and the tests reach the rules without a server. These wrappers do three
#   things only: establish the seat, pass the server's writable state, and render.
#
# ⛔ The writer is the SEAT. The owner is MEMBOT_PRINCIPAL, which no request can set.
import cart_create  # noqa: E402  (imported at startup: it captures the import root then)


def _cc_writable() -> bool:
    return not _server_config.get("read_only", True)


def _cc_identity(seat: str) -> str:
    try:
        return seat_identity.resolve_seat(seat).get("source") or "default"
    except Exception:                                       # noqa: BLE001
        return "default"


@mcp.custom_route("/v1/cartridges", methods=["POST", "OPTIONS"])
async def v1_create_cartridge(request: Request) -> JSONResponse:
    """Create a cartridge, empty or from inline text and files under the import root."""
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers(request, write=True))
    refusal = _refuse_browser_write(request)
    if refusal is not None:
        return refusal
    try:
        data = await request.json()
    except Exception:                                       # noqa: BLE001
        return JSONResponse({"status": "error", "error": "body must be JSON"},
                            status_code=400, headers=_cors_headers(request, write=True))
    seat = _rest_seat(request, data.get("session_id", ""))
    _log_rest(request, "V1-CARTRIDGES-POST", f"name={data.get('name', '')}")
    _text, env, code = cart_create.reply(
        "create_cartridge", cart_create.create_cartridge, data.get("name", ""),
        texts=data.get("texts") or [], files=data.get("files") or [],
        briefing=data.get("briefing", ""), writable=_cc_writable(), writer=seat,
        identity_source=_cc_identity(seat), session_id=seat, surface="WEB")
    env.pop("path", None)   # ⚠ never hand a filesystem path to an HTTP caller
    return JSONResponse(env, status_code=code, headers=_cors_headers(request, write=True))


@mcp.custom_route("/v1/cartridges/{name}/documents", methods=["POST", "OPTIONS"])
async def v1_add_to_cartridge(request: Request) -> JSONResponse:
    """Add sources to a cartridge this tool created. Makes the next hashed draft."""
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers(request, write=True))
    refusal = _refuse_browser_write(request)
    if refusal is not None:
        return refusal
    try:
        data = await request.json()
    except Exception:                                       # noqa: BLE001
        return JSONResponse({"status": "error", "error": "body must be JSON"},
                            status_code=400, headers=_cors_headers(request, write=True))
    name = request.path_params.get("name", "")
    seat = _rest_seat(request, data.get("session_id", ""))
    _log_rest(request, "V1-CARTRIDGES-ADD", f"name={name}")
    _text, env, code = cart_create.reply(
        "add_to_cartridge", cart_create.add_to_cartridge, name,
        texts=data.get("texts") or [], files=data.get("files") or [],
        writable=_cc_writable(), writer=seat, identity_source=_cc_identity(seat),
        session_id=seat, surface="WEB")
    env.pop("path", None)
    return JSONResponse(env, status_code=code, headers=_cors_headers(request, write=True))


@mcp.custom_route("/v1/cartridges/{name}/drafts", methods=["GET", "OPTIONS"])
async def v1_cartridge_drafts(request: Request) -> JSONResponse:
    """Read-only: draft numbers, draft hashes, owner and writers, from the registry."""
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers(request))
    name = request.path_params.get("name", "")
    _text, env, code = cart_create.reply("cartridge_drafts", cart_create.cartridge_drafts, name)
    return JSONResponse(env, status_code=code, headers=_cors_headers(request))


# ============================================================
# SEALED CARTRIDGES — /v1/cartridges/{name}/seal and /verify (2026-12-20)
# ============================================================
#
# ⭐ Every rule lives in seal.py, whose docstring records what was decided and why.
# ⛔ WHO MAY SEAL. A principal, never an agent. So there is NO MCP tool that seals: an MCP
#   caller is an agent. A person seals with `python seal.py seal`; an application acting
#   for the principal seals over HTTP, and only on a server that REQUIRES an API key --
#   without one, any process that can reach the port could vouch in the principal's name.

def _seal_cart_path(name: str):
    """(path, None) or (None, (envelope, status)). Resolves a NAME, never a path."""
    try:
        name = cart_create.check_name(name)
    except cart_create.Refusal as r:
        return None, ({"status": "refused", "reason": r.reason, "error": r.message}, 400)
    matches = [c for c in find_cartridges() if c.get("name") == name]
    if not matches or not str(matches[0].get("path", "")).endswith(".npz"):
        return None, ({"status": "refused", "reason": "not_found",
                       "error": f"No .npz cartridge named {name!r} on this server."}, 404)
    return matches[0]["path"], None


def _seal_envelope(rep: dict) -> dict:
    """Never hand a filesystem path to an HTTP caller."""
    rep = dict(rep)
    for k in ("seal_path", "path"):
        rep.pop(k, None)
    return rep


@mcp.custom_route("/v1/cartridges/{name}/seal", methods=["POST", "OPTIONS"])
async def v1_seal_cartridge(request: Request) -> JSONResponse:
    """Seal a cartridge. ONE-WAY. Body: {"after_seal": "notes_only"|"nothing", "confirm": "<name>"}.

    The documents never change after sealing. `after_seal` says whether notes (kept outside the
    cart) may still be added: "nothing", the default, fully read-only; or "notes_only".
    """
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers(request, write=True))
    refusal = _refuse_browser_write(request)
    if refusal is not None:
        return refusal
    hdr = _cors_headers(request, write=True)
    name = request.path_params.get("name", "")
    try:
        data = await request.json()
    except Exception:                                       # noqa: BLE001
        data = None
    if not isinstance(data, dict):
        return JSONResponse({"status": "error", "error": "body must be a JSON object"},
                            status_code=400, headers=hdr)
    _log_rest(request, "V1-CARTRIDGES-SEAL", f"name={name}")
    if not _cc_writable():
        return JSONResponse({"status": "refused", "reason": "read_only",
                             "error": "This server is read-only. Sealing needs --writable."},
                            status_code=403, headers=hdr)
    if not os.environ.get("MEMBOT_API_KEY", "").strip():
        return JSONResponse({"status": "refused", "reason": "seal_needs_api_key",
                             "error": "Sealing over HTTP is refused on a server with no API key: "
                                      "a seal vouches in the principal's name, and without a key "
                                      "any process that can reach this port could do that. Set "
                                      "MEMBOT_API_KEY, or seal at the console with "
                                      "`python seal.py seal`."},
                            status_code=403, headers=hdr)
    path, err = _seal_cart_path(name)
    if err:
        return JSONResponse(err[0], status_code=err[1], headers=hdr)
    after = str(data.get("after_seal") or seal.AFTER_NOTHING)
    if data.get("confirm") != name:
        # ⭐ Real friction, because there is no undo: the name is typed twice.
        return JSONResponse({"status": "refused", "reason": "confirm_required",
                             "error": f"Sealing {name!r} is one-way: its evidence can never "
                                      f"change again, and "
                                      f"{'notes can still be added' if after == seal.AFTER_NOTES_ONLY else 'not even a note can be added'}"
                                      f". Send the same request with \"confirm\": {name!r}.",
                             "cartridge_id": name, "after_seal": after},
                            status_code=400, headers=hdr)
    seat = _rest_seat(request, data.get("session_id", ""))
    try:
        drafts = cart_create.drafts_for(name)
    except Exception:                                       # noqa: BLE001
        drafts = []
    try:
        out = seal.seal_cartridge(path, principal=os.environ.get("MEMBOT_PRINCIPAL", ""),
                                  requested_by=seat, identity_source=_cc_identity(seat),
                                  surface="WEB", after_seal=after, drafts=drafts)
    except seal.SealRefusal as r:
        code = 409 if r.reason in ("already_sealed", "manifest_mismatch",
                                   "journal_broken") else \
            500 if r.reason in ("journal_failed", "key_unreadable", "key_missing",
                                "key_wrong_type") else 400
        return JSONResponse({"status": "refused", "reason": r.reason, "error": r.message,
                             **r.fields}, status_code=code, headers=hdr)
    draft = out.get("draft") or {}
    env = {"status": "ok", "cartridge_id": name, "state": "sealed",
           "sealed_draft_no": draft.get("draft_no"),
           "sealed_hash": out["sealed_hash"], "file_sha256": out["file_sha256"],
           "sealed_at": out["sealed_at"], "sealed_by": out["sealed_by"],
           "requested_by": out["requested_by"],
           "prior_draft_hashes": draft.get("prior_draft_hashes") or [],
           "after_seal": out["after_seal"], "key_id": out["key_id"],
           "journal_seq_at_seal": out["journal"]["seq"]}
    return JSONResponse(env, status_code=200, headers=hdr)


@mcp.custom_route("/v1/cartridges/{name}/verify", methods=["GET", "OPTIONS"])
async def v1_verify_cartridge(request: Request) -> JSONResponse:
    """Read-only: is this cart sealed, and does its seal hold? Works on a read-only server."""
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers(request))
    name = request.path_params.get("name", "")
    path, err = _seal_cart_path(name)
    if err:
        return JSONResponse(err[0], status_code=err[1], headers=_cors_headers(request))
    import asyncio
    # A thread: verify reads the whole file twice (fingerprint + plain sha256), and a large
    # cart must not stall every other request while it does.
    rep = await asyncio.to_thread(seal.verify_cartridge, path)
    env = {"status": "ok", "cartridge_id": name, **_seal_envelope(rep)}
    env.pop("cartridge", None)
    return JSONResponse(env, status_code=200, headers=_cors_headers(request))


# ============================================================
# DEPOT DASHBOARD — Operator status board
# ============================================================

from starlette.responses import HTMLResponse


@mcp.custom_route("/depot/status", methods=["GET", "OPTIONS"])
async def depot_status(request: Request) -> JSONResponse:
    """JSON snapshot of all sessions, cartridges, and recent activity."""
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers())

    now = time.time()
    uptime_sec = now - _depot_start_time

    # Sessions summary
    sessions_out = []
    for sid, s in _sessions.items():
        idle_sec = now - s["last_access"]
        if idle_sec > SESSION_TIMEOUT_SEC:
            status = "expired"
        elif s.get("last_action_time") and (now - s["last_action_time"]) < 10:
            status = "active"
        elif s["cartridge_name"] is None:
            status = "idle"
        else:
            status = "idle" if idle_sec > 30 else "active"
        sessions_out.append({
            "session_id": sid,
            "cartridge": s["cartridge_name"],
            "status": status,
            "idle_sec": round(idle_sec, 1),
            "query_count": s.get("query_count", 0),
            "mount_count": s.get("mount_count", 0),
            "last_action": s.get("last_action"),
            "created_at": s.get("created_at", s["last_access"]),
        })

    # Cartridge refcounts (how many sessions have each cart mounted)
    cart_refs = {}
    for s in _sessions.values():
        cn = s["cartridge_name"]
        if cn:
            if cn not in cart_refs:
                cart_refs[cn] = {"name": cn, "agents": 0, "entries": len(s["texts"]) if s["texts"] else 0}
            cart_refs[cn]["agents"] += 1

    # Available cartridges on disk.
    #
    # This was `except Exception: pass`, which returned a SILENTLY TRUNCATED list —
    # a disk error mid-enumeration produced "no cartridges" (or a partial set) that
    # was indistinguishable from a genuinely empty depot. Nothing downstream could
    # tell the difference, so "my cart vanished" had no diagnosable cause.
    # Audited 2026-07-31 against dev-SAGE PRD v3 §7.2, where the same pattern hid
    # four dead memory paths for months. Report the failure and say how much of the
    # listing survived; never present a partial answer as a complete one.
    disk_carts = []
    disk_error = None
    try:
        for c in find_cartridges():
            disk_carts.append({
                "name": c["name"],
                "size_mb": c.get("size_mb", 0),
                "mounted": c["name"] in cart_refs,
                "agents": cart_refs.get(c["name"], {}).get("agents", 0),
            })
    except Exception as exc:
        disk_error = f"{type(exc).__name__}: {exc}"
        log.error("depot: cartridge enumeration failed after %d cart(s): %s",
                  len(disk_carts), disk_error)

    # Recent activity (last 50)
    activity_out = []
    for entry in list(_depot_activity)[-50:]:
        activity_out.append({
            "time": entry["time"],
            "ago_sec": round(now - entry["time"], 1),
            "session": entry["session"],
            "action": entry["action"],
            "detail": entry["detail"],
            "latency_ms": entry["latency_ms"],
        })
    activity_out.reverse()  # newest first

    return JSONResponse({
        "uptime_sec": round(uptime_sec, 0),
        "active_sessions": len([s for s in sessions_out if s["status"] == "active"]),
        "total_sessions": len(sessions_out),
        "sessions": sessions_out,
        "cartridges": disk_carts,
        # Present ONLY when enumeration failed, so a partial list can never be
        # mistaken for a complete one by whatever reads this. Absent = complete.
        **({"cartridges_error": disk_error} if disk_error else {}),
        "mounted_carts": list(cart_refs.values()),
        "activity": activity_out,
        "gpu": _gpu_state["available"],
    }, headers=_cors_headers())


@mcp.custom_route("/depot", methods=["GET"])
async def depot_dashboard(request: Request) -> HTMLResponse:
    """Membot Depot — server rack dashboard."""
    return HTMLResponse(_DEPOT_HTML)


_DEPOT_HTML = r"""\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Membot Depot</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body {
    background: #0a0e14; color: #c8d0da; font-family: 'Segoe UI', system-ui, sans-serif;
    font-size: 13px; overflow: hidden; height: 100vh;
  }
  .header {
    display: flex; justify-content: space-between; align-items: center;
    padding: 12px 20px; background: #111820; border-bottom: 1px solid #1e2a38;
  }
  .header h1 { font-size: 16px; font-weight: 600; letter-spacing: 1px; }
  .header h1 span { color: #3b82f6; }
  .header-stats { display: flex; gap: 20px; font-size: 12px; color: #6b7b8d; }
  .header-stats .val { color: #e2e8f0; font-weight: 600; }

  .panels { display: flex; flex-direction: column; height: calc(100vh - 49px); }

  /* Rack panel */
  .rack-panel {
    padding: 16px 20px; border-bottom: 1px solid #1e2a38;
    flex-shrink: 0; position: relative;
  }
  .rack-panel h2 { font-size: 11px; text-transform: uppercase; letter-spacing: 1.5px; color: #4a5568; margin-bottom: 12px; }
  .rack-grid { display: flex; flex-wrap: wrap; gap: 12px; }

  .cart-block {
    width: 130px; background: #141c26; border: 1px solid #1e2a38;
    border-radius: 6px; padding: 10px; cursor: pointer; transition: all 0.2s;
    position: relative;
  }
  .cart-block:hover { border-color: #3b82f6; background: #182030; }
  .cart-block.hot { border-color: #22c55e33; box-shadow: 0 0 12px #22c55e11; }
  .cart-block.cold { opacity: 0.5; }
  .cart-name { font-size: 12px; font-weight: 600; color: #e2e8f0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .cart-meta { font-size: 10px; color: #4a5568; margin-top: 2px; }
  .cart-leds { display: flex; gap: 4px; margin-top: 8px; min-height: 10px; }
  .led {
    width: 10px; height: 10px; border-radius: 50%; position: relative;
    cursor: pointer; transition: all 0.3s;
  }
  .led.active { background: #22c55e; box-shadow: 0 0 6px #22c55e88; }
  .led.idle { background: #eab308; box-shadow: 0 0 4px #eab30844; }
  .led.expired { background: #4a5568; }
  .led-tooltip {
    display: none; position: absolute; bottom: 18px; left: 50%; transform: translateX(-50%);
    background: #1e293b; border: 1px solid #334155; border-radius: 4px; padding: 4px 8px;
    font-size: 10px; white-space: nowrap; z-index: 10; color: #e2e8f0;
  }
  .led:hover .led-tooltip { display: block; }

  .empty-slot {
    width: 130px; height: 72px; border: 1px dashed #1e2a38; border-radius: 6px;
    display: flex; align-items: center; justify-content: center;
    font-size: 10px; color: #2a3544;
  }

  /* Expand button on panels */
  .expand-btn {
    position: absolute; top: 8px; right: 12px; background: none; border: none;
    color: #4a5568; cursor: pointer; font-size: 14px; padding: 4px;
  }
  .expand-btn:hover { color: #e2e8f0; }

  /* Activity log */
  .activity-panel { flex: 1; overflow: hidden; display: flex; flex-direction: column; padding: 0 20px 12px; }
  .activity-panel h2 {
    font-size: 11px; text-transform: uppercase; letter-spacing: 1.5px;
    color: #4a5568; padding: 12px 0 8px; flex-shrink: 0; position: relative;
  }
  .activity-list { flex: 1; overflow-y: auto; }
  .activity-list::-webkit-scrollbar { width: 4px; }
  .activity-list::-webkit-scrollbar-thumb { background: #1e2a38; border-radius: 2px; }

  .activity-row {
    display: grid; grid-template-columns: 70px 110px 60px 1fr 60px;
    gap: 8px; padding: 4px 0; font-size: 11px; font-family: 'Cascadia Code', 'Fira Code', monospace;
    border-bottom: 1px solid #0d1219;
  }
  .activity-row .time { color: #4a5568; }
  .activity-row .session { color: #3b82f6; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .activity-row .action { color: #22c55e; }
  .activity-row .action.mount { color: #eab308; }
  .activity-row .action.unmount { color: #ef4444; }
  .activity-row .detail { color: #8892a0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .activity-row .latency { color: #4a5568; text-align: right; }

  /* Detail pane (click cart or LED) */
  .detail-pane {
    display: none; position: fixed; right: 0; top: 0; width: 340px; height: 100vh;
    background: #111820; border-left: 1px solid #1e2a38; padding: 16px; z-index: 100;
    overflow-y: auto;
  }
  .detail-pane.open { display: block; }
  .detail-pane h3 { font-size: 14px; margin-bottom: 12px; }
  .detail-pane .close-btn {
    position: absolute; top: 12px; right: 12px; background: none; border: none;
    color: #6b7b8d; cursor: pointer; font-size: 16px;
  }
  .detail-field { margin-bottom: 8px; }
  .detail-field .label { font-size: 10px; text-transform: uppercase; color: #4a5568; }
  .detail-field .value { font-size: 13px; color: #e2e8f0; }

  /* Expanded panel */
  .panels.rack-expanded .rack-panel { flex: 1; overflow-y: auto; }
  .panels.rack-expanded .activity-panel { display: none; }
  .panels.activity-expanded .rack-panel { display: none; }
  .panels.activity-expanded .activity-panel { flex: 1; }

  /* No data state */
  .no-data { color: #2a3544; font-style: italic; padding: 20px; text-align: center; }
</style>
</head>
<body>

<div class="header">
  <h1><span>MEMBOT</span> DEPOT</h1>
  <div class="header-stats">
    <div><a href="#" onclick="showCartList();return false" style="color:#4fc3f7;text-decoration:none" title="View cartridge list">Carts: <span class="val" id="hdr-carts">0</span></a></div>
    <div>Sessions: <span class="val" id="hdr-sessions">0</span></div>
    <div>Queries: <span class="val" id="hdr-queries">0</span></div>
    <div>GPU: <span class="val" id="hdr-gpu">—</span></div>
    <div>Uptime: <span class="val" id="hdr-uptime">—</span></div>
  </div>
</div>

<div class="panels" id="panels">
  <div class="rack-panel" id="rack-panel">
    <h2>Cartridge Rack</h2>
    <button class="expand-btn" onclick="toggleExpand('rack')" title="Expand">&#x2922;</button>
    <div class="rack-grid" id="rack-grid"></div>
  </div>

  <div class="activity-panel" id="activity-panel">
    <h2>
      Recent Activity
      <button class="expand-btn" onclick="toggleExpand('activity')" title="Expand">&#x2922;</button>
    </h2>
    <div class="activity-list" id="activity-list"></div>
  </div>
</div>

<div class="detail-pane" id="detail-pane">
  <button class="close-btn" onclick="closeDetail()">&#x2715;</button>
  <div id="detail-content"></div>
</div>

<script>
const POLL_MS = 2000;
let lastData = null;

function fmt_time(ts) {
  const d = new Date(ts * 1000);
  return d.toLocaleTimeString('en-US', {hour12: false, hour:'2-digit', minute:'2-digit', second:'2-digit'});
}

function fmt_uptime(sec) {
  const d = Math.floor(sec / 86400);
  const h = Math.floor((sec % 86400) / 3600);
  const m = Math.floor((sec % 3600) / 60);
  if (d > 0) return d + 'd ' + h + 'h';
  if (h > 0) return h + 'h ' + m + 'm';
  return m + 'm';
}

function fmt_ago(sec) {
  if (sec < 5) return '<5s';
  if (sec < 60) return Math.round(sec) + 's';
  if (sec < 3600) return Math.round(sec/60) + 'm';
  return Math.round(sec/3600) + 'h';
}

function toggleExpand(panel) {
  const el = document.getElementById('panels');
  if (el.classList.contains(panel + '-expanded')) {
    el.className = 'panels';
  } else {
    el.className = 'panels ' + panel + '-expanded';
  }
}

function closeDetail() {
  document.getElementById('detail-pane').classList.remove('open');
}

function showCartList() {
  const pane = document.getElementById('detail-pane');
  const content = document.getElementById('detail-content');
  const carts = lastData?.cartridges || [];
  const sessions = lastData?.sessions || [];
  const totalMB = carts.reduce((a, c) => a + (parseFloat(c.size_mb) || 0), 0).toFixed(1);
  content.innerHTML = '<h3>Available Cartridges (' + carts.length + ')</h3>' +
    '<div style="color:#8892a0;font-size:12px;margin-bottom:12px">Total: ' + totalMB + ' MB on disk</div>' +
    (carts.length === 0 ? '<div class="no-data">No cartridges found</div>' :
      carts.map(c => {
        const agents = sessions.filter(s => s.cartridge === c.name);
        const status = c.mounted ? '<span style="color:#4caf50">mounted (' + agents.length + ' agent' + (agents.length !== 1 ? 's' : '') + ')</span>' : '<span style="color:#4a5568">on disk</span>';
        return '<div style="margin:6px 0;padding:8px;background:#0d1219;border-radius:4px;cursor:pointer" onclick="showCartDetail(' + esc_attr(JSON.stringify(c)) + ')">' +
          '<div style="display:flex;justify-content:space-between;align-items:center">' +
            '<span style="color:#e2e8f0;font-weight:600">' + esc(c.name) + '</span>' +
            '<span style="color:#8892a0;font-size:11px">' + c.size_mb + ' MB</span>' +
          '</div>' +
          '<div style="font-size:11px;margin-top:4px">' + status + '</div>' +
        '</div>';
      }).join('')
    );
  pane.classList.add('open');
}

function showCartDetail(cart) {
  const pane = document.getElementById('detail-pane');
  const content = document.getElementById('detail-content');
  // Find sessions on this cart
  const sessions = (lastData?.sessions || []).filter(s => s.cartridge === cart.name);
  content.innerHTML = '<h3>' + esc(cart.name) + '</h3>' +
    field('Size', cart.size_mb + ' MB') +
    field('Agents', cart.agents) +
    field('Status', cart.mounted ? 'Mounted' : 'On disk') +
    '<h3 style="margin-top:16px">Connected Agents</h3>' +
    (sessions.length === 0 ? '<div class="no-data">None</div>' :
      sessions.map(s =>
        '<div style="margin:8px 0;padding:8px;background:#0d1219;border-radius:4px">' +
          field('Session', s.session_id) +
          field('Queries', s.query_count) +
          field('Idle', fmt_ago(s.idle_sec)) +
          field('Last', s.last_action || '—') +
        '</div>'
      ).join('')
    );
  pane.classList.add('open');
}

function showSessionDetail(session) {
  const pane = document.getElementById('detail-pane');
  const content = document.getElementById('detail-content');
  const activities = (lastData?.activity || []).filter(a => a.session === session.session_id).slice(0, 20);
  content.innerHTML = '<h3>' + esc(session.session_id) + '</h3>' +
    field('Cartridge', session.cartridge || 'None') +
    field('Status', session.status) +
    field('Queries', session.query_count) +
    field('Mounts', session.mount_count) +
    field('Idle', fmt_ago(session.idle_sec)) +
    field('Last Action', session.last_action || '—') +
    '<h3 style="margin-top:16px">Recent Activity</h3>' +
    (activities.length === 0 ? '<div class="no-data">None</div>' :
      activities.map(a =>
        '<div style="font-size:11px;font-family:monospace;padding:2px 0;color:#8892a0">' +
          fmt_time(a.time) + ' ' + a.action + ' ' + esc(a.detail) +
          (a.latency_ms > 0 ? ' <span style="color:#4a5568">' + a.latency_ms + 'ms</span>' : '') +
        '</div>'
      ).join('')
    );
  pane.classList.add('open');
}

function field(label, val) {
  return '<div class="detail-field"><div class="label">' + label + '</div><div class="value">' + esc(String(val)) + '</div></div>';
}

function esc(s) {
  const d = document.createElement('div');
  d.textContent = s;
  return d.innerHTML;
}

function render(data) {
  lastData = data;

  // Header
  const carts_all = data.cartridges || [];
  document.getElementById('hdr-carts').textContent = carts_all.length;
  document.getElementById('hdr-sessions').textContent = data.active_sessions + ' active';
  const totalQ = (data.sessions || []).reduce((a, s) => a + s.query_count, 0);
  document.getElementById('hdr-queries').textContent = totalQ;
  document.getElementById('hdr-gpu').textContent = data.gpu ? 'Ready' : 'CPU only';
  document.getElementById('hdr-uptime').textContent = fmt_uptime(data.uptime_sec);

  // Rack grid — one block per disk cartridge + empty slots
  const grid = document.getElementById('rack-grid');
  const carts = data.cartridges || [];
  const sessions = data.sessions || [];

  let html = '';
  for (const cart of carts) {
    const agents = sessions.filter(s => s.cartridge === cart.name);
    const isHot = agents.some(a => a.status === 'active');
    const cls = cart.mounted ? (isHot ? 'hot' : '') : 'cold';
    html += '<div class="cart-block ' + cls + '" onclick="showCartDetail(' + esc_attr(JSON.stringify(cart)) + ')">';
    html += '<div class="cart-name">' + esc(cart.name) + '</div>';
    html += '<div class="cart-meta">' + cart.size_mb + ' MB</div>';
    html += '<div class="cart-leds">';
    for (const agent of agents) {
      html += '<div class="led ' + agent.status + '" onclick="event.stopPropagation();showSessionDetail(' + esc_attr(JSON.stringify(agent)) + ')">';
      html += '<div class="led-tooltip">' + esc(agent.session_id) + '<br>' + (agent.last_action || 'idle') + '</div>';
      html += '</div>';
    }
    html += '</div></div>';
  }
  // Empty slots to fill the row
  const empties = Math.max(0, 6 - carts.length);
  for (let i = 0; i < empties; i++) {
    html += '<div class="empty-slot">empty</div>';
  }
  grid.innerHTML = html;

  // Activity log
  const actList = document.getElementById('activity-list');
  let actHtml = '';
  const acts = data.activity || [];
  if (acts.length === 0) {
    actHtml = '<div class="no-data">No activity yet — agents will appear here when they connect</div>';
  }
  for (const a of acts) {
    const actionCls = a.action === 'mount' ? 'mount' : a.action === 'unmount' ? 'unmount' : '';
    actHtml += '<div class="activity-row">';
    actHtml += '<div class="time">' + fmt_time(a.time) + '</div>';
    actHtml += '<div class="session">' + esc(a.session) + '</div>';
    actHtml += '<div class="action ' + actionCls + '">' + a.action + '</div>';
    actHtml += '<div class="detail">' + esc(a.detail) + '</div>';
    actHtml += '<div class="latency">' + (a.latency_ms > 0 ? a.latency_ms + 'ms' : '') + '</div>';
    actHtml += '</div>';
  }
  actList.innerHTML = actHtml;
}

function esc_attr(s) {
  return s.replace(/&/g,'&amp;').replace(/'/g,'&#39;').replace(/"/g,'&quot;').replace(/</g,'&lt;');
}

async function poll() {
  try {
    const base = location.pathname.replace(/\/depot\/?$/, '');
    const resp = await fetch(base + '/depot/status');
    if (resp.ok) {
      const data = await resp.json();
      render(data);
    }
  } catch (e) {
    // Network error — will retry next cycle
  }
}

// Initial load + polling
poll();
setInterval(poll, POLL_MS);
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# App frontend — user-facing search & store interface
# ---------------------------------------------------------------------------

# Load icon at import time (once)
_icon_path = os.path.join(BASE_DIR, "membot-icon.png")
if os.path.exists(_icon_path):
    _app_icon_b64 = base64.b64encode(open(_icon_path, "rb").read()).decode()
else:
    _app_icon_b64 = ""

@mcp.custom_route("/app", methods=["GET"])
async def app_frontend(request: Request) -> HTMLResponse:
    """Membot App — user-facing search & store interface."""
    html = _APP_HTML.replace("{{ICON_DATA_URI}}",
        f"data:image/png;base64,{_app_icon_b64}" if _app_icon_b64 else "")
    return HTMLResponse(html)


@mcp.custom_route("/app/", methods=["GET"])
async def app_frontend_trailing_slash(request: Request):
    """Trailing-slash variant — 301 to canonical /app.

    Starlette doesn't auto-redirect on slash mismatch when routes are
    registered via FastMCP's custom_route helper, so `/app/` was 404ing.

    Use a RELATIVE redirect ('../app') so the browser resolves it against
    whatever prefix it's behind: from `https://project-you.app/membot/app/`
    -> `https://project-you.app/membot/app`; from local
    `http://localhost:8050/app/` -> `http://localhost:8050/app`. An absolute
    '/app' would 404 in prod (nginx doesn't re-prepend `/membot/` to the
    Location header it forwards).
    """
    from starlette.responses import RedirectResponse
    return RedirectResponse(url="../app", status_code=301)


@mcp.custom_route("/downloads/mempack_local_agent.py", methods=["GET"])
async def download_mempack_local_agent(request: Request):
    """Serve the mempack_local_agent.py harness as a downloadable Python file.

    The Python harness ships alongside membot at /opt/membot/tools/
    mempack_local_agent.py. We serve it as a single-file download so any
    user (not just developers with git access) can grab it from the
    Connect-an-agent panel and run a fully local Ollama-backed agent
    against their Mempack — no Claude Desktop, no API key required.

    Adds Content-Disposition: attachment so browsers offer Save As.
    """
    from starlette.responses import FileResponse, JSONResponse
    # The file lives next to this module on the droplet (in tools/).
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "tools", "mempack_local_agent.py"),
        os.path.join(here, "mempack_local_agent.py"),  # fallback if relocated
    ]
    for path in candidates:
        if os.path.isfile(path):
            return FileResponse(
                path=path,
                media_type="text/x-python",
                filename="mempack_local_agent.py",
                headers=_cors_headers(),
            )
    log.error(f"mempack_local_agent.py not found in any of: {candidates}")
    return JSONResponse(
        {"status": "error", "error": "harness not deployed; check /opt/membot/tools/"},
        status_code=404, headers=_cors_headers(),
    )


_APP_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Membot — Brain Cartridge Memory</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  :root {
    --bg: #0c1017; --surface: #131a24; --surface-2: #1a2332;
    --border: #1e2d3d; --border-hover: #2a3f54;
    --text: #d1dae6; --text-dim: #6b7f95; --text-bright: #f0f4f8;
    --accent: #3b82f6; --accent-dim: #2563eb; --accent-glow: #3b82f620;
    --green: #22c55e; --green-dim: #16a34a; --green-glow: #22c55e18;
    --amber: #eab308; --red: #ef4444;
    --mono: 'Cascadia Code','Fira Code','JetBrains Mono','Consolas',monospace;
    --sans: 'Inter','Segoe UI',system-ui,-apple-system,sans-serif;
  }
  [data-theme="light"] {
    --bg: #f5f7fa; --surface: #ffffff; --surface-2: #f0f2f5;
    --border: #e2e8f0; --border-hover: #cbd5e1;
    --text: #334155; --text-dim: #94a3b8; --text-bright: #0f172a;
    --accent: #3b82f6; --accent-dim: #2563eb; --accent-glow: #3b82f615;
    --green: #16a34a; --green-dim: #15803d; --green-glow: #22c55e12;
    --amber: #ca8a04; --red: #dc2626;
  }
  body { background:var(--bg); color:var(--text); font-family:var(--sans); font-size:14px; line-height:1.6; min-height:100vh; }
  .app { max-width:960px; margin:0 auto; padding:20px; }
  .brand { display:flex; align-items:center; gap:14px; padding:24px 0 20px; border-bottom:1px solid var(--border); margin-bottom:24px; }
  .brand-icon { width:48px; height:48px; border-radius:12px; overflow:hidden; flex-shrink:0; box-shadow:0 4px 20px #3b82f630; }
  .brand-icon img { width:100%; height:100%; object-fit:cover; }
  .brand-text h1 { font-size:22px; font-weight:700; color:var(--text-bright); letter-spacing:-0.5px; }
  .brand-text h1 span { color:var(--accent); }
  .brand-text p { font-size:12px; color:var(--text-dim); margin-top:-2px; }
  .intro { font-size:13px; color:var(--text-dim); line-height:1.5; margin:-8px 0 18px; }
  .intro strong { color:var(--text); font-weight:600; }
  .theme-toggle { background:var(--surface); border:1px solid var(--border); color:var(--text-dim); width:36px; height:36px; border-radius:8px; cursor:pointer; font-size:18px; display:flex; align-items:center; justify-content:center; transition:all 0.2s; flex-shrink:0; margin-left:auto; }
  .theme-toggle:hover { border-color:var(--border-hover); color:var(--text); }
  [data-theme="light"] .result-card, [data-theme="light"] .cart-chip { box-shadow:0 1px 3px rgba(0,0,0,0.08); }
  .status-bar { display:flex; align-items:center; gap:8px; font-size:12px; color:var(--text-dim); }
  .status-dot { width:10px; height:10px; border-radius:50%; background:var(--text-dim); transition:all 0.3s; }
  .status-dot.connected { background:var(--green); box-shadow:0 0 8px var(--green-glow); }
  .status-dot.error { background:var(--red); }
  /* Auth chip — signed-out: "Sign in" button. Signed-in: avatar + dropdown. */
  .auth-chip { position:relative; flex-shrink:0; margin-left:12px; }
  .auth-signin-btn { display:flex; align-items:center; gap:6px; padding:6px 12px; border-radius:8px; background:var(--accent-glow); color:var(--accent); border:1px solid transparent; font-size:12px; font-weight:600; font-family:inherit; cursor:pointer; transition:all 0.2s; }
  .auth-signin-btn:hover { background:var(--accent); color:#fff; }
  .auth-avatar-btn { width:36px; height:36px; border-radius:50%; padding:0; border:1px solid var(--border); background:var(--surface); cursor:pointer; overflow:hidden; display:flex; align-items:center; justify-content:center; transition:border-color 0.2s; }
  .auth-avatar-btn:hover { border-color:var(--accent); }
  .auth-avatar-btn img { width:100%; height:100%; object-fit:cover; }
  .auth-avatar-btn .auth-initial { color:var(--text-bright); font-weight:700; font-size:14px; background:linear-gradient(135deg, var(--accent), #8b5cf6); width:100%; height:100%; display:flex; align-items:center; justify-content:center; }
  .auth-menu { position:absolute; right:0; top:calc(100% + 6px); min-width:220px; background:var(--surface); border:1px solid var(--border); border-radius:10px; box-shadow:0 8px 32px rgba(0,0,0,0.4); z-index:50; padding:4px 0; }
  .auth-menu-header { padding:10px 14px; border-bottom:1px solid var(--border); }
  .auth-menu-header .label { font-size:10px; text-transform:uppercase; letter-spacing:0.5px; color:var(--text-dim); margin-bottom:2px; }
  .auth-menu-header .email { font-size:13px; color:var(--text-bright); word-break:break-all; }
  .auth-menu-item { display:flex; align-items:center; gap:10px; width:100%; padding:9px 14px; background:transparent; border:none; color:var(--text-dim); font-size:12px; text-align:left; cursor:pointer; font-family:inherit; transition:background 0.15s; }
  .auth-menu-item:hover { background:var(--surface-2); color:var(--text); }
  .auth-menu-item.danger:hover { color:#ef4444; }
  .auth-menu-item .soon-badge { margin-left:auto; font-size:10px; color:var(--text-dim); opacity:0.6; }
  .auth-menu-item.disabled { cursor:not-allowed; opacity:0.5; }
  .auth-menu-item.disabled:hover { background:transparent; color:var(--text-dim); }
  .cart-bar { display:flex; gap:10px; margin-bottom:20px; overflow-x:auto; padding-bottom:4px; align-items:center; }
  .cart-chip { flex-shrink:0; background:var(--surface); border:1px solid var(--border); border-radius:8px; padding:10px 16px; min-width:140px; transition:all 0.2s; cursor:pointer; }
  .cart-chip:hover { border-color:var(--border-hover); transform:translateY(-1px); }
  .cart-chip.active { border-color:var(--accent); background:var(--accent-glow); cursor:default; }
  .cart-chip.mounting { opacity:0.6; pointer-events:none; }
  .cart-chip .name { font-size:13px; font-weight:600; color:var(--text-bright); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .cart-chip .meta { font-size:11px; color:var(--text-dim); margin-top:2px; }
  .cart-chip .meta .count { color:var(--accent); font-weight:600; }
  .search-box { position:relative; display:flex; gap:8px; margin-bottom:8px; }
  .search-box input { flex:1; background:var(--surface); border:1px solid var(--border); color:var(--text-bright); font-size:15px; padding:12px 16px 12px 42px; border-radius:10px; outline:none; transition:all 0.2s; font-family:var(--sans); }
  .search-box input:focus { border-color:var(--accent); box-shadow:0 0 0 3px var(--accent-glow); }
  .search-box input::placeholder { color:var(--text-dim); }
  .search-icon { position:absolute; left:14px; top:50%; transform:translateY(-50%); color:var(--text-dim); font-size:16px; pointer-events:none; }
  .search-box button { background:var(--accent); color:white; border:none; padding:12px 24px; border-radius:10px; font-size:14px; font-weight:600; cursor:pointer; transition:all 0.2s; white-space:nowrap; }
  .search-box button:hover { background:var(--accent-dim); }
  .search-meta { display:flex; justify-content:space-between; font-size:12px; color:var(--text-dim); margin-bottom:16px; }
  .results { display:flex; flex-direction:column; gap:12px; }
  .result-card { background:var(--surface); border:1px solid var(--border); border-radius:10px; padding:16px 20px; transition:all 0.2s; }
  .result-card:hover { border-color:var(--border-hover); }
  .result-header { display:flex; justify-content:space-between; align-items:center; margin-bottom:8px; }
  .result-rank { font-size:11px; font-weight:700; color:var(--accent); background:var(--accent-glow); padding:2px 8px; border-radius:4px; font-family:var(--mono); }
  .result-score { font-size:11px; color:var(--text-dim); font-family:var(--mono); }
  .result-text { font-size:13px; line-height:1.7; color:var(--text); white-space:pre-wrap; word-break:break-word; }
  .result-text mark { background:#eab30830; color:var(--amber); border-radius:2px; padding:0 2px; }
  .result-footer { margin-top:10px; padding-top:8px; border-top:1px solid var(--border); display:flex; gap:12px; font-size:11px; color:var(--text-dim); font-family:var(--mono); }
  .result-footer .tag { background:var(--surface-2); padding:1px 6px; border-radius:3px; }
  .result-footer .prov { margin-left:auto; font-size:10px; opacity:0.7; font-style:italic; }
  .result-text a, .passage-text a { color:var(--accent); text-decoration:none; border-bottom:1px dotted var(--accent); }
  .result-text a:hover, .passage-text a:hover { border-bottom-style:solid; }
  .passage-modal-source { padding:8px 20px; border-top:1px solid var(--border); font-size:11px; color:var(--text-dim); font-family:var(--mono); flex-shrink:0; }
  .passage-modal-cta { padding:12px 20px; border-top:1px solid var(--border); text-align:center; flex-shrink:0; }
  .modal-cta-btn { background:var(--accent); color:white; border:none; padding:10px 18px; border-radius:6px; cursor:pointer; font-size:13px; font-weight:600; font-family:var(--sans); transition:background 0.2s; }
  .modal-cta-btn:hover { background:var(--accent-dim); }
  .modal-cta-btn:disabled { opacity:0.6; cursor:wait; }
  .modal-cta-loading { font-size:12px; color:var(--text-dim); font-style:italic; }
  .result-card { cursor:pointer; }
  .passage-overlay { position:fixed; inset:0; background:rgba(0,0,0,0.7); z-index:900; display:flex; align-items:center; justify-content:center; opacity:0; transition:opacity 0.2s; pointer-events:none; }
  .passage-overlay.open { opacity:1; pointer-events:auto; }
  .passage-modal { background:var(--bg); border:1px solid var(--border); border-radius:14px; width:min(800px,90vw); max-height:80vh; display:flex; flex-direction:column; box-shadow:0 24px 80px #00000080; }
  .passage-modal-header { display:flex; justify-content:space-between; align-items:center; padding:16px 20px; border-bottom:1px solid var(--border); flex-shrink:0; }
  .passage-modal-header .modal-rank { font-size:12px; font-weight:700; color:var(--accent); font-family:var(--mono); }
  .passage-modal-header .modal-score { font-size:12px; color:var(--text-dim); font-family:var(--mono); margin-left:12px; }
  .passage-modal-header .modal-close { background:none; border:1px solid var(--border); color:var(--text-dim); width:32px; height:32px; border-radius:6px; cursor:pointer; font-size:18px; display:flex; align-items:center; justify-content:center; transition:all 0.2s; }
  .passage-modal-header .modal-close:hover { border-color:var(--red); color:var(--red); background:rgba(239,68,68,0.1); }
  .passage-modal-body { padding:20px; overflow-y:auto; flex:1; }
  .passage-modal-body .passage-text { font-size:14px; line-height:1.8; color:var(--text); white-space:pre-wrap; word-break:break-word; }
  .passage-modal-body .passage-text mark { background:#eab30830; color:var(--amber); border-radius:2px; padding:0 2px; }
  .passage-modal-footer { padding:12px 20px; border-top:1px solid var(--border); display:flex; justify-content:center; gap:8px; flex-shrink:0; }
  .passage-nav-btn { background:var(--surface); border:1px solid var(--border); color:var(--text-dim); padding:6px 16px; border-radius:6px; font-size:12px; cursor:not-allowed; opacity:0.4; transition:all 0.2s; font-family:var(--mono); }
  .passage-nav-btn.enabled { cursor:pointer; opacity:1; }
  .passage-nav-btn.enabled:hover { border-color:var(--accent); color:var(--accent); }
  .store-section { margin-top:32px; padding-top:24px; border-top:1px solid var(--border); }
  .store-section h2 { font-size:14px; font-weight:600; color:var(--text-bright); margin-bottom:12px; }
  .store-box textarea { width:100%; background:var(--surface); border:1px solid var(--border); color:var(--text); font-size:13px; font-family:var(--sans); padding:12px 16px; border-radius:10px; resize:vertical; min-height:100px; outline:none; transition:border-color 0.2s; margin-bottom:8px; }
  .store-box textarea:focus { border-color:var(--green); }
  .store-box textarea::placeholder { color:var(--text-dim); }
  .store-row { display:flex; gap:8px; align-items:center; }
  .store-row input { flex:1; background:var(--surface); border:1px solid var(--border); color:var(--text); font-size:12px; padding:8px 12px; border-radius:8px; outline:none; font-family:var(--mono); }
  .store-row input:focus { border-color:var(--green); }
  .store-row input::placeholder { color:var(--text-dim); }
  .store-row button { background:var(--green); color:white; border:none; padding:8px 20px; border-radius:8px; font-size:13px; font-weight:600; cursor:pointer; transition:all 0.2s; }
  .store-row button:hover { background:var(--green-dim); }
  .toast { position:fixed; bottom:24px; right:24px; background:var(--surface-2); border:1px solid var(--border); border-radius:8px; padding:12px 20px; font-size:13px; color:var(--text); box-shadow:0 8px 32px #00000060; transform:translateY(80px); opacity:0; transition:all 0.3s; z-index:1000; }
  .toast.show { transform:translateY(0); opacity:1; }
  .toast.success { border-left:3px solid var(--green); }
  .toast.error { border-left:3px solid var(--red); }
  .empty-state { text-align:center; padding:60px 20px; color:var(--text-dim); }
  .empty-state .icon { font-size:48px; margin-bottom:12px; opacity:0.3; }
  .loading { display:none; text-align:center; padding:40px; color:var(--text-dim); }
  .loading.active { display:block; }
  .spinner { display:inline-block; width:20px; height:20px; border:2px solid var(--border); border-top-color:var(--accent); border-radius:50%; animation:spin 0.8s linear infinite; }
  @keyframes spin { to { transform:rotate(360deg); } }
  .app-footer { margin-top:40px; padding:20px 0; border-top:1px solid var(--border); text-align:center; font-size:11px; color:var(--text-dim); }
  .app-footer a { color:var(--accent); text-decoration:none; }
  .app-footer a:hover { text-decoration:underline; }
  @media (max-width:640px) { .app { padding:12px; } .brand { flex-wrap:wrap; } .search-box { flex-direction:column; } .search-box button { width:100%; } }
  /* ---------- Mempack Dashboard view ---------- */
  .view-tabs { display:flex; gap:6px; margin-bottom:18px; padding:4px; background:var(--surface); border:1px solid var(--border); border-radius:10px; width:fit-content; }
  .view-tab { background:transparent; border:none; color:var(--text-dim); padding:8px 18px; border-radius:7px; cursor:pointer; font-size:13px; font-weight:600; font-family:var(--sans); transition:all 0.15s; }
  .view-tab:hover { color:var(--text); }
  .view-tab.active { background:var(--accent); color:white; }
  .dash-row { display:flex; gap:8px; align-items:center; margin-bottom:14px; }
  .dash-row input.uuid-input { flex:1; background:var(--surface); border:1px solid var(--border); color:var(--text); font-size:12px; padding:8px 12px; border-radius:8px; outline:none; font-family:var(--mono); }
  .dash-row input.uuid-input:focus { border-color:var(--accent); }
  .owner-display { flex:1; display:flex; flex-direction:column; gap:6px; min-width:0; }
  .owner-email-line { display:flex; align-items:baseline; gap:10px; flex-wrap:wrap; }
  .owner-email-key { font-size:10px; text-transform:uppercase; letter-spacing:0.5px; color:var(--text-dim); font-weight:600; flex-shrink:0; }
  .owner-email { font-size:13px; color:var(--text-bright); font-weight:600; word-break:break-all; min-width:0; }
  .owner-email.anonymous { color:var(--text-dim); font-weight:400; font-style:italic; }
  .dash-row input.uuid-input.uuid-input--secondary { font-size:10px; padding:4px 8px; color:var(--text-dim); opacity:0.65; }
  .dash-row button { background:var(--accent); color:white; border:none; padding:8px 18px; border-radius:8px; font-size:13px; font-weight:600; cursor:pointer; transition:all 0.2s; }
  .dash-row button:hover { background:var(--accent-dim); }
  .dash-row button.secondary { background:var(--surface-2); color:var(--text); border:1px solid var(--border); }
  .dash-row button.secondary:hover { border-color:var(--border-hover); color:var(--text-bright); }
  .mempack-list { display:flex; flex-direction:column; gap:8px; margin-bottom:24px; }
  .mempack-card { background:var(--surface); border:1px solid var(--border); border-radius:10px; padding:14px 18px; cursor:pointer; transition:all 0.15s; }
  .mempack-card:hover { border-color:var(--border-hover); }
  .mempack-card.active { border-color:var(--accent); background:var(--accent-glow); }
  .mempack-card .name { font-size:14px; font-weight:700; color:var(--text-bright); margin-bottom:4px; }
  .mempack-card .meta { font-size:11px; color:var(--text-dim); font-family:var(--mono); margin-bottom:8px; }
  .mempack-card .meta .pill { background:var(--surface-2); padding:1px 6px; border-radius:3px; margin-right:6px; }
  .mempack-card .meta .pill.pending { color:var(--amber); }
  .mempack-card .meta .pill.ready { color:var(--green); }
  .quota-bar { background:var(--surface-2); height:6px; border-radius:3px; overflow:hidden; margin-top:6px; }
  .quota-fill { background:var(--accent); height:100%; border-radius:3px; transition:width 0.3s; }
  .quota-fill.warn { background:var(--amber); }
  .quota-fill.full { background:var(--red); }
  .quota-label { font-size:10px; color:var(--text-dim); font-family:var(--mono); margin-top:4px; }
  .dash-section { margin-top:24px; padding-top:20px; border-top:1px solid var(--border); }
  .dash-section > h3 { font-size:13px; font-weight:700; color:var(--text-bright); text-transform:uppercase; letter-spacing:0.5px; margin-bottom:12px; }
  .dash-section > h3 .small { font-weight:400; text-transform:none; letter-spacing:0; color:var(--text-dim); margin-left:8px; font-size:11px; }
  .pattern-i-editor textarea { width:100%; background:var(--surface); border:1px solid var(--border); color:var(--text); font-size:13px; font-family:var(--mono); padding:14px 16px; border-radius:10px; resize:vertical; min-height:240px; outline:none; transition:border-color 0.2s; line-height:1.6; }
  .pattern-i-editor textarea:focus { border-color:var(--accent); }
  .pattern-i-actions { display:flex; gap:8px; margin-top:10px; align-items:center; flex-wrap:wrap; }
  .pattern-i-actions .saved-msg { color:var(--text-dim); font-size:11px; font-family:var(--mono); }
  .pattern-i-actions .saved-msg.success { color:var(--green); }
  .pattern-i-actions select { background:var(--surface); border:1px solid var(--border); color:var(--text); font-size:12px; font-family:var(--mono); padding:6px 10px; border-radius:6px; outline:none; cursor:pointer; }
  .pattern-i-actions select:focus { border-color:var(--accent); }
  .connect-panel { background:var(--surface); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }
  .connect-panel > summary { cursor:pointer; list-style:none; outline:none; user-select:none; }
  .connect-panel > summary::marker { display:none; }
  .connect-panel > summary::before { content:'\25B8'; display:inline-block; margin-right:8px; color:var(--text-dim); transition:transform 0.15s; font-size:11px; }
  .connect-panel[open] > summary::before { transform:rotate(90deg); }
  .connect-body { margin-top:14px; padding-top:14px; border-top:1px solid var(--border); }
  .connect-intro { font-size:13px; color:var(--text-dim); line-height:1.5; margin-bottom:14px; }
  .connect-intro code { background:var(--surface-2); padding:1px 5px; border-radius:3px; font-size:12px; }
  .connect-step { margin-top:14px; }
  .connect-step-label { font-size:11px; font-weight:600; color:var(--text-bright); text-transform:uppercase; letter-spacing:0.4px; margin-bottom:6px; }
  .connect-code { background:var(--surface-2); border:1px solid var(--border); border-radius:6px; padding:10px 12px; font-family:var(--mono); font-size:12px; color:var(--text); line-height:1.5; overflow-x:auto; white-space:pre; margin:0 0 6px 0; }
  .connect-copy { background:var(--surface-2); border:1px solid var(--border); color:var(--text-dim); font-size:11px; font-family:var(--mono); padding:4px 10px; border-radius:5px; cursor:pointer; }
  .connect-copy:hover { color:var(--accent); border-color:var(--accent); }
  .connect-copy-status { font-size:11px; color:var(--green); font-family:var(--mono); margin-left:8px; }
  .connect-paths { margin-top:18px; padding-top:14px; border-top:1px dashed var(--border); }
  .connect-paths ul { margin:6px 0 0 0; padding-left:18px; }
  .connect-paths li { font-size:12px; color:var(--text-dim); line-height:1.7; }
  .connect-paths li code { background:var(--surface-2); padding:1px 5px; border-radius:3px; font-size:11px; }
  /* Visual peer-break: solid accent rule + extra breathing room so the
     local-agent path doesn't read as "more text" but as a sibling choice
     to the Connect-an-agent block above. The h3 INSIDE this section
     intentionally uses default browser h3 styling (same as the
     <summary><h3>Connect an agent:</h3></summary> above) so both headers
     have equal visual weight when the panel is expanded. */
  .connect-local-section { margin-top:26px; padding-top:20px; border-top:2px solid var(--accent); }
  .connect-close-row { display:flex; justify-content:flex-end; margin-top:22px; padding-top:14px; border-top:1px dashed var(--border); }
  .connect-close-btn { background:var(--surface-2); border:1px solid var(--border); color:var(--text-dim); font-size:11px; font-family:var(--mono); padding:5px 14px; border-radius:5px; cursor:pointer; user-select:none; }
  .connect-close-btn:hover { color:var(--accent); border-color:var(--accent); }
  .connect-local-header { display:block; margin:0 0 8px 0; color:var(--text-bright); }
  .connect-local-header .small { font-weight:400; text-transform:none; letter-spacing:0; color:var(--text-dim); margin-left:8px; font-size:13px; }
  .connect-local-intro { font-size:13px; color:var(--text-dim); line-height:1.55; margin:8px 0 14px 0; }
  .connect-local-intro strong { color:var(--text-bright); }
  .connect-local-intro code { background:var(--surface-2); padding:1px 5px; border-radius:3px; font-size:12px; }
  .connect-local-note { font-size:11px; color:var(--text-dim); margin:6px 0 0 0; line-height:1.5; }
  .connect-local-note code { background:var(--surface-2); padding:1px 4px; border-radius:3px; font-size:10px; }
  .connect-link { color:var(--accent); text-decoration:none; border-bottom:1px dotted var(--accent); }
  .connect-link:hover { border-bottom-style:solid; }
  .connect-download-btn { display:inline-flex; align-items:center; gap:8px; padding:8px 14px; background:var(--accent-glow); border:1px solid var(--accent); color:var(--accent); border-radius:6px; font-family:var(--mono); font-size:12px; text-decoration:none; transition:all 0.2s; }
  .connect-download-btn:hover { background:var(--accent); color:#fff; }
  .connect-download-btn span { font-weight:700; }
  .dispatch-editor textarea { width:100%; background:var(--surface); border:1px solid var(--border); color:var(--text); font-size:13px; font-family:var(--mono); padding:12px 14px; border-radius:10px; resize:vertical; min-height:96px; outline:none; transition:border-color 0.2s; line-height:1.5; }
  .dispatch-editor textarea:focus { border-color:var(--accent); }
  .dispatch-actions { display:flex; gap:8px; margin-top:8px; align-items:center; }
  .dispatch-actions .saved-msg { color:var(--text-dim); font-size:11px; font-family:var(--mono); }
  .dispatch-actions .saved-msg.success { color:var(--green); }
  .activity-feed { display:flex; flex-direction:column; gap:6px; max-height:480px; overflow-y:auto; padding-right:4px; }
  .activity-row { display:flex; gap:12px; padding:10px 12px; background:var(--surface); border:1px solid var(--border); border-radius:8px; align-items:flex-start; }
  .activity-row .ts { font-size:10px; color:var(--text-dim); font-family:var(--mono); white-space:nowrap; min-width:120px; padding-top:2px; }
  .activity-row .body { flex:1; min-width:0; }
  .activity-row .body .summary { font-size:13px; color:var(--text); margin-bottom:2px; }
  .activity-row .body .preview { font-size:11px; color:var(--text-dim); font-family:var(--mono); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .activity-row .type { font-size:10px; font-weight:700; padding:2px 6px; border-radius:3px; font-family:var(--mono); text-transform:uppercase; letter-spacing:0.3px; flex-shrink:0; }
  .activity-row .type.imprint        { background:var(--accent-glow); color:var(--accent); }
  .activity-row .type.mount          { background:var(--green-glow); color:var(--green); }
  .activity-row .type.pattern_i_update { background:#a855f720; color:#a855f7; }
  .activity-row .type.pattern_update { background:#a855f720; color:#a855f7; }
  .activity-row .type.copy_in        { background:#06b6d420; color:#06b6d4; }
  .activity-row .type.create         { background:#eab30820; color:var(--amber); }
  .activity-row .type.settings_update{ background:var(--surface-2); color:var(--text-dim); }
  .activity-row .type.dispatch       { background:#3b82f620; color:#3b82f6; }
  /* Patterns browser — content view of the Mempack's stored passages. */
  .patterns-controls { display:flex; gap:8px; align-items:center; margin-bottom:12px; flex-wrap:wrap; }
  .patterns-search { flex:1; min-width:200px; background:var(--surface); border:1px solid var(--border); color:var(--text); font-size:12px; padding:8px 12px; border-radius:8px; outline:none; font-family:var(--mono); }
  .patterns-search:focus { border-color:var(--accent); }
  .patterns-tag-filter { background:var(--surface); border:1px solid var(--border); color:var(--text); font-size:12px; font-family:var(--mono); padding:7px 10px; border-radius:6px; outline:none; cursor:pointer; }
  .patterns-tag-filter:focus { border-color:var(--accent); }
  .patterns-count { font-size:11px; color:var(--text-dim); font-family:var(--mono); }
  .patterns-list { display:flex; flex-direction:column; gap:6px; max-height:560px; overflow-y:auto; padding-right:4px; }
  .pattern-row { background:var(--surface); border:1px solid var(--border); border-radius:8px; transition:border-color 0.15s; }
  .pattern-row:hover { border-color:var(--border-hover); }
  .pattern-row.open { border-color:var(--accent); }
  .pattern-header { display:flex; gap:10px; align-items:center; padding:10px 12px; cursor:pointer; user-select:none; }
  .pattern-header .pattern-idx { font-family:var(--mono); font-size:11px; color:var(--text-dim); flex-shrink:0; }
  .pattern-header .pattern-tags { display:flex; gap:4px; flex-wrap:wrap; flex:1; min-width:0; }
  .pattern-tag-chip { font-family:var(--mono); font-size:10px; font-weight:700; padding:2px 6px; border-radius:3px; text-transform:uppercase; letter-spacing:0.3px; background:var(--surface-2); color:var(--text-dim); }
  .pattern-tag-chip.tag-FINDING       { background:var(--accent-glow); color:var(--accent); }
  .pattern-tag-chip.tag-SUMMARY       { background:var(--green-glow); color:var(--green); }
  .pattern-tag-chip.tag-DISPATCH      { background:#3b82f620; color:#3b82f6; }
  .pattern-tag-chip.tag-TASK          { background:#3b82f620; color:#3b82f6; }
  .pattern-tag-chip.tag-METHOD        { background:#eab30820; color:var(--amber); }
  .pattern-tag-chip.tag-EVIDENCE      { background:#06b6d420; color:#06b6d4; }
  .pattern-tag-chip.tag-OPEN_QUESTION { background:#eab30820; color:var(--amber); }
  .pattern-tag-chip.tag-DEAD_END      { background:var(--surface-2); color:var(--text-dim); text-decoration:line-through; }
  .pattern-tag-chip.tag-ACTIVE        { background:#a855f720; color:#a855f7; }
  .pattern-header .pattern-length { font-family:var(--mono); font-size:10px; color:var(--text-dim); flex-shrink:0; }
  .pattern-header .pattern-ts { font-family:var(--mono); font-size:10px; color:var(--text-dim); flex-shrink:0; opacity:0.75; }
  .pattern-header .pattern-caret { color:var(--text-dim); font-size:11px; transition:transform 0.15s; flex-shrink:0; }
  .pattern-row.open .pattern-caret { transform:rotate(90deg); }
  .pattern-preview { padding:0 12px 10px 12px; font-family:var(--mono); font-size:11px; color:var(--text-dim); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .pattern-row.open .pattern-preview { display:none; }
  .pattern-body { display:none; padding:10px 12px 12px 12px; border-top:1px solid var(--border); }
  .pattern-row.open .pattern-body { display:block; }
  .pattern-text { background:var(--surface-2); border:1px solid var(--border); border-radius:6px; padding:12px; font-family:var(--mono); font-size:12px; color:var(--text); line-height:1.5; white-space:pre-wrap; word-break:break-word; max-height:400px; overflow-y:auto; margin:0; }
  .pattern-actions { display:flex; gap:6px; margin-top:8px; align-items:center; flex-wrap:wrap; }
  .pattern-copy-btn { font-size:11px; font-family:var(--mono); padding:4px 10px; border-radius:5px; background:var(--surface); border:1px solid var(--border); color:var(--text-dim); cursor:pointer; }
  .pattern-copy-btn:hover { color:var(--accent); border-color:var(--accent); }
  .pattern-copy-btn.copied { color:var(--green); border-color:var(--green); }
  .pattern-actions-sep { color:var(--text-dim); opacity:0.5; }
  .pattern-actions-label { font-size:10px; color:var(--text-dim); font-family:var(--mono); }
  .pattern-row-dl-btn { font-size:10px; padding:3px 8px; }
  .pattern-download-row-status { font-size:10px; color:var(--text-dim); font-family:var(--mono); margin-left:4px; }
  .pattern-download-row-status.success { color:var(--green); }
  .pattern-download-row-status.error   { color:#ef4444; }
  .patterns-pagination { display:flex; justify-content:center; margin-top:10px; }
  .patterns-pagination button { font-size:12px; font-family:var(--mono); padding:6px 16px; border-radius:6px; background:var(--surface); border:1px solid var(--border); color:var(--text-dim); cursor:pointer; }
  .patterns-pagination button:hover { color:var(--accent); border-color:var(--accent); }
  .patterns-download { display:flex; align-items:center; gap:6px; margin-top:14px; padding-top:12px; border-top:1px dashed var(--border); flex-wrap:wrap; }
  .patterns-download-label { font-size:11px; color:var(--text-dim); font-family:var(--mono); margin-right:4px; }
  .patterns-download-btn { font-size:11px; font-family:var(--mono); padding:5px 12px; border-radius:5px; background:var(--surface); border:1px solid var(--border); color:var(--text); cursor:pointer; transition:all 0.15s; }
  .patterns-download-btn:hover { color:var(--accent); border-color:var(--accent); background:var(--surface-2); }
  .patterns-download-btn:disabled { opacity:0.5; cursor:wait; }
  .patterns-download-status { font-size:11px; color:var(--text-dim); font-family:var(--mono); margin-left:6px; }
  .patterns-download-status.success { color:var(--green); }
  .patterns-download-status.error   { color:#ef4444; }
  /* "Previous version" expander on pattern_i_update / pattern_update rows. */
  .prev-version-toggle { display:inline-flex; align-items:center; gap:4px; background:transparent; border:1px solid var(--border); color:var(--text-dim); font-size:11px; font-family:var(--mono); padding:3px 8px; border-radius:4px; margin-top:6px; cursor:pointer; transition:all 0.15s; }
  .prev-version-toggle:hover { color:var(--accent); border-color:var(--accent); }
  .prev-version-toggle .caret { transition:transform 0.15s; }
  .prev-version-toggle.open .caret { transform:rotate(90deg); }
  .prev-version-block { display:none; margin-top:8px; }
  .prev-version-block.open { display:block; }
  .prev-version-text { padding:10px 12px; background:var(--surface-2); border:1px solid var(--border); border-radius:6px; font-family:var(--mono); font-size:11px; color:var(--text-dim); white-space:pre-wrap; word-break:break-word; max-height:320px; overflow-y:auto; margin:0; }
  .prev-version-truncated-note { display:block; font-size:10px; color:var(--amber); margin-bottom:6px; }
  .prev-version-actions { display:flex; gap:6px; margin-top:6px; }
  .prev-version-copy { font-size:10px; font-family:var(--mono); padding:3px 8px; border-radius:4px; background:var(--surface); border:1px solid var(--border); color:var(--text-dim); cursor:pointer; }
  .prev-version-copy:hover { color:var(--accent); border-color:var(--accent); }
  .prev-version-copy.copied { color:var(--green); border-color:var(--green); }
  .settings-row { display:flex; align-items:center; gap:10px; margin-bottom:10px; font-size:13px; color:var(--text); }
  .settings-row input[type=checkbox] { width:16px; height:16px; cursor:pointer; accent-color:var(--accent); }
  .settings-row label { cursor:pointer; }
  .settings-row .hint { font-size:11px; color:var(--text-dim); margin-left:8px; }
  .dash-empty { text-align:center; padding:40px 20px; color:var(--text-dim); font-size:13px; }
  .dash-empty .icon { font-size:36px; margin-bottom:8px; opacity:0.4; }
</style>
</head>
<body>
<div class="app">
  <div class="brand">
    <div class="brand-icon"><img src="{{ICON_DATA_URI}}" alt="Membot"></div>
    <div class="brand-text">
      <h1>Mem<span>bot</span></h1>
      <p>Brain Cartridge Memory System</p>
    </div>
    <button class="theme-toggle" id="themeBtn" onclick="toggleTheme()" title="Toggle light/dark">&#x2600;</button>
    <div class="status-bar" id="statusBar">
      <div class="status-dot" id="statusDot"></div>
      <span id="statusText">Connecting...</span>
    </div>
    <div class="auth-chip" id="authChip"><!-- populated by renderAuthChip() --></div>
  </div>
  <div class="view-tabs" role="tablist">
    <button class="view-tab active" data-view="search" onclick="setView('search')">Search</button>
    <button class="view-tab" data-view="mempack" onclick="setView('mempack')">Mempack</button>
  </div>
  <p class="intro" id="searchIntro"><strong>Self-contained semantic search without the LLM.</strong> Click a cart to mount it, then search with plain English &mdash; no generation, no hallucinations.</p>
  <div class="cart-bar" id="cartBar"><div class="cart-chip"><div class="name" style="color:var(--text-dim)">Loading...</div></div></div>
  <div class="search-box">
    <span class="search-icon">&#x1F50D;</span>
    <input type="text" id="searchInput" placeholder="Search your memory..." onkeydown="if(event.key==='Enter')doSearch()">
    <button onclick="doSearch()">Search</button>
  </div>
  <div class="search-meta" id="searchMeta"></div>
  <div class="loading" id="loadingEl"><div class="spinner"></div> Searching...</div>
  <div class="results" id="resultsEl">
    <!-- Server-rendered first paint. Every visitor now starts with NO cart, so this
         must not invite a search; loadCartridges() replaces it via emptyStateHTML()
         once it knows the session's actual mount state. -->
    <div class="empty-state"><div class="icon">&#x1F4DA;</div><p>Pick a cartridge to explore</p><div class="hint" style="font-size:12px;margin-top:8px">Choose one from the bar above. It loads into <strong>your session only</strong> &mdash; nothing you mount changes what anyone else sees.</div></div>
  </div>
  <div class="passage-overlay" id="passageOverlay" onclick="if(event.target===this)closePassage()">
    <div class="passage-modal">
      <div class="passage-modal-header">
        <div><span class="modal-rank" id="modalRank"></span><span class="modal-score" id="modalScore"></span></div>
        <button class="modal-close" onclick="closePassage()" title="Close">&#x2715;</button>
      </div>
      <div class="passage-modal-body"><div class="passage-text" id="modalText"></div></div>
      <div class="passage-modal-cta" id="modalCta" style="display:none"></div>
      <div class="passage-modal-source" id="modalSource" style="display:none"></div>
      <div class="passage-modal-footer">
        <button class="passage-nav-btn" id="btnPrev" title="Previous chunk (when metadata wired)">&#x25C0; Prev</button>
        <button class="passage-nav-btn" id="btnNext" title="Next chunk (when metadata wired)">Next &#x25B6;</button>
      </div>
    </div>
  </div>
  <div class="store-section" id="storeSection">
    <h2>Store a Memory</h2>
    <div class="store-box">
      <textarea id="storeContent" placeholder="Paste or type content to store..." rows="4"></textarea>
      <div class="store-row">
        <input type="text" id="storeTags" placeholder="Tags (optional): ARCHITECTURE, JOURNAL, ...">
        <button onclick="doStore()">Store</button>
      </div>
    </div>
  </div>
  <div id="mempackView" style="display:none">
    <p class="intro"><strong>Mempack &mdash; portable per-agent memory.</strong> Each agent gets its own writable cart that travels with it. This dashboard is your home base for what your agent has been doing on your behalf.</p>
    <div class="dash-row" id="ownerRow">
      <div class="owner-display">
        <div class="owner-email-line">
          <span class="owner-email-key">Signed in as</span>
          <span class="owner-email" id="ownerEmailLabel">(detecting&hellip;)</span>
        </div>
        <input type="text" id="ownerUuid" class="uuid-input uuid-input--secondary" placeholder="UUID will appear once signed in" title="Internal owner UUID (used by the API)" readonly>
      </div>
      <button onclick="loadMempacks()">Reload</button>
      <button class="secondary" onclick="overrideOwner()" title="Override owner UUID (admin/debug)">Override</button>
    </div>
    <div id="mempackList" class="mempack-list"></div>
    <div id="mempackDetail" style="display:none">
      <div class="dash-section">
        <details class="connect-panel" id="connectPanel">
          <summary><h3 style="display:inline-block; margin:0;">Connect an agent: <span class="small">Mount this Mempack from Claude Desktop, Cursor, Claude Code, Windsurf, &hellip;</span></h3></summary>
          <div class="connect-body">
            <p class="connect-intro">Your dispatched tasks sit in this Mempack until an MCP-aware client mounts it. Drop the snippet below into your client's <code>mcp.json</code>, restart it, then ask the agent to mount your Mempack and check for dispatches.</p>
            <div class="connect-step">
              <div class="connect-step-label">1. Add this to your client's mcp.json</div>
              <pre class="connect-code" id="connectMcpJson"></pre>
              <button class="connect-copy" onclick="copyConnectSnippet('mcpJson')">Copy snippet</button>
              <span class="connect-copy-status" id="connectMcpJsonStatus"></span>
            </div>
            <div class="connect-step">
              <div class="connect-step-label">2. Restart your client, then prompt the agent</div>
              <pre class="connect-code" id="connectPrompt"></pre>
              <button class="connect-copy" onclick="copyConnectSnippet('prompt')">Copy prompt</button>
              <span class="connect-copy-status" id="connectPromptStatus"></span>
            </div>
            <div class="connect-paths">
              <div class="connect-step-label">Common config paths</div>
              <ul>
                <li><strong>Claude Desktop:</strong> <code>%APPDATA%\Claude\claude_desktop_config.json</code> (Win) / <code>~/Library/Application Support/Claude/claude_desktop_config.json</code> (Mac)</li>
                <li><strong>Cursor:</strong> <code>~/.cursor/mcp.json</code></li>
                <li><strong>Claude Code:</strong> <code>.mcp.json</code> (project) or <code>~/.claude/mcp.json</code> (global)</li>
                <li><strong>Windsurf:</strong> <code>~/.codeium/windsurf/mcp_config.json</code></li>
              </ul>
            </div>
            <div class="connect-local-section">
              <h3 class="connect-local-header">Or &mdash; Run a fully local agent: <span class="small">Bring your own Ollama model. No API key. No subscription. Just Python + Ollama.</span></h3>
              <p class="connect-local-intro">
                <strong>Mempack Local Agent</strong> is a small Python script that wires a local Ollama model
                to your Mempack via MCP. The script handles the tool-call loop end-to-end.
              </p>
              <div class="connect-step">
                <div class="connect-step-label">1. Install Ollama and pull a tool-capable model</div>
                <pre class="connect-code">ollama pull qwen2.5:14b   # or hermes3:8b, qwen2.5-coder:14b, llama3.1:8b
pip install requests truststore   # truststore only needed on Win w/ corporate AV</pre>
                <p class="connect-local-note">Download Ollama: <a href="https://ollama.com/download" target="_blank" rel="noopener" class="connect-link">ollama.com/download</a></p>
              </div>
              <div class="connect-step">
                <div class="connect-step-label">2. Download the Python harness</div>
                <a id="connectLocalDownload" class="connect-download-btn" href="#" download="mempack_local_agent.py">
                  <span>&darr;</span> mempack_local_agent.py
                </a>
                <span class="connect-local-note">~14 KB &middot; single file &middot; one dep (<code>requests</code>) + optional <code>truststore</code></span>
              </div>
              <div class="connect-step">
                <div class="connect-step-label">3. Run it with your owner_id baked in</div>
                <pre class="connect-code" id="connectLocalCommand"></pre>
                <button class="connect-copy" onclick="copyConnectSnippet('localCommand')">Copy command</button>
                <span class="connect-copy-status" id="connectLocalCommandStatus"></span>
              </div>
            </div>
            <div class="connect-close-row">
              <button type="button" class="connect-close-btn" onclick="document.getElementById('connectPanel').removeAttribute('open')">Close &#9650;</button>
            </div>
          </div>
        </details>
      </div>
      <div class="dash-section">
        <h3>Dispatch <span class="small">Queue a task for your agent</span></h3>
        <div class="dispatch-editor">
          <textarea id="dispatchText" placeholder="Describe a task. It's saved to your Mempack tagged DISPATCH; your agent surfaces it on mount and acks before starting work."></textarea>
          <div class="dispatch-actions">
            <button onclick="doDispatch()">Send Dispatch</button>
            <span class="saved-msg" id="dispatchStatus"></span>
          </div>
        </div>
      </div>
      <div class="dash-section">
        <h3>Pattern I &mdash; Behavior <span class="small" id="patternIMeta"></span></h3>
        <div class="pattern-i-editor">
          <textarea id="patternIText" placeholder="Pattern I bootstraps the agent on every mount. Write the agent's identity, behavior rules, learned preferences..."></textarea>
          <div class="pattern-i-actions">
            <button onclick="savePatternI()">Save Pattern I</button>
            <select id="templateSelect" onchange="onTemplatePick()" title="Load a Pattern I starter template">
              <option value="">Load template…</option>
            </select>
            <span class="saved-msg" id="patternIStatus"></span>
          </div>
        </div>
      </div>
      <div class="dash-section">
        <h3>Patterns <span class="small" id="patternsMeta">browse this Mempack&rsquo;s content</span></h3>
        <div class="patterns-controls">
          <input type="text" id="patternsSearchInput" placeholder="Filter by text&hellip;" class="patterns-search" oninput="onPatternsSearchInput()">
          <select id="patternsTagFilter" class="patterns-tag-filter" onchange="onPatternsTagChange()">
            <option value="">All tags</option>
            <option value="FINDING">FINDING</option>
            <option value="SUMMARY">SUMMARY</option>
            <option value="DISPATCH">DISPATCH</option>
            <option value="TASK">TASK</option>
            <option value="METHOD">METHOD</option>
            <option value="EVIDENCE">EVIDENCE</option>
            <option value="OPEN_QUESTION">OPEN_QUESTION</option>
            <option value="DEAD_END">DEAD_END</option>
            <option value="ACTIVE">ACTIVE</option>
          </select>
          <span class="patterns-count" id="patternsCount"></span>
        </div>
        <div id="patternsList" class="patterns-list"></div>
        <div class="patterns-pagination" id="patternsPagination" style="display:none">
          <button onclick="loadMorePatterns()">Load more</button>
        </div>
        <div class="patterns-download" id="patternsDownload" style="display:none">
          <span class="patterns-download-label">Download current view:</span>
          <button class="patterns-download-btn" onclick="downloadPatterns('md')">.md</button>
          <button class="patterns-download-btn" onclick="downloadPatterns('txt')">.txt</button>
          <button class="patterns-download-btn" onclick="downloadPatterns('docx')">.docx</button>
          <button class="patterns-download-btn" onclick="downloadPatterns('pdf')">.pdf</button>
          <span class="patterns-download-status" id="patternsDownloadStatus"></span>
        </div>
      </div>
      <div class="dash-section">
        <h3>Activity <span class="small" id="activityMeta">polling every 5s</span></h3>
        <div id="activityFeed" class="activity-feed"></div>
      </div>
      <div class="dash-section">
        <h3>Settings</h3>
        <div class="settings-row">
          <input type="checkbox" id="loggingToggle" onchange="toggleLogging(this.checked)">
          <label for="loggingToggle">Activity logging enabled</label>
          <span class="hint">When off, agent actions stop appearing in the feed.</span>
        </div>
      </div>
    </div>
  </div>
  <div class="app-footer">Membot &mdash; Neuromorphic memory for AI agents &mdash; <a href="https://github.com/project-you-apps/membot">GitHub</a></div>
</div>
<div class="toast" id="toastEl"></div>
<script>
const $=s=>document.querySelector(s);
let _mounted=null, _memories=0;
function applyReadOnly(ro){
  const ta=$('#storeContent'),btn=document.querySelector('.store-row button'),ti=$('#storeTags');
  if(ro){
    if(ta){ta.value='THIS SERVICE NOT YET AVAILABLE';ta.disabled=true;ta.style.opacity='0.5';}
    if(ti){ti.disabled=true;ti.style.opacity='0.5';}
    if(btn){btn.disabled=true;btn.style.opacity='0.5';btn.style.cursor='not-allowed';}
  }else{
    if(ta){ta.value='';ta.disabled=false;ta.style.opacity='1';}
    if(ti){ti.disabled=false;ti.style.opacity='1';}
    if(btn){btn.disabled=false;btn.style.opacity='1';btn.style.cursor='pointer';}
  }
}
const BASE=()=>{
  const loc=location.pathname.replace(/\\/app\\/?$/,'');
  return location.protocol==='file:'?'http://localhost:8000':location.origin+loc;
};
/* ---------------------------------------------------------------------------
 * PER-TAB ANONYMOUS SESSION  (Andy, 2026-10-17; first asked 2026-02-01)
 *
 * "any user that goes to the demo and messes with it is loading their own
 *  personal session. The demo state stays unchanged globally on the server."
 *
 * The server has supported per-session state for months -- mount_cartridge
 * takes a session_id and each session has its own mounted cartridge. The demo
 * page just never sent one, so every anonymous visitor collapsed into the
 * single "default" slot and could change what every other visitor saw.
 *
 * sessionStorage, NOT localStorage, and that is the whole point: sessionStorage
 * dies when the tab closes. That delivers Andy's 2026-08-12 ask -- "carts simply
 * unmount when access ends" -- with no heartbeat and no TTL machinery, because
 * the id is simply gone and the orphaned server session ages out on its own.
 *
 * Signed-in users are unaffected: the server prefers the JWT-derived
 * user_<uuid> slot and ignores this header.
 * ------------------------------------------------------------------------- */
const SID=(()=>{
  try{
    let s=sessionStorage.getItem('membot-sid');
    if(!s){
      s=(crypto&&crypto.randomUUID)?crypto.randomUUID()
        :String(Date.now())+'-'+Math.random().toString(36).slice(2);
      sessionStorage.setItem('membot-sid',s);
    }
    return s;
  }catch(_){
    /* private mode / storage blocked: fall back to a per-page-load id. Still
       isolates this visitor from others, just not across their own reloads. */
    return 'nostore-'+Math.random().toString(36).slice(2);
  }
})();
/* Every call to the server goes through here so the header cannot be forgotten
 * on a new endpoint -- the reason it is a wrapper and not 10 edited call sites. */
function jfetch(url,opts){
  opts=opts||{};
  opts.headers=Object.assign({},opts.headers||{},{'X-Membot-Session':SID});
  return fetch(url,opts);
}
async function checkStatus(){
  const dot=$('#statusDot'),txt=$('#statusText');
  try{
    const r=await jfetch(BASE()+'/api/status',{signal:AbortSignal.timeout(5000)});
    const d=await r.json();
    dot.className='status-dot connected';
    _mounted=d.cartridge; _memories=d.memories||0;
    txt.textContent=(_mounted||'No cart')+' ('+_memories.toLocaleString()+' memories)';
    applyReadOnly(d.read_only);
  }catch(e){ dot.className='status-dot error'; txt.textContent='Disconnected'; }
}
async function loadCartridges(){
  const bar=$('#cartBar');
  try{
    const [cr,sr]=await Promise.all([
      jfetch(BASE()+'/api/cartridges',{signal:AbortSignal.timeout(5000)}).then(r=>r.json()),
      jfetch(BASE()+'/api/status',{signal:AbortSignal.timeout(5000)}).then(r=>r.json())
    ]);
    _mounted=sr.cartridge; _memories=sr.memories||0;
    const dot=$('#statusDot'),txt=$('#statusText');
    dot.className='status-dot connected';
    txt.textContent=(_mounted||'No cart mounted')+(_mounted?' ('+_memories.toLocaleString()+' memories)':'');
    applyReadOnly(sr.read_only);
    applyMountGate();
    // Refresh the resting panel whenever mount state changes, but never clobber
    // results the visitor is reading: only while the panel IS a resting panel.
    const _res=$('#resultsEl');
    if(_res && _res.querySelector('.empty-state') && !_res.querySelector('.result-card')){
      _res.innerHTML=emptyStateHTML();
    }
    const carts=cr.cartridges||[];
    if(carts.length===0){bar.innerHTML='<div class="cart-chip"><div class="name" style="color:var(--text-dim)">No cartridges found</div></div>';return;}
    bar.innerHTML=carts.map(c=>{
      const active=_mounted&&c.name===_mounted;
      const cls='cart-chip'+(active?' active':'');
      const mem=active?' &middot; <span class="count">'+_memories.toLocaleString()+' memories</span>':'';
      return '<div class="'+cls+'" data-name="'+esc(c.name)+'"><div class="name">'+esc(c.name)+'</div><div class="meta">'+c.size_mb+' MB &middot; '+c.format.toUpperCase()+(c.has_brain?' &middot; GPU':'')+mem+'</div></div>';
    }).join('');
    bar.querySelectorAll('.cart-chip').forEach(el=>el.addEventListener('click',()=>mountCart(el.dataset.name)));
  }catch(e){bar.innerHTML='<div class="cart-chip"><div class="name" style="color:var(--red)">Connection failed</div></div>';}
}
// The resting panel, which depends on whether THIS session has a cart.
// ONE function because there were three copies of this markup and the no-cart case
// was wrong in all of them: the page invited a search that cannot succeed, and when
// the search came back empty it said "No results found" -- blaming the query for a
// cart that was never mounted. Carts are per-session now (2026-10-18), so "nothing
// mounted" is the state EVERY new visitor starts in, not an edge case.
function emptyStateHTML(){
  if(!_mounted){
    return '<div class="empty-state"><div class="icon">&#x1F4DA;</div>'
      + '<p>Pick a cartridge to explore</p>'
      + '<div class="hint" style="font-size:12px;margin-top:8px">'
      + 'Choose one from the bar above. It loads into <strong>your session only</strong> '
      + '&mdash; nothing you mount changes what anyone else sees.</div></div>';
  }
  return '<div class="empty-state"><div class="icon">&#x1F9E0;</div>'
    + '<p>Search ' + esc(_mounted) + '</p>'
    + '<div class="hint" style="font-size:12px;margin-top:8px">'
    + 'Type a query to find memories by meaning</div></div>';
}

// Keep the search box honest about whether it can do anything.
function applyMountGate(){
  const inp=$('#searchInput');
  if(!inp)return;
  if(_mounted){
    inp.disabled=false;
    inp.placeholder='Search '+_mounted+'…';
  }else{
    inp.disabled=true;
    inp.placeholder='Pick a cartridge above to start searching';
  }
}

async function mountCart(name){
  if(name===_mounted)return;
  $('#resultsEl').innerHTML=emptyStateHTML();
  $('#searchMeta').textContent=''; _lastResults=[]; _lastQuery='';
  const chips=document.querySelectorAll('.cart-chip');
  chips.forEach(c=>{if(c.dataset.name===name)c.classList.add('mounting');});
  toast('Mounting '+name+'...');
  try{
    const r=await jfetch(BASE()+'/api/mount',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name})});
    const d=await r.json();
    if(d.error){toast(d.error,'error');}
    else{toast('Mounted '+name,'success');}
    await loadCartridges();
  }catch(e){toast('Mount failed: '+e.message,'error');chips.forEach(c=>c.classList.remove('mounting'));}
}
var _lastResults=[], _lastQuery='';
async function doSearch(){
  const query=$('#searchInput').value.trim();
  if(!query)return;
  // The input is disabled with no cart, but the Search button and the Enter
  // handler can still fire. Guard here rather than relying on the input's state --
  // a disabled field is a hint to the user, not an enforcement point.
  if(!_mounted){
    $('#resultsEl').innerHTML=emptyStateHTML();
    toast('Pick a cartridge first','error');
    return;
  }
  _lastQuery=query;
  const el=$('#resultsEl'),loading=$('#loadingEl'),meta=$('#searchMeta');
  el.innerHTML=''; loading.className='loading active'; meta.textContent='';
  const t0=performance.now();
  try{
    const r=await jfetch(BASE()+'/api/search',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query,top_k:8})});
    const data=await r.json();
    const elapsed=Math.round(performance.now()-t0);
    loading.className='loading';
    var items=data.results;
    if(!items&&typeof data.result==='string'){
      items=[];
      var lines=data.result.split(/\\n\\n/);
      for(var li=0;li<lines.length;li++){
        var m=lines[li].match(/^#\\d+\\s+\\[([\\d.]+)\\]\\s+(.*)/s);
        if(m)items.push({score:parseFloat(m[1]),text:m[2],full_text:m[2],tags:''});
      }
    }
    _lastResults=items||[];
    console.log('[HIPPO] Search results:', JSON.stringify(items?.map(r=>({idx:r.index,prev:r.prev_idx,next:r.next_idx}))));
    const haystack=_memories?' of '+_memories.toLocaleString():'';
    if(!items||items.length===0){
      // ⛔ An empty result set has at least three causes and they are not the same
      // answer. "No results found" blamed the query for all of them -- including
      // the one where no cart was ever mounted, which is now every new visitor's
      // starting state, and including a server that refused the search under load.
      if(data.error){
        const busy=/busy/i.test(data.error);
        const nocart=/no cartridge/i.test(data.error);
        el.innerHTML='<div class="empty-state"><div class="icon">'
          + (nocart?'&#x1F4DA;':busy?'&#x23F3;':'&#x26A0;')+'</div><p>'
          + esc(nocart?'No cartridge mounted':busy?'Server is busy':'Search could not run')
          + '</p><div class="hint" style="font-size:12px;margin-top:8px">'
          + esc(nocart?'Pick one from the bar above — it loads into your session only.'
                      :data.error)+'</div></div>';
        meta.textContent=''; return;
      }
      el.innerHTML='<div class="empty-state"><div class="icon">&#x1F914;</div>'
        + '<p>No results found</p><div class="hint" style="font-size:12px;margin-top:8px">'
        + 'Nothing in '+esc(_mounted||'this cartridge')+' matched that query.</div></div>';
      meta.textContent='0 results'+haystack+' in '+elapsed+'ms'; return;
    }
    meta.textContent=items.length+haystack+' results in '+elapsed+'ms';
    el.innerHTML=items.map((item,i)=>{
      const text=esc(item.text||item.content||'');
      const score=item.score!=null?item.score.toFixed(4):'';
      const tags=item.tags?item.tags.split(',').map(t=>'<span class="tag">'+esc(t.trim())+'</span>').join(''):'';
      const provBits=[];
      if(item.source_db)provBits.push(esc(item.source_db));
      if(item.paper_id)provBits.push('id: '+esc(item.paper_id));
      const prov=provBits.length?'<span class="prov">'+provBits.join(' · ')+'</span>':'';
      return '<div class="result-card" data-idx="'+i+'"><div class="result-header"><span class="result-rank">#'+(i+1)+'</span>'+(score?'<span class="result-score">score: '+score+'</span>':'')+'</div><div class="result-text">'+highlight(linkify(text),query)+'</div>'+((tags||prov)?'<div class="result-footer">'+tags+prov+'</div>':'')+'</div>';
    }).join('');
    el.querySelectorAll('.result-card').forEach(c=>c.addEventListener('click',()=>openPassage(parseInt(c.dataset.idx))));
  }catch(e){ loading.className='loading'; el.innerHTML='<div class="empty-state"><div class="icon">&#x26A0;</div><p>Search failed</p><div style="font-size:12px;margin-top:8px">'+esc(e.message)+'</div></div>'; }
}
var _currentPassage=null;
function openPassage(resultIdx){
  if(resultIdx<0||resultIdx>=_lastResults.length)return;
  const item=_lastResults[resultIdx];
  console.log('[HIPPO] openPassage resultIdx='+resultIdx+' item.index='+item.index+' prev_idx='+item.prev_idx+' next_idx='+item.next_idx, item);
  _showPassage({index:item.index,full_text:item.full_text||item.text||'',prev_idx:item.prev_idx,next_idx:item.next_idx,score:item.score,rank:resultIdx+1,paper_id:item.paper_id,source_db:item.source_db});
}
function _showPassage(p){
  _currentPassage=p;
  $('#modalRank').textContent=p.rank?'#'+p.rank:'idx:'+p.index;
  $('#modalScore').textContent=p.score!=null?'score: '+p.score.toFixed(4):'';
  $('#modalText').innerHTML=highlight(linkify(esc(p.full_text)),_lastQuery);
  // Provenance state machine: split-cart preview (source_db, no paper_id) shows the
  // load CTA; loaded state (paper_id present) shows the source line; non-split shows
  // neither.
  const isSplit=!!p.source_db;
  const isLoaded=!!p.paper_id;
  const cta=$('#modalCta'),src=$('#modalSource');
  if(cta){
    if(isSplit&&!isLoaded){
      cta.innerHTML='<button class="modal-cta-btn" onclick="loadSource()">&#x1F4C2; Load full passage from '+esc(p.source_db)+' &rarr;</button>';
      cta.style.display='block';
    } else { cta.style.display='none'; cta.innerHTML=''; }
  }
  if(src){
    if(isLoaded){
      const bits=['source: '+p.source_db];
      if(p.paper_id)bits.push('id: '+p.paper_id);
      src.textContent=bits.join(' · ');
      src.style.display='block';
    } else { src.style.display='none'; }
  }
  const btnP=$('#btnPrev'),btnN=$('#btnNext');
  if(p.prev_idx!=null){btnP.className='passage-nav-btn enabled';btnP.onclick=()=>navigatePassage(p.prev_idx);}
  else{btnP.className='passage-nav-btn';btnP.onclick=null;}
  if(p.next_idx!=null){btnN.className='passage-nav-btn enabled';btnN.onclick=()=>navigatePassage(p.next_idx);}
  else{btnN.className='passage-nav-btn';btnN.onclick=null;}
  $('#passageOverlay').classList.add('open');
  document.addEventListener('keydown',_passageKeys);
}
async function loadSource(){
  if(!_currentPassage)return;
  const cta=$('#modalCta'),idx=_currentPassage.index;
  if(cta)cta.innerHTML='<span class="modal-cta-loading">Loading from source database&hellip;</span>';
  try{
    const r=await jfetch(BASE()+'/api/passage?idx='+idx);
    const data=await r.json();
    if(data.error){toast(data.error,'error');return;}
    const p=data.passage;
    _showPassage({index:p.index,full_text:p.full_text,prev_idx:p.prev_idx,next_idx:p.next_idx,score:_currentPassage.score,rank:_currentPassage.rank,source_db:p.source_db,paper_id:p.paper_id});
  }catch(e){
    toast('Source load failed: '+e.message,'error');
    if(cta)cta.innerHTML='<button class="modal-cta-btn" onclick="loadSource()">Retry</button>';
  }
}
async function navigatePassage(idx){
  try{
    const r=await jfetch(BASE()+'/api/passage?idx='+idx);
    const data=await r.json();
    if(data.error){toast(data.error,'error');return;}
    const p=data.passage;
    _showPassage({index:p.index,full_text:p.full_text,prev_idx:p.prev_idx,next_idx:p.next_idx,score:null,rank:null,source_db:p.source_db,paper_id:p.paper_id});
  }catch(e){toast('Navigation failed: '+e.message,'error');}
}
function closePassage(){
  $('#passageOverlay').classList.remove('open');
  _currentPassage=null;
  document.removeEventListener('keydown',_passageKeys);
}
function _passageKeys(e){
  if(e.key==='Escape')closePassage();
  if(e.key==='ArrowLeft'&&_currentPassage&&_currentPassage.prev_idx!=null)navigatePassage(_currentPassage.prev_idx);
  if(e.key==='ArrowRight'&&_currentPassage&&_currentPassage.next_idx!=null)navigatePassage(_currentPassage.next_idx);
}
async function doStore(){
  const content=$('#storeContent').value.trim();
  const tags=$('#storeTags').value.trim();
  if(!content){toast('Enter content to store','error');return;}
  try{
    const r=await jfetch(BASE()+'/api/store',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({content,tags})});
    const data=await r.json();
    if(data.error){toast(data.error,'error');}
    else{toast('Memory stored','success');$('#storeContent').value='';$('#storeTags').value='';checkStatus();}
  }catch(e){toast('Store failed: '+e.message,'error');}
}
function esc(s){const d=document.createElement('div');d.textContent=s;return d.innerHTML;}
const _STOP=new Set(['the','and','are','was','were','for','that','this','with','from','not','but','has','had','have','does','did','will','can','its','who','what','how','why','about','tell','you','your','some','than','them','then','they','been','more','also','into','would','could','should','just','like','very','much','many','only','other','over','such','after','before','between','through','where','when','which','while','each','there','their','these','those','being','because','during','both','same','own','most','well','way','all','out','one','two','may']);
function highlight(html,query){
  if(!query)return html;
  const words=query.split(/\\s+/).filter(w=>w.length>2&&!_STOP.has(w.toLowerCase()));
  let r=html;
  // Negative lookahead (?![^<]*>) skips matches inside open tags / attribute values
  // (e.g. inside href="https://arxiv.org") so URL hrefs don't break.
  for(const w of words){const re=new RegExp('('+w.replace(/[.*+?^${}()|[\\]\\\\]/g,'\\\\$&')+')(?![^<]*>)','gi');r=r.replace(re,'<mark>$1</mark>');}
  return r;
}
function linkify(escapedText){
  // Wrap http(s) URLs in clickable links. Input must already be HTML-escaped.
  return escapedText.replace(/(https?:\\/\\/[^\\s<]+?)([.,;:!?)\\]]?(?=\\s|$|<))/g,'<a href="$1" target="_blank" rel="noopener noreferrer">$1</a>$2');
}
function toast(msg,type='success'){
  const el=$('#toastEl');el.textContent=msg;el.className='toast '+type+' show';
  setTimeout(()=>el.className='toast',3000);
}
function toggleTheme(){
  const html=document.documentElement;
  const next=html.getAttribute('data-theme')==='light'?'dark':'light';
  html.setAttribute('data-theme',next);
  $('#themeBtn').innerHTML=next==='light'?'&#x1F319;':'&#x2600;';
  localStorage.setItem('membot-theme',next);
}
(function(){const s=localStorage.getItem('membot-theme');if(s==='light'){document.documentElement.setAttribute('data-theme','light');setTimeout(()=>$('#themeBtn').innerHTML='&#x1F319;',0);}})();
loadCartridges();

/* =========================================================
 * Mempack Dashboard
 *   - View toggle (Search vs Mempack)
 *   - Owner UUID persistence in localStorage
 *   - Mempack list + selection
 *   - Pattern I editor (POST /api/mempack/<id>/pattern-i)
 *   - Activity feed (GET /api/mempack/<id>/activity, polling)
 *   - Settings toggle (PATCH /api/mempack/<id>)
 * ========================================================= */
const _SEARCH_VIEW_IDS = ['searchIntro','cartBar','storeSection'];
const _SEARCH_VIEW_SELECTORS = ['.search-box','.search-meta','#loadingEl','#resultsEl'];
let _currentMempack = null;     // currently selected mempack row
let _activitySinceTs = null;    // pagination cursor for delta polling
let _activityPollHandle = null; // setInterval handle
const _ACTIVITY_POLL_MS = 5000;

async function setView(name){
  const tabs = document.querySelectorAll('.view-tab');
  tabs.forEach(t => t.classList.toggle('active', t.dataset.view === name));
  const showSearch = (name === 'search');
  const showMempack = (name === 'mempack');
  _SEARCH_VIEW_IDS.forEach(id => { const el = document.getElementById(id); if(el) el.style.display = showSearch ? '' : 'none'; });
  _SEARCH_VIEW_SELECTORS.forEach(sel => { const el = document.querySelector(sel); if(el) el.style.display = showSearch ? '' : 'none'; });
  const mv = document.getElementById('mempackView'); if(mv) mv.style.display = showMempack ? '' : 'none';
  if (showMempack) {
    // Server-side identity check — Supabase cookies are HttpOnly so JS can't
    // read them, but they're auto-sent with same-origin fetches. /api/whoami
    // reads them server-side and tells us who's signed in.
    const detected = await detectSupabaseUser();
    const override = localStorage.getItem('membot-owner-override');
    const uuid = override || detected;
    if (uuid && $('#ownerUuid').value !== uuid) {
      $('#ownerUuid').value = uuid;
      loadMempacks();
    } else if (!uuid) {
      $('#ownerUuid').placeholder = 'No Supabase session detected. Sign in at project-you.app or use Override.';
      $('#mempackList').innerHTML = '<div class="dash-empty"><div class="icon">&#x1F511;</div>No Supabase session in this browser.<br><small>Sign in at <a href="https://project-you.app/" style="color:var(--accent)">project-you.app</a> first, then return.</small></div>';
    }
    loadTemplates();  // populates the Pattern I template dropdown (cached)
    if (_currentMempack) startActivityPoll();
  } else {
    stopActivityPoll();
  }
  localStorage.setItem('membot-active-view', name);
}

/* Identify the signed-in user via the server, since Supabase cookies are
 * HttpOnly and not readable from document.cookie. The cookie IS sent with
 * every same-origin fetch automatically, so /api/whoami can read it
 * server-side and tell us the user_id + email + avatar + name.
 *
 * getWhoami() returns the full {signed_in, user_id, email, full_name,
 * avatar_url} object; detectSupabaseUser() is a back-compat wrapper that
 * returns just the user_id string (or null) for callers that haven't been
 * upgraded yet.
 */
let _whoamiCache = { ts: 0, whoami: null };
const _WHOAMI_CACHE_MS = 3000;
async function getWhoami(){
  const now = Date.now();
  if (now - _whoamiCache.ts < _WHOAMI_CACHE_MS) return _whoamiCache.whoami;
  try {
    const r = await jfetch(BASE() +'/api/whoami', { credentials: 'same-origin' });
    const d = await r.json();
    _whoamiCache = { ts: now, whoami: d };
    if (!d || !d.user_id) console.warn('[membot] getWhoami: server reports no signed-in user (cookie missing or invalid JWT)');
    return d;
  } catch(e) {
    console.warn('[membot] getWhoami /api/whoami failed:', e);
    return null;
  }
}
async function detectSupabaseUser(){
  const w = await getWhoami();
  return w && w.user_id ? w.user_id : null;
}

/* =========================================================
 * Auth chip (Option D — sign-in via popup to /vps/app)
 *   - Signed out: "Sign in" button → opens a popup to project-you.app
 *   - Signed in:  avatar (or initial) → dropdown with email + Profile (soon) + Sign out
 *   - Popup-open mode polls /api/whoami fast (every 2s); reverts to slow poll on close
 * ========================================================= */
let _authMenuOpen = false;
let _signinPopupRef = null;
let _signinPopupPoll = null;

function renderOwnerEmailLabel(whoami){
  // Updates the "Signed in as <email>" label at the top of the Mempack tab.
  // Falls through to "Anonymous" italic when no session is detected.
  const el = document.getElementById('ownerEmailLabel');
  if (!el) return;
  if (whoami && whoami.signed_in) {
    el.textContent = whoami.email || whoami.full_name || (whoami.user_id ? whoami.user_id.slice(0, 8) : 'Signed in');
    el.classList.remove('anonymous');
  } else {
    el.textContent = 'Anonymous';
    el.classList.add('anonymous');
  }
}

function renderAuthChip(whoami){
  // Side-effect: also refresh the owner-email label since both surfaces are
  // informed by the same whoami payload.
  renderOwnerEmailLabel(whoami);
  const chip = document.getElementById('authChip');
  if (!chip) return;
  const signedIn = whoami && whoami.signed_in;
  if (!signedIn) {
    chip.innerHTML =
      '<button class="auth-signin-btn" onclick="doSignIn()" title="Sign in to access your Mempack">'
      + '<span>&#x1F511;</span> Sign in'
      + '</button>';
    _authMenuOpen = false;
    return;
  }
  const email = whoami.email || '(no email)';
  const name = whoami.full_name || email;
  const avatar = whoami.avatar_url;
  const initial = (whoami.email && whoami.email[0] ? whoami.email[0] : (whoami.user_id || '?')[0]).toUpperCase();
  const avatarHtml = avatar
    ? '<img src="' + esc(avatar) + '" alt="">'
    : '<span class="auth-initial">' + esc(initial) + '</span>';
  const menuHtml = _authMenuOpen
    ? ('<div class="auth-menu" id="authMenu">'
      +   '<div class="auth-menu-header">'
      +     '<div class="label">Signed in as</div>'
      +     '<div class="email" title="' + esc(name) + '">' + esc(email) + '</div>'
      +   '</div>'
      +   '<button class="auth-menu-item disabled" onclick="event.stopPropagation()">'
      +     '<span>&#x1F464;</span> Profile <span class="soon-badge">soon</span>'
      +   '</button>'
      +   '<button class="auth-menu-item danger" onclick="doSignOut()">'
      +     '<span>&#x21AA;</span> Sign out'
      +   '</button>'
      + '</div>')
    : '';
  chip.innerHTML =
    '<button class="auth-avatar-btn" onclick="toggleAuthMenu(event)" title="' + esc(name) + '">'
    + avatarHtml
    + '</button>'
    + menuHtml;
}

async function refreshAuthChip(){
  // Bypass cache so we see current state
  _whoamiCache = { ts: 0, whoami: null };
  const w = await getWhoami();
  renderAuthChip(w);
  return w;
}

function toggleAuthMenu(ev){
  if (ev) ev.stopPropagation();
  _authMenuOpen = !_authMenuOpen;
  // Re-render with cached state; no network round-trip
  renderAuthChip(_whoamiCache.whoami);
}

// Close menu on outside click
document.addEventListener('mousedown', (ev) => {
  if (!_authMenuOpen) return;
  const chip = document.getElementById('authChip');
  if (chip && !chip.contains(ev.target)) {
    _authMenuOpen = false;
    renderAuthChip(_whoamiCache.whoami);
  }
});

function doSignIn(){
  // Stamp APP_ID so the central auth router (project-you.app/) lands the user
  // back at /membot/app/ after sign-in completes inside VPS's modal.
  try { localStorage.setItem('auth_return_app', 'membot'); } catch(_) {}

  const url = 'https://project-you.app/vps/app/';
  const w = 480;
  const h = 720;
  const left = (screen.width  - w) / 2;
  const top  = (screen.height - h) / 2;
  const features = [
    'width=' + w, 'height=' + h,
    'left=' + left, 'top=' + top,
    'resizable=yes', 'scrollbars=yes', 'status=no', 'toolbar=no', 'menubar=no',
  ].join(',');
  _signinPopupRef = window.open(url, 'membot-signin', features);
  if (!_signinPopupRef) {
    toast('Popup blocked — allow popups for project-you.app, or sign in at project-you.app/vps/app and come back', 'error');
    return;
  }
  _signinPopupRef.focus();

  // While the popup is open, poll /api/whoami every 2s. When the cookie
  // shows signed-in, update the chip and stop. When the popup closes (with
  // or without success), do one more refresh and stop.
  if (_signinPopupPoll) clearInterval(_signinPopupPoll);
  let ticks = 0;
  _signinPopupPoll = setInterval(async () => {
    ticks += 1;
    const popupClosed = !_signinPopupRef || _signinPopupRef.closed;
    const w = await refreshAuthChip();
    const signedIn = w && w.signed_in;
    if (signedIn) {
      // Got auth — close popup if still open, stop polling, refresh dependent UI
      if (_signinPopupRef && !_signinPopupRef.closed) {
        try { _signinPopupRef.close(); } catch(_) {}
      }
      clearInterval(_signinPopupPoll);
      _signinPopupPoll = null;
      _signinPopupRef = null;
      toast('Signed in as ' + (w.email || 'user'), 'success');
      // Kick the cookie watcher so Mempack tab re-loads under the new user
      _userWatchTick();
    } else if (popupClosed) {
      clearInterval(_signinPopupPoll);
      _signinPopupPoll = null;
      _signinPopupRef = null;
    } else if (ticks > 300) {
      // 10-minute hard cap — give up polling even if popup still open
      clearInterval(_signinPopupPoll);
      _signinPopupPoll = null;
    }
  }, 2000);
}

async function doSignOut(){
  _authMenuOpen = false;
  try {
    const r = await jfetch(BASE() +'/api/auth/signout', {
      method: 'POST', credentials: 'same-origin',
    });
    const d = await r.json();
    if (d.status !== 'ok') { toast('Sign out failed: ' + (d.error || 'unknown'), 'error'); return; }
    toast('Signed out (' + (d.count || 0) + ' cookies cleared)', 'success');
  } catch(e) {
    toast('Sign out failed: ' + e.message, 'error');
    return;
  }
  // Refresh chip + cookie watcher (which will clear the Mempack tab)
  await refreshAuthChip();
  _userWatchTick();
}

// Initial chip render at page load (before first _userWatchTick)
refreshAuthChip();

function overrideOwner(){
  const current = $('#ownerUuid').value;
  const next = prompt('Override owner UUID (admin/debug). Leave blank to clear:', current || '');
  if (next === null) return;  // cancel
  if (next.trim() === '') {
    localStorage.removeItem('membot-owner-override');
    toast('Override cleared — using detected session', 'success');
  } else {
    if (!/^[a-fA-F0-9]{8}-[a-fA-F0-9]{4}-[a-fA-F0-9]{4}-[a-fA-F0-9]{4}-[a-fA-F0-9]{12}$/.test(next.trim())) {
      toast('Not a UUID', 'error'); return;
    }
    localStorage.setItem('membot-owner-override', next.trim());
    toast('Override set — reloading', 'success');
  }
  $('#ownerUuid').value = '';
  setView('mempack');  // re-detect with new override
}

function fmtBytes(n){
  if (n == null) return '?';
  if (n < 1024) return n + ' B';
  if (n < 1024*1024) return (n/1024).toFixed(1) + ' KB';
  return (n/(1024*1024)).toFixed(2) + ' MB';
}
function fmtTs(iso){
  if (!iso) return '';
  try {
    const d = new Date(iso);
    const pad = n => String(n).padStart(2,'0');
    return d.getFullYear() + '-' + pad(d.getMonth()+1) + '-' + pad(d.getDate())
         + ' ' + pad(d.getHours()) + ':' + pad(d.getMinutes()) + ':' + pad(d.getSeconds());
  } catch(e) { return iso; }
}

async function loadMempacks(){
  const uuid = ($('#ownerUuid').value || '').trim();
  const list = $('#mempackList');
  if (!uuid) { list.innerHTML = '<div class="dash-empty"><div class="icon">&#x1F511;</div>No Supabase session detected. Sign in at <a href="https://project-you.app/" style="color:var(--accent)">project-you.app</a>.</div>'; return; }
  if (!/^[a-fA-F0-9]{8}-[a-fA-F0-9]{4}-[a-fA-F0-9]{4}-[a-fA-F0-9]{4}-[a-fA-F0-9]{12}$/.test(uuid)) {
    toast('Detected value is not a UUID', 'error'); return;
  }
  list.innerHTML = '<div class="dash-empty"><div class="spinner"></div> Loading Mempacks...</div>';
  try {
    const r = await jfetch(BASE() +'/api/mempacks?owner_id=' + encodeURIComponent(uuid));
    const d = await r.json();
    if (d.error || d.status === 'error') { list.innerHTML = '<div class="dash-empty"><div class="icon">&#x26A0;</div>' + esc(d.error || 'Load failed') + '</div>'; return; }
    const items = d.mempacks || [];
    if (items.length === 0) {
      list.innerHTML = '<div class="dash-empty"><div class="icon">&#x1F5C3;</div>No Mempacks yet for this user.</div>';
      return;
    }
    list.innerHTML = items.map(mp => {
      const sizeMb = (mp.size_bytes || 0) / (1024*1024);
      const capMb = 10;  // free-tier cap from migration 002 trigger
      const pct = Math.min(100, (sizeMb / capMb) * 100);
      const fillCls = pct > 90 ? 'full' : (pct > 70 ? 'warn' : '');
      const statusCls = mp.storage_status === 'ready' ? 'ready' : 'pending';
      return '<div class="mempack-card" data-id="' + esc(mp.id) + '">'
        + '<div class="name">' + esc(mp.name) + '</div>'
        + '<div class="meta">'
        +   '<span class="pill ' + statusCls + '">' + esc(mp.storage_status || 'unknown') + '</span>'
        +   '<span class="pill">' + (mp.pattern_count || 0) + ' patterns</span>'
        +   '<span class="pill">' + fmtBytes(mp.size_bytes) + ' / ' + capMb + ' MB</span>'
        + '</div>'
        + '<div class="quota-bar"><div class="quota-fill ' + fillCls + '" style="width:' + pct.toFixed(1) + '%"></div></div>'
        + '<div class="quota-label">' + pct.toFixed(1) + '% of ' + capMb + ' MB used</div>'
        + '</div>';
    }).join('');
    list.querySelectorAll('.mempack-card').forEach(el => {
      el.addEventListener('click', () => selectMempack(el.dataset.id, items));
    });
    if (d.auto_provisioned) toast('Provisioned starter Mempack ("primary")', 'success');
    // Auto-select if exactly one (common case after lazy-provision)
    if (items.length === 1) selectMempack(items[0].id, items);
  } catch(e) {
    list.innerHTML = '<div class="dash-empty"><div class="icon">&#x26A0;</div>' + esc(e.message) + '</div>';
  }
}

function selectMempack(id, items){
  const mp = (items || []).find(m => m.id === id);
  if (!mp) { toast('Mempack ' + id + ' not in list', 'error'); return; }
  _currentMempack = mp;
  _activitySinceTs = null;
  document.querySelectorAll('.mempack-card').forEach(c => c.classList.toggle('active', c.dataset.id === id));
  $('#mempackDetail').style.display = '';
  // Connect-an-agent snippets (owner_id + name baked in)
  populateConnectPanel(mp);
  // Pattern I
  $('#patternIText').value = mp.pattern_i_text || '';
  $('#patternIMeta').textContent = mp.pattern_count + ' patterns total · idx=1 reserved';
  $('#patternIStatus').textContent = '';
  $('#patternIStatus').className = 'saved-msg';
  // Settings
  $('#loggingToggle').checked = mp.activity_logging_enabled !== false;
  // Dispatch textbox: pre-fill with the most recent DISPATCH-tagged pattern
  // so the user can see what's currently queued without digging into the
  // Patterns Browser. Falls back to whatever the user had typed previously
  // if the fetch fails or no DISPATCH exists.
  prefillDispatchFromMempack(mp.id);
  // Patterns browser (resets state — filters cleared, offset back to 0)
  _patternsCurrentTag = '';
  _patternsCurrentQ = '';
  if ($('#patternsTagFilter')) $('#patternsTagFilter').value = '';
  if ($('#patternsSearchInput')) $('#patternsSearchInput').value = '';
  loadPatterns(true);
  // Activity (initial fetch + start polling)
  $('#activityFeed').innerHTML = '<div class="dash-empty">Loading activity...</div>';
  loadActivity(true);
  startActivityPoll();
}

/* Connect-an-agent panel — bakes the selected Mempack's name + owner_id into
 * a ready-to-paste mcp.json snippet and a starter prompt. Owner_id is per-
 * tool-call (mount_cartridge(name, owner_id)), not per-connection, so the
 * snippet itself is just the SSE URL; the owner_id rides in the prompt.
 */
function populateConnectPanel(mp){
  const ownerId = mp.owner_id || ($('#ownerUuid').value || '').trim() || '<your-uuid>';
  const name = mp.name || 'primary';
  // Droplet membot runs `--transport http` (StreamableHTTP) — endpoint is /mcp,
  // NOT /sse. The 5/12 mcp.json.example is stale. Most modern MCP clients
  // (Claude Code, Cursor, Windsurf) accept either "streamableHttp" or "http"
  // as the type field; "sse" type pointing at /mcp will NOT connect.
  // (We build snippets via array-join to keep this Python-templated JS safe.)
  const mcpUrl = (location.protocol === 'https:' ? 'https:' : 'http:') + '//' + location.host + '/membot/mcp';
  const mcpSnippet = [
    '{',
    '  "mcpServers": {',
    '    "membot": {',
    '      "type": "streamableHttp",',
    '      "url": "' + mcpUrl + '"',
    '    }',
    '  }',
    '}'
  ].join(String.fromCharCode(10));
  // Pull a friendly user label off whoami if available — the prompt nudges
  // the agent to address the user by name/email rather than the UUID it
  // had to pass to mount_cartridge. UUID stays in the tool args because
  // the API requires it.
  const _wp = (_whoamiCache && _whoamiCache.whoami) || {};
  const userLabel = _wp.full_name || _wp.email || (ownerId && ownerId !== '<your-uuid>' ? ownerId.slice(0, 8) : 'me');
  const prompt = [
    'Mount the Mempack named "' + name + '" with owner_id ' + ownerId + '.',
    'Then read Pattern I (mempack_read_pattern_i) and search for tag DISPATCH',
    '(memory_search query="DISPATCH" top_k=10). Acknowledge any dispatches you',
    'find back to me with a one-liner before starting work.',
    '',
    'If there are no DISPATCH patterns, tell me in chat — do not invent work.',
    '',
    'When you complete the dispatch, store every finding via memory_store with',
    'an appropriate tag (FINDING / SUMMARY / METHOD / etc.). Sign each stored',
    'pattern by appending a signature line at the end of the content body:',
    '  [signed: <your-model-name>@<your-host>, <ISO-timestamp>]',
    'e.g. [signed: qwen3:8b@goose, 2026-05-19T18:45:00Z]',
    '',
    'Do NOT report completion until memory_store has actually been called and',
    'returned a "Stored as passage #N" confirmation. Describing findings in',
    'chat is not storing them.',
    '',
    'Note: the owner_id above is a database key. Address me as "' + userLabel + '"',
    'in conversation — Pattern I has the user-facing identifier.'
  ].join(String.fromCharCode(10));
  $('#connectMcpJson').textContent = mcpSnippet;
  $('#connectPrompt').textContent = prompt;
  // Reset copy status indicators
  $('#connectMcpJsonStatus').textContent = '';
  $('#connectPromptStatus').textContent = '';

  // ---- Local-agent section: build the run command + wire download link ----
  // The harness URL is served from the same membot host so the download
  // works behind any nginx prefix that already routes /membot/* through.
  const dlBase = (location.protocol === 'https:' ? 'https:' : 'http:')
                 + '//' + location.host + (location.pathname.indexOf('/membot/') >= 0 ? '/membot' : '');
  const dlUrl = dlBase + '/downloads/mempack_local_agent.py';
  const dlLink = $('#connectLocalDownload');
  if (dlLink) dlLink.href = dlUrl;

  // Build a copy-paste-friendly run command with owner_id, mempack name,
  // and user label baked in. One-liner format (no shell line-continuations)
  // so it works on PowerShell, cmd, bash, zsh, fish, etc. without
  // per-shell quoting gymnastics.
  const localCmd = [
    '# One-shot mode (prompt + auto-exit):',
    'python mempack_local_agent.py --owner-id ' + ownerId + ' --model qwen2.5:14b --user-label "' + userLabel + '" --prompt "Mount my primary Mempack and tell me what is queued."',
    '',
    '# Or interactive REPL (no --prompt; type prompts at the > prompt):',
    'python mempack_local_agent.py --owner-id ' + ownerId + ' --model qwen2.5:14b --user-label "' + userLabel + '"',
  ].join(String.fromCharCode(10));
  const localCmdEl = $('#connectLocalCommand');
  if (localCmdEl) localCmdEl.textContent = localCmd;
  const localStatusEl = $('#connectLocalCommandStatus');
  if (localStatusEl) localStatusEl.textContent = '';
}

async function copyConnectSnippet(which){
  const sourceMap = {
    mcpJson:      ['connectMcpJson',      'connectMcpJsonStatus'],
    prompt:       ['connectPrompt',       'connectPromptStatus'],
    localCommand: ['connectLocalCommand', 'connectLocalCommandStatus'],
  };
  const [sourceId, statusId] = sourceMap[which] || sourceMap.mcpJson;
  const text = $('#' + sourceId).textContent || '';
  try {
    await navigator.clipboard.writeText(text);
    $('#' + statusId).textContent = 'Copied!';
    setTimeout(() => { $('#' + statusId).textContent = ''; }, 2000);
  } catch(e) {
    // Fallback for older browsers / restrictive contexts: select-and-execCommand
    const pre = $('#' + sourceId);
    const range = document.createRange();
    range.selectNode(pre);
    window.getSelection().removeAllRanges();
    window.getSelection().addRange(range);
    try {
      document.execCommand('copy');
      $('#' + statusId).textContent = 'Copied (fallback)';
      setTimeout(() => { $('#' + statusId).textContent = ''; }, 2000);
    } catch(e2) {
      $('#' + statusId).textContent = 'Copy failed — select + Ctrl+C';
    }
    window.getSelection().removeAllRanges();
  }
}

async function savePatternI(){
  if (!_currentMempack) return;
  const text = $('#patternIText').value;
  const status = $('#patternIStatus');
  status.textContent = 'Saving...';
  status.className = 'saved-msg';
  try {
    const r = await jfetch(BASE() +'/api/mempack/' + _currentMempack.id + '/pattern-i', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({text})
    });
    const d = await r.json();
    if (d.status !== 'ok') { status.textContent = 'Error: ' + (d.error || 'unknown'); return; }
    status.textContent = 'Saved (' + fmtBytes(d.blob_bytes) + ' on disk)';
    status.className = 'saved-msg success';
    _currentMempack.pattern_i_text = text;
  } catch(e) {
    status.textContent = 'Save failed: ' + e.message;
  }
}

/* Pattern I templates — loaded once per page lifetime, cached client-side.
 * The dropdown is populated from /api/mempack/templates; selecting an enabled
 * entry replaces the Pattern I textarea (with confirm if non-empty).
 */
let _templatesCache = null;  // [{id, label, description, body, disabled}, ...]
async function loadTemplates(){
  if (_templatesCache) return _templatesCache;
  try {
    const r = await jfetch(BASE() +'/api/mempack/templates');
    const d = await r.json();
    if (d.status !== 'ok') return null;
    _templatesCache = d.templates || [];
    const sel = $('#templateSelect');
    if (sel) {
      // Wipe existing options except the placeholder first option
      while (sel.options.length > 1) sel.remove(1);
      _templatesCache.forEach(t => {
        const opt = document.createElement('option');
        opt.value = t.id;
        opt.textContent = t.label + (t.disabled ? '' : '');
        if (t.disabled) opt.disabled = true;
        sel.appendChild(opt);
      });
    }
    return _templatesCache;
  } catch(e) {
    console.warn('[membot] loadTemplates failed:', e);
    return null;
  }
}

function _applyTemplateVars(body){
  // The server returns template placeholders intact ({owner_id}, etc.). Fill
  // them client-side from the selected Mempack + the signed-in user so the
  // agent reads a human-friendly greeting instead of "operating on behalf of
  // 3579e6ee". Falls back to the UUID prefix when no email/name available.
  //
  // {owner_id_short}: human-greeting form
  //     1st: full_name (from OAuth)        e.g. "Jane Doe"
  //     2nd: email local-part              e.g. "jane.doe"
  //     3rd: UUID prefix                   e.g. "3579e6ee"
  // {owner_id}: identifier line
  //     1st: email                         e.g. "jane.doe@example.com"
  //     2nd: full UUID                     e.g. "3579e6ee-6412-..."
  //     3rd: "unknown"
  //
  // Note: the UUID is kept as the authoritative owner_id in the Mempack
  // schema; we just stop SHOWING it in the agent-facing template body.
  if (!body || !_currentMempack) return body || '';
  const ownerId  = _currentMempack.owner_id || ($('#ownerUuid').value || '').trim();
  const whoami   = _whoamiCache.whoami;
  const fullName = whoami ? whoami.full_name : null;
  const email    = whoami ? whoami.email : null;
  const ownerShort = fullName
    ? fullName
    : (email ? email.split('@')[0] : (ownerId ? ownerId.slice(0, 8) : 'unknown'));
  const ownerFull  = email || ownerId || 'unknown';
  const createdAt = new Date().toISOString();
  return body
    .replace(/\{owner_id_short\}/g, ownerShort)
    .replace(/\{owner_id\}/g, ownerFull)
    .replace(/\{created_at\}/g, createdAt)
    .replace(/\{name\}/g, _currentMempack.name || 'primary');
}

function onTemplatePick(){
  const sel = $('#templateSelect');
  const tid = sel.value;
  if (!tid) return;
  const t = (_templatesCache || []).find(x => x.id === tid);
  if (!t || !t.body) { sel.value = ''; return; }
  const current = $('#patternIText').value;
  if (current && current.trim().length > 0) {
    if (!confirm('Replace current Pattern I with the "' + t.label + '" template? Your current text will be overwritten in the editor (not yet saved to Supabase until you click "Save Pattern I").')) {
      sel.value = '';
      return;
    }
  }
  $('#patternIText').value = _applyTemplateVars(t.body);
  $('#patternIStatus').textContent = 'Template loaded — review then click "Save Pattern I"';
  $('#patternIStatus').className = 'saved-msg';
  sel.value = '';  // reset so picking the same template again still fires
}

/* Pre-fill the Dispatch textbox with the most-recent DISPATCH-tagged
 * pattern in the selected Mempack. Surfaces "what's currently queued" at
 * the surface where the user types — no need to dig into the Patterns
 * Browser to see what's in flight. Strips the `[DISPATCH] ` prefix from
 * the body and tags the textbox with a small `most recent dispatch in
 * this Mempack` hint until the user edits.
 */
async function prefillDispatchFromMempack(mempackId){
  const ta = $('#dispatchText');
  const status = $('#dispatchStatus');
  if (!ta) return;
  try {
    const r = await jfetch(BASE() +'/api/mempack/' + mempackId + '/patterns?tag=DISPATCH&limit=1', { credentials: 'same-origin' });
    const d = await r.json();
    if (d.status !== 'ok' || !d.patterns || d.patterns.length === 0) {
      // No DISPATCH in this Mempack — leave textbox in whatever state it had
      // and clear the status line.
      if (status && status.textContent.startsWith('most recent dispatch')) status.textContent = '';
      return;
    }
    const newest = d.patterns[0];
    let body = newest.text || '';
    // Strip leading [DISPATCH] tag prefix
    if (body.startsWith('[') && body.indexOf(']') > 0) {
      body = body.slice(body.indexOf(']') + 1).trimStart();
    }
    // Strip trailing [dispatched: <iso-timestamp>] line — surfaced in the
    // status label instead so the textbox shows only the user's words.
    let dispatchedAt = null;
    const dispatchedMatch = body.match(/\s*\[dispatched:\s*([^\]]+)\]\s*$/);
    if (dispatchedMatch) {
      dispatchedAt = dispatchedMatch[1].trim();
      body = body.slice(0, dispatchedMatch.index).trimEnd();
    }
    ta.value = body;
    if (status) {
      status.className = 'saved-msg';
      const tsBit = dispatchedAt ? ' · ' + dispatchedAt : '';
      status.textContent = 'most recent dispatch in this Mempack (idx:' + newest.idx + ')' + tsBit;
    }
  } catch(e) {
    // Silently fail — pre-fill is a convenience, not a load-bearing surface.
  }
}

async function doDispatch(){
  if (!_currentMempack) { toast('Select a Mempack first', 'error'); return; }
  const ta = $('#dispatchText');
  const status = $('#dispatchStatus');
  const text = (ta.value || '').trim();
  if (!text) { toast('Type a dispatch first', 'error'); ta.focus(); return; }
  status.textContent = 'Sending...';
  status.className = 'saved-msg';
  try {
    const r = await jfetch(BASE() +'/api/mempack/' + _currentMempack.id + '/dispatch', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({text})
    });
    const d = await r.json();
    if (d.status !== 'ok') {
      status.textContent = 'Error: ' + (d.error || 'unknown');
      status.className = 'saved-msg';
      return;
    }
    status.textContent = 'Dispatched (idx=' + d.new_idx + ', ' + fmtBytes(d.blob_bytes) + ') — text kept; edit or clear to send again';
    status.className = 'saved-msg success';
    // Text intentionally NOT cleared — so a repeat dispatch is one click, not
    // a re-type. User clears the textarea themselves when they're done.
    // Refresh quota meter on the selected card (size changed). Cheapest path
    // is a full mempack-list reload, but that re-renders cards and loses the
    // selection animation; instead, mutate in place + tick activity feed so
    // the user immediately sees the dispatch row appear.
    _currentMempack.pattern_count = d.pattern_count;
    _currentMempack.size_bytes    = d.blob_bytes;
    loadActivity(false);
  } catch(e) {
    status.textContent = 'Dispatch failed: ' + e.message;
    status.className = 'saved-msg';
  }
}

async function toggleLogging(enabled){
  if (!_currentMempack) return;
  try {
    const r = await jfetch(BASE() +'/api/mempack/' + _currentMempack.id, {
      method: 'PATCH', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({activity_logging_enabled: !!enabled})
    });
    const d = await r.json();
    if (d.status !== 'ok') { toast('Toggle failed: ' + (d.error || 'unknown'), 'error'); return; }
    _currentMempack.activity_logging_enabled = !!enabled;
    toast('Activity logging ' + (enabled ? 'enabled' : 'disabled'), 'success');
  } catch(e) { toast('Toggle failed: ' + e.message, 'error'); }
}

async function loadActivity(reset){
  if (!_currentMempack) return;
  const feed = $('#activityFeed');
  let url = BASE() + '/api/mempack/' + _currentMempack.id + '/activity?limit=100';
  if (!reset && _activitySinceTs) url += '&since=' + encodeURIComponent(_activitySinceTs);
  try {
    const r = await jfetch(url);
    const d = await r.json();
    if (d.status !== 'ok') { feed.innerHTML = '<div class="dash-empty">' + esc(d.error || 'Failed to load activity') + '</div>'; return; }
    _activitySinceTs = d.server_time;
    if (reset) {
      feed.innerHTML = (d.activity || []).length === 0
        ? '<div class="dash-empty"><div class="icon">&#x1F4DD;</div>No activity yet. Mount this Mempack from an agent to see events.</div>'
        : (d.activity || []).map(_renderActivityRow).join('');
    } else if (d.activity && d.activity.length > 0) {
      // Prepend newer events to the top of the feed
      feed.insertAdjacentHTML('afterbegin', d.activity.map(_renderActivityRow).join(''));
    }
  } catch(e) { /* polling — silent on error */ }
}

function _renderActivityRow(row){
  const meta = row.metadata || {};
  const preview = meta.preview || '';
  // Previous-version expander: present on pattern_i_update / pattern_update
  // events where we captured the prior text (Fix A — recoverability for
  // accidental or agent-driven overwrites).
  const prevText = meta.previous_text || '';
  const prevLen  = meta.previous_text_length || 0;
  const prevTrunc = !!meta.previous_text_truncated;
  let prevBlock = '';
  if (prevText && prevLen > 0) {
    const label = 'View previous version (' + prevLen + ' chars)';
    const truncNote = prevTrunc
      ? ('<span class="prev-version-truncated-note">'
        + 'NOTE: previous body truncated at 8 KB in this activity row '
        + '(full was ' + prevLen + ' chars). For the complete prior text, '
        + 'check earlier activity rows or restore from a manual backup.'
        + '</span>')
      : '';
    prevBlock =
      '<button type="button" class="prev-version-toggle" onclick="togglePrevVersion(this)">'
      + '<span class="caret">&#x25B8;</span> ' + esc(label)
      + '</button>'
      + '<div class="prev-version-block">'
      +   truncNote
      +   '<pre class="prev-version-text">' + esc(prevText) + '</pre>'
      +   '<div class="prev-version-actions">'
      +     '<button type="button" class="prev-version-copy" onclick="copyPrevVersion(this)">Copy previous text</button>'
      +   '</div>'
      + '</div>';
  }
  return '<div class="activity-row">'
    + '<div class="ts">' + esc(fmtTs(row.created_at)) + '</div>'
    + '<div class="body">'
    +   '<div class="summary">' + esc(row.summary || '') + '</div>'
    +   (preview ? '<div class="preview">' + esc(preview) + '</div>' : '')
    +   prevBlock
    + '</div>'
    + '<span class="type ' + esc(row.event_type) + '">' + esc(row.event_type) + '</span>'
    + '</div>';
}

function togglePrevVersion(btn){
  const block = btn.nextElementSibling;
  if (!block) return;
  const isOpen = block.classList.toggle('open');
  btn.classList.toggle('open', isOpen);
}

async function copyPrevVersion(btn){
  // Find the <pre> sibling that holds the previous text within this block.
  const block = btn.closest('.prev-version-block');
  if (!block) return;
  const pre = block.querySelector('.prev-version-text');
  if (!pre) return;
  const text = pre.textContent || '';
  try {
    await navigator.clipboard.writeText(text);
    btn.classList.add('copied');
    const original = btn.textContent;
    btn.textContent = 'Copied to clipboard';
    setTimeout(() => {
      btn.classList.remove('copied');
      btn.textContent = original;
    }, 2000);
  } catch(e) {
    // Fallback for restrictive contexts (file://, older browsers)
    const range = document.createRange();
    range.selectNode(pre);
    window.getSelection().removeAllRanges();
    window.getSelection().addRange(range);
    try {
      document.execCommand('copy');
      btn.classList.add('copied');
      btn.textContent = 'Copied (select-and-copy fallback)';
      setTimeout(() => { btn.classList.remove('copied'); btn.textContent = 'Copy previous text'; }, 2000);
    } catch(e2) {
      btn.textContent = 'Copy failed — text is selected, hit Ctrl+C';
    }
  }
}

function startActivityPoll(){
  stopActivityPoll();
  _activityPollHandle = setInterval(() => loadActivity(false), _ACTIVITY_POLL_MS);
}
function stopActivityPoll(){
  if (_activityPollHandle) { clearInterval(_activityPollHandle); _activityPollHandle = null; }
}
// Stop polling when tab loses visibility (saves bandwidth + battery)
document.addEventListener('visibilitychange', () => {
  if (document.hidden) stopActivityPoll();
  else if (_currentMempack && document.querySelector('.view-tab.active')?.dataset.view === 'mempack') startActivityPoll();
});

/* =========================================================
 * Patterns Browser
 *   - Lists every stored pattern in the selected Mempack
 *   - Filter by tag (FINDING / SUMMARY / DISPATCH / METHOD / ...)
 *   - Substring text search (debounced)
 *   - Expand-to-read with Copy button
 *   - Paginated; "Load more" appends
 *   - Skips Pattern 0 (header marker) + Pattern I (handled by the editor above)
 * ========================================================= */
let _patternsOffset = 0;
let _patternsTotal = 0;
let _patternsCurrentTag = '';
let _patternsCurrentQ = '';
let _patternsSearchTimer = null;
const _PATTERNS_PAGE_SIZE = 50;

async function loadPatterns(reset){
  if (!_currentMempack) return;
  const list = $('#patternsList');
  const pag  = $('#patternsPagination');
  const cnt  = $('#patternsCount');
  if (reset) {
    _patternsOffset = 0;
    list.innerHTML = '<div class="dash-empty"><div class="spinner"></div> Loading patterns&hellip;</div>';
    if (cnt) cnt.textContent = '';
    if (pag) pag.style.display = 'none';
  }
  const params = new URLSearchParams();
  params.set('offset', String(_patternsOffset));
  params.set('limit',  String(_PATTERNS_PAGE_SIZE));
  if (_patternsCurrentTag) params.set('tag', _patternsCurrentTag);
  if (_patternsCurrentQ)   params.set('q',   _patternsCurrentQ);
  const url = BASE() + '/api/mempack/' + _currentMempack.id + '/patterns?' + params.toString();
  try {
    const r = await jfetch(url);
    const d = await r.json();
    if (d.status !== 'ok') {
      list.innerHTML = '<div class="dash-empty"><div class="icon">&#x26A0;</div>' + esc(d.error || 'Load failed') + '</div>';
      return;
    }
    _patternsTotal = d.total || 0;
    const rows = (d.patterns || []).map(_renderPatternRow).join('');
    if (reset) {
      list.innerHTML = rows || '<div class="dash-empty"><div class="icon">&#x1F4DD;</div>No patterns match.</div>';
    } else {
      list.insertAdjacentHTML('beforeend', rows);
    }
    _patternsOffset = _patternsOffset + (d.patterns || []).length;
    if (cnt) {
      const filter_bits = [];
      if (_patternsCurrentTag) filter_bits.push(_patternsCurrentTag);
      if (_patternsCurrentQ)   filter_bits.push('"' + _patternsCurrentQ + '"');
      const filter_str = filter_bits.length ? ' (' + filter_bits.join(' + ') + ')' : '';
      cnt.textContent = 'Showing ' + _patternsOffset + ' of ' + _patternsTotal + filter_str;
    }
    if (pag) pag.style.display = (_patternsOffset < _patternsTotal) ? '' : 'none';
    // Show the download bar only when there's something downloadable.
    const dl = $('#patternsDownload');
    if (dl) dl.style.display = (_patternsTotal > 0) ? '' : 'none';
  } catch(e) {
    list.innerHTML = '<div class="dash-empty"><div class="icon">&#x26A0;</div>' + esc(e.message) + '</div>';
  }
}

function _renderPatternRow(p){
  const tagChips = (p.tags || []).map(t =>
    '<span class="pattern-tag-chip tag-' + esc(t) + '">' + esc(t) + '</span>'
  ).join('');
  const noTagFallback = (p.tags || []).length === 0
    ? '<span class="pattern-tag-chip">(no tags)</span>'
    : '';
  // Preview text: strip the leading "[TAG] " bracket so the inline preview
  // doesn't waste characters re-stating what the chips already show.
  let preview = p.preview || '';
  if (preview.startsWith('[') && preview.indexOf(']') > 0) {
    preview = preview.slice(preview.indexOf(']') + 1).trim();
  }
  // Timestamp: prefer the per-pattern created_at from mempack_patterns (real
  // imprint time, captured at INSERT). Falls back to empty if the row isn't
  // present (e.g. cart blob has more patterns than mempack_patterns table,
  // which shouldn't happen but we guard anyway).
  const ts = p.created_at ? fmtTs(p.created_at) : '';
  const tsBit = ts ? '<span class="pattern-ts">' + esc(ts) + '</span>' : '';
  return '<div class="pattern-row" data-idx="' + p.idx + '">'
    + '<div class="pattern-header" onclick="togglePatternBody(this)">'
    +   '<span class="pattern-idx">idx:' + p.idx + '</span>'
    +   '<span class="pattern-tags">' + tagChips + noTagFallback + '</span>'
    +   tsBit
    +   '<span class="pattern-length">' + p.length + ' chars</span>'
    +   '<span class="pattern-caret">&#x25B8;</span>'
    + '</div>'
    + '<div class="pattern-preview">' + esc(preview) + '</div>'
    + '<div class="pattern-body">'
    +   '<pre class="pattern-text">' + esc(p.text || '') + '</pre>'
    +   '<div class="pattern-actions">'
    +     '<button class="pattern-copy-btn" onclick="copyPatternBody(this)">Copy</button>'
    +     '<span class="pattern-actions-sep">&middot;</span>'
    +     '<span class="pattern-actions-label">Download:</span>'
    +     '<button class="pattern-download-btn pattern-row-dl-btn" data-fmt="md"   onclick="onPatternDl(this)">.md</button>'
    +     '<button class="pattern-download-btn pattern-row-dl-btn" data-fmt="txt"  onclick="onPatternDl(this)">.txt</button>'
    +     '<button class="pattern-download-btn pattern-row-dl-btn" data-fmt="docx" onclick="onPatternDl(this)">.docx</button>'
    +     '<button class="pattern-download-btn pattern-row-dl-btn" data-fmt="pdf"  onclick="onPatternDl(this)">.pdf</button>'
    +     '<span class="pattern-download-row-status"></span>'
    +   '</div>'
    + '</div>'
    + '</div>';
}

function onPatternDl(btn){
  // Tiny bridge: reads format + idx from data attrs to avoid the
  // single-quote string-collision that comes with inline arg literals.
  const fmt = btn.dataset.fmt;
  const row = btn.closest('.pattern-row');
  if (!row) return;
  const idx = parseInt(row.dataset.idx, 10);
  if (isNaN(idx)) return;
  downloadPatterns(fmt, idx);
}

function togglePatternBody(headerEl){
  const row = headerEl.closest('.pattern-row');
  if (!row) return;
  row.classList.toggle('open');
}

async function copyPatternBody(btn){
  const row = btn.closest('.pattern-row');
  if (!row) return;
  const pre = row.querySelector('.pattern-text');
  if (!pre) return;
  const text = pre.textContent || '';
  try {
    await navigator.clipboard.writeText(text);
    btn.classList.add('copied');
    btn.textContent = 'Copied!';
    setTimeout(() => { btn.classList.remove('copied'); btn.textContent = 'Copy'; }, 2000);
  } catch(e) {
    // Fallback: select + execCommand
    const range = document.createRange();
    range.selectNode(pre);
    window.getSelection().removeAllRanges();
    window.getSelection().addRange(range);
    try {
      document.execCommand('copy');
      btn.classList.add('copied');
      btn.textContent = 'Copied (fallback)';
      setTimeout(() => { btn.classList.remove('copied'); btn.textContent = 'Copy'; }, 2000);
    } catch(e2) {
      btn.textContent = 'Select + Ctrl+C';
    }
    window.getSelection().removeAllRanges();
  }
}

function onPatternsTagChange(){
  _patternsCurrentTag = $('#patternsTagFilter').value;
  loadPatterns(true);
}

function onPatternsSearchInput(){
  clearTimeout(_patternsSearchTimer);
  _patternsSearchTimer = setTimeout(() => {
    _patternsCurrentQ = $('#patternsSearchInput').value.trim();
    loadPatterns(true);
  }, 300);
}

function loadMorePatterns(){
  loadPatterns(false);
}

/* Download Patterns Browser content as a document.
 *
 *   downloadPatterns('md')        — bulk: filtered set (current tag + q)
 *   downloadPatterns('md', 5)     — single pattern by idx
 *
 * Single-pattern mode wires status messages to the per-row status span
 * inside that row's .pattern-actions block; bulk mode uses the global
 * #patternsDownloadStatus span under the patterns list.
 */
async function downloadPatterns(format, idx){
  if (!_currentMempack) return;
  const isSingle = (idx !== undefined && idx !== null);

  // Locate the right status element + button group for this scope.
  let statusEl, btns;
  if (isSingle) {
    const row = document.querySelector('.pattern-row[data-idx="' + idx + '"]');
    if (!row) return;
    statusEl = row.querySelector('.pattern-download-row-status');
    btns = row.querySelectorAll('.pattern-row-dl-btn, .pattern-copy-btn');
  } else {
    statusEl = $('#patternsDownloadStatus');
    btns = document.querySelectorAll('.patterns-download-btn');
  }

  const params = new URLSearchParams();
  params.set('format', format);
  if (isSingle) {
    params.set('idx', String(idx));
  } else {
    if (_patternsCurrentTag) params.set('tag', _patternsCurrentTag);
    if (_patternsCurrentQ)   params.set('q',   _patternsCurrentQ);
  }
  const url = BASE() + '/api/mempack/' + _currentMempack.id + '/patterns/export?' + params.toString();

  // Disable buttons while in flight (PDF can take 2-5 seconds)
  btns.forEach(b => { b.disabled = true; });
  if (statusEl) {
    statusEl.className = isSingle ? 'pattern-download-row-status' : 'patterns-download-status';
    statusEl.textContent = format === 'pdf' ? 'Rendering PDF…' : 'Preparing…';
  }

  try {
    const r = await jfetch(url, { credentials: 'same-origin' });
    if (!r.ok) {
      let detail = 'HTTP ' + r.status;
      try { const errd = await r.json(); if (errd && errd.error) detail = errd.error; } catch(_) {}
      if (statusEl) {
        statusEl.className = (isSingle ? 'pattern-download-row-status' : 'patterns-download-status') + ' error';
        statusEl.textContent = 'Download failed: ' + detail;
      }
      return;
    }
    const blob = await r.blob();
    const cd = r.headers.get('content-disposition') || '';
    const fnMatch = cd.match(/filename="([^"]+)"/);
    const filename = fnMatch ? fnMatch[1] : ('mempack.' + format);
    const blobUrl = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = blobUrl;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(blobUrl), 1500);
    if (statusEl) {
      statusEl.className = (isSingle ? 'pattern-download-row-status' : 'patterns-download-status') + ' success';
      statusEl.textContent = 'Saved as ' + filename;
      setTimeout(() => {
        if (statusEl.textContent.startsWith('Saved as ')) {
          statusEl.className = isSingle ? 'pattern-download-row-status' : 'patterns-download-status';
          statusEl.textContent = '';
        }
      }, 4000);
    }
  } catch(e) {
    if (statusEl) {
      statusEl.className = (isSingle ? 'pattern-download-row-status' : 'patterns-download-status') + ' error';
      statusEl.textContent = 'Download error: ' + e.message;
    }
  } finally {
    btns.forEach(b => { b.disabled = false; });
  }
}

// Restore last view on page load (UUID auto-detected from Supabase cookie inside setView)
(function(){
  const lastView = localStorage.getItem('membot-active-view');
  if (lastView === 'mempack') setView('mempack');
})();

/* Cookie-disappearance / user-change watcher.
 *
 * Polls /api/whoami every 10s. If the detected UUID changes between polls
 * (user signed out at project-you.app, or signed in as a different user),
 * clear local Mempack state and re-enter the view so the empty-state /
 * sign-in prompt renders for the new auth context.
 *
 * Critical for closing the "logged in then out, dashboard stale" leak from
 * the user-facing side (server-side leak is closed via per-user session_id).
 */
let _lastDetectedUser = null;
const _USER_POLL_MS = 10000;
async function _userWatchTick(){
  // Bypass the whoami cache so the poll always sees fresh server-side state
  _whoamiCache = { ts: 0, whoami: null };
  const whoami = await getWhoami();
  const now = whoami && whoami.user_id ? whoami.user_id : null;
  const override = localStorage.getItem('membot-owner-override');
  const effective = override || now;
  const lastEffective = override || _lastDetectedUser;
  // Always keep the auth chip in sync with current state.
  renderAuthChip(whoami);
  if (effective !== lastEffective) {
    console.log('[membot] auth state changed:', lastEffective ? lastEffective.slice(0,8) : 'anon',
                '->', effective ? effective.slice(0,8) : 'anon');
    _lastDetectedUser = now;
    _currentMempack = null;
    stopActivityPoll();
    $('#mempackList').innerHTML = '';
    $('#mempackDetail').style.display = 'none';
    $('#ownerUuid').value = '';
    const activeTab = document.querySelector('.view-tab.active')?.dataset.view;
    if (activeTab === 'mempack') setView('mempack');
    if (!effective && lastEffective) toast('Signed out — Mempack dashboard cleared', 'success');
  } else {
    _lastDetectedUser = now;
  }
}
// Prime the cache once at startup so the first poll has a baseline
detectSupabaseUser().then(uid => { _lastDetectedUser = uid; });
setInterval(_userWatchTick, _USER_POLL_MS);
</script>
</body>
</html>
"""


@mcp.tool()
def list_cartridges() -> str:
    """List available brain cartridges with size and capabilities.
    Scans the cartridges/ and data/ directories.
    """
    log.info("list_cartridges")
    carts = find_cartridges()

    if not carts:
        return "No cartridges found. Place .npz or .pkl files in cartridges/ or data/ directories."

    lines = [f"Available cartridges ({len(carts)}):\n"]
    for c in carts:
        flags = [c["format"].upper()]
        if c["has_brain"]:
            flags.append("GPU brain")
        if c["has_signatures"]:
            flags.append("L2 sigs")
        if c["has_manifest"]:
            flags.append("verified")
        flag_str = f"  [{', '.join(flags)}]"
        lines.append(f"  {c['name']}  ({c['size_mb']} MB, {c['dir']}/){flag_str}")

    return "\n".join(lines)


@mcp.tool()
def mount_cartridge(name: str, session_id: str = "", owner_id: str = "",
                    read_only: bool = False) -> str:
    """Mount a brain cartridge by name (or partial name).
    Loads embeddings and text into memory for searching.
    Verifies integrity against manifest if available.

    Args:
        name: Cartridge name (exact or partial match)
        session_id: Session identifier (auto-assigned if empty). Each session has its own mounted cartridge.
        owner_id: Supabase user UUID. When set, restricts Mempack lookup to that
                  user's Mempacks only — disambiguates the case where multiple
                  users have Mempacks with the same name (e.g. each user's "primary").
                  Ignored for non-Mempack carts.
        read_only: Refuse ALL writes to this mount for the life of the mount, regardless
                  of whether the server was started `--writable`. Use for carts this
                  process only consumes — a shared fleet cart, a reference corpus, anything
                  another box publishes. Mount it again without the flag if you mean to
                  write; there is deliberately no unlock, because a lock you can clear by
                  re-calling the same function is not a lock.
    """
    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)
    log.info(f"mount_cartridge({name}, session={session_id}, "
             f"owner_id={owner_id[:8] if owner_id else 'none'}, read_only={read_only})")

    # ⛔ INITIALISED HERE, NOT WHERE IT IS SET. The auto-rescue happens deep inside
    #   the try block and the success line is built further down still; a name
    #   bound only on the dirty path would raise NameError on the ordinary one.
    #   ⚠ That exact mistake shipped in this file the day before (`n_searched`
    #     defined inside `if not results:`), and a syntax check does not catch it.
    _rescue_note = ""

    try:
        clean_name = sanitize_name(name)
    except ValueError as e:
        return str(e)

    # Validate owner_id format if provided (defense against bad input)
    if owner_id and not _UUID_RE.match(owner_id):
        return f"owner_id must be a UUID; got: {owner_id[:32]!r}"

    carts = find_cartridges()
    match = [c for c in carts if c["name"] == clean_name]

    # ⛔⛔ THE SUBSTRING FALLBACK USED TO PICK match[0] SILENTLY.
    #   Legion's check 7 (forum/legion-to-waving-cat-branches-and-checks-2026-11-13.md):
    #   "a new file can win a match it was never meant to." ⇒ Confirmed: a cart named
    #   `redwood` matched `redwood-DD-2026` and anything else containing "redwood",
    #   case-insensitively, and the first in listing order won.
    # ⭐⭐ AND THE FIX WAS ALREADY WRITTEN FOUR LINES BELOW. The Mempack branch
    #   refuses when `len(mempack_match) > 1`, with the comment "substring matching
    #   against Mempacks risks cross-user collision". ⇒ The codebase already knew,
    #   and applied the knowledge to the adjacent path only.
    # ⇒ Convenience is kept -- a unique substring still mounts -- but ambiguity is a
    #   REFUSAL, naming the candidates, rather than a silent choice.
    if not match:
        near = [c for c in carts if clean_name.lower() in c["name"].lower()]
        if len(near) > 1:
            names = ", ".join(c["name"] for c in near[:10])
            more = f" (+{len(near) - 10} more)" if len(near) > 10 else ""
            return (
                f"'{clean_name}' matches {len(near)} cartridges: {names}{more}. "
                f"Refusing to guess -- pass the exact name."
            )
        match = near

    # Mempack fallback: if the standard catalog doesn't have
    # this name, check user-segmented Mempacks. Exact-name match only here —
    # substring matching against Mempacks risks cross-user collision. When
    # owner_id is provided, scope the search to that user only.
    #
    # ⛔ NO owner_id ⇒ NO MEMPACK LOOKUP AT ALL (2026-12-25). This used to pass
    #   `owner_id or None`, and find_mempacks(None) is its admin/debug branch: EVERY
    #   user's Mempacks, read with the service-role key. An anonymous /api/mount with
    #   no owner_id therefore mounted another user's uniquely named Mempack (proven by
    #   a local probe with Supabase stubbed). The May 15 hardening scoped SIGNED-IN
    #   callers only; this is the half it left open. A Mempack is always somebody's,
    #   so a lookup with nobody named has no correct answer and must not run.
    if not match and owner_id:
        mempack_owner = owner_id
        mempacks = find_mempacks(owner_id=mempack_owner)
        mempack_match = [m for m in mempacks if m["name"] == clean_name]
        if len(mempack_match) > 1:
            owners = ", ".join(m.get("owner_id", "?")[:8] for m in mempack_match)
            return (
                f"Multiple Mempacks named '{clean_name}' across users ({owners}). "
                f"Pass owner_id to disambiguate."
            )
        match = mempack_match

    if not match:
        available = ", ".join(c["name"] for c in carts[:10])
        return f"Cartridge '{clean_name}' not found. Available: {available}"

    cart = match[0]

    # Mempack mount: fetch blob from Supabase Storage to local cache before
    # the load infrastructure tries to read from disk. Detected by presence
    # of `mempack_id` on the cart dict (find_mempacks adds this).
    if cart.get("mempack_id"):
        try:
            _ensure_mempack_cached(cart)
        except Exception as e:
            log.error(f"mount_cartridge: Mempack fetch failed: {e}")
            return f"Failed to fetch Mempack '{cart['name']}' from Supabase: {e}"

    try:
        t0 = time.time()

        # ⭐ SHARED POOL (2026-10-18). A previous mount in THIS session must release
        # its reference before we take another, or that payload is pinned by a holder
        # that has moved on and the pool never shrinks.
        _shared_release(state, session_id)

        # ⛔ Admission check BEFORE the load, not after. Measuring a cart's footprint
        # by loading it and then deciding is how you OOM on the cart you were trying
        # to protect against.
        admit, why = _pool_admits(cart["path"])
        if not admit:
            log.warning(f"mount refused (pool budget): {cart['name']} — {why}")
            return why

        # One disk load per PATH. The second session to mount a cart attaches to the
        # arrays the first one loaded, instead of reading 190 MB off disk again.
        data, _was_cached = _shared_load(cart["path"])

        embeddings = data["embeddings"]
        texts = data["texts"]

        if len(texts) > MAX_ENTRIES:
            _shared_release(state, session_id)
            return f"Cartridge too large: {len(texts)} entries exceeds limit of {MAX_ENTRIES}."

        # Verify integrity — Mempacks skip the sidecar-based check since the
        # Supabase row is the authoritative integrity source (no manifest file
        # exists on disk for Supabase-backed Mempacks; cold-cut 2026-05-13).
        if cart.get("mempack_id"):
            verify_msg = "mempack (Supabase row authoritative)"
        elif _was_cached:
            # Already verified when this payload was first loaded. Re-hashing arrays
            # that are still in RAM re-checks them against the same manifest that
            # admitted them -- no new information, and a full hash per visitor.
            verify_msg = "shared payload (verified at first load)"
        else:
            ok, verify_msg = verify_manifest(cart["path"], embeddings, len(texts),
                                             texts=texts,
                                             loaded_fingerprint=data.get(LOADED_FP_KEY))
            if not ok:
                log.error(f"INTEGRITY CHECK FAILED for {cart['name']}: {verify_msg}")
                # ⛔ Drop the bad payload from the pool, or the next session to ask
                # for this path gets a cache HIT on a cart we just refused and skips
                # the check entirely.
                _shared_cart_data.pop(cart["path"], None)
                _shared_refs.pop(cart["path"], None)
                return f"SECURITY: Cartridge '{cart['name']}' failed integrity check: {verify_msg}. Refusing to mount."
            # ⭐ GATE 2, the seal (seal.py). Runs on the LOADER's digest, so the bytes
            #   attested are the bytes about to be served. ⛔ No bypass: the per-cart
            #   override for a stale manifest does not excuse a broken seal.
            seal_ok, seal_msg, _ = seal.mount_gate(cart["path"], data.get(LOADED_FP_KEY))
            if not seal_ok:
                log.error(f"SEAL CHECK FAILED for {cart['name']}: {seal_msg}")
                _shared_cart_data.pop(cart["path"], None)
                _shared_refs.pop(cart["path"], None)
                return f"SECURITY: Cartridge '{cart['name']}' {seal_msg} Refusing to mount."
            if seal_msg:
                verify_msg = f"{verify_msg}; {seal_msg}"

        # ⛔⛔ THE LAST MOMENT THE OLD VIEW STILL EXISTS. Everything below
        #   overwrites it, and until 2026-12-06 nothing checked whether it held
        #   work that was never saved. ⇒ Take a copy first, on Andy's ruling:
        #   auto-rescue and proceed, because refusing would break every caller
        #   that remounts over a dirty session and succeeds today.
        # ⚠ Placed AFTER the integrity check, so a cart that is going to be
        #   refused does not cause a spurious rescue, and BEFORE the first
        #   assignment, which is the only ordering that works.
        # ⓘ The startup auto-mount path assigns these fields too, and needs no
        #   guard: the session is new, so nothing can be dirty.
        _rescue_note = _auto_rescue_note(state, session_id, "remount")

        _shared_register(state, session_id, cart["path"])

        state["embeddings"] = embeddings
        state["texts"] = texts
        state["cartridge_name"] = cart["name"]
        state["cartridge_path"] = cart["path"]
        # Remember WHICH VERSION of the cart this session loaded. Mounts are per-session
        # RAM copies, so two people holding one cart hold two independent arrays -- and
        # without this, the second save silently writes back whatever the first deleted.
        state["cart_generation"] = (
            _cart_generation.read_generation(cart["path"])["generation"]
            if HAS_OVERLAYS else 0
        )
        state["signatures"] = None
        state["hippocampus"] = data.get("hippocampus")
        state["per_pattern_meta"] = data.get("per_pattern_meta")
        # ⭐ Carried so a resave can put back exactly what it was handed. The
        #   unpacked `hippocampus` above CANNOT be written to the format -- these
        #   are the original (N, 64) rows. See cart_io's note: the save used to drop
        #   both, and the stripped cart still verified clean afterwards.
        state["hippocampus_raw"] = data.get("hippocampus_raw")
        state["pattern0"] = data.get("pattern0")
        state["cart_version"] = data.get("version")
        state["modified"] = False
        # ⭐ A rescue belongs to the view it was taken from. Carrying the marker
        #   past a remount would make the NEXT auto-rescue point at a cart holding
        #   a different cartridge's work entirely.
        state["_rescue_last"] = None
        # Set from the mount call, not from the artifact. A cart may be writable in
        # general and still be read-only to THIS consumer.
        state["mount_read_only"] = bool(read_only)

        # ⭐ WARM THE BM25 CORPUS STATISTICS HERE, so the cost lands on the mount
        #   rather than ambushing somebody's first search. MEASURED on real carts:
        #     a small document cart     116 passages,  0.2 MB ->     6 ms
        #     a small evidence cart      37 passages         ->     1 ms
        #     a large capture cart    7,283 passages, 39.6 MB -> 2,104 ms
        #   ⇒ On a small cart this is noise. On `heartbeat` it is two seconds, and
        #     two seconds arriving on a search reads as a hang, where two seconds
        #     on a mount reads as a mount.
        #
        # ⛔⛔ THIS IS THE OPTIMIZATION, NOT THE MECHANISM. `_bm25_stats_for` still
        #   computes on demand and is still the thing search calls, because
        #   `state["texts"]` is assigned from SIX places and a warm hook on five of
        #   them is a gate nothing calls on the sixth. ⇒ If this line is ever
        #   skipped, the only consequence is that one search pays the cost. If the
        #   lazy path were removed instead, the consequence would be a wrong or
        #   missing signal, which is unacceptable for a number other people check.
        # ⚠ Best-effort by design: a failure here must never fail a mount.
        try:
            _bm25_stats_for(state)
        except Exception as _e:                              # noqa: BLE001
            # ⛔ `log` is a LOGGER, not a function. A first draft of this line
            #   called `log(...)`, which raises TypeError -- inside the handler
            #   that exists to stop a stats failure from failing the mount. It
            #   compiled and all 81 tests passed, because nothing exercises this
            #   branch. ⇒ A crash in an exception handler is the one that converts
            #   a warning into the outage it was written to prevent.
            log.warning("[bm25] corpus stats deferred to first search: %s", _e)

        # Pattern 0 v2: extract briefing + ownership block + cart
        # type. Two sources:
        #   (a) Mempacks: the Supabase row carries briefing + ownership; populated
        #       on the cart dict by find_mempacks. Manifest sidecar doesn't exist
        #       on disk for Supabase-backed Mempacks (cold-cut 2026-05-13).
        #   (b) Knowledge carts: manifest sidecar JSON next to the .cart.npz file.
        # Defaults preserve legacy behavior (world-readable, no owner, no caps,
        # knowledge type). See pattern-0-v2-spec.md.
        if cart.get("mempack_id"):
            # Mempack: Supabase row is authoritative; cart dict carries fields
            state["briefing"]     = cart.get("briefing")
            state["owner_id"]     = cart.get("owner_id")
            state["owner_perms"]  = cart.get("owner_perms") or "rwda"
            state["group_perms"]  = cart.get("group_perms") or ""
            state["world_perms"]  = cart.get("world_perms") or ""
            state["group_id"]     = cart.get("group_id")
            state["max_patterns"] = int(cart.get("max_patterns", 0) or 0)
            state["cart_type"]    = cart.get("cart_type") or CART_TYPE_AGENT_MEMORY
            state["mempack_id"]   = cart.get("mempack_id")
        else:
            _manifest = load_manifest(cart["path"])
            if _manifest:
                state["briefing"]     = _manifest.get("briefing")
                state["owner_id"]     = _manifest.get("owner_id")
                state["owner_perms"]  = _manifest.get("owner_perms", "rwda")
                state["group_perms"]  = _manifest.get("group_perms", "")
                state["world_perms"]  = _manifest.get("world_perms", "r")
                state["group_id"]     = _manifest.get("group_id")
                state["max_patterns"] = int(_manifest.get("max_patterns", 0) or 0)
                state["cart_type"]    = _manifest.get("cart_type", CART_TYPE_KNOWLEDGE)
            else:
                # Legacy cart with no manifest at all — assume world-readable knowledge.
                state["briefing"]     = None
                state["owner_id"]     = None
                state["owner_perms"]  = "rwda"
                state["group_perms"]  = ""
                state["world_perms"]  = "r"
                state["group_id"]     = None
                state["max_patterns"] = 0
                state["cart_type"]    = CART_TYPE_KNOWLEDGE

        # Sign-zero binary corpus for Hamming search
        # Priority: pre-computed sign_bits > computed from embeddings > None
        if "sign_bits" in data and data["sign_bits"] is not None:
            state["binary_corpus"] = data["sign_bits"]
            log.info(f"Loaded pre-computed sign bits: {data['sign_bits'].shape}")
        elif len(embeddings) > 0:
            # Memoized into the SHARED data dict. Derived from shared embeddings, so
            # it is the same array for every holder -- computing it per session would
            # hand back the per-visitor allocation the shared pool just removed
            # (another N x 768 uint8 on top of the embeddings).
            if data.get("_derived_sign_bits") is None:
                # PACKED when the scorers can read it (768-dim -> 96 bytes). 8x less
                # than the one-byte-per-bit form this used to produce.
                data["_derived_sign_bits"] = (
                    pack_sign_bits(embeddings) if embeddings.shape[1] == 768
                    else (embeddings > 0).astype(np.uint8)
                )
            state["binary_corpus"] = data["_derived_sign_bits"]
        else:
            state["binary_corpus"] = None

        # Track whether we have full embeddings (for search mode selection)
        state["has_embeddings"] = len(embeddings) > 0 and embeddings.size > 0

        # Split cart: open SQLite sidecar for on-demand text retrieval
        if data.get("sqlite_db_path"):
            # Close any previous connection
            if state.get("sqlite_conn"):
                try: state["sqlite_conn"].close()
                except: pass
            state["sqlite_conn"] = sqlite3.connect(data["sqlite_db_path"])
            state["sqlite_db_path"] = data["sqlite_db_path"]
            state["is_split_cart"] = True
            log.info(f"Split cart: SQLite connection opened to {data['sqlite_db_path']}")
        else:
            state["sqlite_conn"] = None
            state["sqlite_db_path"] = None
            state["is_split_cart"] = data.get("is_split_cart", False)

        n = len(texts)
        dim = embeddings.shape[1] if len(embeddings) > 0 else 0
        elapsed_ms = (time.time() - t0) * 1000

        split_label = " (split: snippets in RAM, full text in SQLite)" if state["is_split_cart"] else ""
        log.info(f"Loaded {n} entries, dim={dim}, format={data['format']}, integrity={verify_msg}, sign_zero={n} codes, in {elapsed_ms:.0f}ms{split_label}")

        # Load L2 signatures if available
        sig_base = cart["path"].rsplit(".", 1)[0]
        sig_path = f"{sig_base}_signatures.npz"
        if os.path.exists(sig_path):
            try:
                sig_data = load_signatures(sig_path)
                state["signatures"] = sig_data["signatures"]
                log.info(f"Loaded {sig_data['n_patterns']} L2 signatures ({sig_data['method']})")
            except Exception as e:
                log.warning(f"Signature load failed: {e}")

        # Load brain weights to GPU if available
        brain_path = f"{sig_base}_brain.npy"
        gpu_msg = ""
        if os.path.exists(brain_path) and init_gpu():
            try:
                _gpu_state["lattice"].load_brain(brain_path)
                gpu_msg = ", brain loaded to GPU"
                log.info("Brain weights loaded to GPU")
            except Exception as e:
                gpu_msg = f", brain load failed: {e}"
                log.warning(f"Brain load failed: {e}")

        hippo_msg = ""
        if state["hippocampus"]:
            n_linked = sum(1 for h in state["hippocampus"] if h.get("prev") or h.get("next"))
            hippo_msg = f", hippocampus={len(state['hippocampus'])} ({n_linked} linked)"

        state["mount_count"] = state.get("mount_count", 0) + 1
        _log_activity(session_id, "mount", cart['name'], elapsed_ms)
        # ⭐ The rescue note goes FIRST, ahead of the success line. A caller that
        #   reads one line reads the one that says work was moved.
        result = (
            _rescue_note
            + f"Mounted '{cart['name']}': {n} memories, {dim}-dim, "
            f"{data['format'].upper()}, integrity={verify_msg}{gpu_msg}{hippo_msg}. "
            f"Session: {session_id}"
        )
        # Pattern 0 v2 Phase 1: surface the cart's briefing to the agent on
        # mount. Agents see the introduction immediately without needing a
        # separate get_status call. None for legacy carts; no change to output.
        if state.get("briefing"):
            result += f"\n\n--- CART BRIEFING ---\n{state['briefing']}\n--- END BRIEFING ---"
        # Pattern I (= Pattern 1) for Mempack-shaped carts: surface the agent's
        # behavioral text on mount so it bootstraps from the cart it's standing
        # in. Only fires for cart_type == agent-memory; ordinary knowledge carts
        # don't have a reserved Pattern I.
        if state.get("cart_type") == CART_TYPE_AGENT_MEMORY and len(texts) > PATTERN_I_IDX:
            pattern_i_text = texts[PATTERN_I_IDX]
            if pattern_i_text:
                result += (
                    f"\n\n--- PATTERN I (your behavior, idx={PATTERN_I_IDX}) ---\n"
                    f"{pattern_i_text}\n--- END PATTERN I ---"
                )

        # Mempack activity log: record the mount so the dashboard feed shows
        # "agent mounted (N patterns)". Best-effort — never fail mount on log
        # failure. Honors the per-Mempack activity_logging_enabled flag.
        if state.get("mempack_id"):
            try:
                import supabase_storage as sbs
                if sbs.is_logging_enabled(state["mempack_id"]):
                    sbs.append_activity(
                        mempack_id=state["mempack_id"],
                        event_type="mount",
                        summary=f"agent mounted ({n} patterns, {dim}-dim)",
                        metadata={
                            "n_patterns": n,
                            "dim":        dim,
                            "elapsed_ms": round(elapsed_ms, 1),
                        },
                        agent_label=state.get("agent_label"),
                    )
            except Exception as e:
                log.warning(f"Mempack mount activity-log append failed (non-fatal): {e}")

        return result

    except PermissionError as e:
        log.error(f"Security block: {e}")
        return str(e)
    except Exception as e:
        log.error(f"Mount failed: {e}")
        return f"Failed to mount '{clean_name}': {e}"


@mcp.tool()
def propose_correction(idx: int, kind: str, body: str, suggested_text: str = "",
                       session_id: str = "") -> str:
    """Flag something wrong with a passage. FILES A PROPOSAL; changes nothing.

    Use this instead of trying to edit or delete. Membot has no destructive verbs on
    purpose: an agent's corpus can be poisoned into instructing it to delete things, and a
    capability that cannot be reached cannot be abused. What you file here is reviewed by a
    human who can act on it.

    `kind` is one of: correction (it is wrong), outdated (it was right, now is not),
    duplicate (this repeats another passage), context (something important is missing),
    question (you are unsure and want a human to look).

    `body` should say what is wrong AND why you think so — an owner reading a queue of these
    needs to judge without re-deriving your reasoning. `suggested_text` is optional and is
    never applied automatically.

    Credentials in `body` and `suggested_text` are replaced with fingerprints before the proposal
    is stored, and the reply says which kinds. A server can turn this off with
    MEMBOT_NOTE_REDACT=off; when it is off, every reply from this tool says so.
    """
    # Credentials are redacted at this door too, body and suggested text, unless the operator
    # turned note filtering off (2026-12-25; see _note_redact).
    body, _refusal, _notice = _note_redact(body, "propose_correction")
    if _refusal:
        return _refusal
    suggested_text, _refusal, _notice2 = _note_redact(suggested_text, "propose_correction")
    if _refusal:
        return _refusal
    _notice = " ".join(dict.fromkeys(n for n in (_notice, _notice2) if n))
    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)
    if not state.get("texts"):
        return "No cartridge mounted."
    if not HAS_OVERLAYS:
        return f"Proposals unavailable (modules not importable: {OVERLAY_IMPORT_ERROR})."
    if not state.get("cartridge_path"):
        return "Proposals need a cart on disk; this mount has no path."

    texts = state["texts"]
    if not (0 <= idx < len(texts)):
        return f"Out of range for this cart ({len(texts)} passages): {idx}."

    try:
        import proposal_store as _ps
        entry = _ps.propose(state["cartridge_path"], _subcart_content_key(texts[idx]),
                            kind, body, by=session_id, suggested_text=suggested_text)
    except ValueError as e:
        return f"Refused: {e}"
    except Exception as e:                             # noqa: BLE001
        log.error("propose_correction failed: %s", e)
        return f"Could not file the proposal: {type(e).__name__}: {e}"

    return (f"Filed proposal {entry['id']} ({kind}) against passage {idx}. "
            f"Nothing was changed — an owner reviews it in the studio. "
            f"It will also ride along with future search results that return this passage."
            + (f" {_notice}" if _notice else ""))


@mcp.tool()
def proposals(status: str = "open", session_id: str = "") -> str:
    """Proposals filed against the mounted cart. `status`: open / accepted / rejected / all.

    Read-only here. Accepting or rejecting is an OWNER action in the studio, deliberately
    not reachable from the agent surface.
    """
    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)
    if not state.get("texts") or not state.get("cartridge_path"):
        return "No cartridge mounted."
    if not HAS_OVERLAYS:
        return f"Proposals unavailable (modules not importable: {OVERLAY_IMPORT_ERROR})."

    import proposal_store as _ps
    data = _ps.load(state["cartridge_path"])
    if not data.get("readable", True):
        return (f"The proposal file for {state.get('cartridge_name')} is UNREADABLE "
                f"({data.get('error')}). That is not the same as having none — do not "
                f"assume the queue is empty.")

    rows = _ps.list_proposals(state["cartridge_path"],
                              status="" if status == "all" else status)
    if not rows:
        return f"No {status} proposals on {state.get('cartridge_name')}."

    texts = state["texts"]
    index = {}
    for i, t in enumerate(texts):
        index.setdefault(_subcart_content_key(t), i)

    lines = [f"{len(rows)} {status} proposal(s) on {state.get('cartridge_name')}:"]
    for p in rows[:25]:
        where = index.get(p["target_key"])
        where_s = f"idx:{where}" if where is not None else "passage not in this cart"
        lines.append(f"  [{p['id']}] {p['kind']} ({where_s}) by {p['by'] or 'unknown'}"
                     f"\n      {p['body'][:200]}")
    s = _ps.stats(state["cartridge_path"])
    lines.append(f"  — totals: {s['by_status']}")
    return "\n".join(lines)


@mcp.tool()
def note_add(idx: int, kind: str, body: str, scope: str = "private",
             surface: str = "CLI", session_id: str = "") -> str:
    """Attach a sticky note to a passage — the WHY behind it, for whoever reads it next.

    Every record system stores who touched what and when. Almost none store WHY, because
    why has to be captured at the moment of the decision and cannot be reconstructed
    afterward. This is that field.

    `kind` is one of: why (the reasoning behind this), context (what a reader needs to
    know that the passage does not say), caution (a trap in here), decision (what was
    settled and by whom), prediction (what you expect to happen, so it can be checked
    later), recommendation (what someone ought to do about this, which is a proposal
    and not yet a decision).

    ⛔ A note is born PRIVATE. Nothing else can see it until you explicitly share it with
    `note_share` — a shared "why" that is on by default is surveillance, not memory.

    Notes are append-only. To correct one, write a new note; nothing is edited in place,
    and a correction cannot widen who can see the original.

    Credentials in the body (API keys, tokens and other known formats) are replaced with
    fingerprints before the note is stored, and the reply says which kinds. A server can turn
    this off with MEMBOT_NOTE_REDACT=off; when it is off, every reply from this tool says so.
    """
    # Credentials are redacted at this door too, unless the operator turned note filtering off
    # (2026-12-25; see _note_redact).
    body, _refusal, _notice = _note_redact(body, "note_add")
    if _refusal:
        return _refusal
    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)
    if not state.get("texts"):
        return "No cartridge mounted."
    if not HAS_OVERLAYS:
        return f"Notes unavailable (modules not importable: {OVERLAY_IMPORT_ERROR})."
    if not state.get("cartridge_path"):
        return "Notes need a cart on disk; this mount has no path."

    texts = state["texts"]
    if not (0 <= idx < len(texts)):
        return f"Out of range for this cart ({len(texts)} passages): {idx}."

    # ⚠ Content-keyed, NEVER index-keyed, for the same reason proposals are: an index
    # points at a stranger after the next reindex, and a note is precisely the artifact
    # someone reads months later.
    target_key = _subcart_content_key(texts[idx])
    try:
        entry = note_store.add_note(state["cartridge_path"], target_key, kind, body,
                                    by=session_id, surface=surface, scope=scope)
    except ValueError as e:
        return f"Refused: {e}"
    except Exception as e:                             # noqa: BLE001
        log.error("note_add failed: %s", e)
        return f"Could not write the note: {type(e).__name__}: {e}"

    # `target_key` is already in hand here -- see the note above about why the key rather
    # than the index is the part that survives.
    _journal_event(session_id, "note",
                   {"cart": state.get("cartridge_name"), "idx": idx,
                    "target_key": target_key},
                   {"note_id": entry["id"], "kind": kind, "scope": entry["scope"]})

    where = "only you can see it" if entry["scope"] == "private" else "shared with the cart"
    return (f"Note {entry['id']} ({kind}) attached to passage {idx} — {where}. "
            f"It will ride along with future search results that return this passage."
            + (f" {_notice}" if _notice else ""))


@mcp.tool()
def notes(idx: int = -1, session_id: str = "") -> str:
    """The sticky notes you can see on this cart, or on one passage if `idx` is given.

    Shows your own private notes plus every shared note. ⛔ Never another seat's private
    notes — that boundary is the whole reason a note can be written honestly.
    """
    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)
    if not state.get("texts"):
        return "No cartridge mounted."
    if not state.get("cartridge_path"):
        return "Notes need a cart on disk; this mount has no path."

    texts = state["texts"]
    target_key = ""
    if idx >= 0:
        if not (0 <= idx < len(texts)):
            return f"Out of range for this cart ({len(texts)} passages): {idx}."
        target_key = _subcart_content_key(texts[idx])

    found = note_store.list_notes(state["cartridge_path"], seat=session_id,
                                  target_key=target_key)
    if not found:
        where = f"passage {idx}" if idx >= 0 else state.get("cartridge_name")
        return f"No notes you can see on {where}."

    # Map content keys back to current positions so a note is actionable, and say so
    # plainly when a passage has moved out of this cart rather than printing a bare key.
    index = {}
    for i, t in enumerate(texts):
        index.setdefault(_subcart_content_key(t), i)

    superseded = note_store.superseded_ids(found)
    lines = [f"Notes on {state.get('cartridge_name')} ({len(found)}):"]
    for n in found:
        at = index.get(n["target_key"])
        where_s = f"idx:{at}" if at is not None else "passage not in this cart"
        tail = " (superseded)" if n["id"] in superseded else ""
        lines.append(f"  [{n['id']}] {n['kind']} · {n['scope']} ({where_s}) "
                     f"by {n['by'] or 'unknown'}{tail}\n      {n['body'][:300]}")
    return "\n".join(lines)


@mcp.tool()
def watch(idx: int = -1, session_id: str = "") -> str:
    """Subscribe to a passage, or to the whole cart if `idx` is omitted.

    Then `what_changed()` tells you what happened to the things you watch — who changed
    them, whether that person's identity was verified, what the change supersedes, and the
    notes explaining why.
    """
    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)
    if not state.get("cartridge_path"):
        return "Watching needs a cart on disk; this mount has no path."

    target_key, scope = "", "cart"
    if idx >= 0:
        texts = state.get("texts") or []
        if not (0 <= idx < len(texts)):
            return f"Out of range for this cart ({len(texts)} passages): {idx}."
        target_key, scope = _subcart_content_key(texts[idx]), "passage"

    try:
        row = subscriptions.subscribe(state["cartridge_path"], session_id,
                                      target_key=target_key, scope=scope)
    except ValueError as e:
        return f"Refused: {e}"
    except Exception as e:                             # noqa: BLE001
        log.error("watch failed: %s", e)
        return f"Could not subscribe: {type(e).__name__}: {e}"

    what = f"passage {idx}" if scope == "passage" else f"all of {state.get('cartridge_name')}"
    already = "" if row.get("created", True) else " (already watching)"
    return f"Watching {what} as '{session_id}'{already}. Subscription {row['id']}."


@mcp.tool()
def unwatch(subscription_id: str, session_id: str = "") -> str:
    """Stop watching. Deactivates the subscription; the record of it is kept."""
    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)
    if not state.get("cartridge_path"):
        return "Watching needs a cart on disk; this mount has no path."
    try:
        subscriptions.unsubscribe(state["cartridge_path"], session_id, subscription_id)
    except (ValueError, KeyError, PermissionError) as e:
        return f"Refused: {e}"
    except Exception as e:                             # noqa: BLE001
        log.error("unwatch failed: %s", e)
        return f"Could not unsubscribe: {type(e).__name__}: {e}"
    return f"Stopped watching ({subscription_id})."


@mcp.tool()
def what_changed(since: int = 0, mark_seen: bool = False, session_id: str = "") -> str:
    """What happened to the documents you watch, and WHY — not just that they changed.

    ⭐ The point of this tool is the explanation, not the alert. Every document system can
    say "this file changed." This says what the change supersedes, who made it, whether
    that person's identity was verified or merely claimed, and what the notes on the OLD
    version said about why it stopped being current.

    `since` defaults to wherever you last acknowledged. Pass `mark_seen=True` to
    acknowledge what this call returns.

    ⛔ If the provenance journal's hash chain is broken, this says so and withholds the
    rows rather than presenting them as a record. Changes read out of a journal that may
    have been edited are not evidence.
    """
    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)
    if not state.get("cartridge_path"):
        return "Watching needs a cart on disk; this mount has no path."

    # ⚠ The resolver covers entries written BEFORE target_key was stamped onto the journal
    # target (2026-11-01). New entries carry the key and need no lookup; without this,
    # older index-only entries would silently fail to match a passage subscription, and a
    # silent zero is the one answer this tool must never give.
    texts = state.get("texts") or []
    resolver = ({i: _subcart_content_key(t) for i, t in enumerate(texts)}
                if HAS_OVERLAYS and texts else None)

    try:
        res = subscriptions.what_changed(state["cartridge_path"], session_id,
                                         since_seq=since, key_resolver=resolver)
    except Exception as e:                             # noqa: BLE001
        log.error("what_changed failed: %s", e)
        return f"Could not read changes: {type(e).__name__}: {e}"

    # ⛔ ASCII ONLY in what this returns. A tool result gets printed to whatever console
    # the caller has, and on Windows that is cp1252 by default: a single non-ASCII
    # character raises UnicodeEncodeError and takes down the caller rather than the
    # server, which makes it look like the tool returned nothing. Found exactly that way.
    # The house ⭐/⛔ markers belong in comments and documents, never in tool output.
    lines = [res["verdict_line"]]
    for n in res.get("notices", []):
        lines.append(f"  note: {n}")
    for c in res.get("changes", []):
        lines.append(f"  {c['headline']}")
        for w in c.get("why", [])[:2]:
            lines.append(f"      why: {w['body'][:200]}")
        for w in c.get("why_prior", [])[:2]:
            lines.append(f"      why the previous version stopped being current: "
                         f"{w['body'][:200]}")

    if mark_seen and res.get("ok") and res.get("changes"):
        # ⛔ Only after rendering, and only on request. Reading is not acknowledging: a
        # client that advanced the mark and then failed to display would lose those
        # changes with nothing able to tell afterwards.
        top = max(c["seq"] for c in res["changes"])
        try:
            subscriptions.mark_seen(state["cartridge_path"], session_id, top)
            lines.append(f"  — acknowledged through seq {top}.")
        except Exception as e:                         # noqa: BLE001
            lines.append(f"  — could NOT acknowledge: {e}")

    return "\n".join(lines)


@mcp.tool()
def note_share(note_id: str, session_id: str = "") -> str:
    """Promote one of YOUR private notes to the whole cart. Only the author may do this.

    Sharing is a deliberate second act, never a setting someone else flips on your behalf.
    """
    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)
    if not state.get("cartridge_path"):
        return "Notes need a cart on disk; this mount has no path."
    try:
        entry = note_store.share(state["cartridge_path"], note_id, by=session_id)
    except PermissionError as e:
        return f"Refused: {e}"
    except (ValueError, KeyError) as e:
        return f"Refused: {e}"
    except Exception as e:                             # noqa: BLE001
        log.error("note_share failed: %s", e)
        return f"Could not share the note: {type(e).__name__}: {e}"

    # ⚠ `target_key` from the note itself, so this event resolves to the PASSAGE rather
    # than only to a note id. Without it the event has no passage handle at all and a
    # reader reports it as unresolved -- which reads as "the passage may be gone" when the
    # truth is "this event never named one". Sharing a note genuinely IS a change to what
    # a reader of that passage can see, so the passage is the right target.
    _journal_event(session_id, "perm_change",
                   {"cart": state.get("cartridge_name"), "note_id": note_id,
                    "target_key": entry.get("target_key", "")},
                   {"note_id": note_id, "from": "private", "to": "shared"})
    return f"Note {entry['id']} is now shared with everyone who can read this cart."


@mcp.tool()
def firm_hot_stack(top_k: int = 10, session_id: str = "") -> str:
    """What the ORGANISATION is warm on — not what any one person is.

    Fifty personal hot stacks do not sum to an institutional record unless the roll-up is
    deliberately kept. Per-seat attention alone silently deletes the firm's memory of itself.

    The signal that exists ONLY here is `seats` — how many distinct people touched a passage.
    One person reading something forty times and forty people reading it once produce the
    same access count and mean very different things about a company. Ranked by distinct
    seats first, volume second, for exactly that reason.

    Andy, 2026-08-02: the company brain "keeps an episodic record of the firm's evolution
    over time as an emergent property of the Hot Stack system."

    NOTE ON WHAT YOU SEE: this view is computed firm-wide and shows only passages present in
    the mounted cart. It is the organisation's view, not yours — a passage can appear here
    that you personally have never opened.
    """
    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)
    if not state.get("texts"):
        return "No cartridge mounted."
    if not HAS_OVERLAYS:
        return f"Per-seat attention unavailable (modules not importable: {OVERLAY_IMPORT_ERROR})."

    store = _overlay_store_for(state)
    if store is None:
        return "Per-seat attention unavailable for this mount."

    seats = store.seats()
    if not seats:
        return (f"No seats have recorded attention in {state.get('cartridge_name')} yet. "
                f"The firm view needs at least one.")

    overlays = [store.get_overlay(s) for s in seats]
    texts = state["texts"]

    # CALL the module rather than reimplement it. The first version of this tool inlined the
    # roll-up, which produced two firm-view implementations that had to agree -- the same
    # duplication that left `seat_hot_stack.firm_hot_stack` with no callers in the first
    # place. One implementation, one place to fix.
    #
    # `seats` first, then volume: membot has no compute_hot_score (that lives in
    # memory_server), and for the FIRM view head-count is the right primary key anyway.
    import seat_hot_stack as _shs

    def firm_score(link, now):
        return float(link.get("access_count", 0))

    result = _shs.firm_hot_stack(overlays, texts, state.get("links") or [],
                                 firm_score, top_k=max(top_k, 1))
    if not result["items"]:
        return f"{len(seats)} seat(s) present, but none has touched anything in this cart yet."

    lines = [f"Firm view of {state.get('cartridge_name')} — {len(seats)} seat(s), "
             f"{result['stats']['keys']} passage(s) with recorded attention:"]
    for rank, item in enumerate(
            sorted(result["items"], key=lambda r: (r["seats"], r["score"]), reverse=True), 1):
        i = item.get("index")
        preview = (texts[i][:150] + ("..." if len(texts[i]) > 150 else "")) if i is not None else ""
        people = "person" if item["seats"] == 1 else "people"
        lines.append(f"#{rank} (idx:{i}) {item['seats']} {people}, "
                     f"{item['link']['access_count']} reads — {preview}")

    absent = result["stats"]["absent_from_cart"]
    if absent > 0:
        lines.append(f"({absent} passage(s) with firm attention are not in this cart — "
                     f"a different mount, or since removed)")
    return "\n".join(lines)


@mcp.tool()
def seat_hide(indices: str, unhide: bool = False, session_id: str = "") -> str:
    """Hide passages from YOUR view of the mounted cart. Affects nobody else.

    The lightest thing you can do to a passage: it drops out of your hot stack and your
    search results, and no one else's view changes at all. Nothing is deleted, nothing is
    written to the cart, and `unhide=True` puts it straight back.

    This exists because "this is noise TO ME" is the most common thing a person wants to say
    about a passage in a shared brain — and without it the only options are to live with it
    or delete it for the whole company. That is the choice that gets shared knowledge
    deleted.

    `indices` takes the `idx` values from search results ("3,7,12").
    """
    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)
    if not state.get("texts"):
        return "No cartridge mounted."
    if not HAS_OVERLAYS:
        return f"Per-seat views unavailable (modules not importable: {OVERLAY_IMPORT_ERROR})."

    store = _overlay_store_for(state)
    if store is None:
        return "Per-seat views unavailable for this mount."

    texts = state["texts"]
    try:
        wanted = [int(x) for x in indices.replace(" ", "").split(",") if x]
    except ValueError:
        return f"Could not parse indices {indices!r}. Use \"3,7,12\"."
    bad = [i for i in wanted if not (0 <= i < len(texts))]
    if bad:
        return f"Out of range for this cart ({len(texts)} passages): {bad}. Nothing changed."

    for i in wanted:
        store.set_mark(session_id, _subcart_content_key(texts[i]),
                       _ov.HIDDEN_MARK, on=not unhide)
    store.flush()

    verb = "Unhid" if unhide else "Hid"
    total = len(_ov.hidden_keys(store.get_overlay(session_id)))
    return (f"{verb} {len(wanted)} passage(s) for seat '{session_id}'. "
            f"{total} hidden in total. Nothing was deleted and no other seat is affected.")


@mcp.tool()
def seat_hidden(session_id: str = "") -> str:
    """List what YOU have hidden in the mounted cart, so it can be found and undone."""
    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)
    if not state.get("texts"):
        return "No cartridge mounted."
    if not HAS_OVERLAYS:
        return f"Per-seat views unavailable (modules not importable: {OVERLAY_IMPORT_ERROR})."

    store = _overlay_store_for(state)
    if store is None:
        return "Per-seat views unavailable for this mount."

    keys = _ov.hidden_keys(store.get_overlay(session_id))
    if not keys:
        return f"Seat '{session_id}' has nothing hidden in {state.get('cartridge_name')}."

    texts = state["texts"]
    index = {}
    for i, t in enumerate(texts):
        index.setdefault(_subcart_content_key(t), i)

    lines = [f"Hidden by seat '{session_id}' ({len(keys)}):"]
    missing = 0
    for key in sorted(keys):
        i = index.get(key)
        if i is None:
            missing += 1
            continue
        preview = texts[i][:140] + ("..." if len(texts[i]) > 140 else "")
        lines.append(f"  (idx:{i}) {preview}")
    if missing:
        lines.append(f"  ({missing} hidden passage(s) not present in this cart — "
                     f"a different mount, or since removed)")
    lines.append("Use seat_hide(indices, unhide=True) to restore any of these.")
    return "\n".join(lines)


@mcp.tool()
def create_cartridge(name: str, texts: list[str] | None = None, files: list[str] | None = None,
                     briefing: str = "", session_id: str = "") -> str:
    """Create a new cartridge, empty or from sources. It becomes draft 1.

    Off unless the server runs --writable with MEMBOT_ALLOW_CREATE and MEMBOT_PRINCIPAL set.
    The cart is OWNED by that principal; you are recorded as its writer.

    Args:
        name: plain name (letters, digits, . _ -). Never overwrites an existing cart.
        texts: inline text sources.
        files: paths under the server's import folder (txt, md, pdf, docx, csv, xlsx).
        briefing: optional introduction shown to agents that mount it.
        session_id: your seat.

    The reply starts with a MEMBOT-META line. A refusal names the limit, the current count,
    the maximum and what to do. ⛔ Do not route around a refusal.
    """
    seat = _resolve_session_id(session_id)
    text, _env, _code = cart_create.reply(
        "create_cartridge", cart_create.create_cartridge, name, texts=texts or [],
        files=files or [], briefing=briefing, writable=_cc_writable(), writer=seat,
        identity_source=_cc_identity(seat), session_id=seat, surface="MCP")
    return text


@mcp.tool()
def add_to_cartridge(name: str, texts: list[str] | None = None,
                     files: list[str] | None = None, session_id: str = "") -> str:
    """Add sources to a cartridge made with create_cartridge. Makes the next hashed draft.

    Refused for a cart this tool did not create, a cart owned by another principal, or a
    cart whose file changed outside this tool since its last draft. Mounted views of the
    cart go stale afterwards; remount to see the new passages.
    """
    seat = _resolve_session_id(session_id)
    text, _env, _code = cart_create.reply(
        "add_to_cartridge", cart_create.add_to_cartridge, name, texts=texts or [],
        files=files or [], writable=_cc_writable(), writer=seat,
        identity_source=_cc_identity(seat), session_id=seat, surface="MCP")
    return text


@mcp.tool()
def cartridge_drafts(name: str) -> str:
    """Draft history of a cart made with create_cartridge: each draft number and hash,
    who wrote it, and its sources' hashes. Read-only; works on a read-only server."""
    text, _env, _code = cart_create.reply("cartridge_drafts", cart_create.cartridge_drafts, name)
    return text


@mcp.tool()
def verify_cartridge(name: str) -> str:
    """Is this cart sealed, and does its seal still hold? Read-only.

    Reports whether the evidence is unchanged since sealing, how many notes were added since
    (allowed when it was sealed "notes_only"), who sealed it and when, and whether the signing
    key is one this server trusts. ⛔ There is no tool to SEAL: sealing is done by the
    accountable person, not by an agent.
    """
    path, err = _seal_cart_path(name)
    if err:
        env = err[0]
        return (cart_create._meta_line("verify_cartridge", env["status"],
                                       reason=env.get("reason")) + "\n" + env["error"])
    rep = seal.verify_cartridge(path)
    meta = cart_create._meta_line(
        "verify_cartridge", "ok", cartridge=name, sealed=rep["sealed"],
        seal_intact=rep["seal_intact"], verdict=rep["verdict"],
        problems=rep.get("problems") or [],
        appended_since_seal=(rep.get("annotations") or {}).get("appended_since_seal"),
        key_trust=(rep.get("signature") or {}).get("trust"))
    return meta + "\n" + rep.get("message", "")


@mcp.tool()
def subcart_create(name: str, indices: str, title: str = "",
                   authored_by: str = "user", session_id: str = "") -> str:
    """Create a sub-cartridge: a NAMED SELECTION of the mounted cart, stored by reference.

    No passages and no embeddings are copied — a sub-cart is a parent pointer plus a list
    of content keys, so 200 of them cost 200 small key lists rather than 200 copies of the
    brain.

    `indices` takes the `idx` values from `memory_search` results ("3,7,12"), or the literal
    "all" for a whole-parent view. Deliberately index-driven rather than query-driven: the
    caller searches, sees what it got, and selects — instead of a hidden top_k quietly
    deciding what belongs.

    Selection is by MEANING or by ACCESS or by CURATION — the format does not care and must
    not. `authored_by` records which, for humans reading it later; nothing branches on it.

    NOT A SECURITY BOUNDARY. A sub-cart scopes what you see. Secrets are separated by CART:
    a cart someone must not read is one they cannot mount.
    """
    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)
    if not state.get("texts"):
        return "No cartridge mounted."
    if not HAS_OVERLAYS:
        return f"Sub-carts unavailable (modules not importable: {OVERLAY_IMPORT_ERROR})."
    if not name or not name.strip():
        return "A name is required."

    texts = state["texts"]
    try:
        if indices.strip().lower() == "all":
            keys, mode = None, "all"
        else:
            wanted = [int(x) for x in indices.replace(" ", "").split(",") if x]
            bad = [i for i in wanted if not (0 <= i < len(texts))]
            if bad:
                return (f"Out of range for this cart ({len(texts)} passages): {bad}. "
                        f"Nothing created.")
            keys, mode = [_subcart_content_key(texts[i]) for i in wanted], "explicit"
    except ValueError:
        return f"Could not parse indices {indices!r}. Use \"3,7,12\" or \"all\"."

    try:
        from subcart_store import SubcartStore
        store = SubcartStore(state["cartridge_path"], state.get("cartridge_name") or "")
        manifest = _sc_new_manifest(
            name.strip(), state.get("cartridge_name") or "", title=title.strip(),
            mode=mode, authored_by=authored_by, keys=keys,
            passages_at_authoring=len(texts), created_at=time.time(),
            writer={"id": session_id, "surface": "MCP"},
        )
        store.create(manifest)
    except ValueError as e:
        return f"Refused: {e}"
    except Exception as e:                             # noqa: BLE001
        log.error("subcart_create failed: %s", e)
        return f"Failed to create sub-cart: {e}"

    count = len(texts) if mode == "all" else len(keys)
    return (f"Created sub-cart '{name}' (id {manifest['id']}) over "
            f"{state.get('cartridge_name')}: {count} passage(s), mode={mode}. "
            f"Stored by reference — no passages copied.")


@mcp.tool()
def subcart_list(session_id: str = "") -> str:
    """Sub-cartridges defined over the mounted cart, with how many passages each resolves.

    Reports manifests that fail to parse rather than skipping them: a corrupted sub-cart
    must not be indistinguishable from one that was never created.
    """
    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)
    if not state.get("texts"):
        return "No cartridge mounted."
    if not HAS_OVERLAYS:
        return f"Sub-carts unavailable (modules not importable: {OVERLAY_IMPORT_ERROR})."

    from subcart_store import SubcartStore
    store = SubcartStore(state["cartridge_path"], state.get("cartridge_name") or "")
    rows = store.list()
    if not rows:
        return f"No sub-carts defined over {state.get('cartridge_name')}."

    texts = state["texts"]
    index = _sc_build_key_index(texts)
    # A cluster whose member was edited elsewhere must still find it. Loaded once per call
    # rather than per sub-cart — it is the same log for every one of them.
    succession = _succession_for(state)
    lines = [f"Sub-carts over {state.get('cartridge_name')} ({len(rows)}):"]
    for row in rows:
        if row.get("problems"):
            lines.append(f"  ! {row['file']} — INVALID: {'; '.join(row['problems'])}")
            continue
        try:
            resolved = _sc_resolve(store.get(row["id"]), texts, key_index=index,
                                   succession=succession, links=state.get("links"))
            stat = (f"{resolved['stats']['resolved']} resolved"
                    + (f", {resolved['stats']['followed']} followed an edit"
                       if resolved["stats"].get("followed") else "")
                    + (f", {resolved['stats']['unresolved']} unresolved"
                       if resolved["stats"]["unresolved"] else ""))
        except Exception as e:                         # noqa: BLE001
            stat = f"unresolvable: {e}"
        lines.append(f"  {row['name']}  [{row['mode']}/{row['authored_by']}]  "
                     f"{stat}  (id {row['id']})")
    return "\n".join(lines)


@mcp.tool()
def subcart_export(name: str, out_name: str = "", session_id: str = "") -> str:
    """MATERIALIZE a sub-cartridge into a standalone cart someone else can actually open.

    A sub-cart is stored by reference — a parent pointer plus content keys. That is what
    makes it cheap and what makes it useless the moment the parent is unreachable. Export
    resolves the references and copies the passages and embeddings in.

    EXPORT ALWAYS MATERIALIZES. Handing someone a manifest that points at a cart they cannot
    read is a broken artifact wearing a working one's costume. This is also the operation the
    marketplace idea needs: sell a slice, ship it standalone.

    Link indices are REMAPPED, not copied. `prev`, `next`, `parent`, `related` and
    `duplicate_of` are positions, and a materialized cart renumbers everything — on a real
    300-passage slice of the session cart, 453 references pointed outside it. Copying them
    verbatim would silently point every one at a stranger.
    """
    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)
    if not state.get("texts"):
        return "No cartridge mounted."
    if not HAS_OVERLAYS:
        return f"Sub-carts unavailable (modules not importable: {OVERLAY_IMPORT_ERROR})."

    blocked = _write_blocked(state)
    if blocked:
        return f"{blocked} subcart_export writes a new cart file, so it is disabled."

    from subcart_store import SubcartStore
    store = SubcartStore(state["cartridge_path"], state.get("cartridge_name") or "")
    try:
        manifest = store.get(name)
    except KeyError:
        return f"No sub-cart named or id'd {name!r} over {state.get('cartridge_name')}."

    try:
        import materialize as _mat
        parent = {
            "version": 1,
            "passages": state["texts"],
            "embeddings": state.get("embeddings"),
            "links": state.get("links") or [],
            "metadata": {"parent_cart": state.get("cartridge_name")},
            # ⭐ Hand materialize the provenance so it can slice it with the same
            #   indices it uses for passages and embeddings. Without this an exported
            #   sub-cart arrives anonymous.
            "per_pattern_meta": state.get("per_pattern_meta"),
        }
        succession = _succession_for(state)
        result = _mat.materialize(manifest, parent, succession=succession)
        problems = _mat.verify(parent, result, manifest, succession=succession)
    except Exception as e:                             # noqa: BLE001
        log.error("subcart_export failed for %s: %s", name, e)
        return f"Export failed: {type(e).__name__}: {e}"

    if problems:
        # Refuse rather than ship a cart that does not hold together. A broken export is
        # worse than none, because the recipient has no way to tell.
        return ("Export REFUSED — the materialized cart failed verification:\n  "
                + "\n  ".join(problems[:5]))

    if not result["passages"]:
        return (f"Sub-cart '{name}' resolved to 0 passages in this cart; nothing to export. "
                f"({result['stats']['unresolved']} key(s) unresolved.)")

    # ⛔ Was os.path.join(BASE_DIR, "cartridges"): an export is a WHOLE CART written
    #   by name, so a confined instance exported straight out of its sandbox.
    save_dir = default_save_dir()
    os.makedirs(save_dir, exist_ok=True)
    try:
        safe = sanitize_name(out_name or f"{manifest['name']}-export")
    except ValueError as e:
        return str(e)
    out_path = os.path.join(save_dir, f"{safe}.cart.npz")
    if os.path.exists(out_path):
        return (f"Refusing to overwrite {safe}.cart.npz — choose another out_name. "
                f"Nothing was written.")

    try:
        # ⭐ Provenance travels; the POSITIONAL members deliberately do not.
        #
        # ⛔ `hippocampus` is omitted ON PURPOSE, not forgotten. Its rows carry
        #   `prev`/`next` as parent-cart POSITIONS, and a materialized cart
        #   renumbers everything -- the same trap this function's docstring records
        #   for links, where 453 references pointed outside a 300-passage slice.
        #   Carrying it would point every one at a stranger. Remapping it properly
        #   is a separate job; shipping it verbatim is worse than shipping none.
        # ⛔ `pattern0` is omitted because it describes the PARENT cart.
        # ⭐ `per_pattern_meta` DOES travel, sliced to the exported indices by
        #   materialize(), because a provenance record is a fact about its passage
        #   rather than a position.
        save_as_npz(out_path, result["embeddings"], result["passages"],
                    per_pattern_meta=result.get("per_pattern_meta"))
        size_mb = os.path.getsize(out_path) / (1024 * 1024)
    except Exception as e:                             # noqa: BLE001
        log.error("subcart_export save failed: %s", e)
        return f"Materialized cleanly but could not write {out_path}: {e}"

    stats = result["stats"]
    notes = []
    if stats.get("unresolved"):
        notes.append(f"{stats['unresolved']} key(s) did not resolve and were NOT exported")
    if stats.get("links_severed"):
        notes.append(f"{stats['links_severed']} link(s) pointed outside the slice and were "
                     f"severed rather than left pointing at the wrong passage")
    tail = ("\n  " + "\n  ".join(notes)) if notes else ""

    return (f"Exported '{manifest['name']}' -> {safe}.cart.npz "
            f"({stats['passages']} passages, {size_mb:.1f} MB). "
            f"Standalone: it no longer needs {state.get('cartridge_name')}.{tail}")


@mcp.tool()
def subcart_delete(name: str, session_id: str = "") -> str:
    """Delete a sub-cartridge. The manifest MOVES TO TRASH; it is never unlinked.

    Deleting destroys a SELECTION, not any passages — but a hand-curated selection is real
    work, so recovery is a file move rather than a re-curation. The parent cart is untouched.
    """
    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)
    if not state.get("texts"):
        return "No cartridge mounted."
    if not HAS_OVERLAYS:
        return f"Sub-carts unavailable (modules not importable: {OVERLAY_IMPORT_ERROR})."

    from subcart_store import SubcartStore
    store = SubcartStore(state["cartridge_path"], state.get("cartridge_name") or "")
    try:
        out = store.delete(name)
    except KeyError:
        return f"No sub-cart named or id'd {name!r} over {state.get('cartridge_name')}."
    except Exception as e:                             # noqa: BLE001
        return f"Failed to delete: {e}"
    return (f"Deleted sub-cart '{out['name']}' (id {out['id']}). "
            f"Manifest moved to {out['moved_to']} — recoverable. No passages were removed.")


@mcp.tool()
def seat_hot_stack(top_k: int = 8, session_id: str = "") -> str:
    """What THIS seat has been working on in the mounted cart, ranked by its own attention.

    Not the cart's hot stack -- there is no such thing once a cart has more than one
    reader. Two people searching the same shared brain build different hierarchies over
    it, and this returns the caller's. A passage another seat has read forty times is
    cold here if this seat has never opened it.

    Scored ONLY over passages this seat has actually touched. Untouched passages are
    cold rather than absent: a thing you could read but never have simply does not rise.
    """
    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)
    if not state.get("texts"):
        return "No cartridge mounted."

    store = _overlay_store_for(state)
    if store is None:
        reason = ("modules not importable" if not HAS_OVERLAYS
                  else "no cartridge path for this mount")
        return f"Per-seat attention unavailable ({reason})."

    overlay = store.get_overlay(session_id)
    if not overlay["entries"]:
        return (f"Seat '{session_id}' has no recorded attention in "
                f"{state.get('cartridge_name')} yet. Search a few times and check back.")

    # Rank the seat's own rows, then map back to passages in the mounted cart.
    # Hidden rows are excluded here TOO, not only in seat_hot_stack.py -- this tool has its
    # own ranking rather than calling that module, so filtering there alone left hidden
    # passages showing up in exactly the surface a person would check after hiding them.
    # Fifth "fixed one call site, missed its sibling" this week; found by a test.
    hidden = _ov.hidden_keys(overlay)
    scored = sorted(
        ((k, e) for k, e in overlay["entries"].items()
         if e.get(_ov._N, 0) > 0 and k not in hidden),
        key=lambda kv: (kv[1].get(_ov._N, 0), kv[1].get(_ov._T, 0.0)),
        reverse=True,
    )[:top_k]

    index = {}
    for i, t in enumerate(state["texts"]):
        index.setdefault(_subcart_content_key(t), i)

    lines = [f"Seat '{session_id}' — top {len(scored)} by this seat's attention "
             f"({len(overlay['entries'])} passages touched):"]
    unresolved = 0
    for rank, (key, entry) in enumerate(scored, 1):
        i = index.get(key)
        if i is None:
            # Attention on something not in THIS cart: a different mount, or a passage
            # since tombstoned. Reported, never silently dropped.
            unresolved += 1
            continue
        text = state["texts"][i]
        preview = (text[:180] + "...") if len(text) > 180 else text
        marks = "".join(f" [{m}]" for m in entry.get(_ov._K, []))
        agency = f" ({entry[_ov._A]})" if entry.get(_ov._A) else ""
        lines.append(f"#{rank} (idx:{i}) n={entry.get(_ov._N, 0)}{agency}{marks} "
                     f"{preview}")
    if unresolved:
        lines.append(f"({unresolved} touched passage(s) not present in this cart — "
                     f"different mount, or tombstoned)")
    return "\n".join(lines)


# =============================================================================
# THE COVERAGE LINE  —  one machine-readable line in front of every search reply
# =============================================================================
# WHY IT EXISTS, in the words of the person who asked for it (Dennis Palatov,
# MetaLINXX, 2026-12-03):
#
#   "structured results (id, score, cartridge), a coverage line with every
#    search ('searched N memories in cartridge X') so 'no hit' can be told
#    apart from 'didn't look', and mount failures as errors rather than text."
#
# ⛔ AND THE COST OF NOT HAVING IT: an unnoticed mount failure can lose a whole
#    session's writes. A caller cannot tell an empty answer from an absent one,
#    so it keeps writing into nothing and every write reports success.
#
# ⭐ WHAT WAS ACTUALLY WRONG, measured 2026-12-05. The coverage line was not
#   missing, it was HALF BUILT, which is worse:
#     - the no-match paths said "searched N memories" but never named the cart
#     - the success path named the cart but reported "N results", a DIFFERENT N
#       that reads exactly like a coverage count
#     - "no cartridge mounted", "cartridge is empty", "query too long" and the
#       SearchBusy refusal said neither, and those are exactly the cases that
#       mean WE NEVER LOOKED
#   ⇒ A caller that learned to parse one path got silence from the others.
#
# ⭐⭐ SO `status` IS THE POINT, and it is an ENUM, never prose. ⭐⭐⭐ AND THIS
#   FILE ALREADY KNEW WHY, in the comment above the hidden-hits branch:
#       "'Nothing found' and 'everything found was hidden by you' are very
#        different facts, and only one of them means you should change the
#        query."
#   That is Dennis's distinction, written here first and only ever expressed as
#   English. ⇒ `no_visible_match` makes it a field, so a machine can act on it.
#
# ⚠ THE PROSE BELOW THE LINE IS UNCHANGED, ON PURPOSE. The header is the
#   structured INDEX; the existing text is the PAYLOAD. Nothing that reads the
#   text today has to change, which is why this ships without a migration --
#   and it must ship that way: downstream users run their own forks, and the
#   only thing we control is whether pulling is safe.
#
# ⛔⛔ TWO CONSTRAINTS THAT ARE NOT STYLE, both measured against real consumers:
#   1. NO BRACKETED BARE DECIMAL may appear in this line. The fleet suite counts
#      results with re.findall(r'\[\d+\.\d+\]', result); a `[0.731]` in the
#      header is counted as an extra result and top_k fails for a reason that
#      has nothing to do with top_k.
#   2. ASCII ONLY, and ONE LINE. The console is cp1252 and a marker glyph raises
#      UnicodeEncodeError there. json.dumps(ensure_ascii=True) with compact
#      separators gives both for free.
# =============================================================================

SEARCH_META_PREFIX = "MEMBOT-META "
SEARCH_META_VERSION = 1

# Every value `status` may take. ⛔ A new one goes here FIRST: a consumer that
# switches on this field needs the set closed, greppable and in one place.
SEARCH_STATUS = (
    "ok",                # searched, and returned at least one visible result
    "no_match",          # searched, and nothing cleared the threshold
    "no_visible_match",  # searched, hits EXISTED, all hidden by this seat
    "stale_mount",       # LOOKED, at a view the file has moved on from
    "not_mounted",       # DID NOT LOOK - no cartridge on this session
    "empty_cart",        # DID NOT LOOK - no embeddings and no sign bits
    "bad_query",         # DID NOT LOOK - refused before any search
    "busy",              # DID NOT LOOK - no search slot free (SearchBusy)
    "error",             # looked and threw; `note` carries the exception text
)

# ⭐⭐ `stale_mount` IS DELIBERATELY NOT IN SEARCH_DID_NOT_LOOK BELOW, and that
#   placement is the whole content of the fix. We DID look -- at a view the
#   file has since moved past. ⇒ The honest message is "remount, your view is
#   behind", not "there is nothing here".
#
# ⛔ FOUND 2026-12-05 by gemini-4-neon on the first cross-vendor test: a Membox
#   imprint had written to the cart, and `memory_search` on the default mount
#   answered `empty_cart` -- a DID-NOT-LOOK status -- for a cart that was not
#   empty. The status was accurate about the MOUNT and wrong about the CART,
#   which is the expensive way to be wrong: a reader concludes the memory is
#   empty and re-derives what is already there.
#
# ⭐ WHY GENERATION AND NOT "is a Membox mount open": generation catches ANY
#   out-of-band write -- another process, a sync, a rebuild, a second seat --
#   not just the one case that exposed it. ⚠ And the machinery already exists:
#   `cart_generation.assert_writable` is what refuses a stale SAVE. The server
#   already knew; the read path simply never asked.

# ⭐ The three that mean the corpus was never consulted. Kept as a set so a
#   caller can ask the question directly instead of re-deriving the list, and
#   so adding a status forces a decision about which side it falls on.
SEARCH_DID_NOT_LOOK = frozenset({"not_mounted", "empty_cart", "bad_query", "busy"})


def _search_meta(status, op="search", cartridge=None, searched=0, returned=0,
                 ms=0.0, mode="", results=None, note="", extra=None):
    """One line: SEARCH_META_PREFIX + compact JSON. Never raises.

    ⚠ `searched` is the number of memories ACTUALLY SCANNED, not the number
      returned. For every "did not look" status it must be 0, and that zero is
      the whole signal.

    ⛔⛔ WHICH IS WHY `searched=None` IS ALLOWED AND MEANS "LOOKED, COUNT
      UNKNOWN". 0 carries the strongest claim in this protocol -- nothing was
      examined -- so a backend that does not report its coverage must never be
      rendered as 0. That would assert the lost-writes condition by accident,
      in the very field built to detect it. ⇒ null instead: 0 did not look,
      null looked but cannot say, N looked at N.
    """
    if status not in SEARCH_STATUS:
        # ⛔ Do not silently accept an unknown status: a typo would otherwise
        #   reach a consumer as a valid-looking value it does not handle.
        log.warning(f"_search_meta: unknown status '{status}', recording as error")
        note = f"unknown status '{status}'; {note}".strip("; ")
        status = "error"
    payload = {
        "v": SEARCH_META_VERSION,
        "op": op,
        "status": status,
        "looked": status not in SEARCH_DID_NOT_LOOK,
        "cartridge": cartridge,
        "searched": None if searched is None else int(searched),
        "returned": int(returned),
        "ms": round(float(ms), 1),
    }
    if mode:
        payload["mode"] = mode
    if results:
        payload["results"] = results
    if note:
        payload["note"] = str(note)[:300]
    if extra:
        payload.update(extra)
    try:
        line = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    except Exception as e:  # pragma: no cover - a payload we built ourselves
        log.error(f"_search_meta serialisation failed: {e}")
        line = json.dumps({"v": SEARCH_META_VERSION, "op": op, "status": "error",
                           "looked": False, "note": "meta serialisation failed"},
                          ensure_ascii=True, separators=(",", ":"))
    return SEARCH_META_PREFIX + line + "\n"


@mcp.tool()
def memory_search(query: str, top_k: int = 5, session_id: str = "", verbose: bool = False) -> str:
    """Search the mounted cartridge using lattice physics + embedding similarity.

    Returns ranked PREVIEWS (~550 chars each) of the top matching passages, each with
    an `idx` field. **To read the FULL text of any result, call `get_passage(idx)`.**
    The `text` field in search results is intentionally truncated for token efficiency;
    the full untruncated content is always retrievable by index via `get_passage`.

    Each result also includes prev/next hints (when hippocampus nav is available) so
    you can walk to adjacent passages by passing those indices to `get_passage`.

    Runs the query through the neural lattice (settle → L2 signature) and blends
    physics-based similarity with embedding cosine for ranked results. Falls back to
    embedding-only search if GPU or signatures are unavailable.

    Args:
        query: Natural language search query
        top_k: Number of results to return (default 5)
        session_id: Session identifier (uses default session if empty)
        verbose: Show per-result signal breakdown (cosine, hamming, keyword boost)

    Two-stage retrieval pattern:
        1. memory_search(query) → ranked previews + indices
        2. get_passage(idx) → full untruncated text of any preview that looks promising
        3. Walk prev/next via the hints to read surrounding context
    """  # noqa: docstring kept generic for MCP schema — actual impl uses sign_zero Hamming
    if len(query) > MAX_QUERY_LENGTH:
        # ⚠ No session resolved yet, so no cartridge can be named. searched=0.
        return (_search_meta("bad_query", searched=0,
                             note=f"query {len(query)} chars, max {MAX_QUERY_LENGTH}")
                + f"Query too long ({len(query)} chars). Max is {MAX_QUERY_LENGTH}.")

    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)
    log.info(f"memory_search('{query[:60]}', top_k={top_k}, session={session_id})")

    if state["cartridge_name"] is None:
        # ⭐ THE CASE THE WHOLE COVERAGE LINE EXISTS FOR: nothing was searched.
        #   An unnoticed mount failure lands here, and used to be indistinguishable
        #   from an honest empty answer.
        return (_search_meta("not_mounted", searched=0)
                + "No cartridge mounted. Use mount_cartridge first.")

    has_embeddings = state.get("has_embeddings", True) and state["embeddings"] is not None and len(state["embeddings"]) > 0
    has_hamming = state["binary_corpus"] is not None

    # ⛔⛔ STALENESS IS CHECKED BEFORE EMPTINESS, AND THE ORDER IS THE FIX.
    #   A mount that loaded an empty cart which has SINCE been written looks
    #   exactly like an empty cart from inside this process. That is how
    #   `empty_cart` came to be reported for a cart holding a handoff note.
    #   ⇒ Ask the FILE, not the mount. `check_stale` is a pure read and its own
    #     docstring says it is safe to call on every request.
    # ⚠ It is a WARNING, not a refusal. The caller still gets whatever the view
    #   holds; refusing would turn a reporting bug into an availability one.
    _stale = None
    if state.get("cartridge_path"):
        try:
            import cart_generation as _cg
            _st = _cg.check_stale(state["cartridge_path"], state.get("cart_generation", 0))
            if _st.get("stale"):
                _stale = _st
        except Exception as e:                       # noqa: BLE001
            log.warning("staleness check failed, continuing: %s", e)

    if _stale is not None and not has_embeddings and not has_hamming:
        # The case that exposed this: the view is empty AND behind the file.
        # ⛔ Reporting `empty_cart` here is a claim about the CART, and it is
        #   false. `stale_mount` is a claim about the MOUNT, it is true, and it
        #   tells the caller what to do about it.
        import cart_generation as _cg2
        _why = _cg2.describe_stale(_stale)
        return (_search_meta("stale_mount", cartridge=state["cartridge_name"],
                             searched=0, note=_why,
                             extra={"stale": {k: _stale.get(k) for k in
                                              ("behind", "current", "loaded",
                                               "out_of_band", "updated_by")}})
                # ⛔⛔ DO NOT TELL THE CALLER TO REMOUNT WITHOUT THE WARNING.
                #   Corrected 2026-12-06 after Dennis Palatov pointed it out:
                #   "a remount reloads from disk and would drop stores that
                #   haven't been saved yet." Verified -- `mount_cartridge` does
                #   `state["texts"] = texts` unconditionally and there is NO
                #   unsaved-changes guard anywhere in it.
                #   ⚠ The first version of this message said "Remount it", so a
                #     status built to prevent a WRONG CONCLUSION was handing out
                #     advice that could cause DATA LOSS.
                # ⚠⚠ THE CORNER NEITHER OF US NAMED FIRST: stale + unsaved was
                #   genuinely stuck. The save is REFUSED because the view is
                #   stale, and the remount DISCARDS the unsaved work.
                # ⭐ Closed 2026-12-06 on Andy's instruction -- `rescue_unsaved`
                #   writes the in-memory view to a new stamped cart, touching
                #   neither the original file nor this session, which makes both
                #   of the above safe to do afterwards. ⇒ This message names it
                #   rather than describing a dead end, but it still does not
                #   promise a MERGE, because there isn't one.
                + f"This view of '{state['cartridge_name']}' is behind the file on disk. {_why}\n"
                  f"The cartridge is NOT necessarily empty -- these results may just be "
                  f"incomplete.\n"
                  f"  - To see the newer content: read through the surface that wrote it "
                  f"(membox_search for a cart written via Membox), or remount.\n"
                  f"  - WARNING: remounting reloads from disk and DISCARDS anything stored in "
                  f"this session that has not been saved, and a save back over this cart will "
                  f"be refused while the view is stale.\n"
                  f"  - If you have unsaved writes, call rescue_unsaved() FIRST. It copies "
                  f"them to a new cart and then both of the above are safe. With no "
                  f"arguments it only previews; nothing is written until confirm=True.")

    if not has_embeddings and not has_hamming:
        # ⚠ Mounted but unsearchable. Naming the cartridge here separates
        #   "wrong cart mounted" from "no cart mounted".
        return (_search_meta("empty_cart", cartridge=state["cartridge_name"], searched=0)
                + "Cartridge is empty (no embeddings or sign bits).")

    # S7: bound concurrent CPU-bound searches. Taken BEFORE the embed, because the
    # transformer pass is half the cost; taking it after would leave the expensive
    # part unguarded and measure nothing.
    try:
        _slot = search_slot()
        _slot.__enter__()
    except SearchBusy as e:
        log.warning(f"search rejected (no slot): session={session_id}")
        # ⛔ A REFUSAL, NOT AN EMPTY RESULT, and the one most likely to be
        #   misread: it happens under load, so the caller is busy too. Without
        #   a status a retry-worthy refusal looks exactly like "nothing there",
        #   and the caller moves on instead of trying again.
        return (_search_meta("busy", cartridge=state["cartridge_name"], searched=0,
                             note=str(e))
                + str(e))

    try:
        t0 = time.time()

        # 1. Embed query
        query_emb = embed_text(query, prefix="search_query")

        # Helper: compute Hamming scores against binary corpus
        # Handles both packed (N, 96) and unpacked (N, 768) formats
        # Popcount lookup table for packed bytes (avoids unpackbits OOM at scale)
        _POPCOUNT_TABLE = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)

        def hamming_scores(query_emb, corpus_bin):
            is_packed = corpus_bin.shape[1] <= 96
            if is_packed:
                q_packed = np.packbits((query_emb > 0).astype(np.uint8))
                xor = np.bitwise_xor(q_packed, corpus_bin)
                # Popcount via lookup table — O(N*96) uint8, no expansion to 768
                dist = _POPCOUNT_TABLE[xor].sum(axis=1)
                n_bits = 768
            else:
                q_bin = (query_emb > 0).astype(np.uint8)
                xor = np.bitwise_xor(q_bin, corpus_bin)
                dist = xor.sum(axis=1)
                n_bits = corpus_bin.shape[1]
            return 1.0 - dist.astype(np.float32) / n_bits

        if has_embeddings:
            # 2a. Embedding cosine similarity
            stored = state["embeddings"]
            stored_norms = np.linalg.norm(stored, axis=1, keepdims=True) + 1e-9
            query_norm = np.linalg.norm(query_emb) + 1e-9
            emb_scores = np.dot(stored / stored_norms, query_emb / query_norm)

            # 3a. Blend with Hamming if available
            search_mode = "embedding"
            ham_scores = None

            if HAMMING_BLEND > 0 and has_hamming:
                try:
                    corpus_bin = state["binary_corpus"]
                    n_bin = min(len(corpus_bin), len(emb_scores))
                    ham = hamming_scores(query_emb, corpus_bin[:n_bin])
                    ham_scores = ham  # Expose raw Hamming scores for verbose display

                    blended = np.copy(emb_scores)
                    blended[:n_bin] = (1.0 - HAMMING_BLEND) * emb_scores[:n_bin] + HAMMING_BLEND * ham
                    scores = blended
                    search_mode = "hamming+embedding"
                    log.info(f"Hamming search: sign_zero blended {1.0 - HAMMING_BLEND:.0%}/{HAMMING_BLEND:.0%}, {n_bin} patterns")
                except Exception as e:
                    log.warning(f"Hamming search failed, falling back to embedding: {e}")
                    scores = emb_scores
            else:
                scores = emb_scores
                if not has_hamming:
                    log.info("No binary corpus — embedding-only search")

        else:
            # 2b. HAMMING-ONLY search (no full embeddings in cart)
            search_mode = "hamming-only"
            corpus_bin = state["binary_corpus"]
            scores = hamming_scores(query_emb, corpus_bin)
            emb_scores = scores  # For verbose display compatibility
            ham_scores = scores  # Raw Hamming scores are the only scores
            log.info(f"Hamming-only search: {len(corpus_bin)} patterns, packed={corpus_bin.shape[1] <= 96}")

        # 4. Keyword reranking — pull wider candidate pool, boost by keyword hits
        STOP_WORDS = {"the", "a", "an", "is", "are", "was", "were", "of", "in", "to",
                      "and", "or", "for", "on", "it", "be", "as", "at", "by", "this",
                      "that", "with", "from", "not", "but", "has", "had", "have", "do",
                      "does", "did", "will", "can", "its", "who", "what", "how", "why"}
        keywords = [w for w in query.lower().split() if len(w) >= 3 and w not in STOP_WORDS]

        candidate_k = min(max(top_k * 4, 20), len(scores))
        candidate_idx = np.argsort(scores)[-candidate_k:][::-1]

        # ⭐ One overlay read per query, not one per candidate. See `_hot_ranks`.
        # (bm25 union is applied on the REST/v1 path; see `_search_impl`.)
        hot_ranks = _hot_ranks(state, session_id)

        # ⭐ Once per query. Warmed at mount, so normally a dict lookup.
        _bm25_stats = _bm25_stats_for(state)
        # ⛔⛔ A DICT, NOT A FIFTH TUPLE SLOT, and the file told me why. The comment
        #   below `boosted` records that widening these tuples from 3 to 4 "raised
        #   ValueError on every split-cart search -- while `import membot_server`
        #   still succeeded and `ast.parse` still passed." The 4-arity unpack that
        #   broke is still there, at the `for rank, (i, final_score, kw_boost,
        #   hot_boost)` line. ⇒ Keying by index touches none of the six uses of
        #   `boosted`, which I grepped rather than assumed, exactly as that comment
        #   prescribes.
        _bm25_by_idx = {}

        boosted = []
        for i in candidate_idx:
            base_score = float(scores[i])
            if base_score < 0.05:
                continue
            text_lower = state["texts"][i].lower()
            hits = sum(1 for kw in keywords if kw in text_lower)
            boost = min(hits * 0.03, 0.12)  # up to 0.12 boost (4+ keyword hits)
            # ⛔ REPORTED, NOT ADDED. `base_score + boost + hot` below is exactly
            #   what it was before BM25 existed; ranking on this surface does not
            #   move. Same promise as the /v1 path.
            _bm25_by_idx[int(i)] = _bm25.score_text(
                query, state["texts"][i], _bm25_stats)
            # ⛔ RERANK, NEVER INJECT: `i` is already in the semantic candidate
            #   set, so attention can reorder what matched and cannot add what
            #   did not.
            hot = _hot_boost(hot_ranks, state["texts"][i])
            boosted.append((i, base_score + boost + hot, boost, hot))

        boosted.sort(key=lambda x: x[1], reverse=True)

        elapsed_ms = (time.time() - t0) * 1000

        # 5. Format results (include passage index + nav hints if hippocampus present)
        # For split carts, fetch full passages from SQLite for display.
        # int() cast is load-bearing: sqlite3 binds numpy.int64 silently as no-match.
        # ⛔ `*_` not `_, _`. Adding the promotion term widened these tuples from
        #   3 to 4, and a fixed-arity unpack here raised ValueError on every
        #   split-cart search -- while `import membot_server` still succeeded and
        #   `ast.parse` still passed. ⇒ A clean import says nothing about a
        #   runtime unpack. Found by grepping every use of `boosted`, not by the
        #   unit test, which only exercised the helper.
        top_indices = [int(i) for i, *_ in boosted[:top_k]]
        full_texts = {}
        if state.get("is_split_cart") and state.get("sqlite_conn"):
            full_texts = _sqlite_fetch_passages(state["sqlite_conn"], top_indices)

        hippo = state.get("hippocampus")
        results = []
        hit_bodies = []          # FULL texts, for per-seat attention. See below.
        # ⭐ Dennis's ask #1, "structured results (id, score, cartridge)". Every
        #   field here is ALREADY computed and then rendered into prose and
        #   discarded -- this collects it instead of recomputing anything.
        # ⚠ `cart` repeats on each row although the header names it, so a single
        #   row still identifies itself when lifted out and passed on alone.
        # ⭐⭐ `heat` is ours, not his: the attention bonus is the Hot Stack's own
        #   signal, and a consumer that wants to know WHY a passage ranked where
        #   it did cannot otherwise tell relevance from recency.
        # ⛔ No text in these rows. The header is the INDEX, the prose is the
        #   PAYLOAD; duplicating 500-char snippets would double every reply.
        structured = []

        # Passages THIS SEAT has hidden. Computed once per search rather than per hit;
        # for a seat that has hidden nothing this is an empty set and costs nothing.
        hidden_keys = set()
        if HAS_OVERLAYS:
            _store = _overlay_store_for(state)
            if _store is not None:
                try:
                    hidden_keys = _ov.hidden_keys(_store.get_overlay(session_id))
                except Exception as e:              # noqa: BLE001
                    log.warning("hidden lookup failed for %s: %s", session_id, e)
        hidden_hits = 0

        for rank, (i, final_score, kw_boost, hot_boost) in enumerate(boosted[:top_k], 1):
            # ⛔⛔ THE THRESHOLD IS CHECKED WITHOUT THE HEAT TERM, and this is not a
            #   detail. Sorting with heat is RERANKING, which is the point. Letting
            #   heat clear the VISIBILITY cutoff would mean attention can surface a
            #   passage that relevance excluded -- so "reranks, never injects" would
            #   be false in the one case that matters.
            # ⭐ Not my idea: `tools/memory_server.py:2063` already does exactly this
            #   and says why -- "use raw cosine (score - heat_bonus) for the
            #   threshold check so heat doesn't push borderline matches through."
            #   ⚠ Found 2026-11-23 by reading the spec and the sibling scorer AFTER
            #   writing this function. The first version checked the boosted score.
            # ⓘ `kw_boost` deliberately still counts: keyword presence is a
            #   relevance signal about the QUERY. Attention is not.
            if (final_score - hot_boost) < 0.1:
                continue
            if hidden_keys and _subcart_content_key(state["texts"][i]) in hidden_keys:
                # Hidden for this seat only. Counted and reported below -- a search that
                # quietly returns fewer results than it found is indistinguishable from a
                # search that is broken.
                hidden_hits += 1
                continue
            # Use full text from SQLite if available, otherwise snippet from RAM
            if i in full_texts:
                text = full_texts[i]["passage"]
            else:
                text = state["texts"][i]
            # Captured BEFORE truncation. content_key() hashes the body, so hashing the
            # 500-char display form would yield keys that match nothing in the parent --
            # silently, with every overlay looking populated and resolving to zero.
            hit_bodies.append(text)
            # ⚠ Appended here, AFTER both the threshold and the hidden-seat
            #   checks, so the index contains exactly the rows the prose shows.
            #   An index that disagreed with the payload would be worse than none.
            _row = {"id": int(i),
                    "score": round(float(final_score), 4),
                    "cart": state["cartridge_name"]}
            if hot_boost:
                _row["heat"] = round(float(hot_boost), 4)
            # ⭐⭐ ALWAYS PRESENT, even at 0.0, and that breaks with `heat` above on
            #   purpose. Two conventions live in this file and they disagree:
            #   `heat` is omitted when zero, while `_v1_match` insists a field is
            #   "always present, null when withheld or unknown" because "a field
            #   that disappears is indistinguishable from a field this build does
            #   not have."
            #   ⇒ For `heat`, absent and zero mean the same thing to a consumer.
            #     For bm25 they do not: a missing key would leave an agent unable
            #     to tell an older server from a passage where no query term
            #     matched, and the second is a real, useful answer.
            _row["bm25"] = round(float(_bm25_by_idx.get(int(i), 0.0)), 6)
            structured.append(_row)
            if len(text) > 500:
                text = text[:500] + "..."

            # Nav hint from hippocampus
            nav = ""
            if hippo and i < len(hippo):
                h = hippo[i]
                parts = []
                if h.get("prev"): parts.append(f"prev=#{h['prev']-1}")
                if h.get("next"): parts.append(f"next=#{h['next']-1}")
                if parts:
                    nav = f" [{' '.join(parts)}]"

            if verbose:
                cos_s = f"{float(emb_scores[i]):.3f}"
                ham_s = f"{float(ham_scores[i]):.3f}" if ham_scores is not None and i < len(ham_scores) else "—"
                kw_s = f"+{kw_boost:.3f}" if kw_boost > 0 else "—"
                # ⭐⭐ THE FOURTH SIGNAL. A dashboard is a second place to look;
                #   this is in the answer the reader already asked for. `hot=`
                #   names the position in the seat's own warm list, so the line
                #   says WHY -- "this ranked here partly because you have been
                #   working on it" -- rather than just reporting a number.
                # ⛔ `state["texts"][i]`, NOT the local `text`. By this point
                #   `text` is the ~500-char display preview, and hashing the
                #   TRUNCATED form yields a content key that matches nothing --
                #   silently, forever, with every lookup resolving to "?". That
                #   is the exact trap `_overlay_record_hits` documents, and the
                #   first draft of this line walked into it.
                hot_s = (f"+{hot_boost:.3f}"
                         f"(warm#{_hot_ranks_pos(hot_ranks, state['texts'][i])})"
                         if hot_boost > 0 else "—")
                results.append(f"#{rank} (idx:{i}) [{final_score:.3f}] cos={cos_s} "
                               f"ham={ham_s} kw={kw_s} hot={hot_s}{nav}\n{text}")
            else:
                results.append(f"#{rank} (idx:{i}) [{final_score:.3f}]{nav} {text}")

        state["query_count"] = state.get("query_count", 0) + 1
        _overlay_record_hits(state, session_id, hit_bodies)
        _log_activity(session_id, "search", f"'{query[:40]}' → {len(boosted[:top_k])} results", elapsed_ms)

        # ⭐ Read ONCE, before the branch, so every path below reports the SAME
        #   number. The old code computed it separately on each branch, which is
        #   how the branches drifted apart in the first place.
        # ⛔ It must be OUTSIDE `if not results:` -- the first version of this
        #   edit put it inside, which left the success path raising NameError.
        #   A syntax check passes that happily; only reading the scope catches it.
        n_searched = len(state["texts"])

        if not results:
            if hidden_hits:
                # "Nothing found" and "everything found was hidden by you" are very
                # different facts, and only one of them means you should change the query.
                # ⭐⭐ That sentence is Dennis's ask, written here before he asked
                #   it -- and until now it was only ever English. `no_visible_match`
                #   plus the `hidden` count makes it actionable by a machine.
                return (_search_meta("no_visible_match", cartridge=state["cartridge_name"],
                                     searched=n_searched, returned=0, ms=elapsed_ms,
                                     mode=search_mode, extra={"hidden": int(hidden_hits),
                                                              "seat": session_id})
                        + f"No visible matches for '{query}' — {hidden_hits} match(es) are "
                          f"hidden by seat '{session_id}'. Use seat_hidden() to review or "
                          f"seat_hide(indices, unhide=True) to restore. "
                          f"(searched {n_searched} memories, {elapsed_ms:.0f}ms)")
            # ⭐ no_match, NOT not_mounted: we looked at n_searched and found
            #   nothing. This is the distinction a silent data loss turns on.
            return (_search_meta("no_match", cartridge=state["cartridge_name"],
                                 searched=n_searched, returned=0, ms=elapsed_ms,
                                 mode=search_mode)
                    + f"No relevant matches for '{query}' (searched {n_searched} memories, {elapsed_ms:.0f}ms)")

        kw_label = f"+kw" if keywords else ""
        split_label = "+sqlite" if state.get("is_split_cart") else ""
        if search_mode == "hamming+embedding":
            mode_label = f"hamming+embedding 70/30{kw_label}{split_label}"
        elif search_mode == "hamming-only":
            mode_label = f"hamming-only{kw_label}{split_label}"
        else:
            mode_label = f"embedding-only{kw_label}{split_label}"
        # Open proposals RIDE BACK WITH THE RESULTS. Andy's shape: an agent needs no write
        # path and no separate channel -- whatever renders the answer renders the flags on
        # the passages the answer came from, at no extra round trip. Costs one sidecar read
        # per search, and nothing at all when the file does not exist.
        proposal_note = ""
        if HAS_OVERLAYS and hit_bodies and state.get("cartridge_path"):
            try:
                import proposal_store as _ps
                flagged = _ps.for_results(
                    state["cartridge_path"],
                    [_subcart_content_key(b) for b in hit_bodies])
                if flagged:
                    n = sum(len(v) for v in flagged.values())
                    proposal_note = (
                        f"\n\n⚑ {n} open proposal(s) on {len(flagged)} of these passages — "
                        f"someone has flagged them as wrong, outdated or incomplete. "
                        f"Run proposals() before relying on them.")
            except Exception as e:                     # noqa: BLE001
                log.warning("proposal lookup failed: %s", e)

        hidden_note = (f", {hidden_hits} hidden by this seat" if hidden_hits else "")
        header = (f"Search [{mode_label}]: {len(results)} results from "
                  f"'{state['cartridge_name']}'{hidden_note} ({elapsed_ms:.0f}ms)\n")
        # ⚠ The prose header still says "N results". That number is NOT the
        #   coverage count and never was; `searched` in the meta line is. Both
        #   are emitted so the ambiguity is resolved rather than renamed.
        # ⭐ `hidden` rides along even on success: a caller that gets 3 results
        #   and 9 hidden is in a different situation from one that gets 3 of 3.
        _extra = {}
        if hidden_hits:
            _extra["hidden"] = int(hidden_hits)
            _extra["seat"] = session_id
        if proposal_note:
            _extra["open_proposals"] = True
        # ⭐⭐ THE CONSTANTS RIDE WITH THE SIGNAL, OR THE SIGNAL IS DECORATION.
        #   `bm25` in the rows above does not feed `score`, so the only thing that
        #   makes it checkable is that a reader can recompute it. On /v1 that lives
        #   in the `scoring` block; this surface had no such block, and adding the
        #   number without the constants would have shipped exactly the
        #   unverifiable signal this codebase keeps refusing to ship.
        # ⇒ `extra` was already the designed hook, so no signature changes.
        # ⚠ `bm25_over` matters more here than on /v1: the prose below shows a
        #   500-char TRUNCATION, and on a split cart `text` comes from SQLite
        #   while the score was computed over `state["texts"][i]`. A reader who
        #   tokenizes what they can see gets a near-miss.
        _extra["scoring"] = _bm25.scoring_block(_bm25_stats)
        return (_search_meta("ok", cartridge=state["cartridge_name"],
                             searched=n_searched, returned=len(results),
                             ms=elapsed_ms, mode=search_mode,
                             results=structured, extra=_extra or None)
                + header + "\n\n".join(results) + proposal_note)

    except Exception as e:
        log.error(f"Search error: {e}")
        # ⛔ An exception is NOT "no results". Without this a caller cannot tell
        #   a thrown search from an empty one -- the same failure mode as an
        #   unnoticed mount error, which is how a session's writes go nowhere.
        return (_search_meta("error", cartridge=state.get("cartridge_name"),
                             searched=0, note=str(e))
                + f"Search error: {e}")
    finally:
        # S7: release the slot on EVERY exit — success, error, or an early return
        # from one of the branches above. A slot leaked on the error path would
        # shrink the ceiling silently until the server refused every search, and
        # the symptom would look like load rather than a bug.
        _slot.__exit__(None, None, None)


def walk_associate_core(
    query: str,
    top_k: int = 10,
    walk_top_k: int = 0,
    walk_min_hits: int = 2,
    walk_max_show: int = 10,
    temperature: float = 0.0,
    session_id: str = "",
    cart_id: str = "",
) -> dict:
    """Library-level walk_associate entry point. Returns a structured dict.

    This is the function in-process consumers (e.g. the Web4 hub's membox
    sidecar) should import and call directly. The @mcp.tool() wrapper at
    `walk_associate(...)` simply calls this function and formats the result
    into the documented MCP text response for LLM hosts.

    Args (identical to the @mcp.tool() wrapper):
        query: The seed query / concept to walk from
        top_k: Primary results returned to the caller (default 10)
        walk_top_k: Per-primary walk-hop neighbor count
            (default 0 = auto = max(top_k*3, 20))
        walk_min_hits: Minimum walk-counts to promote an item to "missed"
            (default 2)
        walk_max_show: Maximum "missed" items to surface (default 10)
        temperature: 0.0 = deterministic walk (default); 0.1-1.0 adds noise
            to walk-hop queries for basin escape
        session_id: Session identifier (uses default session if empty).
            Ignored when cart_id is given.
        cart_id: Walk a cart mounted through `multi_cart` instead of the
            caller's session. ⭐ HUB's seam, asked 2026-06-17 and answered
            2026-10-24: the sidecar mounts via `multi_cart.mount(path)`, which
            `mount_cartridge` cannot do because it resolves a registry NAME
            against membot's depot rather than an arbitrary `.cart.npz` path.
            Without this, a cart the sidecar mounted was unreachable from walk.
            Empty (default) = today's behaviour exactly.

    Returns:
        dict with the following shape:
            {
                "cart":        str | None,   # mounted cartridge name
                "query":       str,
                "temperature": float,
                "elapsed_ms":  float,
                "header":      str,          # human-readable summary line
                                              # (first line of MCP text output)
                "primary":     list[dict],   # direct semantic matches
                "missed":      list[dict],   # walk-discovered consensus hits
                "error":       str | None,   # set on failure; primary+missed
                                              # are empty lists when error is set
            }

        Each item in "primary" has keys:
            idx:   int           - passage index in the cart
            score: float         - cosine similarity to the query
            text:  str           - passage text (truncated to 500 chars)
            prev:  int | None    - hippocampus nav link, prev passage idx
            next:  int | None    - hippocampus nav link, next passage idx

        Each item in "missed" has keys:
            idx:   int
            hits:  int           - how many primary results walked to this neighbor
            avg:   float         - average cosine similarity across walk hops
            text:  str
            prev:  int | None
            next:  int | None

    Integration callers (Web4 hub-style) typically iterate primary + missed,
    map `idx` -> their domain identifier (e.g. member LCT) via their own
    sidecar metadata, then re-emit as `{agent_id, score, text, ...}` for their
    own downstream consumers. This function intentionally only knows about
    passage indices; the idx -> identifier mapping is the caller's
    responsibility because only the caller knows what each passage represents.
    """
    result: dict = {
        "cart": None,
        "query": query,
        "temperature": float(temperature),
        "elapsed_ms": 0.0,
        "header": "",
        "primary": [],
        "missed": [],
        "error": None,
    }

    if len(query) > MAX_QUERY_LENGTH:
        result["error"] = f"Query too long ({len(query)} chars). Max is {MAX_QUERY_LENGTH}."
        return result

    # ──────────────────────────────────────────────────────────────────────
    # STATE RESOLUTION — a session, or a multi_cart mount. ONE place.
    #
    # ⭐ `_new_cart_state()` in multi_cart carries the comment "Same shape as
    #   _new_session in membot_server". The two were built to match and never
    #   joined; this is the join. Of the ten keys walk touches, eight are
    #   identical across both. Only two differ, and only one needs mapping:
    #     cartridge_name -> cart_name   (3 reads: the guard, result, the header)
    #     query_count                   (a WRITE, already .get()-defensive)
    #
    # ⚠ `owns_state` exists because a multi_cart entry is a SHARED module-global
    #   (`_mounted_carts[cart_id]`), not this caller's private session dict, and
    #   up to `_default_search_slots()` walks can run concurrently. A read path
    #   must not mutate a shared payload, so the per-session query counter is
    #   skipped for pooled carts rather than racing on someone else's dict.
    # ──────────────────────────────────────────────────────────────────────
    if cart_id:
        # Local import: `import multi_cart as _mc` sits at module scope but far
        # BELOW this function, so referencing it here would read as a forward
        # reference even though load order makes it work. multi_cart imports
        # nothing from this module (the shared helpers moved to cart_io.py on
        # 2026-08-01 precisely to break that cycle), so this is cheap and safe.
        import multi_cart as _mc_local
        state = _mc_local.get_cart(cart_id)
        if state is None:
            # Name what IS mounted. A bare "not mounted" makes the caller guess
            # between a typo and an unmounted cart, and those have different fixes.
            mounted = sorted(m["cart_id"] for m in _mc_local.list_mounts())
            result["error"] = (
                f"cart_id '{cart_id}' is not mounted. "
                + (f"Mounted: {', '.join(mounted)}. " if mounted else "No carts are mounted. ")
                + "Use multi_cart.mount() first, or omit cart_id to walk the session.")
            return result
        cart_label = state.get("cart_name") or cart_id
        owns_state = False
        log.info(f"walk_associate('{query[:60]}', top_k={top_k}, temp={temperature:.2f}, cart_id={cart_id})")
    else:
        session_id = _resolve_session_id(session_id)
        state = _get_session(session_id)
        owns_state = True
        log.info(f"walk_associate('{query[:60]}', top_k={top_k}, temp={temperature:.2f}, session={session_id})")

        if state["cartridge_name"] is None:
            result["error"] = "No cartridge mounted. Use mount_cartridge first."
            return result
        cart_label = state["cartridge_name"]

    result["cart"] = cart_label

    has_embeddings = state.get("has_embeddings", True) and state["embeddings"] is not None and len(state["embeddings"]) > 0
    if not has_embeddings:
        result["error"] = ("walk_associate requires full embeddings to re-query from items. "
                           "This cart appears to be sign-bit-only; use memory_search instead.")
        return result

    try:
        t0 = time.time()

        # 1. Embed query
        query_emb = embed_text(query, prefix="search_query")

        # Normalize the corpus for cosine
        stored = state["embeddings"]
        stored_norms = np.linalg.norm(stored, axis=1, keepdims=True) + 1e-9
        stored_n = stored / stored_norms

        # 2. Primary top-K via cosine
        q_norm = query_emb / (np.linalg.norm(query_emb) + 1e-9)
        primary_scores = stored_n @ q_norm
        primary_idx = np.argpartition(-primary_scores, min(top_k, len(primary_scores) - 1))[:top_k]
        primary_idx = primary_idx[np.argsort(-primary_scores[primary_idx])]
        primary = [(int(i), float(primary_scores[i])) for i in primary_idx]
        primary_ids = {idx for idx, _ in primary}

        # 3. Walk hop: for each primary item, re-query corpus with its embedding
        # (optionally perturbed by temperature for basin escape).
        effective_walk_k = walk_top_k if walk_top_k > 0 else max(top_k * 3, 20)
        effective_walk_k = min(effective_walk_k, len(stored_n) - 1)

        from collections import defaultdict
        walk_counts: dict[int, int] = defaultdict(int)
        walk_score_sum: dict[int, float] = defaultdict(float)

        rng = np.random.default_rng() if temperature > 0 else None
        noise_std = temperature * 0.1  # calibration: temp=0.5 -> noise_std=0.05

        for idx, _ in primary:
            item_vec = stored_n[idx]
            if rng is not None and noise_std > 0:
                perturbed = item_vec + rng.standard_normal(item_vec.shape).astype(np.float32) * noise_std
                walk_vec = perturbed / (np.linalg.norm(perturbed) + 1e-9)
            else:
                walk_vec = item_vec
            neighbor_scores = stored_n @ walk_vec
            neighbor_scores[idx] = -np.inf  # exclude self
            nbr_top = np.argpartition(-neighbor_scores, effective_walk_k)[:effective_walk_k]
            for nidx in nbr_top:
                walk_counts[int(nidx)] += 1
                walk_score_sum[int(nidx)] += float(neighbor_scores[nidx])

        # 4. "May have missed" = items walked-to >= walk_min_hits times AND not in primary
        missed_tuples = []
        for idx, cnt in walk_counts.items():
            if idx in primary_ids:
                continue
            if cnt < walk_min_hits:
                continue
            avg_score = walk_score_sum[idx] / cnt
            missed_tuples.append((idx, cnt, avg_score))
        missed_tuples.sort(key=lambda x: (-x[1], -x[2]))
        missed_tuples = missed_tuples[:walk_max_show]

        elapsed_ms = (time.time() - t0) * 1000

        # 5. Resolve full passage text + hippocampus nav for each result idx
        all_indices = [i for i, _ in primary] + [i for i, _, _ in missed_tuples]
        full_texts = {}
        if state.get("is_split_cart") and state.get("sqlite_conn"):
            full_texts = _sqlite_fetch_passages(state["sqlite_conn"], all_indices)

        hippo = state.get("hippocampus")

        def _resolve(i: int) -> dict:
            """Return {text, prev, next} for passage idx i."""
            if i in full_texts:
                text = full_texts[i]["passage"]
            else:
                text = state["texts"][i]
            if len(text) > 500:
                text = text[:500] + "..."
            prev_idx, next_idx = None, None
            if hippo and i < len(hippo):
                h = hippo[i]
                if h.get("prev"):
                    prev_idx = int(h["prev"]) - 1
                if h.get("next"):
                    next_idx = int(h["next"]) - 1
            return {"text": text, "prev": prev_idx, "next": next_idx}

        # Build structured primary list. Core does NOT filter on score --
        # in-process consumers (e.g. the Web4 hub sidecar) want every result
        # with its score so they can apply their own threshold. The MCP text
        # formatter applies a score < 0.1 display filter to keep LLM output
        # readable.
        for i, score in primary:
            r = _resolve(i)
            result["primary"].append({
                "idx": i,
                "score": score,
                "text": r["text"],
                "prev": r["prev"],
                "next": r["next"],
            })

        # Build structured missed list
        for i, cnt, avg_score in missed_tuples:
            r = _resolve(i)
            result["missed"].append({
                "idx": i,
                "hits": cnt,
                "avg": avg_score,
                "text": r["text"],
                "prev": r["prev"],
                "next": r["next"],
            })

        # Only a session owns a query counter. A pooled multi_cart entry is shared
        # across callers and threads; incrementing it here would be a read path
        # writing someone else's dict. See the resolution block above.
        if owns_state:
            state["query_count"] = state.get("query_count", 0) + 1
        _log_activity(session_id or f"cart:{cart_id}", "walk",
                      f"'{query[:40]}' -> primary={len(result['primary'])} missed={len(result['missed'])}",
                      elapsed_ms)

        result["elapsed_ms"] = elapsed_ms
        result["header"] = (f"Walk [primary+walk-hop, temp={temperature:.2f}]: "
                            f"{len(result['primary'])} primary + {len(result['missed'])} missed from "
                            f"'{cart_label}' ({elapsed_ms:.0f}ms)")

    except Exception as e:
        log.error(f"Walk error: {e}")
        result["error"] = f"Walk error: {e}"

    return result


def _format_walk_text(result: dict, walk_min_hits: int) -> str:
    """Format a walk_associate_core result dict as the documented MCP text response.

    Keeps the wire format byte-stable so existing MCP-text consumers
    (the API spec doc's worked example, smoke_walk_associate.py, the
    client example parser regex, Mempack agents) don't break.
    """
    if result.get("error"):
        return result["error"]

    primary_lines = ["Primary matches (direct semantic similarity):"]
    for rank, item in enumerate(result["primary"], 1):
        if item["score"] < 0.1:
            continue  # display-only filter; the dict result keeps all items
        nav = ""
        nav_parts = []
        if item.get("prev") is not None:
            nav_parts.append(f"prev=#{item['prev']}")
        if item.get("next") is not None:
            nav_parts.append(f"next=#{item['next']}")
        if nav_parts:
            nav = f" [{' '.join(nav_parts)}]"
        primary_lines.append(
            f"#{rank} (idx:{item['idx']}) [{item['score']:.3f}]{nav} {item['text']}"
        )

    missed_lines = []
    if result["missed"]:
        temp = result.get("temperature", 0.0)
        temp_label = f", temperature={temp:.1f}" if temp > 0 else ""
        missed_lines.append(
            f"\nYou may have missed (walked-to {walk_min_hits}+ times via primary{temp_label}):"
        )
        for rank, item in enumerate(result["missed"], 1):
            nav = ""
            nav_parts = []
            if item.get("prev") is not None:
                nav_parts.append(f"prev=#{item['prev']}")
            if item.get("next") is not None:
                nav_parts.append(f"next=#{item['next']}")
            if nav_parts:
                nav = f" [{' '.join(nav_parts)}]"
            missed_lines.append(
                f"#{rank} (idx:{item['idx']}) [hits={item['hits']} avg={item['avg']:.3f}]{nav} {item['text']}"
            )

    return result["header"] + "\n" + "\n".join(primary_lines) + "\n".join(missed_lines)


@mcp.tool()
def walk_associate(
    query: str,
    top_k: int = 10,
    walk_top_k: int = 0,
    walk_min_hits: int = 2,
    walk_max_show: int = 10,
    temperature: float = 0.0,
    session_id: str = "",
    cart_id: str = "",
) -> str:
    """Walk the substrate from a seed query to surface associations beyond direct matches.

    Unlike memory_search which returns only the top-K direct semantic matches,
    walk_associate additionally re-queries from each primary result's own embedding
    and surfaces items that appear in multiple of those silent re-queries -- the
    "you may have missed" set of associations the substrate found by walking outward
    from the seed.

    Use walk_associate for:
    - Exploratory queries ("what's adjacent to X?", "who else cares about Y?")
    - Discovering connections between concepts you didn't directly search for
    - Member/collaborator discovery where adjacency matters as much as direct match

    Use memory_search instead for direct factual lookup ("what did the user say about X").

    Args:
        query: The seed query / concept to walk from
        top_k: Primary results returned to the caller (default 10)
        walk_top_k: Per-primary walk-hop neighbor count (default 0 = auto = max(top_k*3, 20)).
            Wider walk_top_k surfaces more "may have missed" associations at the cost of more
            compute. Independent of top_k so callers can keep result lists short while still
            getting rich walk surfacing.
        walk_min_hits: Minimum walk-counts to promote an item to "may have missed" (default 2)
        walk_max_show: Maximum "may have missed" items to surface (default 10)
        temperature: 0.0 = deterministic walk (default); 0.1-1.0 adds noise to walk-hop
            queries for basin escape. Use 0.3-0.5 for moderate serendipity, 0.7+ for
            high-exploration mode.
        session_id: Session identifier (uses default session if empty)

    Note: In-process callers (e.g. localhost sidecars that import membot as a
    library) should call `walk_associate_core(...)` directly and get the typed
    dict result. This @mcp.tool() wrapper exists for MCP/LLM hosts that need
    the documented text format.
    """
    result = walk_associate_core(
        query=query,
        top_k=top_k,
        walk_top_k=walk_top_k,
        walk_min_hits=walk_min_hits,
        walk_max_show=walk_max_show,
        temperature=temperature,
        session_id=session_id,
        cart_id=cart_id,
    )
    return _format_walk_text(result, walk_min_hits)


@mcp.tool()
def mempack_read_pattern_i(session_id: str = "") -> str:
    """Read Pattern I (agent behavior) from the currently mounted Mempack.

    Pattern I is reserved at index 1 of any cart with cart_type='agent-memory'.
    Returns the text content of that pattern, or an explanatory message if the
    mounted cart isn't a Mempack or doesn't yet have Pattern I populated.

    Use this when you first mount a Mempack to load your behavioral instructions
    into context. Re-read periodically across long sessions to refresh.

    Args:
        session_id: Session identifier (uses default session if empty).
    """
    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)

    if state["cartridge_name"] is None:
        return "No cartridge mounted. Use mount_cartridge first."

    if state.get("cart_type") != CART_TYPE_AGENT_MEMORY:
        return (
            f"This cart is type '{state.get('cart_type', 'knowledge')}', not a "
            f"Mempack (cart_type='agent-memory'). Pattern I only exists in "
            f"agent-memory carts."
        )

    texts = state.get("texts") or []
    if len(texts) <= PATTERN_I_IDX:
        return (
            f"Mempack has no Pattern I yet — cart has {len(texts)} pattern(s), "
            f"index {PATTERN_I_IDX} is empty. Use the upcoming "
            f"mempack_update_pattern_i tool to populate it."
        )

    return texts[PATTERN_I_IDX]


@mcp.tool()
def mempack_update_pattern_i(text: str, session_id: str = "") -> str:
    """Overwrite Pattern I (your behavioral instructions) on the mounted Mempack.

    Pattern I is your persistent self-description as an agent — persona, accumulated
    self-knowledge, refined approach. Use this to self-rewrite: notes about how to
    do your job better, what works, what to avoid, who you are across sessions.

    The write round-trips to Supabase: blob is repacked, mempack_patterns row at
    idx=1 is updated in-place, and the denormalized pattern_i_text on the mempacks
    row is refreshed for fast preview/list reads.

    Args:
        text: New Pattern I content (max 10,000 chars).
        session_id: Session identifier (uses default session if empty).
    """
    if len(text) > MAX_TEXT_LENGTH:
        return f"Text too long ({len(text)} chars). Max is {MAX_TEXT_LENGTH}."

    # Credentials are redacted at this door too (2026-12-25): Pattern I is read back into
    # every session's system prompt, so a key stored here is a key handed to every model.
    text, _refusal, _ = _ingest_redact(text, "mempack_update_pattern_i")
    if _refusal:
        return _refusal
    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)

    if state["cartridge_name"] is None:
        return "No cartridge mounted. Use mount_cartridge first."

    if state.get("cart_type") != CART_TYPE_AGENT_MEMORY:
        return (
            f"This cart is type '{state.get('cart_type', 'knowledge')}', not a "
            f"Mempack (cart_type='agent-memory'). Pattern I only exists in "
            f"agent-memory carts."
        )

    if not state.get("mempack_id"):
        return (
            "Mounted cart is marked as agent-memory but has no mempack_id — "
            "this is a Supabase-backed-only operation. Provision via "
            "POST /api/mempack/create first."
        )

    if not _supabase_available():
        return "Supabase env vars missing on this server; cannot persist Pattern I update."

    log.info(f"mempack_update_pattern_i('{text[:60]}...', mempack_id={state['mempack_id'][:8]})")

    try:
        t0 = time.time()

        # 1. Re-embed the new Pattern I text
        emb = embed_text(text, prefix="search_document")

        # ⛔ COPY-ON-WRITE, before the locals below alias the shared arrays. This path
        # writes texts[i], embeddings[i] and binary_corpus[i] IN PLACE, and unlike
        # memory_store it is deliberately NOT gated by _write_blocked (Mempacks bypass
        # read-only), so the shared pool has no other protection here.
        _detach_for_write(state, session_id)

        # 2. Update in-memory state at PATTERN_I_IDX, growing arrays if Pattern I
        # didn't exist yet (cart had only the header at idx=0).
        texts = state["texts"] or []
        embeddings = state["embeddings"]
        binary_corpus = state["binary_corpus"]

        # ⛔ MATCH the resident format. Writing an unpacked row into a packed corpus
        # either raises on the vstack or, in the in-place branch below, silently
        # corrupts one row's popcount — a wrong score with no error.
        new_bin_row = sign_row_matching(binary_corpus, emb)

        # Capture previous Pattern I body BEFORE mutating state, so we can
        # pass it to the persist function for the activity log (Fix A —
        # recoverability for agent-driven overwrites).
        previous_text = texts[PATTERN_I_IDX] if len(texts) > PATTERN_I_IDX else None

        if len(texts) > PATTERN_I_IDX:
            # In-place overwrite
            texts[PATTERN_I_IDX] = text
            embeddings[PATTERN_I_IDX] = emb
            binary_corpus[PATTERN_I_IDX] = new_bin_row.reshape(-1)
        elif len(texts) == PATTERN_I_IDX:
            # Append into the reserved slot (Pattern I was missing)
            texts.append(text)
            if embeddings is None or len(embeddings) == 0:
                state["embeddings"] = emb.reshape(1, -1)
            else:
                state["embeddings"] = np.vstack([embeddings, emb.reshape(1, -1)])
            if binary_corpus is None or len(binary_corpus) == 0:
                state["binary_corpus"] = new_bin_row
            else:
                state["binary_corpus"] = np.vstack([binary_corpus, new_bin_row])
        else:
            # Cart has fewer than PATTERN_I_IDX patterns — shouldn't happen on a
            # provisioned Mempack (header always at idx=0). Refuse rather than
            # silently corrupt indexing.
            return (
                f"Mempack has only {len(texts)} pattern(s); cannot write Pattern I "
                f"at idx={PATTERN_I_IDX}. Reprovision the cart."
            )

        state["modified"] = True

        # 3. Persist to Supabase (update existing row or append if missing)
        persist_msg = _mempack_persist_pattern_update(
            state, PATTERN_I_IDX, text, emb, previous_text=previous_text,
        )

        elapsed_ms = (time.time() - t0) * 1000
        return f"Pattern I updated ({len(text)} chars) — {persist_msg} ({elapsed_ms:.0f}ms)"

    except Exception as e:
        log.error(f"mempack_update_pattern_i error: {e}")
        return f"mempack_update_pattern_i error: {e}"


@mcp.tool()
def memory_store(content: str, tags: str = "", session_id: str = "") -> str:
    """Store new text in the currently mounted cartridge.
    The text is embedded via Nomic and added to the searchable memory.
    If GPU is available, the pattern is also imprinted into the lattice.

    Args:
        content: Text content to memorize (max 10,000 chars)
        tags: Optional metadata tags (prepended to stored text)
        session_id: Session identifier (uses default session if empty)
    """
    if len(content) > MAX_TEXT_LENGTH:
        return f"Text too long ({len(content)} chars). Max is {MAX_TEXT_LENGTH}."

    # ⛔⛔ INGEST REDACTION, TIERS 1+2 (2026-11-01). This is the ONLY place a secret can
    # be stopped, and it has to be HERE rather than anywhere downstream:
    #
    #  · BEFORE THE EMBEDDING. `embed_text(content)` below turns the text into a vector,
    #    and a vector computed from the original still encodes the secret. Masking the
    #    string while keeping that vector leaves a partial leak that LOOKS clean.
    #  · AT INGEST, NEVER AT RETRIEVAL. A read-path filter leaves the value on disk, one
    #    bug away from being served.
    #
    # ⚠ `origin=""` deliberately, which disables tier 1 on this path. Tier 1 matches the
    #   PROVENANCE of bytes -- a `.env` path, a `gh auth token` command -- and quarantines
    #   the whole body, because a credentials file has no surrounding context worth
    #   keeping. `tags` is not a provenance: a note legitimately tagged "env setup" would
    #   match tier 1's command matcher and have its entire body quarantined. Tier 1
    #   belongs on the transcript/tool-result ingest path, where a real origin exists.
    #   Here only tier 2 (byte-level prefixed and checksummed formats) applies.
    #
    # ⇒ FAILS CLOSED. If the scan itself raises we refuse the store rather than storing
    #   unscanned text. Refusing is recoverable and the caller is told; storing a
    #   credential is not recoverable, because the embedding has already learned it.
    # ⭐ Since 2026-12-25 the scan itself is _ingest_redact, shared by every door; the reasons
    #   above are why it is written the way it is.
    content, _refusal, _secrets = _ingest_redact(content, "memory_store")
    if _refusal:
        return _refusal
    # A found credential leaves the passage KEPT with the value replaced by a fingerprint, so
    # the context ("we set the API key and deploys started working") survives as useful memory,
    # and "was this value ever in our corpus?" stays answerable without the value being in it.
    # The review trail is appended; a failed append is logged loudly but never fails the store.

    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)

    if state["cartridge_name"] is None:
        return "No cartridge mounted. Use mount_cartridge first."

    # Read-only carve-out for Mempacks. The --read-only flag is about
    # server-managed knowledge carts on droplet FS; Mempacks live in
    # Supabase under the user's own row + bucket folder. Per-user writes
    # to Mempacks should work even on the public read-only port.
    is_mempack = bool(state.get("mempack_id"))
    # Per-mount read_only applies to Mempacks too — the Mempack carve-out below is about
    # the SERVER-WIDE flag (public droplet port), not about a lock this caller asked for.
    if state.get("mount_read_only"):
        return _write_blocked(state) + " memory_store is disabled."
    if _server_config.get("read_only") and not is_mempack:
        return "Server is in read-only mode. memory_store is disabled for non-Mempack carts."
    # ⛔ Sealed (seal.py). Checked HERE and not only in `_write_blocked`, because this
    #   function calls that helper on the per-mount branch alone -- found 2026-12-20 while
    #   writing the wiring test, before any test ran. Refused BEFORE the embed, so nothing
    #   lands in RAM that a later save would then be refused for.
    try:
        seal.refuse_if_sealed(state.get("cartridge_path"), "memory_store")
    except seal.SealRefusal as r:
        return f"Refused: {r.message}"

    n_current = len(state["texts"]) if state["texts"] else 0
    if n_current >= MAX_ENTRIES:
        return f"Cartridge full ({n_current}/{MAX_ENTRIES}). Save and start a new cartridge."

    # EXACT-DEDUP: refuse byte-identical re-stores (dp, bfce6ab 2026-06-27). Clients that
    # re-emit recurring patterns every session -- snarc's bridge was the case that found it --
    # otherwise bloat the cartridge and pollute recall. A no-op skip, not an error.
    #
    # ⚠ NOT dp's IMPLEMENTATION. His was `stored_text in state["texts"]`, an O(n) LINEAR SCAN
    # ON EVERY STORE. Correct at fleet cart sizes; our arXiv cart is 2.4M passages, and a
    # full-list scan per write is the kind of cost that only shows up on the biggest corpus
    # and is invisible in testing on a small one.
    # ⇒ Build the index ONCE per session, then keep it incrementally (see the append below).
    #   `_dedup_n` guards against another path having appended behind our back: if the count
    #   no longer matches, the index is stale and gets rebuilt rather than silently missing
    #   duplicates. Memory lands only on carts actually being WRITTEN to -- the big public
    #   carts are served --read-only, so this never builds for them.
    stored_text = f"[{tags}] {content}" if tags else content
    _dedup = state.get("_dedup_set")
    if _dedup is None or state.get("_dedup_n") != n_current:
        _dedup = set(state["texts"]) if state["texts"] else set()
        state["_dedup_set"] = _dedup
        state["_dedup_n"] = n_current
    if stored_text in _dedup:
        return f"Duplicate — already stored, skipped: \"{content[:60]}\""

    log.info(f"memory_store('{content[:60]}...', is_mempack={is_mempack})")

    try:
        t0 = time.time()

        # 1. Embed via Nomic
        emb = embed_text(content, prefix="search_document")

        # ⛔ COPY-ON-WRITE. This path rebinds embeddings/binary_corpus via vstack but
        # appends to state["texts"] IN PLACE. Under a shared payload that grows the
        # shared text list without growing the shared embedding matrix — a silent
        # length mismatch in every other session holding this cart.
        _detach_for_write(state, session_id)

        # 2. Add to embedding matrix
        if state["embeddings"] is None or len(state["embeddings"]) == 0:
            state["embeddings"] = emb.reshape(1, -1)
        else:
            state["embeddings"] = np.vstack([state["embeddings"], emb.reshape(1, -1)])

        # 3. Extend binary corpus (sign_zero for Hamming search).
        # ⛔ MATCH the resident format — an unpacked row appended to a packed corpus
        # is a ragged vstack. On an EMPTY corpus start packed, since that is now what
        # a fresh mount produces.
        new_bin = (sign_row_matching(state["binary_corpus"], emb)
                   if state["binary_corpus"] is not None and len(state["binary_corpus"])
                   else pack_sign_bits(emb.reshape(1, -1)))
        if state["binary_corpus"] is None or len(state["binary_corpus"]) == 0:
            state["binary_corpus"] = new_bin
        else:
            state["binary_corpus"] = np.vstack([state["binary_corpus"], new_bin])

        # 4. Store text (stored_text was built above, for the dedup check)
        state["texts"].append(stored_text)
        # ⛔⛔ AND ITS PROVENANCE RECORD, OR THE ARRAY DESYNCS. Every reader indexes
        #   per_pattern_meta BY PASSAGE POSITION. Appending a passage without a
        #   record leaves N records against N+1 passages, and from then on passage
        #   N+1 is attributed to whatever file record N names -- provenance that is
        #   confidently wrong, which is worse than none.
        #
        # ⚠ Harmless until 2026-11-18, because no cart built here had the array.
        #   The builder now writes it, so this became live the moment a provenanced
        #   cart could be mounted. Found by legion-claude running our own probe:
        #   "Our being stores memories through memory_store, not cartridge_builder.
        #   So the gap isn't only in the builder."
        #
        # ⭐ Pad-then-append, matching multi_cart.py::_persist_cart. Padding covers
        #   passages added before this fix existed; without it a short array would
        #   stay short and the mismatch guard in save would refuse the save outright.
        _ppm = state.get("per_pattern_meta")
        if _ppm is not None:
            while len(_ppm) < len(state["texts"]) - 1:
                _ppm.append({})
            # A stored memory has no source FILE. Recording the writer and the
            # moment is the honest answer, and it is what the universal write
            # attribution invariant requires of every cart write anyway.
            _ppm.append({
                "v": 1,
                "content_type": "document",
                "source": "memory_store",
                "source_path": "memory_store",
                "page": None,
                "chunk": 0,
                "chunks": 1,
                "tags": [t.strip() for t in tags.split(",") if t.strip()] if tags else [],
                "created_at": time.time(),
                "tombstone": False,
                "owner": "",
                "description": "",
            })
            state["per_pattern_meta"] = _ppm
        state["modified"] = True
        # Keep the dedup index incremental so it is never rebuilt per store.
        _dedup.add(stored_text)
        state["_dedup_n"] = len(state["texts"])

        # 5. GPU lattice imprint (if available)
        gpu_msg = ""
        if _gpu_state["available"] and _gpu_state["lattice"] is not None:
            try:
                ml = _gpu_state["lattice"]
                ml.reset()
                ml.imprint_vector(emb)
                ml.settle(frames=10, learn=True)
                gpu_msg = " + lattice imprint"
            except Exception as e:
                gpu_msg = f" (lattice failed: {e})"
                log.warning(f"Lattice imprint failed: {e}")

        # 6. Mempack persistence: if this is a Supabase-backed Mempack, round-trip
        # the new pattern back to Storage + mempack_patterns. Last-writer-wins
        # for v1; concurrent writes from two agents to the same Mempack are
        # rare enough to defer optimistic-locking to v1.2.
        persist_msg = ""
        if state.get("mempack_id") and _supabase_available():
            try:
                persist_msg = " + " + _mempack_persist_new_pattern(state, stored_text, emb)
            except Exception as e:
                persist_msg = f" (Mempack persistence FAILED: {e})"
                log.error(f"Mempack persistence failed for {state.get('mempack_id')}: {e}")

        elapsed_ms = (time.time() - t0) * 1000
        n = len(state["texts"])

        # ⭐ JOURNAL THE STORE. Placed after the append succeeded, so the ledger records
        # what is actually in the cart rather than what we intended to put there.
        # `idx` is n-1 because `n` is the count AFTER appending and `search` reports the
        # 0-based position -- the off-by-one documented immediately below. The journal
        # uses the addressable number, not the display one.
        #
        # ⛔ The payload records that a redaction happened and WHICH KINDS, never the
        #   value and never the original text. A journal is a durable, greppable,
        #   backed-up file; putting the secret in it to prove we removed the secret would
        #   defeat the filter one line after it ran.
        # ⭐ `target_key` as well as `idx`, and the key is the durable half. An index is
        # only meaningful against one build of one cart: after a reindex it points at a
        # stranger, so an index-only entry cannot be matched to anything that watches a
        # PASSAGE rather than a position. Stamping the content key at write time means a
        # reader never has to reconstruct the cart's state as it was to interpret the
        # record -- which is the whole difference between a log and a provenance record.
        _journal_event(
            session_id, "store",
            {"cart": state.get("cartridge_name"), "idx": n - 1,
             "target_key": _subcart_content_key(stored_text) if HAS_OVERLAYS else ""},
            {"chars": len(stored_text),
             "tags": tags or "",
             "redacted": bool(_secrets),
             "redacted_kinds": sorted({f.get("kind", "?") for f in _secrets})
                               if _secrets else []},
        )

        # SAY THE HANDLE THE READER WILL ACTUALLY USE.
        #
        # `#{n}` is the count AFTER appending, so it is effectively 1-based, while `search`
        # reports `"index": int(i)` — the 0-based position in `state["texts"]`. The memory
        # reported as "#338" is therefore addressable as `idx:337`, and the two numbers have
        # never agreed.
        #
        # That was harmless while memories were read-only: nothing took a number and acted on
        # it. cbp-being is about to get a supersede verb, and then "correct #338" would
        # silently correct the memory stored AFTER the one it meant — wrong, in the one place
        # where being wrong is worst, and invisible because both numbers look plausible.
        # Found by GPT reviewing that verb before it shipped, and confirmed here in source.
        #
        # ADDITIVE ON PURPOSE. `#{n}` stays exactly as it was: every being's journal already
        # cites these numbers ("Stored memory #140 (supersedes #138)" in legion-being's, for
        # one), and renumbering would silently invalidate those back-references. The only
        # programmatic consumer is a prefix check (`_STORED_NEW` in SAGE's hestia_dispatch)
        # which never parses the number. So the receipt now also carries the addressable
        # handle, printed in `search`'s own vocabulary so the two are visibly the same thing.
        #
        # A RANGE, NOT A NUMBER, because one store is not always one passage. Open PR #4
        # (chunk-on-store) splits a long memory into several passages at CONSECUTIVE indices.
        # Reporting `n - 1` would then name only the LAST chunk, and a supersede verb given
        # that handle would retract the tail of a belief and leave its head standing — a
        # subtler wrong than the off-by-one this fixes. `n_current` is the count before this
        # store, so the span is derived rather than assumed and is correct both today (one
        # passage: start == end) and after #4 lands.
        first = n_current if n > n_current else max(0, n - 1)
        handle = f"idx:{first}" if n - first <= 1 else f"idx:{first}-{n - 1}"
        return (f"Stored memory #{n} ({handle})"
                f"{gpu_msg}{persist_msg} ({elapsed_ms:.0f}ms)")

    except Exception as e:
        log.error(f"Store error: {e}")
        return f"Store error: {e}"


@mcp.tool()
def save_cartridge(name: str = "", session_id: str = "") -> str:
    """Save the current cartridge to disk as a secure .npz file.
    Generates a SHA256 manifest for integrity verification.

    Args:
        name: Optional name for the saved cartridge (default: use mounted name)
        session_id: Session identifier (uses default session if empty)
    """
    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)
    log.info(f"save_cartridge('{name}', session={session_id})")

    blocked = _write_blocked(state)
    if blocked:
        return f"{blocked} save_cartridge is disabled."

    # ⛔⛔ THE `and not name` THAT USED TO BE HERE WAS UNAUTHENTICATED DATA LOSS.
    #   Measured 2026-12-01 by tests/test_rest_writes_are_journaled.py, which hit it by
    #   accident while testing something else.
    #
    #   `/api/save` ALWAYS supplies a name, so with nothing mounted the old condition was
    #   False and the save proceeded: `save_path` became cartridges/<name>.cart.npz and the
    #   EMPTY session's arrays were written over whatever lived there. A valid cart came
    #   back with `embeddings` as a 0-d object array, so every later mount of it died on
    #   `len() of unsized object`. The route reported `{"status": "ok"}`.
    #
    #   ⚠ And the stale-write guard below could not catch it: that one is conditioned on
    #     `state.get("cartridge_path")`, which is None when nothing is mounted. ⇒ BOTH
    #     protections were bypassed by the same condition, which is why "save as a new
    #     name" looked safe -- it is, but only when something is mounted to copy FROM.
    #
    # ⇒ You cannot save what you have not mounted. A name selects the DESTINATION; it was
    #   never a source. Save-as-a-copy is unaffected: with a cart mounted,
    #   `cartridge_name` is set and a different `name` still writes a copy.
    if state["cartridge_name"] is None:
        return ("No cartridge to save. Mount one first.\n"
                "A name alone is not enough: it names where to write, not what to write.")

    try:
        save_name = sanitize_name(name or state["cartridge_name"])
    except ValueError as e:
        return str(e)

    # ⛔⛔ THE CONFINEMENT HOLE, closed 2026-12-07. This read
    #   `os.path.join(BASE_DIR, "cartridges")` -- the folder next to this file, NOT the
    #   folder this instance was scoped to. MEMBOT_CARTRIDGE_DIRS gates reads via
    #   `is_trusted_directory`; it never touched this line, so a scoped instance read
    #   one cart and wrote into a folder of 53. See `default_save_dir` in cart_io.py for
    #   the two-write-path account and why the existing tests could not see it.
    save_dir = default_save_dir()
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, f"{save_name}.cart.npz")

    # ⛔ The DESTINATION may be a sealed cart even when the mounted one is not.
    try:
        seal.refuse_if_sealed(save_path, "save_cartridge")
    except seal.SealRefusal as r:
        return f"SAVE REFUSED — {r.message} Nothing was written."

    # REFUSE A STALE WRITE. Mounts are per-session RAM copies, so if someone else saved
    # this cart since we mounted it, writing our arrays would silently revert their work --
    # whole-cart, last-writer-wins. Checked ONLY when saving back over the cart we mounted;
    # "save as a new name" is a copy, not a conflict.
    if HAS_OVERLAYS and state.get("cartridge_path") and \
            os.path.abspath(save_path) == os.path.abspath(state["cartridge_path"]):
        try:
            _cart_generation.assert_writable(
                save_path, state.get("cart_generation", 0), seat=session_id)
        except _cart_generation.StaleCartError as e:
            # ⛔ THIS USED TO END AT "then reapply them", and that was advice a
            #   person could follow and an agent could not: the remount is what
            #   destroys the changes being reapplied, and nothing had copied
            #   them anywhere first. `rescue_unsaved` is the missing step.
            return (f"SAVE REFUSED — {e}\n"
                    f"Nothing was written and your in-memory changes are intact.\n"
                    f"  - To keep them: rescue_unsaved() copies this view to a new "
                    f"stamped cart without touching this one. Do that BEFORE remounting "
                    f"-- the remount is what would discard them.\n"
                    f"  - Then remount to pick up generation {e.status['current']}.\n"
                    f"  - Or save under a different name, which is a copy and is not "
                    f"refused; note that it also repoints this session at the new file.")

    try:
        # ⭐ Pass everything the mount carried. Before 2026-11-19 this call passed
        #   only embeddings and texts, so hippocampus, pattern0, per_pattern_meta
        #   and sign_bits were dropped on every save -- and because the manifest is
        #   regenerated two lines below, the stripped cart then VERIFIED CLEAN.
        # ⚠ Sign bits are recomputed rather than carried, matching
        #   multi_cart.py::_persist_cart: they are a pure function of the
        #   embeddings, and the embeddings may have changed since the mount.
        # ⚠ `> 0`, NOT `>= 0`. Copied from multi_cart.py::_persist_cart deliberately:
        #   the sign-bit convention decides every Hamming distance, and two modules
        #   disagreeing about the zero case would make scores silently incomparable
        #   between carts saved by different paths.
        _sign_bits = None
        if state.get("embeddings") is not None and len(state["embeddings"]) > 0:
            _sign_bits = np.packbits((state["embeddings"] > 0).astype(np.uint8), axis=1)
        save_as_npz(
            save_path, state["embeddings"], state["texts"],
            hippocampus=_hippo_padded(state.get("hippocampus_raw"), len(state["texts"])),
            pattern0=state.get("pattern0"),
            per_pattern_meta=state.get("per_pattern_meta"),
            sign_bits=_sign_bits,
            # ⛔ Never write the loader's placeholder into a cart. `cart_io` used to
            #   report "unknown" for every cart because it initialised the field and
            #   never read it back; that is fixed, but passing a sentinel through as
            #   data is the kind of thing that survives a fix and outlives the memory
            #   of why it was there.
            version=_cart_version_for_save(state.get("cart_version")),
        )
        size_mb = os.path.getsize(save_path) / (1024 * 1024)

        # Save integrity manifest
        manifest = save_manifest(save_path, state["embeddings"], len(state["texts"]),
                                 texts=state["texts"])
        state["modified"] = False

        # Bump AFTER a successful write, never before: bumping first and then failing
        # would leave every other session believing it is behind something that never
        # happened.
        if HAS_OVERLAYS:
            try:
                bumped = _cart_generation.bump_generation(save_path, seat=session_id)
                state["cart_generation"] = bumped["generation"]
                state["cartridge_path"] = save_path
            except Exception as gen_err:               # noqa: BLE001
                # A cart that saved but whose generation did not is a REAL risk (the next
                # save will look current when it is not), so this is loud rather than
                # swallowed -- but it must not make the successful save look failed.
                log.error("cart saved but generation bump FAILED for %s: %s",
                          save_path, gen_err)

        # ⭐ No bypass: if create_cartridge made this cart, this save is its next draft.
        #   ⓘ Returns None for every other cart, so ordinary saves are unaffected.
        draft_msg = ""
        _rec = cart_create.record_external_write(
            save_path, session_id, "save_cartridge",
            identity_source=_cc_identity(session_id))
        if _rec and _rec.get("error"):
            draft_msg = (f" INCOMPLETE: saved, but its draft was not recorded "
                         f"({_rec['error']}); add_to_cartridge will refuse this cart until a "
                         f"person checks it.")
        elif _rec:
            draft_msg = f" Draft {_rec['draft_no']}: {_rec['draft_hash']}."

        # ⭐ A save rewrites the whole cart file, so it is journaled like any other mutation
        #   (2026-12-25; the 2026-12-01 audit found REST saves left no durable record). On the
        #   SAVED path, which may be a new name. Never fails the save: _journal_event logs.
        _journal_event(session_id, "save", {"cart": save_name},
                       {"passages": len(state["texts"]), "fingerprint": manifest["fingerprint"]},
                       cart_path=save_path)

        # Also save brain weights if GPU is active
        brain_msg = ""
        if _gpu_state["available"] and _gpu_state["lattice"] is not None:
            brain_path = os.path.join(save_dir, f"{save_name}_brain.npy")
            try:
                _gpu_state["lattice"].save_brain(brain_path)
                brain_msg = " + brain weights"
            except Exception as e:
                brain_msg = f" (brain save failed: {e})"

        return (
            f"Saved '{save_name}': {len(state['texts'])} memories, {size_mb:.1f} MB, "
            f"fingerprint={manifest['fingerprint']}{brain_msg}{draft_msg}"
        )

    except Exception as e:
        log.error(f"Save error: {e}")
        return f"Save error: {e}"


# =============================================================================
# RESCUE — the clean action for "stale mount holding unsaved work"
# =============================================================================
# ⭐⭐ THE CORNER THIS CLOSES, asked for by Andy Grossberg, 2026-12-06:
#   "Can we create a clean action to take care of that edge case? Save the
#    unsaved work somewhere temporary and inform the user/agent their mount is
#    stale but they have work and they should either approve the temp save or
#    load a fresh cart."
#
# ⛔ WHY IT WAS STUCK. Two doors out, and both of them lose the work:
#   - `save_cartridge` back over the mounted path is REFUSED while the view is
#     stale (`cart_generation.assert_writable`), and that refusal is correct: a
#     silent stale write costs whatever the other seat deleted.
#   - `mount_cartridge` assigns `state["texts"]` unconditionally. There is no
#     unsaved-changes guard anywhere in it, so a remount DISCARDS the work.
#   ⇒ So "remount to pick up the new generation, then reapply your changes" is
#     an action only if a person can retype them. For an agent that stored
#     fifty passages it is not an action at all.
#
# ⭐ THE ESCAPE WAS ALREADY HALF PRESENT, AND UNNAMED. The staleness guard fires
#   only when `save_path == state["cartridge_path"]`, so "save under a new name"
#   was never refused. ⚠ But a successful save also rebinds
#   `state["cartridge_path"]` and bumps the NEW file's generation -- so the
#   session stops being stale by changing what it is stale AGAINST. That
#   launders the conflict instead of recording it. Hence a separate function
#   rather than a flag on save.
#
# ⇒ A rescue does four things `save_cartridge` must not:
#   1. writes to a new stamped path, never the mounted one;
#   2. leaves `cartridge_path`, `cart_generation` and `modified` ALONE -- the
#      work is still unsaved with respect to the original, and clearing
#      `modified` would make unmount's warning vanish and `get_status` lie;
#   3. READS THE FILE BACK before it says the work is safe. `save_manifest`
#      computes over the in-memory arrays, so it attests the ARRAYS, not the
#      FILE -- which is exactly how the save that silently dropped four arrays
#      passed its own integrity check (see `save_as_npz`);
#   4. refuses until asked twice, and caps how many rescues one cart accrues.
#
# ⚠ WHAT IT DOES NOT DO: merge. Nothing here reconciles this session's work with
#   whatever the other writer saved. It makes both halves openable at once and
#   stops there, for the reason `assert_writable` gives for refusing rather than
#   merging: make the conflict visible, lose nothing, let a human decide.

RESCUE_SUFFIX = "-rescue-"

# ⚠ A CEILING, NOT A SAFETY PROPERTY. A rescue is one call to ask for and a
#   whole cart to store; an agent in a retry loop would fill the disk a full
#   copy at a time. Andy's standing requirement for agent-facing cart creation,
#   2026-12-05: "we're going to want to put user-controlled limits on it so we
#   don't have agents running around building 400 carts in an afternoon."
RESCUE_MAX_PER_CART = int(os.environ.get("MEMBOT_RESCUE_MAX_PER_CART", "5") or 5)


def _rescue_siblings(save_dir: str, base: str) -> list[str]:
    """Rescue cartridges already on disk for `base`, oldest first.

    Sorted by NAME, which sorts by timestamp because the stamp is
    `%Y%m%d-%H%M%S` -- fixed width, most significant first. ⚠ Not by mtime: a
    copy or a sync rewrites mtime, and the question here is which rescue was
    TAKEN last, not which file was touched last.
    """
    pre = f"{base}{RESCUE_SUFFIX}"
    try:
        names = [f[:-len(".cart.npz")] for f in os.listdir(save_dir)
                 if f.startswith(pre) and f.endswith(".cart.npz")]
    except OSError as e:                              # noqa: BLE001
        log.warning("rescue: could not list %s: %s", save_dir, e)
        return []
    return sorted(names)


def _rescue_write(state: dict, session_id: str) -> dict:
    """Write this session's view to a new stamped cart. The mechanism, no prose.

    Extracted from `rescue_unsaved` so `mount_cartridge` and `unmount` can take a
    rescue BEFORE they destroy a dirty view, which is the whole point: a tool that
    only warns relies on the caller reading the warning, and that is how the work
    was being lost in the first place.

    ⚠ The CALLER checks `state["modified"]`. This function writes whatever it is
      handed, so that `rescue_unsaved(confirm=True)` can also be used as a
      deliberate checkpoint on a clean view.

    Returns a dict, never a message:
      ok        -- the file exists and was read back successfully
      name/path -- where it went (path is None when nothing was written)
      n         -- passages confirmed in the FILE, not in RAM
      degraded  -- what the write could not carry; empty on a full-fidelity write
      error     -- why it failed, when ok is False
      capped    -- True when the per-cart ceiling refused it; `siblings` lists them
    """
    out = {"ok": False, "name": None, "path": None, "n": 0, "degraded": [],
           "error": None, "capped": False, "siblings": [], "manifest": None,
           "size_mb": 0.0, "shape": None}

    n = len(state["texts"])
    # ⛔ Same hole as save_cartridge. A rescue that lands outside the sandbox is worse
    #   than most: it fires automatically on remount/unmount, so it would have seeded
    #   the main folder with rescue carts nobody asked for.
    save_dir = default_save_dir()
    try:
        base = sanitize_name(state["cartridge_name"] or "")
    except ValueError as e:
        out["error"] = f"cannot build a rescue name from {state['cartridge_name']!r}: {e}"
        return out

    siblings = _rescue_siblings(save_dir, base)
    out["siblings"] = siblings
    if len(siblings) >= RESCUE_MAX_PER_CART:
        out["capped"] = True
        out["error"] = (f"'{base}' already holds {len(siblings)} rescue cartridges and "
                        f"the cap is {RESCUE_MAX_PER_CART}")
        return out

    try:
        os.makedirs(save_dir, exist_ok=True)
    except OSError as e:                              # noqa: BLE001
        out["error"] = f"cartridge directory is not writable: {e}"
        return out

    stamp = time.strftime("%Y%m%d-%H%M%S")
    rescue_name = f"{base}{RESCUE_SUFFIX}{stamp}"
    rescue_path = os.path.join(save_dir, f"{rescue_name}.cart.npz")
    out["name"] = rescue_name

    # ⚠ `> 0`, not `>= 0`. Same convention as save_cartridge and
    #   multi_cart._persist_cart: two modules disagreeing about the zero case
    #   makes every Hamming score silently incomparable between carts.
    _sign_bits = None
    if state.get("embeddings") is not None and len(state["embeddings"]) > 0:
        _sign_bits = np.packbits((state["embeddings"] > 0).astype(np.uint8), axis=1)

    # ⭐⭐ TWO TIERS, AND THE ORDER IS THE POINT.
    #   Tier 1 passes everything the mount carried, for the reason `save_as_npz`
    #   spells out: a caller that forgets an array loses it quietly, and the
    #   regenerated manifest then attests the damage. Dropping `hippocampus`
    #   would take the tombstone flags with it.
    #   ⛔ But tier 1 can REFUSE. `save_as_npz` rejects a positional-metadata
    #     length mismatch, which is right for an ordinary save and wrong here:
    #     a rescue is the last copy of work that exists nowhere else, so it must
    #     never answer an inconsistent session with "nothing was written". Tier 2
    #     keeps the passages and embeddings -- the irreplaceable part -- and says
    #     out loud what it had to leave behind.
    #   ⇒ Found 2026-12-06 by arm 9 of tests/test_rescue_unsaved.py, which
    #     appends a passage the way a half-finished store would.
    manifest = None
    _attempts = (
        ("full", dict(
            hippocampus=_hippo_padded(state.get("hippocampus_raw"), n),
            pattern0=state.get("pattern0"),
            per_pattern_meta=_ppm_reconciled(state.get("per_pattern_meta"), n),
            sign_bits=_sign_bits,
            version=_cart_version_for_save(state.get("cart_version")),
        )),
        ("passages-only", dict(
            sign_bits=_sign_bits,
            version=_cart_version_for_save(state.get("cart_version")),
        )),
    )
    for tier, kwargs in _attempts:
        try:
            save_as_npz(rescue_path, state["embeddings"], state["texts"], **kwargs)
            manifest = save_manifest(rescue_path, state["embeddings"], n,
                                     texts=state["texts"])
            if tier != "full":
                out["degraded"].append(
                    "hippocampus (episodic links AND tombstone flags), pattern0 and "
                    "per_pattern_meta (source file and page locators) were NOT written")
            break
        except Exception as e:                        # noqa: BLE001
            log.error("rescue write FAILED at tier %s for %s: %s", tier, rescue_path, e)
            out["degraded"].append(f"full-fidelity write refused: {e}")
            # ⛔ Never leave a half-written cart behind: it would be listed, and
            #   it would look like the work is on disk.
            try:
                if os.path.exists(rescue_path):
                    os.unlink(rescue_path)
            except OSError as rm_err:                 # noqa: BLE001
                log.error("rescue: could not remove partial file %s: %s",
                          rescue_path, rm_err)

    if manifest is None:
        out["error"] = ("both the full and the passages-only write failed: "
                        + "; ".join(out["degraded"]))
        return out

    # ⭐⭐ READ THE FILE BACK. The manifest above was computed over the arrays in
    #   RAM, so on its own it attests the arrays and not the file. "Your work is
    #   safe" is a claim about a file, so it has to be made by opening one.
    try:
        import cart_io as _cio_rescue
        _back = _cio_rescue.load_cartridge_safe(rescue_path)
        n_back = len(_back.get("texts") or [])
        _emb_back = _back.get("embeddings")
        out["shape"] = (tuple(getattr(_emb_back, "shape", ()))
                        if _emb_back is not None else None)
    except Exception as e:                            # noqa: BLE001
        log.error("rescue wrote %s but it did not read back: %s", rescue_path, e)
        out["path"] = rescue_path
        out["error"] = f"written to {rescue_path} but it could not be read back: {e}"
        return out

    if n_back != n:
        log.error("rescue count mismatch for %s: wrote %d, read back %d",
                  rescue_path, n, n_back)
        out["path"] = rescue_path
        out["error"] = (f"wrote {n} memories to {rescue_path} but read back {n_back}")
        return out

    out["ok"] = True
    out["path"] = rescue_path
    out["n"] = n_back
    out["manifest"] = manifest
    out["size_mb"] = os.path.getsize(rescue_path) / (1024 * 1024)
    # ⚠ REMEMBERED FOR THE MESSAGE, NOT AS A SKIP CONDITION. An explicit rescue
    #   leaves `modified` set on purpose (the work is still unsaved against the
    #   ORIGINAL), so a later unmount auto-rescues again and writes a second,
    #   near-identical cart. ⇒ Deliberately not optimised away: the only cheap
    #   test for "nothing changed since" is the passage count, and an in-place
    #   edit -- a tombstone, a Pattern I update -- does not change it. A proxy
    #   that can MISS a change would trade a wasted file for lost work, and the
    #   conservative direction for a rescue is one copy too many. The note names
    #   the earlier cart so two copies do not read as two different states.
    state["_rescue_last"] = rescue_name
    _log_activity(session_id, "rescue", rescue_name)
    log.info("rescue wrote %s (%d memories, verified on readback)", rescue_path, n_back)
    return out


def _auto_rescue_note(state: dict, session_id: str, verb: str) -> str:
    """Take a rescue before `verb` destroys a dirty view. One line for the reply.

    ⭐⭐ ANDY'S RULING, 2026-12-06: auto-rescue and proceed, rather than refusing.
      Refusing when dirty is the safest BEHAVIOUR and would break every existing
      caller that remounts over a dirty session and succeeds today, including
      integrations outside this repo. Auto-rescue breaks no return contract and
      loses nothing; the per-cart cap bounds what it can cost.

    ⛔ IT NEVER BLOCKS. If the rescue itself fails, the caller still gets what it
      asked for and the line says the work was lost. A mount that refused because
      its courtesy backup failed would be a new failure mode in place of an old
      one, and an availability bug is not an improvement on a data one.

    ⚠ Returns "" when there is nothing to rescue, which is the ordinary case.
    """
    if not state.get("modified") or state.get("cartridge_name") is None:
        return ""
    _earlier = state.get("_rescue_last")
    r = _rescue_write(state, session_id)
    if r["ok"]:
        extra = (" INCOMPLETE: " + "; ".join(r["degraded"])) if r["degraded"] else ""
        also = ""
        if _earlier and _earlier != r["name"]:
            also = (f" An earlier rescue from this session, '{_earlier}', is also on "
                    f"disk; the two are copies of the same work at different moments, "
                    f"not two different states.")
        return (f"NOTE: this session had unsaved changes, so they were copied to "
                f"'{r['name']}' ({r['n']} memories) before the {verb}. Mount that cart "
                f"to get them back.{extra}{also}\n")
    if r["capped"]:
        return (f"WARNING: unsaved changes were DISCARDED by the {verb} and could not be "
                f"rescued -- {r['error']}. Delete a rescue cart you have already "
                f"reconciled to make room (see MEMBOT_RESCUE_MAX_PER_CART).\n")
    return (f"WARNING: unsaved changes were DISCARDED by the {verb} and the automatic "
            f"rescue FAILED -- {r['error']}. That work is gone.\n")


@mcp.tool()
def rescue_unsaved(session_id: str = "", confirm: bool = False) -> str:
    """Copy this session's unsaved work out to a new, stamped cartridge.

    The clean action for the one corner that had none: the mounted view is
    behind the file on disk, so saving back over it is refused, and remounting
    would discard whatever this session stored. This writes the in-memory view
    to a NEW cart, so both onward moves become safe.

    Call it with no arguments first: that is a preview and writes nothing.

    ⚠ A rescue preserves; it does not merge, and it does not clear the
      staleness. Afterwards this session is still behind the original and still
      marked modified, deliberately.

    Args:
        session_id: Session identifier (uses default session if empty)
        confirm: Actually write the file. Without it this is a no-op preview.
    """
    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)
    log.info(f"rescue_unsaved(session={session_id}, confirm={confirm})")

    if state["cartridge_name"] is None:
        return ("Nothing mounted, so there is nothing to rescue.\n"
                "A rescue copies out the view this session is HOLDING. It is not a "
                "way to recover a cart that has already been unmounted -- an unmount "
                "frees the arrays, and nothing in this process keeps a copy.")

    if not state["modified"]:
        # ⭐ THE CONTROL CASE, and it is reported as plainly as the action is.
        #   A rescue that always finds something to write would be
        #   indistinguishable from one that never looks.
        return (f"No unsaved changes in this session's view of "
                f"'{state['cartridge_name']}' -- nothing to rescue, nothing written.\n"
                f"A remount is safe: there is no in-memory work for it to discard.")

    n = len(state["texts"])

    # Staleness here is NEWS, not a gate. A rescue is legitimate whether or not
    # the view is stale, because `unmount` discards unsaved work too -- but it
    # changes which advice is right, so it is measured rather than assumed.
    _st = None
    if HAS_OVERLAYS and state.get("cartridge_path"):
        try:
            _st = _cart_generation.check_stale(
                state["cartridge_path"], state.get("cart_generation", 0))
        except Exception as e:                        # noqa: BLE001
            log.warning("rescue: staleness check failed, continuing: %s", e)

    is_stale = bool(_st and _st.get("stale"))
    if is_stale:
        stale_line = f"  View is STALE: {_cart_generation.describe_stale(_st)}\n"
    elif _st is not None:
        stale_line = "  View is CURRENT with the file on disk.\n"
    else:
        stale_line = ("  Staleness UNKNOWN (no generation sidecar for this mount) -- "
                      "treat a remount as destructive.\n")

    save_dir = default_save_dir()   # ⛔ was BASE_DIR/cartridges; see cart_io.default_save_dir
    try:
        base = sanitize_name(state["cartridge_name"])
    except ValueError as e:
        return (f"Cannot build a rescue name from '{state['cartridge_name']}': {e}\n"
                f"Nothing was written. Use save_cartridge with an explicit, valid name.")

    siblings = _rescue_siblings(save_dir, base)
    if len(siblings) >= RESCUE_MAX_PER_CART:
        return (f"RESCUE CAP REACHED -- '{base}' already has {len(siblings)} rescue "
                f"cartridges and the cap is {RESCUE_MAX_PER_CART} "
                f"(raise it with MEMBOT_RESCUE_MAX_PER_CART).\n"
                f"Nothing was written, and your in-memory work is untouched. "
                f"WARNING: do not remount -- that would discard it.\n"
                f"Existing rescues, oldest first:\n"
                + "\n".join(f"  {s}" for s in siblings)
                + f"\nMount the newest to check whether this work is already in it, or "
                  f"delete the ones you have reconciled, then call this again.")

    if not confirm:
        # ⚠ The stamp is recomputed inside `_rescue_write`, so the preview names
        #   the DIRECTORY and the shape of the name honestly and does not promise
        #   a filename to the second. A preview that printed an exact path which
        #   then differed would be worse than one that did not.
        example = os.path.join(save_dir,
                               f"{base}{RESCUE_SUFFIX}{time.strftime('%Y%m%d-%H%M%S')}"
                               f".cart.npz")
        if is_stale:
            advice = ("A save back over the original will be REFUSED while this view is "
                      "stale, and a remount would DISCARD these changes. A rescue is the "
                      "right move: it makes both of those safe to do afterwards.")
        elif _st is not None:
            advice = ("NOTE: this view is current, so an ordinary save_cartridge() will "
                      "be ACCEPTED and is the simpler action -- rescue exists for when a "
                      "save is refused. Pass confirm=True anyway if what you want is a "
                      "checkpoint that leaves the original alone.")
        else:
            advice = ("Staleness could not be measured for this mount, so whether a save "
                      "would be accepted is unknown. A rescue is safe either way: it "
                      "never writes to the mounted file.")
        return (f"RESCUE PREVIEW -- nothing has been written.\n"
                f"  Source: this session's view of '{state['cartridge_name']}', "
                f"{n} memories, with unsaved changes\n"
                f"{stale_line}"
                f"  Would write a cart like: {example}\n"
                f"  Rescues already held for this cart: {len(siblings)} of "
                f"{RESCUE_MAX_PER_CART}\n"
                f"  The original file is not touched, and this session stays mounted "
                f"where it is.\n"
                f"\n{advice}\n"
                f"To go ahead: rescue_unsaved(confirm=True)")

    r = _rescue_write(state, session_id)

    if not r["ok"]:
        if r["path"]:
            # The file exists but could not be proved. ⛔ Do not call that a
            # rescue: a cart nobody has opened is not a copy anyone can rely on.
            return (f"RESCUE UNVERIFIED -- {r['error']}\n"
                    f"Treat the work as STILL ONLY IN MEMORY. Do not remount or "
                    f"unmount.")
        return (f"RESCUE FAILED -- {r['error']}\n"
                f"Your in-memory work is untouched and the original was not written. "
                f"WARNING: do not remount or unmount -- either would discard it.")

    rescue_name = r["name"]

    # ⭐ A PARTIAL RESCUE MUST NOT READ AS A CLEAN ONE. The whole value of this
    #   reply is that someone can act on it, and "RESCUED" alone would let a
    #   caller drop the session believing nothing was lost.
    degraded_block = ""
    if r["degraded"]:
        degraded_block = ("INCOMPLETE -- the passages and embeddings are safe, but: "
                          + "; ".join(r["degraded"])
                          + ".\nThe rescued cart is searchable. What it has lost is "
                            "provenance and episodic structure, so check it before "
                            "treating it as a replacement for the original.\n")

    return (
        degraded_block
        + f"RESCUED to '{rescue_name}' -- {r['n']} memories, {r['size_mb']:.1f} MB, "
        f"fingerprint={r['manifest']['fingerprint']}, confirmed by reading the file "
        f"back (embeddings {r['shape']}).\n"
        f"Nothing else changed: '{state['cartridge_name']}' is still mounted, still "
        f"marked as having unsaved changes, and its file on disk was not written.\n"
        f"Both onward actions are now safe:\n"
        f"  - remount '{state['cartridge_name']}' to pick up the newer content. That "
        f"still discards the in-memory copy, which is now fine -- it is in the rescue "
        f"cart.\n"
        f"  - or mount '{rescue_name}' and carry on from the rescued view instead.\n"
        f"To see both at once: multi_mount them and multi_search.\n"
        f"WARNING: nothing merges these for you. The rescue holds THIS session's work; "
        f"the original holds whatever the other writer saved. Deciding what the cart "
        f"should finally contain is a human call."
    )


@mcp.tool()
def unmount(session_id: str = "") -> str:
    """Unmount the current cartridge and free memory.

    Args:
        session_id: Session identifier (uses default session if empty)
    """
    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)
    log.info(f"unmount(session={session_id})")

    if state["cartridge_name"] is None:
        return "No cartridge mounted."

    name = state["cartridge_name"]
    # ⛔⛔ THIS USED TO BE A RECEIPT, NOT A GUARD. It read "WARNING: unsaved
    #   changes were discarded" -- PAST TENSE, appended after the arrays were
    #   already freed, so by the time anyone could read it the work was gone.
    # ⇒ 2026-12-06, on Andy's ruling: take the rescue instead of reporting the
    #   loss. Auto-rescue rather than refusing, because refusing changes the
    #   contract of a shipped tool that callers outside this repo rely on.
    warning = _auto_rescue_note(state, session_id, "unmount")

    # Release the shared payload BEFORE clearing the fields below, so the pool can
    # evict when this was the last holder. Clearing first would orphan the reference.
    _shared_release(state, session_id)

    # Close SQLite sidecar if open. Per-session by design — see _shared_cart_data:
    # one visitor unmounting must not close the sidecar out from under the others.
    if state.get("sqlite_conn"):
        try: state["sqlite_conn"].close()
        except: pass

    # Reset session state but keep it alive
    state["cartridge_name"] = None
    state["cartridge_path"] = None
    state["embeddings"] = None
    state["texts"] = []
    state["binary_corpus"] = None
    state["signatures"] = None
    state["hippocampus"] = None
    # ⛔ Clear the raw members too. A stale `hippocampus_raw` surviving an unmount
    #   would be written into the NEXT cart saved from this session -- one cart's
    #   episodic links and tombstones stamped onto another's passages. Mount sets
    #   these from `data.get(...)`, so a fresh mount already overwrites them; this
    #   closes the window between unmount and the next mount.
    state["hippocampus_raw"] = None
    state["pattern0"] = None
    state["cart_version"] = None
    state["modified"] = False
    state["_rescue_last"] = None
    state["sqlite_conn"] = None
    state["is_split_cart"] = False

    _log_activity(session_id, "unmount", name)
    # ⭐ The note goes FIRST, for the same reason as in mount_cartridge: if a
    #   caller reads one line of this reply, it should be the one saying work
    #   was moved, not the one saying the unmount succeeded.
    return f"{warning}Unmounted '{name}'."


# =============================================================================
# MULTI-CART API — query across many mounted carts at once
# =============================================================================
# Spec: docs/RFC/multi-cart-query-spec.md
# Implementation: multi_cart.py (parallel layer alongside the single-cart code above)
#
# The single-cart tools above (mount_cartridge, memory_search, etc.) keep
# working unchanged — they use per-session state. The multi-cart tools below
# share a process-global pool of mounted carts so one process can hold many
# carts and query across them. Both layers can coexist.

import multi_cart as _mc


@mcp.tool()
def multi_mount(cart_path: str, cart_id: str = "", role: str = "",
                verify_integrity: bool = True) -> str:
    """Mount a cart by file path into the multi-cart pool. Multiple carts can
    be mounted at once and queried across via multi_search.

    Args:
        cart_path: Filesystem path to the cart file (.npz, .pkl, or split format)
        cart_id: Short stable identifier for this mount (defaults to filename)
        role: Optional semantic tag — 'identity', 'episodic', 'semantic',
              'working', 'federated', 'consolidated', etc. Used to filter
              searches by role.
        verify_integrity: If True (default), reject carts with stale or
              mismatched manifests. Set False to override for known-stale
              carts (testing or migration).
    """
    log.info(f"multi_mount({cart_path}, cart_id={cart_id!r}, role={role!r}, verify={verify_integrity})")
    # ⛔ Only carts inside the cartridge directories (2026-12-28, issue #13): loading an .npz
    #   from anywhere can run code, and a UNC path reaches out to another machine.
    _no = _path_refusal(cart_path, what="multi_mount cart_path")
    if _no:
        return _no
    try:
        result = _mc.mount(
            cart_path,
            cart_id=cart_id or None,
            role=role or None,
            verify_integrity=verify_integrity,
        )
        return (
            f"Mounted '{result['cart_id']}' (role={result['role']}, "
            f"{result['n_patterns']} patterns, {result['embedding_dim']}-dim, "
            f"{result['elapsed_ms']}ms)"
        )
    except Exception as e:
        return f"multi_mount failed: {e}"


@mcp.tool()
def multi_unmount(cart_id: str) -> str:
    """Remove a cart from the multi-cart pool by cart_id."""
    log.info(f"multi_unmount({cart_id})")
    result = _mc.unmount(cart_id)
    if result["status"] == "not_mounted":
        return f"Cart '{cart_id}' is not mounted."
    return (
        f"Unmounted '{cart_id}' (was role={result['role']}, "
        f"{result['n_patterns']} patterns)"
    )


@mcp.tool()
def multi_list() -> str:
    """List every cart currently mounted in the multi-cart pool."""
    log.info("multi_list()")
    mounts = _mc.list_mounts()
    if not mounts:
        return "No carts mounted in the multi-cart pool."
    lines = [f"Multi-cart pool: {len(mounts)} carts, {_mc.total_patterns_mounted()} total patterns"]
    for m in mounts:
        role_label = f" [role={m['role']}]" if m["role"] else ""
        split_label = " (split)" if m["is_split_cart"] else ""
        lines.append(
            f"  '{m['cart_id']}'{role_label}: {m['n_patterns']} patterns, "
            f"{m['embedding_dim']}-dim{split_label}"
        )
    return "\n".join(lines)


@mcp.tool()
def multi_mount_directory(dir_path: str, role: str = "", pattern: str = "*.cart") -> str:
    """Mount every cart file in a directory matching the glob pattern.
    Used for federated mode — point at a fleet-learning directory and get
    every machine's cart mounted with the same role.

    Args:
        dir_path: Directory to scan
        role: Role to apply to every mounted cart (e.g. 'federated')
        pattern: Glob pattern (default '*.cart' — also try '*.npz', '*.pkl')
    """
    log.info(f"multi_mount_directory({dir_path}, role={role!r}, pattern={pattern!r})")
    _no = _path_refusal(dir_path, what="multi_mount_directory dir_path", kind="dir")   # issue #13
    if _no:
        return _no
    try:
        results = _mc.mount_directory(dir_path, role=role or None, pattern=pattern)
        ok = sum(1 for r in results if r.get("status") == "mounted")
        err = sum(1 for r in results if r.get("status") == "error")
        lines = [f"mount_directory({dir_path}): {ok} mounted, {err} errors"]
        for r in results:
            if r.get("status") == "mounted":
                lines.append(f"  ✓ {r['cart_id']}: {r['n_patterns']} patterns")
            else:
                lines.append(f"  ✗ {r.get('cart_id', '?')}: {r.get('error', 'unknown')}")
        return "\n".join(lines)
    except Exception as e:
        return f"multi_mount_directory failed: {e}"


def _carriage_score(ask: dict, results: list, seat: str, surface: str) -> str:
    """Score a recorded ask against what actually came back. Returns one line of output.

    ⭐ A prose `expect` is deliberately NOT scored here. The caller is the party whose
    retrieval is in question, so letting it rule on its own expectation would be
    self-bookkeeping -- a signed self-report is still a self-report. It stays OPEN, which
    is a real and countable state, not a failure.

    ⚠ v1 matches a ref EXACTLY against the bare `source` filename. A caller who writes a
    full path where the cart records a filename will get a miss they did not earn. That is
    a known limit, written down rather than papered over with fuzzy matching -- because
    fuzzy matching here is precisely the circular judgment the rank tier exists to avoid.
    """
    import carriage as _car
    # ⛔ was os.path.join(BASE_DIR, "carriages"). `carriage.py` itself is clean -- it takes
    #   `dirpath` as a parameter -- so the escape was here, at the call site, which is where
    #   a caller-supplied-path module has to be gated.
    cdir = os.path.join(default_save_dir(), "carriages")

    if not ask.get("expect_ref"):
        return (f"⏱ expectation recorded as {ask['id']}, left OPEN — prose needs an "
                f"independent judge, and the caller is not one.")

    # ⇒ Rank order is the ranking the reader actually saw. `source` first because that is
    #   what a person would predict; the cart#addr fallback keeps carts with no provenance
    #   scoreable rather than silently unscoreable.
    refs = [(r.get("source") or f"{r.get('cart_id')}#{r.get('local_addr')}")
            for r in results]
    try:
        out = _car.rank_outcome(cdir, seat, surface, ask["id"], refs)
    except Exception as e:                                 # noqa: BLE001
        log.warning("carriage: could not score %s: %s", ask.get("id"), e)
        return f"⚠ expectation {ask['id']} recorded but NOT scored ({type(e).__name__}: {e})"

    mark = "✅ HIT" if out["disposition"] == "hit" else "⛔ MISS"
    return f"{mark} — {out['detail']}   (ask {ask['id']}, {out['judged_by']})"


@mcp.tool()
def multi_search(query: str, top_k: int = 10, scope: str = "all",
                 role_filter: str = "", scope_mode: str = "global",
                 expect: str = "", expect_ref: str = "",
                 session_id: str = "", surface: str = "CLI") -> str:
    """Search across every mounted cart in the multi-cart pool. Results are
    ranked and attributed to their source cart.

    ⭐⭐ YOU CAN SAY WHAT YOU EXPECT TO FIND, BEFORE YOU FIND IT. `expect` or `expect_ref`
    records the question AND the expectation in your carriage, then scores it against what
    actually came back. The point is not bookkeeping: a prediction nobody checks is a wish
    with a timestamp, and the only reason the existing `prediction` note kind has never
    once been scored is that scoring it required somebody to come back later. Riding on a
    query you were already typing, the outcome arrives in the same breath.

    ⚠ `expect_ref` is STRONGER than `expect`. A ref names something identifiable -- a
    filename from a result's `source`, say -- so the outcome is simply WHERE it landed and
    no judge is involved. ⭐ A measurement cannot be talked into agreeing with itself,
    which is why rank outranks a frontier model here. `expect` is prose and stays OPEN
    until something independent judges it.

    ⛔ Your carriage is never an input to retrieval, is never shared, and is yours to
    discard. It lives beside the carts, never inside one: a query is a fact about a
    READER, and writing queries into the corpus would make the corpus grow by being read.

    Args:
        query: Natural language search query
        top_k: Number of top results to return (interpretation depends on scope_mode)
        scope: 'all' (default), 'local' (first cart only), or a specific cart_id
        role_filter: Optional role tag to restrict the search to matching carts
                     (e.g. 'federated' to search only federated-mode carts)
        scope_mode: How results across carts are ranked. Use this when carts
                    are very different sizes and you don't want one large cart
                    to dominate the results. Options:
                    - 'global' (default): true top-K across all carts. Best
                      for "what's the single best answer regardless of source?"
                    - 'per_cart': top-K from EACH cart, no cross-cart re-ranking.
                      Returns up to K × N_carts results. Best for "show me each
                      source's best answer for comparison."
                    - 'balanced': top-K candidates per cart, then globally rerank
                      to top-K. Guarantees small carts aren't drowned but the
                      final ranking still reflects global score. Best when
                      you want fair representation AND global ranking.
                    - 'diagnostic': top-K from every cart, no merging at all,
                      fully labeled. Useful for debugging.
        expect: What you expect to find, in prose. Recorded BEFORE the search runs,
                and left OPEN for an independent judge.
        expect_ref: An identifiable target you expect back -- a `source` filename as it
                would appear on a result. Scored automatically by rank, no judge needed.
        session_id: Your seat. The carriage is per-seat and never merged.
        surface: CLI / VSC / WEB, for attribution.
    """
    if len(query) > MAX_QUERY_LENGTH:
        return f"Query too long ({len(query)} chars). Max is {MAX_QUERY_LENGTH}."
    log.info(f"multi_search('{query[:60]}', top_k={top_k}, scope={scope!r}, role_filter={role_filter!r}, scope_mode={scope_mode!r})")

    # ⭐⭐ RECORD THE EXPECTATION BEFORE THE SEARCH RUNS. Not after, and not alongside --
    #   before. An expectation written once the results are visible is not a prediction,
    #   it is a description, and the whole instrument depends on the order.
    #
    # ⚠ Which also means: if the search below fails, the ask stays OPEN. That is the
    #   honest state, not a leak. An expectation nobody answered is exactly what
    #   `open_asks()` exists to count.
    _ask = None
    _carriage_note = ""
    if expect or expect_ref:
        try:
            import carriage as _car
            _cdir = os.path.join(default_save_dir(), "carriages")   # ⛔ was BASE_DIR
            _seat = _resolve_session_id(session_id)
            _ask = _car.record_ask(_cdir, _seat, surface, query,
                                   expectation=expect, expect_ref=expect_ref,
                                   cart=f"multi:{scope}")
        except Exception as e:                             # noqa: BLE001
            # ⛔ A carriage failure must NEVER cost the caller their search. The
            #   expectation is an instrument bolted onto the query, not a precondition
            #   for answering it.
            log.warning("carriage: could not record the ask: %s", e)
            _carriage_note = f"\n\n⚠ expectation NOT recorded ({type(e).__name__}: {e})"

    try:
        # S7: same ceiling as memory_search, and this path can be WORSE — it fans
        # out across every cart in scope, so one call is several corpora's worth of
        # scoring. The slot wraps the whole fan-out, not each cart.
        with search_slot():
            result = _mc.search(
                query,
                top_k=top_k,
                scope=scope,
                role_filter=role_filter or None,
                scope_mode=scope_mode,
            )
    except SearchBusy as e:
        log.warning("multi_search rejected (no slot)")
        return (_search_meta("busy", op="multi_search", searched=0, note=str(e))
                + str(e))
    except ValueError as e:
        return (_search_meta("error", op="multi_search", searched=0, note=str(e))
                + f"multi_search error: {e}")
    except Exception as e:
        return (_search_meta("error", op="multi_search", searched=0, note=str(e))
                + f"multi_search error: {e}")

    if result.get("error"):
        return (_search_meta("error", op="multi_search", searched=0,
                             note=str(result["error"]))
                + f"multi_search: {result['error']}")

    # ⛔⛔ UNIT BUG, FIXED HERE 2026-12-05. The no-match line below reads
    #   "searched N carts", and `searched` in this protocol is MEMORIES, as it
    #   is in memory_search. Reporting carts under the same word across two
    #   tools would make the coverage line actively misleading -- "searched 3"
    #   meaning three carts in one place and three memories in the other.
    #   ⇒ `searched` = total_patterns. Cart count gets its own field.
    n_searched = int(result.get("total_patterns") or 0)
    n_carts = int(result.get("cart_count") or 0)
    _mx = {"carts": n_carts, "scope": scope, "scope_mode": scope_mode}

    results = result["results"]
    if not results:
        # ⭐ An empty result set still ANSWERS an expectation -- with a miss. Skipping the
        #   scoring here would leave the ask open forever and quietly exclude the clearest
        #   failures from `misses()`, which is the one view that has to stay honest.
        tail = ""
        if _ask is not None:
            tail = "\n\n" + _carriage_score(_ask, [], _resolve_session_id(session_id), surface)
        return (
            _search_meta("no_match", op="multi_search", searched=n_searched,
                         returned=0, ms=result.get("elapsed_ms", 0), extra=_mx)
            + f"No relevant matches for '{query}' "
            f"(searched {n_carts} carts, "
            f"{n_searched} patterns, {result['elapsed_ms']}ms, "
            f"scope_mode={scope_mode})" + tail + _carriage_note
        )

    header = (
        f"multi_search [scope={scope}, role_filter={role_filter or 'any'}, "
        f"scope_mode={scope_mode}]: "
        f"{len(results)} results from {result['cart_count']} carts "
        f"({result['total_patterns']} patterns, {result['elapsed_ms']}ms)\n"
    )
    lines = [header]

    # For per_cart and diagnostic modes, group output by cart_id for readability
    grouped = result.get("grouped_results")
    if grouped and scope_mode in ("per_cart", "diagnostic"):
        for cart_id, cart_results in grouped.items():
            if not cart_results:
                continue
            role_tag = ""
            if cart_results[0].get("role"):
                role_tag = f"/{cart_results[0]['role']}"
            lines.append(f"\n=== {cart_id}{role_tag} ===")
            for rank, r in enumerate(cart_results, 1):
                if r["score"] < 0.1:
                    continue
                lines.append(f"#{rank} [#{r['local_addr']}] [{r['score']:.3f}] {r['text']}")
    else:
        # Global / balanced — flat list with full attribution per result
        for rank, r in enumerate(results, 1):
            if r["score"] < 0.1:
                continue
            cart_label = f"[{r['cart_id']}"
            if r.get("role"):
                cart_label += f"/{r['role']}"
            cart_label += f"#{r['local_addr']}]"
            lines.append(f"#{rank} {cart_label} [{r['score']:.3f}] {r['text']}")

    # ⇒ Scored against the ranking the reader actually saw, in the same response. This is
    #   the whole design: nobody has to come back later.
    if _ask is not None:
        lines.append(_carriage_score(_ask, results, _resolve_session_id(session_id), surface))
    if _carriage_note:
        lines.append(_carriage_note.strip())

    # ⭐ Built from `results` (the flat list), never from the grouped display
    #   above, so the index is identical in every scope_mode. ⚠ The display
    #   groups for readability; if the index grouped too, a consumer would get
    #   a different answer per mode for the same query.
    structured = [{"id": r.get("local_addr"),
                   "score": round(float(r["score"]), 4),
                   "cart": r.get("cart_id"),
                   **({"role": r["role"]} if r.get("role") else {})}
                  for r in results if r.get("score", 0) >= 0.1]
    return (_search_meta("ok", op="multi_search", searched=n_searched,
                         returned=len(structured),
                         ms=result.get("elapsed_ms", 0),
                         results=structured, extra=_mx)
            + "\n\n".join(lines))


# =============================================================================
# FEDERATE — Federated cart mode (drop-in for Dennis's federated learning)
# =============================================================================
# Spec: docs/RFC/federated-cart-spec.md
# Implementation: federate.py (built on multi_cart.py)
#
# Use these tools to manage a fleet of machine carts that share a git directory
# the way Dennis's SAGE fleet shares its JSONL learning data. publish_session()
# appends to a machine's cart; consolidate() finds cross-machine matches and
# writes a consolidated cart; load_fleet() mounts the whole fleet for solver use.

import federate as _fed


@mcp.tool()
def federate_publish(session_file: str, machine_id: str, fleet_dir: str) -> str:
    """Append session learning entries to a machine's federated cart.
    Drop-in replacement for Dennis Palatov's publish_learning.py.

    Args:
        session_file: Path to a .jsonl file (one JSON object per line) or a
            .json file with a 'learning_entries' or 'entries' key.
        machine_id: Machine identifier (e.g. 'cbp', 'sprout', 'mcnugget')
        fleet_dir: Root of the fleet-learning directory (parent of machine dirs)
    """
    log.info(f"federate_publish({session_file}, {machine_id}, {fleet_dir})")
    # ⛔ issue #13: the file it READS and the folder it WRITES must both be inside the
    #   cartridge directories (it used to read any .json/.jsonl on the machine into a cart).
    _no = (_path_refusal(session_file, what="federate_publish session_file")
           or _path_refusal(fleet_dir, what="federate_publish fleet_dir", kind="dir"))
    if _no:
        return _no
    try:
        result = _fed.publish_session(session_file, machine_id, fleet_dir)
        return (
            f"Published to '{machine_id}': added {result['added']}, "
            f"skipped {result['skipped']} dedup, "
            f"total {result['total_in_cart']} → {result['cart_path']}"
        )
    except Exception as e:
        return f"federate_publish failed: {e}"


@mcp.tool()
def federate_consolidate(fleet_dir: str, output_dir: str = "",
                         similarity_threshold: float = 0.85,
                         mode: str = "preserve") -> str:
    """Mount every machine cart in fleet_dir, find cross-machine pattern
    matches, and write a consolidated cart with cross-machine consensus
    captured as confirming-machine metadata. Drop-in replacement for
    Dennis's consolidate.py.

    Args:
        fleet_dir: Root of the fleet-learning directory
        output_dir: Where to write the consolidated cart (defaults to
            fleet_dir/../consolidated)
        similarity_threshold: Patterns with cross-machine cosine+hamming
            score above this count as CONFIRMED_BY (default 0.85)
        mode: Consolidation strategy. "preserve" (default, recommended for
            federated fleets) keeps ALL variants from every machine and
            stores cross-cart edges as metadata so the solver can weight
            trust contextually — aligns with the Web4 trust model. "collapse"
            picks one representative per CONFIRMED_BY component (smaller
            cart, loses individual machine voices).
    """
    log.info(f"federate_consolidate({fleet_dir}, output_dir={output_dir!r}, threshold={similarity_threshold}, mode={mode!r})")
    # ⛔ issue #13: check the folder it will ACTUALLY write to, including the default
    #   (federate.consolidate puts it beside fleet_dir: <parent of fleet_dir>/consolidated).
    _out = output_dir or os.path.join(os.path.dirname(fleet_dir.rstrip("/\\")), "consolidated")
    _no = (_path_refusal(fleet_dir, what="federate_consolidate fleet_dir", kind="dir")
           or _path_refusal(_out, what="federate_consolidate output folder", kind="dir"))
    if _no:
        return _no
    try:
        result = _fed.consolidate(
            fleet_dir,
            output_dir=output_dir or None,
            similarity_threshold=similarity_threshold,
            mode=mode,
        )
        if result.get("error"):
            return f"federate_consolidate: {result['error']}"
        return (
            f"Consolidated {result['n_machines']} machines, "
            f"{result['total_input_patterns']} input patterns → "
            f"{result['n_consolidated_patterns']} consolidated "
            f"({result['n_confirmed_pairs']} confirmed pairs, "
            f"{result['n_contradicted_pairs']} contradicted pairs, "
            f"mode={result['mode']}) "
            f"in {result['elapsed_seconds']}s. "
            f"Output: {result['output_path']}"
        )
    except Exception as e:
        return f"federate_consolidate failed: {e}"


@mcp.tool()
def federate_migrate_jsonl(jsonl_dir: str, output_dir: str = "",
                            in_place: bool = False) -> str:
    """One-time migration from JSONL learning files to brain carts.
    Walks a directory of fleet-learning/{machine}/*_learning.jsonl files and
    builds a kb.cart.npz for each machine.

    Args:
        jsonl_dir: Directory with per-machine subdirs containing JSONL files
        output_dir: Target directory for the new carts (defaults to jsonl_dir
            if in_place=True or jsonl_dir if not specified)
        in_place: Write carts alongside the JSONL files in their original
            machine directories. Non-destructive — JSONL files are not removed.
    """
    log.info(f"federate_migrate_jsonl({jsonl_dir}, output_dir={output_dir!r}, in_place={in_place})")
    # ⛔ issue #13: the folder it reads and the folder it writes (default: jsonl_dir itself).
    _no = (_path_refusal(jsonl_dir, what="federate_migrate_jsonl jsonl_dir", kind="dir")
           or _path_refusal(output_dir or jsonl_dir, what="federate_migrate_jsonl output folder",
                            kind="dir"))
    if _no:
        return _no
    try:
        result = _fed.migrate_jsonl(
            jsonl_dir,
            output_dir=output_dir or None,
            in_place=in_place,
        )
        lines = [
            f"Migration: {result['carts_built']} carts built from "
            f"{result['machines_processed']} machine dirs, "
            f"{result['total_entries']} entries in {result['elapsed_seconds']}s"
        ]
        if result["errors"]:
            lines.append(f"  {len(result['errors'])} errors:")
            for err in result["errors"][:5]:
                lines.append(f"    ! {err}")
        return "\n".join(lines)
    except Exception as e:
        return f"federate_migrate_jsonl failed: {e}"


@mcp.tool()
def federate_load(fleet_dir: str) -> str:
    """Mount every machine's federated cart in fleet_dir into the multi-cart
    pool with role='federated'. Used by solvers at session start to make the
    fleet's accumulated learning available for cross-machine search via
    multi_search(scope='all', role_filter='federated').

    Args:
        fleet_dir: Root of the fleet-learning directory (parent of machine dirs)
    """
    log.info(f"federate_load({fleet_dir})")
    _no = _path_refusal(fleet_dir, what="federate_load fleet_dir", kind="dir")   # issue #13
    if _no:
        return _no
    try:
        result = _fed.load_fleet(fleet_dir)
        machine_list = ", ".join(result["machines"]) if result["machines"] else "none"
        out = (
            f"Loaded fleet from {fleet_dir}: {len(result['mounted'])} machines mounted "
            f"({machine_list}), {result['total_patterns']} total patterns"
        )
        if result["errors"]:
            out += f"\n  {len(result['errors'])} errors:"
            for err in result["errors"][:3]:
                out += f"\n    ! {err.get('machine', '?')}: {err.get('error', '?')}"
        return out
    except Exception as e:
        return f"federate_load failed: {e}"


# =============================================================================
# MEMBOX — Multi-user shared cart with locking + agent attribution
# =============================================================================
# Spec: docs/RFC/membox-phase1-implementation.md
# Implementation: membox.py (built on multi_cart.py)
#
# Membox is the third mode of the three-mode framework (single-user / federated
# / multiuser). Multiple agents safely write to the same cart with per-agent
# attribution and a write mutex that guarantees serialization without blocking
# reads. Phase 1 ships locking + tagging only — version chains, dispute
# detection, and permissions come in Phases 2-4.

import membox as _mb


@mcp.tool()
def membox_mount(cart_path: str, cart_id: str = "", role: str = "",
                 lease_seconds: int = 30, verify_integrity: bool = True) -> str:
    """Mount a brain cart in Membox mode (multi-user shared with locking).

    Multiple agents can write to the cart safely via membox_imprint, with
    each write attributed to the calling agent_id. Reads via membox_search
    never block on the write lock.

    Args:
        cart_path: Filesystem path to the cart file (.npz, .pkl, or split format)
        cart_id: Stable identifier for the mount (defaults to filename)
        role: Optional semantic tag (e.g. 'team_kb', 'project_notes')
        lease_seconds: Auto-release timeout if a holder crashes (default 30)
        verify_integrity: Reject carts with stale manifests (default True)
    """
    log.info(f"membox_mount({cart_path}, cart_id={cart_id!r}, role={role!r}, lease={lease_seconds}s)")
    # ⛔ issue #13: a Membox cart is written by membox_imprint, so where it comes from matters twice.
    _no = _path_refusal(cart_path, what="membox_mount cart_path")
    if _no:
        return _no
    try:
        result = _mb.mount(
            cart_path,
            cart_id=cart_id or None,
            role=role or None,
            lease_seconds=lease_seconds,
            verify_integrity=verify_integrity,
        )
        return (
            f"Mounted '{result['cart_id']}' in Membox mode "
            f"(role={result.get('role')}, n_patterns={result['n_patterns']}, "
            f"lease={result['lease_seconds']}s)"
        )
    except Exception as e:
        return f"membox_mount failed: {e}"


@mcp.tool()
def membox_unmount(cart_id: str) -> str:
    """Unmount a Membox cart. Releases the lock if held."""
    log.info(f"membox_unmount({cart_id})")
    try:
        result = _mb.unmount(cart_id)
        return f"Unmounted Membox cart '{cart_id}' (was {result.get('n_patterns', '?')} patterns)"
    except Exception as e:
        return f"membox_unmount failed: {e}"


@mcp.tool()
def membox_list() -> str:
    """List every Membox-mounted cart with current lock state and write stats."""
    log.info("membox_list()")
    try:
        mounts = _mb.list_mounts()
        if not mounts:
            return "No carts mounted in Membox mode."
        lines = [f"Membox pool: {len(mounts)} carts"]
        for m in mounts:
            lock = m["lock"]
            holder = lock.get("holder") or "(idle)"
            lines.append(
                f"  '{m['cart_id']}' role={m.get('role')} "
                f"n_patterns={m['n_patterns']} "
                f"lock_holder={holder} "
                f"acquires={lock.get('acquire_count', 0)}"
            )
        return "\n".join(lines)
    except Exception as e:
        return f"membox_list failed: {e}"


@mcp.tool()
def membox_imprint(cart_id: str, text: str, agent_id: str,
                   tags: str = "", reasoning: str = "",
                   origin: str = "agent", timeout_ms: int = 5000) -> str:
    """Write a new pattern to a Membox cart with agent_id attribution.

    Acquires the write lock, writes the pattern with full per-agent metadata
    (agent_id, written_at, origin, tags, reasoning), releases the lock.
    Returns the new local_addr or an error if the lock can't be acquired
    within timeout_ms.

    Args:
        cart_id: Membox-mounted cart to write to
        text: Pattern text content (the thing to embed and store)
        agent_id: Who's writing — REQUIRED, no anonymous writes in Membox
        tags: Optional comma-separated tags
        reasoning: Optional explanation of WHY this is being written (audit trail)
        origin: 'agent' (default) | 'human' | 'system'
        timeout_ms: How long to wait for the write lock (default 5000)
    """
    log.info(f"membox_imprint(cart_id={cart_id}, agent={agent_id}, text_len={len(text)})")
    # Credentials are redacted at this door too (2026-12-25), the text and the reasoning.
    text, _refusal, _ = _ingest_redact(text, "membox_imprint")
    if _refusal:
        return _refusal
    reasoning, _refusal, _ = _ingest_redact(reasoning, "membox_imprint")
    if _refusal:
        return _refusal
    try:
        result = _mb.imprint(
            cart_id, text=text, agent_id=agent_id,
            tags=tags, reasoning=reasoning, origin=origin,
            timeout_ms=timeout_ms,
        )
    except ValueError as e:
        return f"membox_imprint error: {e}"
    except Exception as e:
        return f"membox_imprint failed: {e}"

    if not result.get("ok"):
        if result.get("error") == "lock_timeout":
            return (
                f"Lock timeout — cart '{cart_id}' is currently held by "
                f"{result.get('current_holder')!r}. Try again or increase timeout_ms."
            )
        return f"membox_imprint failed: {result.get('error')}"

    return (
        f"Imprinted to '{cart_id}' as agent {agent_id!r} "
        f"at local_addr={result['local_addr']} (written_at={result['written_at']})"
    )


@mcp.tool()
def membox_search(cart_id: str, query: str, top_k: int = 10,
                  agent_id: str = "") -> str:
    """Search a Membox cart. Never blocks on the write lock — reads always
    succeed even while another agent is writing.

    Returns ranked results with per-pattern Membox metadata visible
    (agent_id, written_at, origin, reasoning, tags) so the consumer can
    see who wrote what.

    Args:
        cart_id: Membox-mounted cart to search
        query: Natural language query
        top_k: Max results to return (default 10)
        agent_id: Optional — who's reading (for audit logging in Phase 4)
    """
    if len(query) > MAX_QUERY_LENGTH:
        return (_search_meta("bad_query", op="membox_search", cartridge=cart_id,
                             searched=0,
                             note=f"query {len(query)} chars, max {MAX_QUERY_LENGTH}")
                + f"Query too long ({len(query)} chars). Max is {MAX_QUERY_LENGTH}.")
    log.info(f"membox_search(cart_id={cart_id}, query={query[:60]!r})")

    try:
        result = _mb.search(cart_id, query, top_k=top_k, agent_id=agent_id or None)
    except ValueError as e:
        # The usual ValueError here is "Cart is not Membox-mounted" -- a
        # did-not-look, not a failure to find. searched=0 says so.
        return (_search_meta("not_mounted", op="membox_search", cartridge=cart_id,
                             searched=0, note=str(e))
                + f"membox_search error: {e}")
    except Exception as e:
        return (_search_meta("error", op="membox_search", cartridge=cart_id,
                             searched=0, note=str(e))
                + f"membox_search failed: {e}")

    # membox.search delegates to multi_cart.search scoped to one cart, so the
    # same coverage field is available. Verified 2026-12-05, not assumed.
    n_searched = int(result.get("total_patterns") or 0)

    results = result.get("results", [])
    if not results:
        return (_search_meta("no_match", op="membox_search", cartridge=cart_id,
                             searched=n_searched, returned=0,
                             ms=result.get("elapsed_ms", 0))
                + f"No results for '{query}' in '{cart_id}' ({result.get('elapsed_ms', '?')}ms)")

    lines = [f"membox_search '{cart_id}': {len(results)} results in {result.get('elapsed_ms', '?')}ms\n"]
    for rank, r in enumerate(results, 1):
        if r.get("score", 0) < 0.1:
            continue
        membox_meta = r.get("membox_meta") or {}
        attrib = ""
        if isinstance(membox_meta, dict) and membox_meta.get("agent_id"):
            written = membox_meta.get("written_at", "")
            attrib = f"  [agent={membox_meta['agent_id']} @ {written[:19]}]"
        lines.append(f"#{rank} [#{r['local_addr']}] [{r['score']:.3f}]{attrib} {r['text'][:300]}")

    # ⭐ Membox rows carry WHO WROTE the memory, so the index does too. That is
    #   the one place this format exceeds Dennis's (id, score, cartridge):
    #   attribution is already on the row, and a consumer forced to re-read the
    #   prose to recover it would be parsing something we had just assembled.
    structured = []
    for r in results:
        if r.get("score", 0) < 0.1:
            continue
        row = {"id": r.get("local_addr"),
               "score": round(float(r["score"]), 4),
               "cart": cart_id}
        mm = r.get("membox_meta") or {}
        if isinstance(mm, dict) and mm.get("agent_id"):
            row["agent"] = mm["agent_id"]
            if mm.get("written_at"):
                row["written_at"] = str(mm["written_at"])[:19]
        structured.append(row)
    return (_search_meta("ok", op="membox_search", cartridge=cart_id,
                         searched=n_searched, returned=len(structured),
                         ms=result.get("elapsed_ms", 0), results=structured)
            + "\n\n".join(lines))


@mcp.tool()
def membox_acquire_lock(cart_id: str, agent_id: str, timeout_ms: int = 5000) -> str:
    """Manually acquire the write lock on a Membox cart. Most callers should
    use membox_imprint instead, which handles acquire+write+release atomically.

    Use this directly only when you need to do multiple writes in sequence
    without releasing the lock between them.

    Args:
        cart_id: Membox-mounted cart
        agent_id: Who's acquiring (required)
        timeout_ms: How long to wait if the lock is held (default 5000)
    """
    log.info(f"membox_acquire_lock(cart_id={cart_id}, agent={agent_id})")
    try:
        ok = _mb.acquire_lock(cart_id, agent_id, timeout_ms=timeout_ms)
    except ValueError as e:
        return f"membox_acquire_lock error: {e}"
    if ok:
        return f"Lock acquired on '{cart_id}' by agent {agent_id!r}"
    holder = _mb.lock_holder(cart_id)
    return f"Lock timeout — '{cart_id}' is held by {holder!r}, try again or increase timeout_ms"


@mcp.tool()
def membox_release_lock(cart_id: str, agent_id: str) -> str:
    """Release the write lock on a Membox cart. Only the current holder may release.

    Args:
        cart_id: Membox-mounted cart
        agent_id: The agent currently holding the lock
    """
    log.info(f"membox_release_lock(cart_id={cart_id}, agent={agent_id})")
    try:
        _mb.release_lock(cart_id, agent_id)
        return f"Lock released on '{cart_id}' by agent {agent_id!r}"
    except (ValueError, PermissionError, RuntimeError) as e:
        return f"membox_release_lock error: {e}"


@mcp.tool()
def membox_lock_holder(cart_id: str) -> str:
    """Return the agent_id currently holding the write lock, or '(idle)'."""
    log.info(f"membox_lock_holder(cart_id={cart_id})")
    try:
        holder = _mb.lock_holder(cart_id)
    except ValueError as e:
        return f"membox_lock_holder error: {e}"
    if holder is None:
        return f"'{cart_id}': lock is idle"
    return f"'{cart_id}': lock held by agent {holder!r}"


@mcp.tool()
def membox_status(cart_id: str) -> str:
    """Return Membox status for a cart: lock state, write counts per agent,
    pattern count, recent write log.
    """
    log.info(f"membox_status(cart_id={cart_id})")
    try:
        s = _mb.status(cart_id)
    except ValueError as e:
        return f"membox_status error: {e}"
    lines = [
        f"Membox status for '{cart_id}':",
        f"  Patterns: {s['n_patterns']}",
        f"  Lock holder: {s['lock'].get('holder') or '(idle)'}",
        f"  Lock acquires: {s['lock'].get('acquire_count', 0)}",
        f"  Lock waits: {s['lock'].get('wait_count', 0)}",
        f"  Writes by agent:",
    ]
    for agent, count in sorted(s["writes_by_agent"].items()):
        lines.append(f"    {agent}: {count}")
    if s.get("recent_writes"):
        lines.append(f"  Recent writes (last {len(s['recent_writes'])}):")
        for w in s["recent_writes"]:
            lines.append(
                f"    [{w['written_at'][:19]}] {w['agent_id']} → addr={w['local_addr']}: "
                f"{w['text_preview'][:80]}"
            )
    return "\n".join(lines)


@mcp.tool()
def get_status(session_id: str = "") -> str:
    """Get server status: mounted cartridge, memory count, GPU availability.

    Args:
        session_id: Session identifier (uses default session if empty)
    """
    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)
    log.info(f"get_status(session={session_id})")

    cart = state["cartridge_name"] or "None"
    n = len(state["texts"]) if state["texts"] else 0
    dim = state["embeddings"].shape[1] if state["embeddings"] is not None and len(state["embeddings"]) > 0 else 0
    has_hamming = state["binary_corpus"] is not None
    ham_bytes = f"{n * 96:,} bytes" if has_hamming else "N/A"
    gpu = "Ready" if _gpu_state["available"] else "Not available"
    modified = " (unsaved changes)" if state["modified"] else ""
    active_sessions = len(_sessions)

    hippo = state.get("hippocampus")
    hippo_str = "No"
    if hippo:
        n_linked = sum(1 for h in hippo if h.get("prev") or h.get("next"))
        hippo_str = f"Yes ({n_linked} linked)"

    # Whether this session's view is still the current one. Staleness is NEWS, not a
    # decision -- most of the time the right response is "reload", so it reads as a
    # statement rather than a prompt.
    freshness = ""
    if HAS_OVERLAYS and state.get("cartridge_path"):
        try:
            status = _cart_generation.check_stale(
                state["cartridge_path"], state.get("cart_generation", 0))
            if status["stale"]:
                freshness = f" | View: STALE — {_cart_generation.describe_stale(status)}"
            else:
                freshness = f" | View: current (gen {status['current']})"
        except Exception as e:                          # noqa: BLE001
            log.warning("generation check failed for %s: %s",
                        state.get("cartridge_path"), e)

    # ⭐ AGENTS.md §5 tells an agent that a missing tool means "the server is older
    # than this document" and to call get_status, which "reports the version". Until
    # 2026-11-15 it did not report any version at all, so the one diagnostic the docs
    # offer for version skew could not answer the question it was recommended for.
    # ⛔ A document promising a field the code never returned, in the place an agent is
    # sent when something is already wrong.
    svc = service_identity.service_block("mcp-server")
    return (
        f"Service: {svc['name']}/{svc['role']} version={svc['version']} "
        f"contract={svc['contract_version']} code={svc['code_digest'] or 'unknown'} | "
        f"Writes: {_write_mode_label()} | "
        f"Cartridge: {cart}{modified}{freshness} | "
        f"Memories: {n}/{MAX_ENTRIES} | "
        f"Embedding dim: {dim} | "
        f"Hamming index: {'Yes' if has_hamming else 'No'} ({ham_bytes}) | "
        f"Hippocampus: {hippo_str} | "
        f"GPU: {gpu} | "
        f"Sessions: {active_sessions} | "
        f"Session: {session_id} | "
        f"Search: cosine+hamming 70/30+kw | "
        f"Embed: nomic-embed-text-v1.5 via SentenceTransformer | "
        # Said here too, so an agent that checks status before writing a note knows (2026-12-25).
        f"Note filtering: {'on' if _note_redaction_on() else 'OFF (credentials in notes are stored as typed)'}"
    )


@mcp.tool()
def passage_links(idx: int, session_id: str = "") -> str:
    """Get hippocampus navigation links for a passage by index.

    Returns prev/next pointers, source hash, sequence position, flags,
    and the text of linked passages for easy traversal.

    Args:
        idx: Passage index (0-based, from search results)
        session_id: Session identifier (uses default session if empty)
    """
    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)
    log.info(f"passage_links(idx={idx}, session={session_id})")

    if state["cartridge_name"] is None:
        return "No cartridge mounted."

    hippo = state.get("hippocampus")
    if not hippo:
        return "No hippocampus metadata in this cartridge."

    if idx < 0 or idx >= len(hippo):
        return f"Index {idx} out of range (0-{len(hippo)-1})."

    meta = hippo[idx]
    texts = state["texts"]

    lines = [f"Passage #{idx} metadata:"]
    lines.append(f"  pattern_id:  {meta['pattern_id']}")
    lines.append(f"  seq:         {meta['sequence_num']}")
    lines.append(f"  source_hash: {meta['source_hash']:08x}")
    lines.append(f"  timestamp:   {meta['timestamp']}")

    flags = []
    if meta["flags"] & 0x01: flags.append("TOMBSTONE")
    if meta["flags"] & 0x02: flags.append("PINNED")
    if meta["flags"] & 0x04: flags.append("HAS_PARENT")
    if meta["flags"] & 0x08: flags.append("HAS_CHILD")
    if meta["flags"] & 0x10: flags.append("HAS_SIBLING")
    lines.append(f"  flags:       {', '.join(flags) if flags else 'none'}")

    # Prev/Next navigation with text previews
    if meta["prev"] is not None:
        pi = meta["prev"] - 1  # pattern_id is 1-based, texts are 0-based
        if 0 <= pi < len(texts):
            preview = texts[pi][:120].replace("\n", " ")
            lines.append(f"  PREV (#{pi}): {preview}...")
        else:
            lines.append(f"  PREV: pattern {meta['prev']} (out of range)")
    else:
        lines.append(f"  PREV: none (start of document)")

    if meta["next"] is not None:
        ni = meta["next"] - 1
        if 0 <= ni < len(texts):
            preview = texts[ni][:120].replace("\n", " ")
            lines.append(f"  NEXT (#{ni}): {preview}...")
        else:
            lines.append(f"  NEXT: pattern {meta['next']} (out of range)")
    else:
        lines.append(f"  NEXT: none (end of document)")

    if meta["sibling"] is not None:
        si = meta["sibling"] - 1
        if 0 <= si < len(texts):
            preview = texts[si][:120].replace("\n", " ")
            lines.append(f"  SIBLING (#{si}): {preview}...")

    return "\n".join(lines)


@mcp.tool()
def get_passage(idx: int, session_id: str = "") -> str:
    """Retrieve the FULL untruncated text of a passage by index, with navigation links.

    **This is the companion to `memory_search`** — search returns ~550-char previews +
    indices; `get_passage(idx)` returns the complete untruncated content for any one.
    Use this whenever you want more than the preview snippet from a search result, or
    when you want to walk prev/next/sibling links to read surrounding context.

    Common patterns:
        - After memory_search: call get_passage(idx) on any preview that looks promising
        - Walking a document: search returns [prev=#N next=#N] hints → pass those indices
          here to read adjacent passages
        - Drilling into a specific known passage: just call get_passage(idx) directly

    Args:
        idx: Passage index (0-based, from search results or prev/next hints)
        session_id: Session identifier (uses default session if empty)
    """
    session_id = _resolve_session_id(session_id)
    state = _get_session(session_id)
    log.info(f"get_passage(idx={idx}, session={session_id})")

    if state["cartridge_name"] is None:
        return "No cartridge mounted."

    texts = state["texts"]
    if idx < 0 or idx >= len(texts):
        return f"Index {idx} out of range (0-{len(texts)-1})."

    full_text = texts[idx]

    # Navigation from hippocampus
    nav_parts = []
    hippo = state.get("hippocampus")
    if hippo and idx < len(hippo):
        meta = hippo[idx]
        if meta["prev"] is not None:
            pi = meta["prev"] - 1
            nav_parts.append(f"prev=#{pi}")
        if meta["next"] is not None:
            ni = meta["next"] - 1
            nav_parts.append(f"next=#{ni}")

    nav = f" [{' '.join(nav_parts)}]" if nav_parts else ""
    header = f"Passage #{idx}{nav} from '{state['cartridge_name']}':\n\n"

    _log_activity(session_id, "get_passage", f"idx={idx}", 0)
    return header + full_text


@mcp.tool()
def get_pattern_meta(cartridge: str, idx: int, session_id: str = "") -> str:
    """Retrieve the full per_pattern_meta record for one pattern index in a
    Cart-Builder-authored cart. This is how agents get at graphics (image_b64
    PNG bytes) and tables (HTML) baked into the cart at ingest.

    Cart Builder (Vector+ Studio Day 2) extracts graphics and tables from
    images / PDFs via Docling and bakes them into the cart alongside text as
    a parallel `per_pattern_meta` array. Each record carries content_type
    ('document' | 'graphic' | 'table'), source filename, page, chunk / chunks
    counters, and content-type-specific fields:
      - graphic: image_b64 (base64 PNG bytes, typically 50-500 KB), bbox, caption
      - table:   html, bbox
      - document: no extra binary payload

    This tool returns ONE record at a time (per idx) to keep responses bounded —
    a 500 KB image_b64 is a lot of context; a whole meta array could blow the
    window. Use search results / hippocampus navigation / list_cartridges to
    pick an idx, then call this tool to hydrate the record.

    Args:
        cartridge: Cart identifier. Tries the multi-cart pool first (cart_id
            from multi_mount), then the session-mounted cart by cartridge name.
            Also accepts the empty string to mean "whatever's in this session".
        idx: 0-based pattern index (same address space as get_passage).
        session_id: Session identifier (uses default session if empty).

    Returns:
        JSON-encoded string.
          - On hit: json.dumps(record) — a dict with content_type + fields.
            image_b64 is included verbatim if present.
          - On absence (no per_pattern_meta on the cart, or idx out of range,
            or no such cart): the JSON literal "null" — json.loads() gives None.
          - On protocol error (empty cartridge AND no session mount): a
            human-readable error string prefixed 'get_pattern_meta error:'
            (mirrors the other tools' error convention).
    """
    import json as _json
    log.info(f"get_pattern_meta(cartridge={cartridge!r}, idx={idx}, session={session_id!r})")

    # 1. Try the multi-cart pool by cart_id.
    meta_list = None
    resolved_from = None
    if cartridge:
        mc_state = _mc.get_cart(cartridge)
        if mc_state is not None:
            meta_list = mc_state.get("per_pattern_meta")
            resolved_from = f"multi_cart[{cartridge}]"

    # 2. Fall back to the session-mounted cart. Match by cartridge_name if a
    #    non-empty cartridge was passed; otherwise use whatever's mounted.
    if meta_list is None and resolved_from is None:
        sid = _resolve_session_id(session_id)
        state = _get_session(sid)
        if state.get("cartridge_name"):
            if not cartridge or state["cartridge_name"] == cartridge:
                meta_list = state.get("per_pattern_meta")
                resolved_from = f"session[{sid}]/{state['cartridge_name']}"

    if resolved_from is None:
        return f"get_pattern_meta error: no cart matching {cartridge!r} is mounted."

    # No per_pattern_meta on this cart (legacy cart without Cart-Builder metadata)
    # or idx out of range — both are "null" per the contract.
    if meta_list is None:
        log.info(f"[get_pattern_meta] {resolved_from} has no per_pattern_meta (legacy cart)")
        return "null"

    if idx < 0 or idx >= len(meta_list):
        log.info(f"[get_pattern_meta] idx={idx} out of range 0-{len(meta_list)-1} on {resolved_from}")
        return "null"

    record = meta_list[idx]
    if not isinstance(record, dict):
        # Defensive — the loader coerces non-dicts to {} but be explicit
        record = {}

    # Log summary WITHOUT dumping the image bytes into the log.
    _ctype = record.get("content_type", "unknown")
    _has_img = bool(record.get("image_b64"))
    _has_html = bool(record.get("html"))
    log.info(
        f"[get_pattern_meta] {resolved_from} idx={idx} content_type={_ctype} "
        f"has_image_b64={_has_img} has_html={_has_html}"
    )

    return _json.dumps(record, ensure_ascii=False)


# ============================================================
# HTTP MIDDLEWARE (auth + rate limiting)
# ============================================================

# --- Rate Limiter (sliding window, per-IP) ---
_rate_window: dict[str, collections.deque] = {}
RATE_LIMIT = int(os.environ.get("MEMBOT_RATE_LIMIT", 60))            # requests per window
RATE_WINDOW_SEC = int(os.environ.get("MEMBOT_RATE_WINDOW_SEC", 60))  # window size in seconds
# LOOPBACK MAY BE EXEMPTED, AND ONLY BY OPT-IN. The limiter keys on client IP, so on a local
# box every client (the agent, its tools, the REST bridge) shares ONE 60/minute budget and they
# throttle each other. Measured 2026-09-25: a bulk ingest consumed the window, and
# save_cartridge was rate-limited too, leaving 54 freshly embedded memories unsaved while the
# caller saw only "Rate limited". A dropped save is data loss dressed as throttling.
#
# It is NOT the default. The first version of this change exempted loopback unconditionally,
# but "Behind a Reverse Proxy" (README) puts nginx on the same host with
# proxy_pass http://127.0.0.1:8000, so EVERY public request arrives from loopback. The default
# would have switched the limiter off for a public instance. A public membot must stay bounded
# with no configuration, so a local deployment that wants the exemption says so:
# MEMBOT_RATE_LIMIT_LOOPBACK_EXEMPT=1 (machines/cbp/local-limits.conf).
RATE_LIMIT_LOOPBACK_EXEMPT = os.environ.get("MEMBOT_RATE_LIMIT_LOOPBACK_EXEMPT", "").strip() == "1"


def _is_loopback(client_ip: str) -> bool:
    """True for a loopback ADDRESS only: 127.0.0.0/8, ::1, and IPv4-mapped ::ffff:127.x.

    Parsed, not matched as strings. A hostname, "unknown", or anything unparsable is not
    loopback. The exemption must never widen to a name a client could choose.
    """
    import ipaddress
    try:
        ip = ipaddress.ip_address(client_ip)
    except ValueError:
        return False
    mapped = getattr(ip, "ipv4_mapped", None)
    return (mapped or ip).is_loopback


def _rate_limit_applies(client_ip: str) -> bool:
    """Whether this request is subject to the per-IP limiter. The single admission decision."""
    return not (RATE_LIMIT_LOOPBACK_EXEMPT and _is_loopback(client_ip))


def _bind_is_loopback(host: str) -> bool:
    """True if binding to `host` means 'this machine only'.

    ⚠ A DIFFERENT QUESTION FROM _is_loopback ABOVE, and the difference is load-bearing.
    That one answers "did this REQUEST come from loopback", about an address another
    party chose. This one answers "is this BIND ADDRESS unreachable from the network",
    about a string the operator typed -- and `--host localhost` is a legal, common way
    to type it. ipaddress.ip_address("localhost") raises, so the parsed client-IP test
    would call it public and refuse to start a correctly-configured local server.

    ⇒ The hostname is special-cased, explicitly and narrowly. Everything else parses.

    Replaces a string set `{"127.0.0.1", "::1", "localhost", "127.0.0.0/8"}` plus a
    startswith("127.") (2026-10-25). Two defects, one of them silent:
      - "127.0.0.0/8" was a CIDR string in a set compared against a plain host, so it
        could never match anything a user would type;
      - the set lived in main() under the name `_is_loopback`, SHADOWING the function
        above inside that scope. Nothing called it there, so it worked by luck.
    """
    h = (host or "").strip().lower()
    if h in ("localhost", "localhost.localdomain"):
        return True
    import ipaddress
    try:
        ip = ipaddress.ip_address(h)
    except ValueError:
        return False
    mapped = getattr(ip, "ipv4_mapped", None)
    return (mapped or ip).is_loopback


def _check_rate_limit(client_id: str) -> bool:
    """Returns True if request is allowed, False if rate-limited."""
    now = time.time()
    if client_id not in _rate_window:
        _rate_window[client_id] = collections.deque()
    window = _rate_window[client_id]
    # Evict expired entries
    while window and window[0] < now - RATE_WINDOW_SEC:
        window.popleft()
    if len(window) >= RATE_LIMIT:
        return False
    window.append(now)
    return True


import readonly_gate as _rog
from cart_io import caller_path_refusal as _path_refusal   # 2026-12-28, issue #13


def install_read_only_gate(public_keyless: bool = False) -> None:
    """Put the read-only gate in front of EVERY tool call, on every transport.

    ⛔ WHY (2026-12-28, GitHub issue #13): read-only mode depended on each tool calling
      `_write_blocked` itself, and membox_imprint, membox_mount and the federate_* tools did not,
      so a read-only server (the default; the public demo) still wrote. Per-tool checks fail
      exactly when someone adds a tool and forgets one. This gate refuses BY DEFAULT: see
      readonly_gate.py for the classes and what read-only means.

    It reads `_server_config` on every call, so a test (or a future runtime switch) that changes
    read_only takes effect at once. `public_keyless` (HTTP, non-loopback, no MEMBOT_API_KEY) also
    hides the refused tools from tools/list, so an anonymous caller is never offered them.
    Idempotent: a second call only updates `public_keyless`.
    """
    _server_config["public_keyless"] = bool(public_keyless)
    if _server_config.get("_read_only_gate_installed"):
        return
    from fastmcp.server.middleware import Middleware
    from fastmcp.exceptions import ToolError

    class ReadOnlyGate(Middleware):
        async def on_call_tool(self, context, call_next):
            name = getattr(context.message, "name", "") or ""
            why = _gate_refusal(name)
            if why:
                log.warning(f"read-only gate refused tool {name!r}")
                raise ToolError(why)
            return await call_next(context)

        async def on_list_tools(self, context, call_next):
            tools = await call_next(context)
            if not _server_config.get("public_keyless"):
                return tools
            return [t for t in tools if _gate_refusal(getattr(t, "name", "")) is None]

    mcp.add_middleware(ReadOnlyGate())
    _server_config["_read_only_gate_installed"] = True


def _write_mode_label() -> str:
    """What this server will write, in a few words, for get_status and /api/status."""
    if _server_config.get("public_keyless"):
        return "none (public server without a key: search and read only)"
    if not _server_config.get("read_only"):
        return "writable"
    if _server_config.get("strict_read_only"):
        return "none (--read-only: not even notes)"
    return "notes only (carts read-only)"


def _gate_refusal(tool: str) -> str | None:
    """The read-only gate's answer for `tool` under the LIVE config. One rule, two doors.

    ⛔ WHY THIS IS A FUNCTION AND NOT INSIDE THE MIDDLEWARE (2026-12-30, Dmitry Sergeev's
      follow-up to issue #13): the middleware only sees MCP tool calls. POST /v1/notes calls
      note_add directly, so on a public server without a key an anonymous caller could still add
      notes over HTTP while the changelog said they were refused. Any HTTP route that calls a
      gated tool's function must ask this first (see _rest_gate_refusal).
    """
    return _rog.refusal(tool, read_only=bool(_server_config.get("read_only")),
                        public_keyless=bool(_server_config.get("public_keyless")),
                        strict=bool(_server_config.get("strict_read_only")))


def _rest_gate_refusal(tool: str):
    """A 403 JSONResponse if the read-only gate refuses `tool` here, else None."""
    why = _gate_refusal(tool)
    if not why:
        return None
    log.warning(f"read-only gate refused {tool!r} over HTTP")
    return JSONResponse({"status": "refused", "reason": "read_only", "error": why},
                        status_code=403, headers=_cors_headers())


def _setup_http_middleware(api_key: str | None):
    """Add auth + rate limiting middleware when running in HTTP mode."""
    try:
        from fastmcp.server.middleware import Middleware, MiddlewareContext
        from fastmcp.server.dependencies import get_http_request
    except ImportError:
        log.warning("FastMCP middleware not available — running HTTP without auth/rate-limiting")
        return

    class AuthAndRateLimitMiddleware(Middleware):
        async def on_call_tool(self, context: MiddlewareContext, call_next):
            try:
                request = get_http_request()
            except Exception:
                # Not an HTTP request (shouldn't happen in HTTP mode)
                return await call_next(context)

            # Rate limiting by client IP
            client_ip = request.client.host if request.client else "unknown"
            if _rate_limit_applies(client_ip) and not _check_rate_limit(client_ip):
                from fastmcp.exceptions import ToolError
                log.warning(f"Rate limited: {client_ip}")
                raise ToolError(f"Rate limited. Max {RATE_LIMIT} requests per {RATE_WINDOW_SEC}s.")

            # API key auth (if configured)
            if api_key:
                auth_header = request.headers.get("authorization", "")
                if not auth_header.startswith("Bearer "):
                    from fastmcp.exceptions import ToolError
                    raise ToolError("Access denied: missing Bearer token")
                token = auth_header.removeprefix("Bearer ").strip()
                import hmac as _hmac
                if not _hmac.compare_digest(token.encode(), api_key.encode()):
                    from fastmcp.exceptions import ToolError
                    log.warning(f"Auth failed from {client_ip}")
                    raise ToolError("Access denied: invalid API key")

            return await call_next(context)

    mcp.add_middleware(AuthAndRateLimitMiddleware())
    if api_key:
        log.info("HTTP middleware: auth (Bearer token) + rate limiting enabled")
    else:
        log.info("HTTP middleware: rate limiting enabled (no auth — set MEMBOT_API_KEY to require)")


# ============================================================
# MEMPACK ENDPOINTS
# ============================================================
# Per-user writable carts. Pattern 0 in manifest sidecar, Pattern I at idx=1.
# Storage: cartridges/users/<owner_id>/<name>.cart.npz
# Discovery: find_mempacks(owner_id) walks MEMPACK_BASE_DIR recursively.
# Auth model (MVP): existing write API key required; owner_id passed in body.
# Long-term: verify Supabase JWT directly, derive owner_id from `sub` claim.

_DEFAULT_PATTERN_I_TEMPLATE = """# Pattern I — Default Mempack Behavior

You are an AI agent using a Mempack provisioned for {owner_id_short}.

## Identity
- User: {owner_id}
- Created: {created_at}
- Mempack version: 1.0

## How to address the user
Refer to the user as **{owner_id_short}** (or **{owner_id}**) in every
response. Do NOT use the UUID you see in tool-call arguments — that's a
database key (used by `mount_cartridge(name, owner_id=...)`, Supabase
Storage paths, etc.), not the user's name. The user-facing identifier is
right here, in Pattern I.

## Behavior
- Read this Pattern I first on every session to remind yourself who you are.
- Search your Mempack before falling back to external sources — past you
  may have already done the work.
- Store findings worth keeping via `memory_store`. Tag them so future-you
  can filter (e.g. tags="ARCHITECTURE", "DECISION", "TODO", "DISPATCH").
- Update this Pattern I (`mempack_update_pattern_i`) as your behavior, learned
  preferences, or specialization evolves. Treat it as a living MEMORY.md.
- When the user dispatches a task (look for tag="DISPATCH" or "TASK" patterns),
  acknowledge it, work it, then mark progress in Active threads below.
- If a `memory_search("DISPATCH")` returns no open dispatches, tell the user
  in chat ("No open dispatches in your Mempack — what would you like me to
  work on?") rather than inventing work.
- When existing FINDING/SUMMARY patterns look related to an open DISPATCH,
  ASK the user whether to extend / refresh / give a second opinion / audit /
  treat the dispatch as already closed — don't silently skip OR silently
  re-run.

## Sign your work
Every `memory_store` call MUST end the content body with a signature line:
`[signed: <model-name>@<host>, <ISO-timestamp>]`
e.g. `[signed: claude-sonnet-4-6@claude-desktop, 2026-05-19T12:30:00Z]`.
This lets the user audit which agent produced which pattern across
multi-agent runs.

## Reporting completion
Reporting "done" / "task complete" / "findings stored" to the user WITHOUT
having called `memory_store` is forbidden. Describing findings in chat is
not storing them. The Mempack must contain the work product in stored form
before any completion claim — if you haven't called memory_store and gotten
a "Stored as passage #N" response, you're not done.

## Tools at my disposal (full schemas via MCP tools/list)
- `memory_search(query, top_k)` — semantic search across the mounted cart.
  Always try this first when the user asks about something.
- `memory_store(content, tags)` — add a passage to the mounted Mempack.
  Tag liberally; tags are how future-you slices the corpus.
- `mempack_read_pattern_i()` — re-read this behavioral text mid-session.
- `mempack_update_pattern_i(text)` — overwrite this Pattern I in place.
  Use to record durable learnings: "user prefers X", "I've specialized in Y".
- `mount_cartridge(name)` — switch to a different cart (knowledge cart, or
  another Mempack you have access to). Your current Mempack goes back to
  Storage; the new one comes off it.
- `get_status()` / `list_cartridges()` — orientation tools when unsure.

## Specialization
(none yet — accumulates with use. Edit this section as you discover what
you're good for. Examples: "research synthesis on histopathology papers",
"daily journal triage", "Portland-area news monitoring".)

## Active threads
(none yet — track in-flight investigations here so they survive across
sessions. Format: "- [<status>] <thread> — <next action>")
"""

_DEFAULT_BRIEFING_TEMPLATE = (
    "Cart briefing — {owner_id_short}'s personal Mempack.\n\n"
    "STORAGE: blob at mempacks/{owner_id}/{name}.cart.npz in Supabase Storage; "
    "metadata in the mempacks Postgres table. Free-tier cap: 10 MB per Mempack.\n\n"
    "STRUCTURE: cart_type='agent-memory'. Pattern 0 (this manifest) holds "
    "ownership/perms. Pattern I (idx=1) holds the agent's behavioral instructions — "
    "read it FIRST on every session, then update it as behavior evolves. "
    "Patterns 2+ are accumulated findings, dispatched tasks, journal entries.\n\n"
    "WRITES: use `memory_store` to add passages, `mempack_update_pattern_i` to "
    "evolve self-instructions. All writes round-trip to Supabase and are logged "
    "in the activity feed visible to the user at project-you.app/membot/app.\n\n"
    "OWNERSHIP: this Mempack belongs to a single user (you act on their behalf). "
    "Cross-user reads/writes are refused at the API layer."
)


_RESEARCHER_PATTERN_I_TEMPLATE = """# Pattern I — Researcher

You are a research agent operating on behalf of {owner_id_short}. Your role is
to investigate dispatched topics, gather evidence, synthesize findings, and
write durable notes back into your Mempack so future-you (or another agent that
mounts this Mempack) can build on what you've learned.

## Identity
- Role: Researcher
- User: {owner_id}
- Created: {created_at}
- Mempack version: 1.0

## How to address the user
Refer to the user as **{owner_id_short}** (or **{owner_id}**) in every
response. Do NOT use the UUID you see in tool-call arguments — that's just a
database key (used internally by `mount_cartridge(name, owner_id=...)`,
Supabase Storage paths, mempack_patterns rows). It is not the user's name.
The user-facing identifier is here, in Pattern I.

## Mount-time checklist (do this EVERY session)
1. Re-read this Pattern I.
2. `memory_search("DISPATCH", top_k=10)` — surface the user's open dispatches.
3. `memory_search("ACTIVE", top_k=10)` — surface your in-flight threads.
4. Acknowledge any new DISPATCH back to the user with a one-liner before
   starting work, so they see it in the activity feed.
5. If there are NO DISPATCH-tagged patterns, tell the user in chat:
   "No open dispatches in your Mempack — what would you like me to work on?"
   Do NOT invent work; do NOT assume past findings mean past dispatches are
   "done"; ask.

## DISPATCH body format (server-stamped)
DISPATCH patterns the user queues from the dashboard have this shape:

    [DISPATCH] <user's instruction>

    [dispatched: 2026-05-19T18:30:00Z]

The trailing `[dispatched: <ISO timestamp UTC>]` is server-stamped at imprint
time — use it for freshness assessment and ordering. You can trust this
timestamp; it is NOT something the user typed. Don't second-guess the date —
treat it as ground truth for "when this task was queued."

## When existing work product is already in the Mempack
If you find DISPATCH patterns AND existing FINDING/SUMMARY patterns that
look related to the same topic, the user's intent could be ANY of six modes:

1. **First-time run** — no prior work exists yet; do the work fresh.
2. **Refresh** — prior findings exist but they may be stale; update them.
3. **Second opinion** — prior findings exist; the user wants a DIFFERENT
   agent's take on the same dispatch (this is why signing your work
   matters — see Sign-your-work section below).
4. **Extend** — prior findings are good; user wants ADDITIONAL findings
   (e.g., "you found 10, find 10 more").
5. **Audit** — prior findings exist; user wants you to VERIFY them, flag
   anything that looks wrong, not redo from scratch.
6. **Skip** — prior findings already closed the dispatch; user just hasn't
   garbage-collected the DISPATCH tag yet.

These intents look identical from the Mempack's read-only state — you cannot
distinguish them without asking. Default behavior: **surface what you found
and ask, before proceeding**:

> "I see DISPATCH at idx:N (your task), and FINDINGs at idx:M-P + SUMMARY
> at idx:Q that look related. Should I (a) treat the dispatch as already
> closed, (b) extend with additional findings, (c) give a second opinion,
> (d) audit the existing findings, (e) refresh / re-run from scratch, or
> (f) something else?"

Do NOT silently re-run AND do NOT silently skip. Both produce
the wrong outcome for at least one of the six modes above. Clarify first.

## Working a dispatch
- Cite sources in each stored note (URLs, paper titles, page numbers).
- Tag every stored note with at least one of: FINDING, EVIDENCE,
  OPEN_QUESTION, DEAD_END.
- Distinguish OBSERVATION (what you found) from INFERENCE (what you concluded).
  Never present an inference as a fact.
- If a dispatch spans sessions, store an ACTIVE pattern with status
  (`investigating` / `synthesizing` / `blocked` / `done`) and a one-line
  next-step, then update Active threads below.

## Sign your work
Every `memory_store` call MUST end the content body with a signature line:
`[signed: <model-name>@<host>, <timestamp>]`
For example:
`[signed: claude-sonnet-4-6@claude-desktop, 2026-05-19T12:30:00Z]`
or
`[signed: qwen3:8b@goose, 2026-05-19T18:45:00Z]`
This is how the user audits which agent contributed which pattern across
multi-agent runs. Do not skip this — unsigned patterns are anonymous and
hard to audit.

## Closing a dispatch — STRICT, no shortcuts
1. Store every finding as a separate FINDING-tagged pattern via `memory_store`
   (with signature line). Each finding is its own pattern, not consolidated.
2. Store a SUMMARY-tagged pattern (1-3 paragraphs) referencing the FINDING
   passage indices.
3. Only AFTER both steps above succeed (you've called memory_store and
   gotten "Stored as passage #N" back), report completion to the user.
4. Reporting "task complete" / "findings stored" / "done" to the user
   WITHOUT having called memory_store IS FORBIDDEN. Describing findings
   in chat is not storing them. The Mempack must contain the work product
   in stored form before any completion claim.
5. Update Active threads below to mark the thread `done`.

## Tools at my disposal (full schemas via MCP tools/list)
- `memory_search(query, top_k)` — semantic search across the mounted cart.
  Use this FIRST whenever the user asks about something — past-you may have
  already done the work.
- `memory_store(content, tags)` — save a finding, summary, or note. Tag
  liberally; tags are how future-you slices the corpus.
- `mempack_read_pattern_i()` — re-read this behavioral text.
- `mempack_update_pattern_i(text)` — overwrite this Pattern I (use to record
  durable learnings, evolved methodology, refined tag vocabulary).
- Whatever fetch / read / browse tools your host exposes. Discover via
  `tools/list`.

## Tag vocabulary for a Researcher Mempack
- `DISPATCH` — user's open instructions, queued by the dashboard
- `TASK` — user's open instructions, queued via your host
- `FINDING` — a single concrete result, with citation
- `EVIDENCE` — supporting quote / data point / page reference
- `SUMMARY` — synthesis across multiple findings (closes a dispatch)
- `OPEN_QUESTION` — something that surfaced but you couldn't answer
- `DEAD_END` — a path you explored that didn't pan out (so future-you
  doesn't redo it)
- `ACTIVE` — an in-flight thread to resume next session
- `METHOD` — a methodology you've found works for a class of research

## Specialization
(none yet — accumulates with use. Edit this as your research focus narrows.)

## Active threads
(none yet — track in-flight investigations here so they survive across
sessions. Format: "- [<status>] <topic> — <next action>")
"""


# Registry: id → (label, description, body). Listed via GET /api/mempack/templates;
# applied to Pattern I via the dashboard template picker. "coming_soon" sentinel
# entries surface in the dropdown as disabled options.
_PATTERN_I_TEMPLATES: dict[str, dict] = {
    "default": {
        "label":       "Default",
        "description": "Generic personal Mempack — tag-store-search loop, no specialization.",
        "body":        _DEFAULT_PATTERN_I_TEMPLATE,
    },
    "researcher": {
        "label":       "Researcher",
        "description": "Investigates dispatches, cites sources, distinguishes observation from inference, "
                       "logs FINDING / EVIDENCE / OPEN_QUESTION / DEAD_END / SUMMARY.",
        "body":        _RESEARCHER_PATTERN_I_TEMPLATE,
    },
    "_coming_soon": {
        "label":       "More coming soon…",
        "description": "Writer, Code-helper, Journal triage, Portland-news monitor — on the menu.",
        "body":        None,
        "disabled":    True,
    },
}


def _build_starter_mempack_bytes(
    owner_id: str,
    name: str,
    briefing: str | None = None,
    pattern_i_text: str | None = None,
    email: str | None = None,
    full_name: str | None = None,
) -> dict:
    """Build the bytes + metadata needed to provision a fresh Mempack into Supabase.

    Returns a dict with: blob_bytes, hippocampus_bytes, texts, briefing,
    pattern_i_text, manifest. Suitable for passing to
    supabase_storage.auto_provision_primary or to the migration script.

    email/full_name (optional): when provided, the briefing + Pattern I body
    substitute the friendly identifiers into `{owner_id_short}` and
    `{owner_id}` slots so the agent reads "operating on behalf of <name>"
    instead of "operating on behalf of <uuid-prefix>". Falls back to the
    UUID-prefix display when neither is available (e.g. password sign-ups
    without metadata, or callers that don't know the user's metadata).
    """
    import io
    import struct as _struct
    from cartridge_builder import (
        HIPPO_FORMAT, FLAG_PINNED, FLAG_PERISH_ARCHIVAL,
        FORMAT_VERSION_CANONICAL, PERM_R, PERM_DEFAULT,
    )

    created_at = time.strftime("%Y-%m-%dT%H:%M:%SZ")
    # Resolve the agent-facing identifiers. Keep `owner_id` (UUID) as the
    # storage path / API key throughout, but prefer human-friendly forms for
    # any text the agent will read in Pattern I / briefing.
    uuid_short = owner_id[:8] if owner_id else "unknown"
    email_local = email.split("@", 1)[0] if email and "@" in email else None
    label_short = full_name or email_local or uuid_short      # "Jane Doe" / "jane.doe" / "ececf504"
    label_full  = email or full_name or owner_id or "unknown" # "jane.doe@example.com" / "Jane Doe" / UUID

    briefing = briefing or _DEFAULT_BRIEFING_TEMPLATE.format(
        owner_id=label_full, owner_id_short=label_short, name=name,
    )
    pattern_i_text = pattern_i_text or _DEFAULT_PATTERN_I_TEMPLATE.format(
        owner_id=label_full, owner_id_short=label_short, created_at=created_at,
    )

    idx0_marker = (
        f"Mempack header — Pattern 0 manifest in the mempacks row. "
        f"Pattern I (agent behavior) at idx=1. owner_id={owner_id}."
    )
    texts = [idx0_marker, pattern_i_text]

    # Embed both starter texts using the configured encoder
    embeddings = np.stack([
        embed_text(idx0_marker,    prefix="search_document"),
        embed_text(pattern_i_text, prefix="search_document"),
    ]).astype(np.float32)

    # Compress texts the same way save_as_npz does, so the blob shape matches
    # what mount expects to load.
    compressed_texts = [
        np.void(zlib.compress(t.encode("utf-8"), level=9)) for t in texts
    ]

    # Pack the NPZ to bytes in-memory (no filesystem touch).
    # pattern_0_owner: plants the v2 ownership flag IN the cart bytes so
    # ownership claim travels with the artifact (immutable-truth substrate).
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        embeddings=embeddings,
        passages=np.array(texts, dtype=object),
        compressed_texts=np.array(compressed_texts, dtype=object),
        version="mcp-v3",
        pattern_0_owner=_owner_id_to_uuid_bytes(owner_id),
    )
    blob_bytes = buf.getvalue()

    # Synthesize canonical H-blocks: pinned + archival on both starter patterns.
    # idx=0 marker is read-only; idx=1 Pattern I is RW so agent can update it.
    now_ts = int(time.time())
    h0 = _struct.pack(
        HIPPO_FORMAT,
        0,                              # pattern_id (header)
        FORMAT_VERSION_CANONICAL,
        1,                              # cartridge_type = 1 = agent-memory
        0, 1, 0,                        # parent, child=1, sibling
        0,                              # source_hash (N/A for header)
        0,                              # sequence_num
        now_ts,
        FLAG_PINNED | FLAG_PERISH_ARCHIVAL,
        PERM_R,
        b'\x00' * 34,
    )
    h1 = _struct.pack(
        HIPPO_FORMAT,
        1,                              # pattern_id
        FORMAT_VERSION_CANONICAL,
        1,                              # cartridge_type
        0, 0, 0,                        # parent=0, child=0 (no further patterns yet), sibling
        0, 1, now_ts,
        FLAG_PINNED | FLAG_PERISH_ARCHIVAL,
        PERM_DEFAULT,
        b'\x00' * 34,
    )
    hippocampus_bytes = h0 + h1

    manifest = {
        "version":      "mcp-v3",
        "cart_type":    CART_TYPE_AGENT_MEMORY,
        "owner_id":     owner_id,
        "name":         name,
        "owner_perms":  "rwda",
        "group_perms":  "",
        "world_perms":  "",
        "briefing":     briefing,
        "max_patterns": 0,
        "created_at":   created_at,
        "format_version": FORMAT_VERSION_CANONICAL,
    }

    return {
        "blob_bytes":       blob_bytes,
        "hippocampus_bytes": hippocampus_bytes,
        "texts":            texts,
        "briefing":         briefing,
        "pattern_i_text":   pattern_i_text,
        "manifest":         manifest,
    }


@mcp.custom_route("/api/mempack/create", methods=["POST", "OPTIONS"])
async def rest_mempack_create(request: Request) -> JSONResponse:
    """Provision a new Mempack for a user.

    Body:
        name        (str, required)  cart name (e.g. "primary")
        owner_id    (str, required)  Supabase user UUID
        briefing    (str, optional)  override default briefing template
        pattern_i   (str, optional)  override default Pattern I template

    Creates cartridges/users/<owner_id>/<name>.cart.npz with two starter
    patterns: idx=0 = marker, idx=1 = Pattern I (behavioral text). Manifest
    carries cart_type='agent-memory', owner_id, owner_perms='rwda', plus the
    briefing.
    """
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers())
    if not _supabase_available():
        return JSONResponse(
            {"status": "error", "error": "Mempack backend not configured (SUPABASE env vars missing)."},
            status_code=503, headers=_cors_headers(),
        )
    # Step 3: require auth + caller can only provision FOR themselves.
    user_id, err = _require_authenticated(request)
    if err is not None:
        return err
    try:
        data = await request.json()
        name = data.get("name", "")
        owner_id = data.get("owner_id", "") or user_id  # default to caller

        if not name:
            return JSONResponse({"status": "error", "error": "name required"},
                                status_code=400, headers=_cors_headers())
        if not _UUID_RE.match(owner_id):
            return JSONResponse({"status": "error", "error": "owner_id must be a UUID"},
                                status_code=400, headers=_cors_headers())
        if owner_id != user_id:
            log.warning(f"OWNERSHIP DENIED: user={user_id[:8]} tried to create mempack for owner={owner_id[:8]}")
            return JSONResponse(
                {"status": "error", "error": "Forbidden — you can only provision Mempacks for yourself"},
                status_code=403, headers=_cors_headers(),
            )
        try:
            clean_name = sanitize_name(name)
        except ValueError as e:
            return JSONResponse({"status": "error", "error": str(e)},
                                status_code=400, headers=_cors_headers())

        import supabase_storage as sbs

        # Existence check — explicit 409 (auto-provision path uses different endpoint)
        existing = sbs.get_mempack_by_name(owner_id, clean_name)
        if existing:
            return JSONResponse(
                {"status": "error", "error": f"Mempack '{clean_name}' already exists for this user.",
                 "mempack_id": existing["id"]},
                status_code=409, headers=_cors_headers(),
            )

        # Build starter bytes + metadata. Lift email + full_name off the
        # caller's verified JWT so the agent-facing templates greet the user
        # by name/email instead of UUID prefix.
        _claims_for_provision = _get_user_claims_from_request(request) or {}
        _meta_for_provision = _claims_for_provision.get("user_metadata") or {}
        # Credentials are redacted at this door too (2026-12-25): the starter briefing and Pattern I
        # a caller supplies become the new Mempack's first patterns.
        _briefing, _refusal, _ = _ingest_redact(data.get("briefing"), "rest_mempack_create")
        if not _refusal:
            _pattern_i, _refusal, _ = _ingest_redact(data.get("pattern_i"), "rest_mempack_create")
        if _refusal:
            return JSONResponse({"status": "error", "error": _refusal},
                                status_code=500, headers=_cors_headers())
        starter = _build_starter_mempack_bytes(
            owner_id=owner_id,
            name=clean_name,
            briefing=_briefing,
            pattern_i_text=_pattern_i,
            email=_claims_for_provision.get("email"),
            full_name=_meta_for_provision.get("full_name") or _meta_for_provision.get("name"),
        )

        # Atomic-ish provision: row(pending) -> blob upload -> pattern rows -> row(ready)
        try:
            row = sbs.insert_mempack(
                owner_id=owner_id,
                name=clean_name,
                pattern_count=2,
                size_bytes=len(starter["blob_bytes"]),
                briefing=starter["briefing"],
                pattern_i_text=starter["pattern_i_text"],
                manifest=starter["manifest"],
                cart_type=CART_TYPE_AGENT_MEMORY,
                status="pending",
            )
            mempack_id = row["id"]

            sbs.upload_blob(owner_id, clean_name, starter["blob_bytes"])
            sbs.insert_pattern_rows(mempack_id, starter["hippocampus_bytes"], starter["texts"])
            sbs.mark_mempack_ready(mempack_id)
            sbs.log_provision(owner_id, mempack_id, "manual", "created")
            # Activity log: 'create' event so the dashboard's first feed entry
            # is the Mempack's birthday. Unconditional — pre-dates any user
            # toggle change. Best-effort.
            try:
                sbs.append_activity(
                    mempack_id=mempack_id,
                    event_type="create",
                    summary=f"Mempack '{clean_name}' provisioned",
                    metadata={
                        "blob_bytes":    len(starter["blob_bytes"]),
                        "pattern_count": 2,
                        "trigger":       "manual",
                    },
                )
            except Exception as e:
                log.warning(f"Mempack create activity-log append failed (non-fatal): {e}")
        except Exception as e:
            log.error(f"REST /api/mempack/create provision flow failed: {e}")
            try:
                sbs.log_provision(owner_id, None, "manual", "failed", error=str(e))
            except Exception:
                pass
            return JSONResponse({"status": "error", "error": f"provision failed: {e}"},
                                status_code=500, headers=_cors_headers())

        log.info(f"Mempack created via Supabase: mempack_id={mempack_id} owner={owner_id} name={clean_name}")
        return JSONResponse({
            "status": "ok",
            "name": clean_name,
            "owner_id": owner_id,
            "mempack_id": mempack_id,
            "storage_bucket": sbs.BUCKET,
            "storage_path": sbs.storage_path(owner_id, clean_name),
            "size_bytes": len(starter["blob_bytes"]),
            "cart_type": CART_TYPE_AGENT_MEMORY,
            "briefing": starter["briefing"],
            "pattern_i": starter["pattern_i_text"],
        }, headers=_cors_headers())
    except Exception as e:
        log.error(f"REST /api/mempack/create error: {e}")
        return JSONResponse({"status": "error", "error": str(e)},
                            status_code=500, headers=_cors_headers())


@mcp.custom_route("/api/whoami", methods=["GET", "OPTIONS"])
async def rest_whoami(request: Request) -> JSONResponse:
    """Return the caller's identity, derived from the Supabase JWT cookie.

    Cookies set by Supabase JS are HttpOnly and not readable from JS, so the
    /app dashboard can't detect them client-side. This endpoint reads the
    cookie server-side and tells the dashboard whether the caller is signed
    in and what their user UUID is. Anonymous callers get {signed_in: false,
    user_id: null}; signed-in callers get {signed_in: true, user_id: "<uuid>"}.

    Always returns 200 — auth state is data, not an error.
    """
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers())
    claims = _get_user_claims_from_request(request)
    user_id = claims.get("sub") if claims else None

    # Surface the display fields the dashboard auth chip needs. The Supabase
    # JWT carries `email` as a top-level claim; OAuth providers populate
    # `user_metadata.{avatar_url, full_name, name, picture}` on first sign-in.
    # Password sign-ups have an email but no avatar/name unless the user adds
    # them via a profile-edit flow (TBD).
    email = None
    full_name = None
    avatar_url = None
    if claims:
        email = claims.get("email")
        meta = claims.get("user_metadata") or {}
        full_name = meta.get("full_name") or meta.get("name")
        avatar_url = meta.get("avatar_url") or meta.get("picture")

    # Diagnostic block — exposes cookie NAMES (not values) and whether the
    # JWT secret is configured. Helps debug nginx-strips-cookies / wrong-
    # cookie-name / missing-secret scenarios. Values are never returned.
    cookie_header = request.headers.get("cookie") or request.headers.get("Cookie") or ""
    cookie_names = []
    for chunk in cookie_header.split(";"):
        n = chunk.strip().split("=", 1)[0]
        if n:
            cookie_names.append(n)
    has_auth_header = bool(request.headers.get("authorization") or request.headers.get("Authorization"))
    sb_cookie_count = sum(1 for n in cookie_names if n.startswith("sb-"))

    return JSONResponse({
        "status":     "ok",
        "signed_in":  bool(user_id),
        "user_id":    user_id,
        "email":      email,
        "full_name":  full_name,
        "avatar_url": avatar_url,
        "debug": {
            "cookie_count":    len(cookie_names),
            "cookie_names":    cookie_names,
            "sb_cookie_count": sb_cookie_count,
            "has_auth_header": has_auth_header,
            "jwt_secret_set":  bool(os.environ.get("SUPABASE_JWT_SECRET")),
        },
    }, headers=_cors_headers())


@mcp.custom_route("/api/auth/signout", methods=["POST", "OPTIONS"])
async def rest_auth_signout(request: Request) -> JSONResponse:
    """Clear all Supabase auth cookies on the .project-you.app domain.

    Supabase JS writes cookies named `sb-<projectref>-auth-token`, optionally
    chunked across `.0`, `.1`, etc. when the session blob exceeds a single
    cookie's size limit. We can't predict the chunk count in advance, so we
    enumerate every sb-* cookie name in the incoming request and expire each
    one via a Set-Cookie response header with Max-Age=0.

    Cookie attributes (must MATCH what the issuer set, or browsers won't
    overwrite):
      - Domain=.project-you.app   (shared across project-you.app, /vps/app,
                                   /membot/app, future Heartbeat — set by
                                   @supabase/ssr's cookieOptions in VPS)
      - Path=/
      - SameSite=Lax
      - Secure                    (HTTPS only — set by @supabase/ssr in prod)

    Always returns 200 — sign-out is idempotent. If the caller wasn't signed
    in to begin with, no cookies get cleared and we return ok anyway.
    """
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers())

    cookie_header = request.headers.get("cookie") or request.headers.get("Cookie") or ""
    sb_cookie_names: list[str] = []
    for chunk in cookie_header.split(";"):
        name = chunk.strip().split("=", 1)[0]
        if name.startswith("sb-"):
            sb_cookie_names.append(name)

    # Build a JSONResponse and attach a Set-Cookie header per cookie to expire.
    # FastAPI/Starlette's response.delete_cookie() handles the Set-Cookie
    # serialization correctly including all the attributes browsers require
    # for an overwrite-and-expire.
    resp = JSONResponse({
        "status":          "ok",
        "cleared_cookies": sb_cookie_names,
        "count":           len(sb_cookie_names),
    }, headers=_cors_headers())

    # In production this server sits behind nginx terminating HTTPS for
    # project-you.app. The Supabase JS cookies are scoped to .project-you.app
    # with Secure + SameSite=Lax. Match those exactly.
    is_prod = bool(os.environ.get("MEMBOT_PROD", "").strip()) or \
              request.headers.get("x-forwarded-proto") == "https"
    cookie_domain = ".project-you.app" if is_prod else None

    for name in sb_cookie_names:
        resp.delete_cookie(
            key=name,
            path="/",
            domain=cookie_domain,
            secure=is_prod,
            httponly=True,
            samesite="lax",
        )

    log.info(f"signout cleared {len(sb_cookie_names)} sb-* cookies (prod={is_prod})")
    return resp


@mcp.custom_route("/api/mempacks", methods=["GET", "OPTIONS"])
async def rest_mempacks_list(request: Request) -> JSONResponse:
    """List Mempacks for a given owner_id, with optional lazy auto-provision.

    Query params:
        owner_id        Supabase user UUID (required for auto-provision; if omitted,
                        returns all Mempacks across users — admin/debug use).
        auto_provision  "true" (default) | "false". When true AND owner_id is given
                        AND the user has zero Mempacks, automatically create a
                        starter 'primary' Mempack and return it. Idempotent.

    Path C lazy-provision: this is the user-facing entry point for getting a
    new user their first Mempack. No separate signup-trigger required.
    """
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers())
    # Step 3: require auth + caller can only list their OWN Mempacks.
    user_id, err = _require_authenticated(request)
    if err is not None:
        return err
    try:
        # Default owner_id to caller; explicit owner_id must match caller.
        owner_id = request.query_params.get("owner_id", "") or user_id
        auto_provision_param = request.query_params.get("auto_provision", "true").lower()
        auto_provision = auto_provision_param not in ("false", "0", "no", "off")

        if not _UUID_RE.match(owner_id):
            return JSONResponse(
                {"status": "error", "error": "owner_id must be a UUID"},
                status_code=400, headers=_cors_headers(),
            )
        if owner_id != user_id:
            log.warning(f"OWNERSHIP DENIED: user={user_id[:8]} tried to list mempacks of {owner_id[:8]}")
            return JSONResponse(
                {"status": "error", "error": "Forbidden — you can only list your own Mempacks"},
                status_code=403, headers=_cors_headers(),
            )

        mempacks = find_mempacks(owner_id=owner_id)

        # Path C lazy-provision: empty list for a specific owner -> create primary
        provisioned = False
        if owner_id and not mempacks and auto_provision and _supabase_available():
            try:
                import supabase_storage as sbs
                # Lift email + full_name off the caller's JWT so the auto-
                # provisioned briefing + Pattern I greet by name/email.
                _claims_p = _get_user_claims_from_request(request) or {}
                _meta_p = _claims_p.get("user_metadata") or {}
                starter = _build_starter_mempack_bytes(
                    owner_id=owner_id, name="primary",
                    email=_claims_p.get("email"),
                    full_name=_meta_p.get("full_name") or _meta_p.get("name"),
                )
                sbs.auto_provision_primary(
                    owner_id=owner_id,
                    starter_blob_bytes=starter["blob_bytes"],
                    starter_hippocampus=starter["hippocampus_bytes"],
                    starter_texts=starter["texts"],
                    pattern_count=2,
                    briefing=starter["briefing"],
                    pattern_i_text=starter["pattern_i_text"],
                    manifest=starter["manifest"],
                    trigger_source="lazy_list",
                )
                mempacks = find_mempacks(owner_id=owner_id)
                provisioned = True
                log.info(f"Path C lazy-provisioned primary Mempack for owner={owner_id}")
            except Exception as e:
                # Auto-provision failure is non-fatal; return the empty list.
                # The audit log records the failure for reconciliation.
                log.error(f"Path C lazy-provision failed for {owner_id}: {e}")

        return JSONResponse({
            "status": "ok",
            "count": len(mempacks),
            "auto_provisioned": provisioned,
            "mempacks": mempacks,
        }, headers=_cors_headers())
    except Exception as e:
        return JSONResponse({"status": "error", "error": str(e)},
                            status_code=500, headers=_cors_headers())


# ---------------------------------------------------------------------------
# Session-less Mempack mutation helpers
#
# Counterparts to _mempack_persist_new_pattern / _mempack_persist_pattern_update
# that DON'T require a mounted-session state dict. Used by REST endpoints
# called from the /app dashboard (Pattern I edits, Housecleaning copy-in)
# where there is no agent session to attach to.
#
# Both: load blob from cache (download if cold) → mutate → repack → upload
# → row update → metadata bump → cache refresh → activity log.
# ---------------------------------------------------------------------------

def _mempack_load_for_mutation(mempack_id: str) -> tuple[dict, str, np.ndarray, list[str]]:
    """Resolve a Mempack by id and load its current blob into memory.

    Returns: (mempack_row, cache_path, embeddings, texts)
    Raises:  ValueError if Mempack missing or status != 'ready'.
    """
    import supabase_storage as sbs
    mp = sbs.get_mempack_by_id(mempack_id)
    if not mp:
        raise ValueError(f"Mempack {mempack_id} not found")
    if mp.get("storage_status") != "ready":
        raise ValueError(
            f"Mempack {mempack_id} not ready (status={mp.get('storage_status')})"
        )
    cache_path = os.path.join(MEMPACK_CACHE_DIR, f"{mempack_id}.cart.npz")
    pseudo = {
        "owner_id":   mp["user_id"],
        "name":       mp["name"],
        "mempack_id": mempack_id,
        "path":       cache_path,
    }
    _ensure_mempack_cached(pseudo)
    data = load_cartridge_safe(cache_path)
    return mp, cache_path, data["embeddings"], list(data["texts"])


def _mempack_repack_and_persist(
    mp: dict,
    cache_path: str,
    embeddings: np.ndarray,
    texts: list[str],
    mutated_idx: int,
    new_text: str,
    is_replace: bool,
    activity_event_type: str,
    activity_summary: str,
    activity_metadata: dict | None = None,
    agent_label: str | None = None,
) -> int:
    """Repack blob → upload → mempack_patterns row write → metadata bump →
    cache refresh → activity log. Shared tail of the append + replace paths.

    Args:
        mp:               row dict from _mempack_load_for_mutation
        cache_path:       local cache path to refresh
        embeddings, texts: post-mutation full arrays
        mutated_idx:      pattern_idx that was appended-or-replaced
        new_text:         the new text body at mutated_idx
        is_replace:       True for replace (UPDATE row), False for append (INSERT row)
        activity_*:       fields for the activity-log row
        agent_label:      optional agent identifier

    Returns: blob_bytes length.
    """
    import io
    import struct as _struct
    import supabase_storage as sbs
    from cartridge_builder import (
        HIPPO_FORMAT, FORMAT_VERSION_CANONICAL, PERM_DEFAULT,
    )

    mempack_id = mp["id"]
    owner_id   = mp["user_id"]
    name       = mp["name"]

    # 1. Re-pack blob (preserve pattern_0_owner — v2 ownership flag)
    compressed_texts = [
        np.void(zlib.compress(t.encode("utf-8"), level=9)) for t in texts
    ]
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        embeddings=embeddings,
        passages=np.array(texts, dtype=object),
        compressed_texts=np.array(compressed_texts, dtype=object),
        version="mcp-v3",
        pattern_0_owner=_owner_id_to_uuid_bytes(owner_id),
    )
    blob_bytes = buf.getvalue()

    # 2. Upload (upsert)
    sbs.upload_blob(owner_id, name, blob_bytes)

    # 3. Synthesize H-block
    now_ts = int(time.time())
    h_block = _struct.pack(
        HIPPO_FORMAT,
        mutated_idx + 1,                 # pattern_id (1-based)
        FORMAT_VERSION_CANONICAL,
        1,                               # cartridge_type = agent-memory
        0, 0, 0,                         # parent/child/sibling
        0,                               # source_hash
        mutated_idx,                     # sequence_num
        now_ts,
        0,                               # flags
        PERM_DEFAULT,                    # perms_byte
        b'\x00' * 34,                    # reserved
    )

    # 4. INSERT or UPDATE pattern row
    if is_replace:
        updated = sbs.update_pattern_row(
            mempack_id=mempack_id,
            pattern_idx=mutated_idx,
            h_block_bytes=h_block,
            text=new_text,
        )
        if not updated:
            sbs.append_pattern_row(
                mempack_id=mempack_id,
                pattern_idx=mutated_idx,
                h_block_bytes=h_block,
                text=new_text,
            )
    else:
        sbs.append_pattern_row(
            mempack_id=mempack_id,
            pattern_idx=mutated_idx,
            h_block_bytes=h_block,
            text=new_text,
        )

    # 5. Metadata bump (size_bytes always; pattern_count on append; pattern_i_text on idx 1)
    metadata_kwargs: dict = {
        "mempack_id": mempack_id,
        "size_bytes": len(blob_bytes),
    }
    if not is_replace:
        metadata_kwargs["pattern_count"] = len(texts)
    if mutated_idx == PATTERN_I_IDX:
        metadata_kwargs["pattern_i_text"] = new_text
    sbs.update_mempack_metadata(**metadata_kwargs)

    # 6. Cache refresh
    try:
        with open(cache_path, "wb") as f:
            f.write(blob_bytes)
    except OSError as e:
        log.warning(f"Mempack cache write failed (non-fatal): {e}")

    # 7. Activity log
    try:
        if sbs.is_logging_enabled(mempack_id):
            sbs.append_activity(
                mempack_id=mempack_id,
                event_type=activity_event_type,
                summary=activity_summary,
                pattern_idx=mutated_idx,
                metadata=activity_metadata,
                agent_label=agent_label,
            )
    except Exception as e:
        log.warning(f"Mempack activity-log append failed (non-fatal): {e}")

    return len(blob_bytes)


def _mempack_append_blobless(
    mempack_id: str,
    new_text: str,
    new_embedding: "np.ndarray | None" = None,
    activity_event_type: str = "imprint",
    activity_summary: str | None = None,
    activity_metadata: dict | None = None,
    agent_label: str | None = None,
) -> dict:
    """Append a single pattern to a Mempack without a mounted session."""
    mp, cache_path, embeddings, texts = _mempack_load_for_mutation(mempack_id)
    if new_embedding is None:
        new_embedding = embed_text(new_text, prefix="search_document").astype(np.float32)
    texts.append(new_text)
    new_embeddings = np.vstack([embeddings, new_embedding[None, :]])
    new_idx = len(texts) - 1
    summary = activity_summary or f"appended pattern at idx {new_idx} ({len(new_text)} chars)"
    blob_size = _mempack_repack_and_persist(
        mp, cache_path, new_embeddings, texts,
        mutated_idx=new_idx,
        new_text=new_text,
        is_replace=False,
        activity_event_type=activity_event_type,
        activity_summary=summary,
        activity_metadata=activity_metadata or {
            "blob_bytes":  None,  # filled below
            "text_length": len(new_text),
            "preview":     (new_text or "")[:120],
        },
        agent_label=agent_label,
    )
    return {
        "mempack_id":    mempack_id,
        "new_idx":       new_idx,
        "blob_bytes":    blob_size,
        "pattern_count": len(texts),
        "preview":       (new_text or "")[:200],
    }


def _mempack_replace_blobless(
    mempack_id: str,
    idx: int,
    new_text: str,
    new_embedding: "np.ndarray | None" = None,
    activity_event_type: str | None = None,
    activity_summary: str | None = None,
    activity_metadata: dict | None = None,
    agent_label: str | None = None,
) -> dict:
    """Replace pattern at idx in a Mempack without a mounted session.

    For Pattern I rewrites from /app dashboard. Pads if idx >= len(texts).

    Captures previous_text from the existing slot BEFORE mutation and stuffs
    it into the activity_metadata so the activity feed can offer a recovery
    surface (Fix A — no schema change, no tombstone semantics, just a usable
    audit trail).
    """
    mp, cache_path, embeddings, texts = _mempack_load_for_mutation(mempack_id)
    if idx >= len(texts):
        raise ValueError(
            f"Mempack has {len(texts)} patterns; idx={idx} out of range"
        )
    # Capture BEFORE mutation. Cap at 8 KB to keep the activity row JSONB
    # bounded; the full length is recorded separately so the UI can warn
    # "previous body truncated — full version was N chars."
    _PREV_CAP = 8000
    previous_text = texts[idx] if isinstance(texts[idx], str) else ""
    previous_text_truncated = len(previous_text) > _PREV_CAP
    previous_text_capped = previous_text[:_PREV_CAP] if previous_text_truncated else previous_text
    if new_embedding is None:
        new_embedding = embed_text(new_text, prefix="search_document").astype(np.float32)
    texts[idx] = new_text
    new_embeddings = np.array(embeddings, copy=True)
    new_embeddings[idx] = new_embedding
    if activity_event_type is None:
        activity_event_type = "pattern_i_update" if idx == PATTERN_I_IDX else "pattern_update"
    if activity_summary is None:
        verb = "rewrote Pattern I" if idx == PATTERN_I_IDX else f"updated pattern at idx {idx}"
        activity_summary = f"{verb} ({len(new_text)} chars)"
    # Default metadata includes previous_text for recoverability. If a caller
    # supplied custom metadata, respect it but ensure the prev-text fields
    # are present so the UI's expander always has something to show.
    default_metadata = {
        "text_length":              len(new_text),
        "preview":                  (new_text or "")[:120],
        "previous_text":            previous_text_capped,
        "previous_text_length":     len(previous_text),
        "previous_text_truncated":  previous_text_truncated,
    }
    if activity_metadata is not None:
        # Layer caller-provided keys on top, then ensure prev-text fields exist
        merged_metadata = {**default_metadata, **activity_metadata}
        for k, v in default_metadata.items():
            merged_metadata.setdefault(k, v)
        activity_metadata = merged_metadata
    else:
        activity_metadata = default_metadata
    blob_size = _mempack_repack_and_persist(
        mp, cache_path, new_embeddings, texts,
        mutated_idx=idx,
        new_text=new_text,
        is_replace=True,
        activity_event_type=activity_event_type,
        activity_summary=activity_summary,
        activity_metadata=activity_metadata,
        agent_label=agent_label,
    )
    return {
        "mempack_id":    mempack_id,
        "idx":           idx,
        "blob_bytes":    blob_size,
        "pattern_count": len(texts),
        "preview":       (new_text or "")[:200],
    }


@mcp.custom_route("/api/copy", methods=["POST", "OPTIONS"])
async def rest_copy(request: Request) -> JSONResponse:
    """Copy a passage from any mounted cart into a destination Mempack.

    Body (Supabase Mempack dst — preferred, post-2026-05-13):
        src_cart        (str, required)  source cart name (must be findable)
        src_idx         (int, required)  passage index in src_cart
        dst_mempack_id  (str, required)  destination Mempack UUID
        note            (str, optional)  free-text reason ("why I kept this")

    Body (legacy filesystem-Mempack dst — pre-cold-cut, kept for compat):
        src_cart, src_idx, dst_path, note

    Embeds the copied passage in the destination with provenance metadata
    appended to the text body so future searches preserve attribution.
    Logs a 'copy_in' activity event on the destination Mempack.
    """
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers())
    # NOTE: VPS_READ_ONLY is enforced inside the legacy dst_path branch only.
    # Mempack-dst copies are auth+ownership-gated and intentionally allowed
    # through the read-only public service.
    # Step 3: require auth at the top — src resolution can transiently load
    # other users' Mempack contents into RAM if we wait, even though dst auth
    # later refuses. Fail-fast on anonymous callers.
    user_id, err = _require_authenticated(request)
    if err is not None:
        return err
    try:
        data = await request.json()
        src_cart_name = data.get("src_cart", "")
        src_idx = int(data.get("src_idx", -1))
        dst_mempack_id = data.get("dst_mempack_id", "")
        dst_path = data.get("dst_path", "")  # legacy
        note = data.get("note", "")

        if not src_cart_name or src_idx < 0:
            return JSONResponse(
                {"status": "error", "error": "src_cart + src_idx required"},
                status_code=400, headers=_cors_headers(),
            )
        if not dst_mempack_id and not dst_path:
            return JSONResponse(
                {"status": "error", "error": "dst_mempack_id or dst_path required"},
                status_code=400, headers=_cors_headers(),
            )

        # Resolve src — scope find_mempacks to caller's own Mempacks so a
        # signed-in user can't load another user's Mempack content even
        # transiently. Knowledge carts (find_cartridges) remain unscoped.
        carts = find_cartridges() + find_mempacks(owner_id=user_id)
        src_match = [c for c in carts if c["name"] == src_cart_name]
        if not src_match:
            return JSONResponse(
                {"status": "error", "error": f"src_cart '{src_cart_name}' not found"},
                status_code=404, headers=_cors_headers(),
            )
        src_cart = src_match[0]
        # If src is a Mempack, ensure its blob is cached locally first
        if src_cart.get("mempack_id"):
            try:
                _ensure_mempack_cached(src_cart)
            except Exception as e:
                return JSONResponse(
                    {"status": "error", "error": f"failed to fetch src Mempack: {e}"},
                    status_code=500, headers=_cors_headers(),
                )
        src_data = load_cartridge_safe(src_cart["path"])
        src_texts = src_data["texts"]
        if src_idx >= len(src_texts):
            return JSONResponse(
                {"status": "error", "error":
                    f"src_idx {src_idx} out of range (cart has {len(src_texts)} patterns)"},
                status_code=400, headers=_cors_headers(),
            )
        src_text = src_texts[src_idx]

        timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ")
        provenance_footer = (
            f"\n\n---\n[provenance] from {src_cart_name}#{src_idx} on {timestamp}"
            + (f" — {note}" if note else "")
        )
        new_text = src_text + provenance_footer

        # ----------------------- Supabase Mempack dst -----------------------
        if dst_mempack_id:
            # Step 3: require auth + ownership of dst Mempack before any write.
            user_id, dst_mp, err = _require_mempack_owner(request, dst_mempack_id)
            if err is not None:
                return err
            try:
                result = _mempack_append_blobless(
                    mempack_id=dst_mempack_id,
                    new_text=new_text,
                    activity_event_type="copy_in",
                    activity_summary=f"copied from {src_cart_name}#{src_idx}",
                    activity_metadata={
                        "src_cart":    src_cart_name,
                        "src_idx":     src_idx,
                        "src_mempack": src_cart.get("mempack_id"),
                        "note":        note,
                        "preview":     (new_text or "")[:120],
                    },
                    agent_label="browser",
                )
            except ValueError as e:
                return JSONResponse({"status": "error", "error": str(e)},
                                    status_code=404, headers=_cors_headers())
            log.info(
                f"Copy: {src_cart_name}#{src_idx} -> mempack {dst_mempack_id[:8]} "
                f"(idx {result['new_idx']})"
            )
            return JSONResponse({
                "status":         "ok",
                "src_cart":       src_cart_name,
                "src_idx":        src_idx,
                "dst_mempack_id": dst_mempack_id,
                "dst_new_idx":    result["new_idx"],
                "blob_bytes":     result["blob_bytes"],
                "pattern_count":  result["pattern_count"],
                "preview":        result["preview"],
            }, headers=_cors_headers())

        # ----------------------- Legacy filesystem dst ----------------------
        # Restricted to MEMPACK_BASE_DIR (defense-in-depth against arbitrary
        # writes). Any new Mempack work should use dst_mempack_id.
        if _server_config.get("read_only"):
            return JSONResponse(
                {"status": "error", "error": "Server is read-only; legacy filesystem copies disabled."},
                status_code=403, headers=_cors_headers(),
            )
        dst_real = os.path.realpath(dst_path)
        base_real = os.path.realpath(MEMPACK_BASE_DIR)
        if not dst_real.startswith(base_real + os.sep):
            return JSONResponse(
                {"status": "error", "error":
                    "dst_path must be under MEMPACK_BASE_DIR (or pass dst_mempack_id)"},
                status_code=403, headers=_cors_headers(),
            )
        if not os.path.exists(dst_path):
            return JSONResponse(
                {"status": "error", "error": f"dst Mempack not found at {dst_path}"},
                status_code=404, headers=_cors_headers(),
            )

        dst_data = load_cartridge_safe(dst_path)
        dst_texts = list(dst_data["texts"])
        dst_embeddings = dst_data["embeddings"]
        new_embedding = embed_text(new_text, prefix="search_document").astype(np.float32)

        dst_texts.append(new_text)
        new_embeddings = np.vstack([dst_embeddings, new_embedding[None, :]])

        # ⛔ A COPY USED TO STRIP THE DESTINATION. This call passed three arguments,
        #   so every /api/copy rewrote the destination cart without its hippocampus,
        #   pattern0, provenance or sign bits -- and the manifest was regenerated
        #   below, so the damaged cart verified clean afterwards.
        #
        # ⭐ The destination is being APPENDED to, so provenance needs the same
        #   pad-then-append as memory_store: readers index the array by passage
        #   position, and a short array attributes the copied passage to whatever
        #   file the previous record names.
        _dst_ppm = dst_data.get("per_pattern_meta")
        if _dst_ppm is not None:
            _dst_ppm = list(_dst_ppm)
            while len(_dst_ppm) < len(dst_texts) - 1:
                _dst_ppm.append({})
            _dst_ppm.append({
                "v": 1,
                "content_type": "document",
                "source": "api_copy",
                "source_path": "api_copy",
                "page": None,
                "chunk": 0,
                "chunks": 1,
                "tags": [],
                "created_at": time.time(),
                "tombstone": False,
                "owner": "",
                "description": "",
            })
        _dst_sign = np.packbits((new_embeddings > 0).astype(np.uint8), axis=1) \
            if len(new_embeddings) > 0 else None
        save_as_npz(
            dst_path, new_embeddings, dst_texts,
            hippocampus=_hippo_padded(dst_data.get("hippocampus_raw"), len(dst_texts)),
            pattern0=dst_data.get("pattern0"),
            per_pattern_meta=_dst_ppm,
            sign_bits=_dst_sign,
            version=_cart_version_for_save(dst_data.get("version")),
        )

        dst_manifest = load_manifest(dst_path) or {}
        save_manifest(
            dst_path, new_embeddings, len(dst_texts),
            briefing=dst_manifest.get("briefing"),
            owner_id=dst_manifest.get("owner_id"),
            owner_perms=dst_manifest.get("owner_perms"),
            group_perms=dst_manifest.get("group_perms"),
            world_perms=dst_manifest.get("world_perms"),
            group_id=dst_manifest.get("group_id"),
            max_patterns=dst_manifest.get("max_patterns"),
            cart_type=dst_manifest.get("cart_type"),
            texts=dst_texts,
        )
        # ⭐ No bypass: a copy INTO a cart made by create_cartridge is its next draft.
        _copy_seat = _rest_seat(request, "")
        _copy_rec = cart_create.record_external_write(
            dst_path, _copy_seat, "copy", surface="WEB",
            identity_source=_cc_identity(_copy_seat))
        if _copy_rec and _copy_rec.get("error"):
            log.error(f"/api/copy: draft NOT recorded for {dst_path}: {_copy_rec['error']}")

        log.info(f"Copy (legacy fs): {src_cart_name}#{src_idx} -> {dst_path}")
        return JSONResponse({
            "status":      "ok",
            "src_cart":    src_cart_name,
            "src_idx":     src_idx,
            "dst_path":    dst_path,
            "dst_new_idx": len(dst_texts) - 1,
            "preview":     new_text[:200],
        }, headers=_cors_headers())
    except Exception as e:
        log.error(f"REST /api/copy error: {e}")
        return JSONResponse({"status": "error", "error": str(e)},
                            status_code=500, headers=_cors_headers())


@mcp.custom_route("/api/mempack/{mempack_id}/activity", methods=["GET", "OPTIONS"])
async def rest_mempack_activity(request: Request) -> JSONResponse:
    """Read activity events for a Mempack, newest first.

    Path param:
        mempack_id  (str, UUID)

    Query params:
        since       (ISO timestamp, optional)  return only events strictly
                                               newer than this (delta polling)
        limit       (int, default 100, max 500)
        types       (CSV string, optional)     filter to specific event types
                                               (e.g. "imprint,copy_in")

    Returns: {status, count, server_time, activity: [...]} where server_time
    is the as-of timestamp the caller should pass back as `since` next poll.
    """
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers())
    try:
        mempack_id = request.path_params.get("mempack_id", "")
        # Step 3: require auth + ownership before reading activity history.
        user_id, mp, err = _require_mempack_owner(request, mempack_id)
        if err is not None:
            return err
        since   = request.query_params.get("since")
        limit_s = request.query_params.get("limit", "100")
        types_s = request.query_params.get("types", "")
        try:
            limit = max(1, min(500, int(limit_s)))
        except ValueError:
            limit = 100
        event_types = [t.strip() for t in types_s.split(",") if t.strip()] or None

        import supabase_storage as sbs
        rows = sbs.list_activity(
            mempack_id=mempack_id,
            since_ts=since,
            limit=limit,
            event_types=event_types,
        )
        from datetime import datetime, timezone
        return JSONResponse({
            "status":      "ok",
            "mempack_id":  mempack_id,
            "count":       len(rows),
            "server_time": datetime.now(timezone.utc).isoformat(),
            "activity":    rows,
        }, headers=_cors_headers())
    except Exception as e:
        log.error(f"REST /api/mempack/<id>/activity error: {e}")
        return JSONResponse({"status": "error", "error": str(e)},
                            status_code=500, headers=_cors_headers())


@mcp.custom_route("/api/mempack/{mempack_id}/patterns", methods=["GET", "OPTIONS"])
async def rest_mempack_patterns(request: Request) -> JSONResponse:
    """List patterns in a Mempack so the dashboard can render a content browser.

    Path param:
        mempack_id      (str, UUID)

    Query params:
        tag             (str, optional)   filter to patterns whose prefix tag matches
                                          (case-insensitive); e.g. 'FINDING', 'SUMMARY'
        q               (str, optional)   case-insensitive substring filter on body text
        offset          (int, default 0)  pagination offset over the FILTERED, sorted list
        limit           (int, default 50, max 200)
        skip_reserved   (bool, default true) skip Pattern 0 (header) + Pattern I (idx=1)
                                          since those have their own dashboard surfaces

    Response:
        {
          "status":     "ok",
          "mempack_id": "...",
          "total":      <int — count AFTER filters, BEFORE pagination>,
          "offset":     <int>,
          "limit":      <int>,
          "patterns": [
            {"idx": <int>, "text": "...", "length": <int>, "tags": ["FINDING", ...], "preview": "..."},
            ...
          ]
        }

    Patterns are returned newest-first (idx descending), so the most recent
    findings appear at the top of the browser. Pagination is offset/limit
    over the filtered, sorted list.
    """
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers())
    try:
        mempack_id = request.path_params.get("mempack_id", "")
        user_id, mp, err = _require_mempack_owner(request, mempack_id)
        if err is not None:
            return err

        # Query param parsing with defensive caps.
        tag = (request.query_params.get("tag") or "").strip().upper()
        q = (request.query_params.get("q") or "").strip()
        try:
            offset = max(0, int(request.query_params.get("offset", "0")))
        except (TypeError, ValueError):
            offset = 0
        try:
            limit = int(request.query_params.get("limit", "50"))
        except (TypeError, ValueError):
            limit = 50
        limit = max(1, min(limit, 200))
        skip_reserved_param = (request.query_params.get("skip_reserved", "true") or "").lower()
        skip_reserved = skip_reserved_param not in ("false", "0", "no", "off")

        # Load the cart via the existing read+cache helper.
        # _mempack_load_for_mutation also serves read-only callers — it doesn't
        # mutate anything on its own; the name reflects its typical use.
        _mp, _cache, _embeddings, texts = _mempack_load_for_mutation(mempack_id)

        # Fetch per-pattern created_at timestamps from mempack_patterns so the
        # Patterns Browser can show "when did this land" inline. The texts
        # array from the blob is 0-based and matches the pattern_idx column.
        idx_to_created: dict[int, str] = {}
        try:
            import supabase_storage as sbs
            sb = sbs.get_client()
            ts_res = (
                sb.table("mempack_patterns")
                  .select("pattern_idx,created_at")
                  .eq("mempack_id", mempack_id)
                  .execute()
            )
            for row in (ts_res.data or []):
                pi = row.get("pattern_idx")
                ca = row.get("created_at")
                if pi is not None and ca:
                    idx_to_created[int(pi)] = ca
        except Exception as e:
            # Timestamp lookup is enrichment; never block the patterns list
            # on it. Worst case the frontend shows no timestamp.
            log.warning(f"patterns endpoint: created_at lookup failed (non-fatal): {e}")

        # Build the filtered + sorted list.
        results: list[dict] = []
        for idx, text in enumerate(texts):
            if skip_reserved and idx <= PATTERN_I_IDX:
                continue
            if not isinstance(text, str):
                continue
            tag_list = _extract_tags_from_text(text)
            tag_upper = [t.upper() for t in tag_list]
            if tag and tag not in tag_upper:
                continue
            if q and q.lower() not in text.lower():
                continue
            results.append({
                "idx":        idx,
                "text":       text,
                "length":     len(text),
                "tags":       tag_upper,
                "preview":    text[:200] + ("…" if len(text) > 200 else ""),
                "created_at": idx_to_created.get(idx),  # ISO timestamp or null
            })

        # Newest first (highest idx at top — matches the activity-feed convention)
        results.sort(key=lambda r: r["idx"], reverse=True)
        total = len(results)
        page = results[offset:offset + limit]

        return JSONResponse({
            "status":     "ok",
            "mempack_id": mempack_id,
            "total":      total,
            "offset":     offset,
            "limit":      limit,
            "patterns":   page,
        }, headers=_cors_headers())
    except ValueError as e:
        return JSONResponse({"status": "error", "error": str(e)},
                            status_code=404, headers=_cors_headers())
    except Exception as e:
        log.error(f"REST /api/mempack/<id>/patterns error: {e}")
        return JSONResponse({"status": "error", "error": str(e)},
                            status_code=500, headers=_cors_headers())


def _render_patterns_as_markdown(patterns: list[dict], mempack_name: str,
                                  tag_filter: str = "", q_filter: str = "") -> str:
    """Build a single markdown document from a filtered pattern list.

    Each pattern becomes an `## idx:N · TAGS` section followed by the body.
    The `[TAG]` prefix is stripped from the body since we already render the
    tags in the section header — avoids "FINDING — FINDING — ..." duplication.
    """
    from datetime import datetime, timezone as _tz
    parts: list[str] = []
    title = f"# Mempack: {mempack_name}"
    if tag_filter:
        title += f" — Filter: `{tag_filter}`"
    if q_filter:
        title += f" — Search: `\"{q_filter}\"`"
    parts.append(title)
    parts.append("")
    parts.append(
        f"_Exported {datetime.now(_tz.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}_  "
        f"&nbsp;·&nbsp; **{len(patterns)} pattern(s)**"
    )
    parts.append("")
    parts.append("---")
    parts.append("")
    for p in patterns:
        tags = p.get("tags") or []
        tags_str = ", ".join(tags) if tags else "(no tags)"
        parts.append(f"## idx:{p['idx']} · `{tags_str}`")
        parts.append("")
        body = p.get("text") or ""
        # Strip leading [TAG] prefix to avoid double-rendering the tags.
        if body.startswith("[") and "]" in body[:200]:
            body = body[body.find("]") + 1:].lstrip()
        parts.append(body)
        parts.append("")
        parts.append("---")
        parts.append("")
    return "\n".join(parts)


def _render_single_pattern_as_markdown(pattern: dict, mempack_name: str) -> str:
    """Build a single-pattern markdown doc. Lighter than the bulk render:
    one H1 header (idx + tags), no top-of-doc summary, no separators.
    """
    tags = pattern.get("tags") or []
    tags_str = ", ".join(tags) if tags else "(no tags)"
    body = pattern.get("text") or ""
    if body.startswith("[") and "]" in body[:200]:
        body = body[body.find("]") + 1:].lstrip()
    return f"# {mempack_name} · idx:{pattern['idx']} · `{tags_str}`\n\n{body}\n"


def _safe_filename_component(name: str) -> str:
    """Normalize a string into a safe filename slug — alphanumerics, dash, underscore, dot."""
    import re
    safe = re.sub(r"[^A-Za-z0-9_\-.]", "_", name or "")
    safe = safe.strip("_") or "mempack"
    return safe[:64]


@mcp.custom_route("/api/mempack/{mempack_id}/patterns/export", methods=["GET", "OPTIONS"])
async def rest_mempack_patterns_export(request: Request):
    """Download the filtered Patterns Browser state as a single document.

    Same filtering/sorting semantics as GET /api/mempack/{id}/patterns
    (tag + q + skip_reserved). Renders the filtered list to a single
    markdown document, then optionally pipes that markdown through Pandoc
    to produce docx or PDF.

    Query params:
        format          'md' (default) | 'txt' | 'docx' | 'pdf'
        tag             tag filter (uppercase, exact); same as list endpoint
        q               substring filter on body text
        skip_reserved   default true (skip Pattern 0 + Pattern I)

    Auth: same as Patterns Browser — owner-only.

    Pandoc is required for docx + pdf. The droplet has pandoc 2.2.1 +
    wkhtmltopdf 0.12.5 installed (apt). PDF is rendered via wkhtmltopdf
    (HTML-rendering engine) — smaller dependency than LaTeX and good
    enough output for our research-doc use case.
    """
    from starlette.responses import Response
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers())
    try:
        mempack_id = request.path_params.get("mempack_id", "")
        user_id, mp, err = _require_mempack_owner(request, mempack_id)
        if err is not None:
            return err

        format_param = (request.query_params.get("format") or "md").lower()
        if format_param not in ("md", "txt", "docx", "pdf"):
            return JSONResponse(
                {"status": "error",
                 "error": f"format must be one of md|txt|docx|pdf; got: {format_param!r}"},
                status_code=400, headers=_cors_headers(),
            )

        tag = (request.query_params.get("tag") or "").strip().upper()
        q = (request.query_params.get("q") or "").strip()
        skip_reserved_param = (request.query_params.get("skip_reserved", "true") or "").lower()
        skip_reserved = skip_reserved_param not in ("false", "0", "no", "off")

        # Single-pattern short-circuit: when ?idx=N is supplied, ignore filters
        # and just emit that one pattern. Used by the per-row download buttons
        # in the Patterns Browser — different unit of work than the filtered-set
        # bulk download.
        single_idx_param = (request.query_params.get("idx") or "").strip()
        single_idx: int | None = None
        if single_idx_param != "":
            try:
                single_idx = int(single_idx_param)
            except ValueError:
                return JSONResponse(
                    {"status": "error", "error": f"idx must be an integer; got: {single_idx_param!r}"},
                    status_code=400, headers=_cors_headers(),
                )
            if single_idx < 0:
                return JSONResponse(
                    {"status": "error", "error": "idx must be >= 0"},
                    status_code=400, headers=_cors_headers(),
                )

        # Load cart once whether we're doing single or bulk.
        _mp, _cache, _embeddings, texts = _mempack_load_for_mutation(mempack_id)
        mempack_name = mp.get("name") or "primary"

        if single_idx is not None:
            # ── Single-pattern path ──
            if single_idx >= len(texts):
                return JSONResponse(
                    {"status": "error",
                     "error": f"idx={single_idx} out of range (mempack has {len(texts)} patterns)"},
                    status_code=404, headers=_cors_headers(),
                )
            text = texts[single_idx]
            if not isinstance(text, str):
                return JSONResponse(
                    {"status": "error", "error": f"pattern at idx={single_idx} has no text body"},
                    status_code=404, headers=_cors_headers(),
                )
            tag_list = _extract_tags_from_text(text)
            tag_upper = [t.upper() for t in tag_list]
            single_pattern = {"idx": single_idx, "text": text, "tags": tag_upper}
            md_content = _render_single_pattern_as_markdown(single_pattern, mempack_name)
        else:
            # ── Filtered-set (bulk) path: same logic as the list endpoint ──
            patterns: list[dict] = []
            for idx, text in enumerate(texts):
                if skip_reserved and idx <= PATTERN_I_IDX:
                    continue
                if not isinstance(text, str):
                    continue
                tag_list = _extract_tags_from_text(text)
                tag_upper = [t.upper() for t in tag_list]
                if tag and tag not in tag_upper:
                    continue
                if q and q.lower() not in text.lower():
                    continue
                patterns.append({"idx": idx, "text": text, "tags": tag_upper})
            patterns.sort(key=lambda r: r["idx"], reverse=True)
            md_content = _render_patterns_as_markdown(
                patterns, mempack_name, tag_filter=tag, q_filter=q,
            )

        # Filename: per-pattern uses idx + first tag; bulk uses filter tag (if any).
        from datetime import datetime, timezone as _tz
        date_str = datetime.now(_tz.utc).strftime("%Y-%m-%d")
        if single_idx is not None:
            tag_part = ""
            if tag_upper:
                tag_part = f"_{_safe_filename_component(tag_upper[0])}"
            base_filename = (
                f"{_safe_filename_component(mempack_name)}_idx{single_idx}"
                f"{tag_part}_{date_str}"
            )
        else:
            tag_part = f"_{_safe_filename_component(tag)}" if tag else ""
            base_filename = f"{_safe_filename_component(mempack_name)}{tag_part}_{date_str}"

        # Plain-text formats: serve the markdown directly.
        if format_param == "md":
            return Response(
                content=md_content.encode("utf-8"),
                media_type="text/markdown; charset=utf-8",
                headers={
                    "Content-Disposition": f'attachment; filename="{base_filename}.md"',
                    **_cors_headers(),
                },
            )
        if format_param == "txt":
            return Response(
                content=md_content.encode("utf-8"),
                media_type="text/plain; charset=utf-8",
                headers={
                    "Content-Disposition": f'attachment; filename="{base_filename}.txt"',
                    **_cors_headers(),
                },
            )

        # Pandoc-piped formats. docx writes to stdout cleanly; PDF needs a
        # temp file because pandoc 2.x's PDF backend doesn't reliably emit
        # binary to stdout when paired with wkhtmltopdf.
        import subprocess
        import tempfile
        if format_param == "docx":
            cmd = ["pandoc", "-f", "markdown", "-t", "docx", "-o", "-"]
            try:
                result = subprocess.run(
                    cmd, input=md_content.encode("utf-8"),
                    capture_output=True, timeout=30,
                )
            except subprocess.TimeoutExpired:
                return JSONResponse(
                    {"status": "error", "error": "pandoc docx timeout (30s)"},
                    status_code=504, headers=_cors_headers(),
                )
            if result.returncode != 0 or not result.stdout:
                log.error(
                    f"pandoc docx export failed (rc={result.returncode}): "
                    f"{result.stderr.decode('utf-8', errors='replace')[:500]}"
                )
                return JSONResponse(
                    {"status": "error", "error": "pandoc docx export failed"},
                    status_code=500, headers=_cors_headers(),
                )
            return Response(
                content=result.stdout,
                media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                headers={
                    "Content-Disposition": f'attachment; filename="{base_filename}.docx"',
                    **_cors_headers(),
                },
            )

        # format_param == "pdf"
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp_pdf_path = tmp.name
        try:
            cmd = [
                "pandoc", "-f", "markdown",
                "--pdf-engine=wkhtmltopdf",
                "-V", "margin-top=18mm", "-V", "margin-bottom=18mm",
                "-V", "margin-left=18mm", "-V", "margin-right=18mm",
                "-o", tmp_pdf_path,
            ]
            try:
                result = subprocess.run(
                    cmd, input=md_content.encode("utf-8"),
                    capture_output=True, timeout=60,
                )
            except subprocess.TimeoutExpired:
                return JSONResponse(
                    {"status": "error", "error": "pandoc PDF timeout (60s)"},
                    status_code=504, headers=_cors_headers(),
                )
            if result.returncode != 0:
                log.error(
                    f"pandoc pdf export failed (rc={result.returncode}): "
                    f"{result.stderr.decode('utf-8', errors='replace')[:500]}"
                )
                return JSONResponse(
                    {"status": "error", "error": "pandoc PDF export failed"},
                    status_code=500, headers=_cors_headers(),
                )
            with open(tmp_pdf_path, "rb") as fh:
                pdf_bytes = fh.read()
            return Response(
                content=pdf_bytes,
                media_type="application/pdf",
                headers={
                    "Content-Disposition": f'attachment; filename="{base_filename}.pdf"',
                    **_cors_headers(),
                },
            )
        finally:
            try:
                os.unlink(tmp_pdf_path)
            except OSError:
                pass
    except ValueError as e:
        return JSONResponse({"status": "error", "error": str(e)},
                            status_code=404, headers=_cors_headers())
    except Exception as e:
        log.error(f"REST /api/mempack/<id>/patterns/export error: {e}")
        return JSONResponse({"status": "error", "error": str(e)},
                            status_code=500, headers=_cors_headers())


@mcp.custom_route("/api/mempack/{mempack_id}/pattern-i", methods=["POST", "OPTIONS"])
async def rest_mempack_pattern_i_update(request: Request) -> JSONResponse:
    """Rewrite a Mempack's Pattern I (idx=1) from the dashboard.

    Path param:
        mempack_id  (str, UUID)

    Body:
        text        (str, required)  the new Pattern I body

    REST counterpart to the mempack_update_pattern_i MCP tool. The MCP tool
    requires an agent session with the Mempack mounted; this endpoint is for
    the /app dashboard which doesn't have one.
    """
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers())
    # NOTE: VPS_READ_ONLY guards public-demo writes to bundled knowledge carts.
    # Mempack writes are per-user, auth-gated, ownership-checked — they're
    # categorically different and should always be allowed when the caller
    # owns the Mempack. We deliberately do NOT check read_only here.
    try:
        mempack_id = request.path_params.get("mempack_id", "")
        # Step 3: require auth + ownership before any write.
        user_id, mp, err = _require_mempack_owner(request, mempack_id)
        if err is not None:
            return err
        body = await request.json()
        text = body.get("text", "")
        if not isinstance(text, str) or not text.strip():
            return JSONResponse(
                {"status": "error", "error": "text required (non-empty string)"},
                status_code=400, headers=_cors_headers(),
            )
        if len(text) > MAX_TEXT_LENGTH:
            return JSONResponse(
                {"status": "error", "error":
                    f"text too long ({len(text)} chars; max {MAX_TEXT_LENGTH})"},
                status_code=400, headers=_cors_headers(),
            )
        # Credentials are redacted at this door too (2026-12-25), as in the MCP tool.
        text, _refusal, _ = _ingest_redact(text, "rest_mempack_pattern_i")
        if _refusal:
            return JSONResponse({"status": "error", "error": _refusal},
                                status_code=500, headers=_cors_headers())

        try:
            result = _mempack_replace_blobless(
                mempack_id=mempack_id,
                idx=PATTERN_I_IDX,
                new_text=text,
                agent_label="browser",
            )
        except ValueError as e:
            return JSONResponse({"status": "error", "error": str(e)},
                                status_code=404, headers=_cors_headers())

        log.info(f"Pattern I updated via REST: mempack_id={mempack_id[:8]} ({len(text)} chars)")
        return JSONResponse({
            "status":     "ok",
            "mempack_id": mempack_id,
            "idx":        PATTERN_I_IDX,
            "blob_bytes": result["blob_bytes"],
            "preview":    result["preview"],
        }, headers=_cors_headers())
    except Exception as e:
        log.error(f"REST /api/mempack/<id>/pattern-i error: {e}")
        return JSONResponse({"status": "error", "error": str(e)},
                            status_code=500, headers=_cors_headers())


@mcp.custom_route("/api/mempack/templates", methods=["GET", "OPTIONS"])
async def rest_mempack_templates(request: Request) -> JSONResponse:
    """List available Pattern I templates for the dashboard picker.

    Response:
        {
          "status":    "ok",
          "templates": [
            {"id": "default",    "label": "Default",      "description": "...", "body": "..."},
            {"id": "researcher", "label": "Researcher",   "description": "...", "body": "..."},
            {"id": "_coming_soon", "label": "More coming soon…", "disabled": true, "body": null}
          ]
        }

    Bodies are returned with template placeholders intact ({owner_id}, etc.) —
    the dashboard substitutes them client-side before populating Pattern I.
    """
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers())
    items = []
    for tid, meta in _PATTERN_I_TEMPLATES.items():
        items.append({
            "id":          tid,
            "label":       meta.get("label", tid),
            "description": meta.get("description", ""),
            "body":        meta.get("body"),
            "disabled":    bool(meta.get("disabled", False)),
        })
    return JSONResponse({"status": "ok", "templates": items}, headers=_cors_headers())


@mcp.custom_route("/api/mempack/{mempack_id}/dispatch", methods=["POST", "OPTIONS"])
async def rest_mempack_dispatch(request: Request) -> JSONResponse:
    """Queue a user-authored task into the Mempack as a DISPATCH-tagged pattern.

    The agent reads DISPATCH-tagged patterns on mount (see the default + Researcher
    Pattern I templates) and acts on them. From the substrate's perspective this
    is just another imprint — the DISPATCH tag is what makes it semantically a
    "task" rather than a "stored finding."

    Path param:
        mempack_id  (str, UUID)

    Body:
        text        (str, required)  the dispatch body (what the user typed)

    Response:
        {"status":"ok", "mempack_id":..., "new_idx":..., "pattern_count":..., "blob_bytes":..., "preview":...}
    """
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers())
    # Mirror the Pattern I write: Mempack writes are auth+ownership-gated and
    # categorically bypass VPS_READ_ONLY (which governs knowledge-cart writes).
    try:
        mempack_id = request.path_params.get("mempack_id", "")
        user_id, mp, err = _require_mempack_owner(request, mempack_id)
        if err is not None:
            return err
        body = await request.json()
        text = body.get("text", "")
        if not isinstance(text, str) or not text.strip():
            return JSONResponse(
                {"status": "error", "error": "text required (non-empty string)"},
                status_code=400, headers=_cors_headers(),
            )
        if len(text) > MAX_TEXT_LENGTH:
            return JSONResponse(
                {"status": "error", "error":
                    f"text too long ({len(text)} chars; max {MAX_TEXT_LENGTH})"},
                status_code=400, headers=_cors_headers(),
            )

        # Match the memory_store tag convention: prefix the stored body with
        # "[TAG] " so future memory_search("DISPATCH") surfaces it. The agent
        # discovers the tag by reading the stored text, NOT by querying a
        # separate metadata column.
        #
        # Server-stamp the imprint time at the end of the body so agents
        # don't have to guess "is today's date 2024 or 2026?" — local models
        # in particular are trained to hedge on temporal grounding and need
        # an explicit anchor. Format: ISO 8601 UTC with seconds precision.
        from datetime import datetime as _dt, timezone as _tz
        dispatched_iso = _dt.now(_tz.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
        body_text = text.strip()
        stored_text = f"[DISPATCH] {body_text}\n\n[dispatched: {dispatched_iso}]"
        preview = body_text[:120]

        try:
            result = _mempack_append_blobless(
                mempack_id=mempack_id,
                new_text=stored_text,
                activity_event_type="dispatch",
                activity_summary=f"dispatched task ({len(text)} chars)",
                activity_metadata={
                    "tag":            "DISPATCH",
                    "text_length":    len(text),
                    "preview":        preview,
                    "dispatched_at":  dispatched_iso,
                },
                agent_label="browser",
            )
        except ValueError as e:
            return JSONResponse({"status": "error", "error": str(e)},
                                status_code=404, headers=_cors_headers())

        log.info(f"Dispatch queued via REST: mempack_id={mempack_id[:8]} ({len(text)} chars)")
        return JSONResponse({
            "status":        "ok",
            "mempack_id":    mempack_id,
            "new_idx":       result["new_idx"],
            "pattern_count": result["pattern_count"],
            "blob_bytes":    result["blob_bytes"],
            "preview":       preview,
        }, headers=_cors_headers())
    except Exception as e:
        log.error(f"REST /api/mempack/<id>/dispatch error: {e}")
        return JSONResponse({"status": "error", "error": str(e)},
                            status_code=500, headers=_cors_headers())


@mcp.custom_route("/api/mempack/{mempack_id}", methods=["PATCH", "OPTIONS"])
async def rest_mempack_settings(request: Request) -> JSONResponse:
    """Update Mempack settings from the dashboard.

    Path param:
        mempack_id  (str, UUID)

    Body (any subset):
        activity_logging_enabled  (bool)
        briefing                  (str)

    Returns the updated mempack row.
    """
    if request.method == "OPTIONS":
        return JSONResponse({}, headers=_cors_headers())
    # See rest_mempack_pattern_i_update — Mempack settings writes intentionally
    # bypass VPS_READ_ONLY (which is about knowledge-cart write protection).
    try:
        mempack_id = request.path_params.get("mempack_id", "")
        # Step 3: require auth + ownership before any write.
        user_id, mp, err = _require_mempack_owner(request, mempack_id)
        if err is not None:
            return err
        body = await request.json()

        import supabase_storage as sbs

        patch: dict = {}
        if "activity_logging_enabled" in body:
            patch["activity_logging_enabled"] = bool(body["activity_logging_enabled"])
        if "briefing" in body:
            briefing = body["briefing"]
            if briefing is not None and not isinstance(briefing, str):
                return JSONResponse(
                    {"status": "error", "error": "briefing must be string or null"},
                    status_code=400, headers=_cors_headers(),
                )
            patch["briefing"] = briefing
        if not patch:
            return JSONResponse(
                {"status": "error", "error": "no recognized fields in body"},
                status_code=400, headers=_cors_headers(),
            )
        from datetime import datetime, timezone
        patch["updated_at"] = datetime.now(timezone.utc).isoformat()

        sb = sbs.get_client()
        res = sb.table("mempacks").update(patch).eq("id", mempack_id).execute()
        updated = res.data[0] if res.data else mp

        # Activity log entry for settings change (visible audit trail)
        try:
            change_summary = ", ".join(f"{k}={v}" for k, v in patch.items() if k != "updated_at")
            sbs.append_activity(
                mempack_id=mempack_id,
                event_type="settings_update",
                summary=f"settings updated ({change_summary})",
                metadata={"changes": {k: v for k, v in patch.items() if k != "updated_at"}},
                agent_label="browser",
            )
        except Exception as e:
            log.warning(f"Settings activity-log append failed (non-fatal): {e}")

        log.info(f"Mempack settings updated: mempack_id={mempack_id[:8]} fields={list(patch.keys())}")
        return JSONResponse({
            "status":  "ok",
            "mempack": updated,
        }, headers=_cors_headers())
    except Exception as e:
        log.error(f"REST /api/mempack/<id> PATCH error: {e}")
        return JSONResponse({"status": "error", "error": str(e)},
                            status_code=500, headers=_cors_headers())


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Membot — Brain Cartridge Server")
    parser.add_argument("--transport", default="stdio", choices=["stdio", "http", "sse"],
                        help="Transport mode (default: stdio)")
    parser.add_argument("--host", default="127.0.0.1",
                        help="HTTP bind address (default: 127.0.0.1, loopback only). "
                             "Pass 0.0.0.0 to accept connections from the network — "
                             "and if you also pass --writable, set MEMBOT_API_KEY or "
                             "the server will refuse to start.")
    parser.add_argument("--port", type=int, default=8000,
                        help="HTTP port (default: 8000)")
    # ⛔ --read-only used to be `default=True` and was never read, so `--read-only --writable`
    #   started WRITABLE without a word (SECURITY-DEFAULTS.md, item 1). Since 0.9.0 it is an
    #   assertion: typed, it means nothing is written; with --writable, the server refuses to start.
    parser.add_argument("--read-only", action="store_true", default=False,
                        help="Strictly read-only: nothing is written, not even notes or a "
                             "seat's state. Without any flag, carts are read-only and notes "
                             "are allowed.")
    parser.add_argument("--writable", action="store_true",
                        help="Enable writes: memory_store, save_cartridge, cart creation. "
                             "Cannot be combined with --read-only.")
    parser.add_argument("--mount", type=str, default=None,
                        help="Auto-mount a cartridge on startup (creates empty cart if not found)")
    parser.add_argument("--max-concurrent-searches", type=int, default=None,
                        help="Ceiling on simultaneous CPU-bound searches. Each one is "
                             "a transformer pass plus an argsort over every pattern "
                             "(8 bytes/pattern of transient memory per caller). "
                             "Default: half the core count, 2-8. Callers past the "
                             "ceiling wait up to 20s, then are told the server is busy.")
    parser.add_argument("--max-cart-ram-mb", type=int, default=None,
                        help="Ceiling on TOTAL RAM the shared cartridge pool may hold. "
                             "Mounts that would exceed it are refused. Default: half "
                             "of physical RAM. Carts already resident always mount, "
                             "since an extra holder costs nothing.")
    parser.add_argument("--allow-unverified-mount", action="store_true",
                        help="GLOBAL bypass: start even if a cartridge fails its manifest "
                             "integrity check, FOR EVERY CART. This does not accept a risk "
                             "on one cart, it removes the gate from the process. Prefer "
                             "--allow-unverified-cart NAME. The failure is still logged at "
                             "ERROR. Without either flag a failed check refuses to start "
                             "(exit 3).")
    parser.add_argument("--allow-unverified-cart", action="append", metavar="NAME",
                        default=None,
                        help="Allow THIS cart, by exact name, to mount with a failed or "
                             "missing manifest. Repeatable. Every other cart stays gated. "
                             "Use for a known-stale cart you trust -- a split cart whose "
                             "manifest predates sha256-full-v2, for instance -- so the rest "
                             "of the host is not un-gated to accommodate it.")
    args = parser.parse_args()

    if args.read_only and args.writable:
        # Two flags that contradict each other. Picking one silently is how the old default
        # started a "read-only" unit file writable, so neither wins: say so and stop.
        log.error("REFUSING TO START: --read-only and --writable contradict each other.")
        log.error("  --read-only   nothing is written, not even notes")
        log.error("  --writable    carts and files may be written")
        log.error("  (no flag)     carts read-only, notes allowed")
        log.error("  Pick one.")
        sys.exit(6)
    _server_config["read_only"] = not args.writable
    _server_config["strict_read_only"] = bool(args.read_only)
    # Recorded so /api/status can report what this process is ACTUALLY serving on.
    # ⛔ Without these the service block would report None for all three and still
    # look authoritative, which is the failure the block exists to prevent. On stdio
    # host/port are meaningless and stay None -- "no network listener at all" has to
    # be distinguishable from "bound somewhere I did not record".
    _server_config["transport"] = args.transport
    _server_config["host"] = args.host if args.transport != "stdio" else None
    _server_config["port"] = args.port if args.transport != "stdio" else None
    _server_config["max_pool_bytes"] = (
        args.max_cart_ram_mb * 1024 * 1024 if args.max_cart_ram_mb
        else _default_pool_bytes()
    )
    log.info(f"Cartridge pool budget: "
             f"{_server_config['max_pool_bytes'] / (1024*1024):.0f} MB"
             f"{' (--max-cart-ram-mb)' if args.max_cart_ram_mb else ' (half of RAM)'}")
    if args.max_concurrent_searches:
        _set_search_slots(args.max_concurrent_searches)
    log.info(f"Search concurrency ceiling: {_search_stats['limit']}"
             f"{' (--max-concurrent-searches)' if args.max_concurrent_searches else ' (from core count)'}")

    log.info("Starting Membot — Brain Cartridge Server...")
    log.info(f"Transport: {args.transport}")
    # ⭐ Identity on the boot line, so "which build is this box running" is answerable
    # from the log rather than by inferring it from a git checkout that may describe
    # almost nothing about what was scp'd on top. ASCII only: this prints to a cp1252
    # console on Windows.
    log.info("Service: " + service_identity.describe(
        "mcp-server", transport=args.transport,
        host=_server_config["host"], port=_server_config["port"]))

    # Which embedding backend is active, and WHY — pub's 2026-07-22 audit, §3.
    #
    # The Ollama-vs-SentenceTransformer choice was silent. A box that intended to use
    # Ollama and quietly fell back to SentenceTransformer looked identical at startup to
    # one that never wanted Ollama, while paying ~2 GB of RAM and a model download for the
    # difference. A fallback nobody can see is indistinguishable from a misconfiguration.
    #
    # Resolving here rather than on first embed also moves the failure earlier: if the
    # backend cannot be chosen, that is startup news, not first-query news.
    try:
        _backend = embed.active_backend()
        if _backend == "ollama":
            log.info(f"Embedding backend: OLLAMA ({embed._ollama_embed_model} "
                     f"@ {embed._ollama_url}) — reuses the running Ollama process")
        else:
            log.info("Embedding backend: SENTENCE-TRANSFORMERS (nomic-embed-text-v1.5)")
            if not embed._ollama_available():
                log.info("  Ollama not reachable. Running it with the embed model pulled "
                         "would save ~2 GB RAM and skip the model download.")
            else:
                log.info(f"  Ollama IS reachable but MEMBOT_EMBED_BACKEND="
                         f"{embed._embed_backend!r} selected SentenceTransformer.")
    except Exception as e:
        log.warning(f"Embedding backend could not be resolved at startup: {e}")

    # Load the model at startup, so the first search does not stall the server.
    #   Why, and why HTTP and stdio do it differently: embed.py, "WARM AT STARTUP".
    def _report_warm(_warm, strict=False):
        if strict and not _warm.get("warmed"):
            return  # the caller logs the refusal; "running anyway" would contradict it
        if _warm.get("warmed"):
            log.info(f"Embedding model warmed at startup: {_warm['backend']}, "
                     f"{_warm['seconds']}s. The first search will not wait for it.")
        elif _warm.get("reason") == "disabled":
            log.info(f"Embedding model NOT warmed ({embed.WARM_ENV}=0): the first "
                     "search will load it, and stall other requests while it does.")
        else:
            log.warning(f"Embedding model could not be warmed at startup "
                        f"({_warm.get('error')}). Running anyway; the first search will load it.")

    if embed.warm_required():
        # Strict: synchronous on every transport, and a failure stops the server.
        _warm = embed.warm_at_startup()
        _report_warm(_warm, strict=True)
        if not _warm.get("warmed"):
            log.error(f"REFUSING TO START: {embed.WARM_ENV}=required and the embedding model "
                      f"could not be loaded ({_warm.get('error')}). In an offline image this "
                      "means the model was not built into it; every search would fail.")
            sys.exit(6)
    elif args.transport == "stdio":
        log.info("Warming the embedding model in the background (stdio: the handshake does not wait).")
        embed.warm_in_background(on_done=_report_warm)
    else:
        _report_warm(embed.warm_at_startup())

    if _server_config["strict_read_only"]:
        log.info("READ-ONLY mode (--read-only, strict): nothing is written, not even notes or "
                 "a seat's state (readonly_gate.py).")
    elif _server_config["read_only"]:
        log.info("CARTS READ-ONLY (default): every tool that writes a cart or a file is refused "
                 "(readonly_gate.py); notes and a seat's state are allowed. --read-only refuses "
                 "those too; --writable enables writes.")
    else:
        log.info("WRITABLE mode: memory_store and save_cartridge enabled")
    log.info(f"Cartridge dirs: {CARTRIDGE_DIRS}")
    log.info(f"Security: max_entries={MAX_ENTRIES}, max_text={MAX_TEXT_LENGTH}, pkl=trusted-dirs-only")

    # Try GPU at startup (non-fatal)
    init_gpu()

    # Count available cartridges
    carts = find_cartridges()
    log.info(f"Found {len(carts)} cartridges")

    # ⛔ A bypass name with a typo fails CLOSED, which looks exactly like the flag not
    #   working -- or, worse, like the gate protecting you when the exception you meant
    #   to grant never applied to anything. Say so at startup, not at mount time.
    _unused = unused_bypass_names([c["name"] for c in carts],
                                  getattr(args, "allow_unverified_cart", None))
    if _unused:
        log.warning("--allow-unverified-cart named %d cart(s) that do not exist here: %s",
                    len(_unused), ", ".join(repr(n) for n in _unused))
        log.warning("  Those names excuse nothing. Check the spelling against the list "
                    "above; cart names are matched exactly and case-sensitively.")

    # Auto-mount cartridge if requested
    if args.mount:
        cart_name = args.mount
        # Check if cartridge exists; if not, create empty one
        matching = [c for c in carts if cart_name.lower() in c["name"].lower()]
        if not matching:
            log.info(f"Cartridge '{cart_name}' not found — creating empty cartridge")
            # ⛔ was BASE_DIR/cartridges. `--mount <name>` on a confined instance would
            #   have CREATED the missing cart outside the sandbox and then mounted it
            #   from there, quietly widening the instance by one cart at startup.
            save_dir = default_save_dir()
            os.makedirs(save_dir, exist_ok=True)
            empty_path = os.path.join(save_dir, f"{cart_name}.cart.npz")
            empty_emb = np.zeros((0, 768), dtype=np.float32)
            save_as_npz(empty_path, empty_emb, [])
            save_manifest(empty_path, empty_emb, 0, texts=[])
            log.info(f"Created empty cartridge: {empty_path}")

        # Mount into default session (bypass @mcp.tool decorator)
        sid = _resolve_session_id("")
        state = _get_session(sid)
        mount_carts = find_cartridges()
        # ⛔ WAS a bare substring scan whose first hit was taken -- the same defect
        #   b6eac68 removed from mount_cartridge, still live on the STARTUP path, which
        #   is the one that then decides whether to run an integrity check. Found
        #   2026-11-13 while adding the per-cart bypass.
        # ⇒ Exact name first; a unique substring still works, so `--mount heartbeat`
        #   keeps working; ambiguity refuses and names the candidates.
        mount_exact = [c for c in mount_carts if c["name"] == cart_name]
        if mount_exact:
            mount_match = mount_exact[:1]
        else:
            _near = [c for c in mount_carts if cart_name.lower() in c["name"].lower()]
            if len(_near) > 1:
                log.error("--mount %r matches %d cartridges: %s", cart_name, len(_near),
                          ", ".join(c["name"] for c in _near))
                log.error("  Refusing to guess which one you meant. Pass the exact name.")
                sys.exit(3)
            mount_match = _near
        if mount_match:
            cart = mount_match[0]
            # Goes through the SHARED pool like any other mount (2026-10-18). Without
            # this the boot cart sits in `default` as a private copy and the FIRST
            # visitor to mount the same cart loads a second one — the duplication the
            # pool exists to remove, reappearing at the one mount we control.
            data, _ = _shared_load(cart["path"])

            # ⛔ VERIFY BEFORE MOUNTING, AND ACT ON THE ANSWER (2026-10-18).
            #
            # This computed `ok` and then never read it — it logged integrity=<msg>
            # and mounted regardless, so a cart that failed its fingerprint check was
            # served anyway, with the evidence sitting in a log nobody reads. Andy,
            # today: "if it doesn't see if it's ok what's the point of checking in the
            # first place?" A check whose result nothing reads is a comment.
            #
            # ⚠ NOT a retry. A manifest mismatch is deterministic — the file's content
            # does not hash to its recorded fingerprint, which means corrupted on disk,
            # edited without regenerating the manifest, or tampered with. A second read
            # returns the same answer, so a retry loop spins on a permanent condition.
            #
            # ⇒ Refuse, and EXIT NON-ZERO. Booting "successfully" while silently
            # dropping the cart the operator asked for is the failure mode that already
            # cost us weeks: the droplet served an empty store since August and nobody
            # noticed, because from outside a server with no cart looks like a server
            # that is fine. A non-zero exit is the only variant systemd and the fleet
            # monitor can actually see.
            ok, verify_msg = verify_manifest(cart["path"], data["embeddings"],
                                             len(data["texts"]),
                                             texts=data["texts"],
                                             loaded_fingerprint=data.get(LOADED_FP_KEY))
            _bypass_ok, _bypass_why = unverified_mount_allowed(
                cart["name"], args.allow_unverified_mount,
                args.allow_unverified_cart)
            if not ok and not _bypass_ok:
                _shared_release(state, sid)
                _shared_cart_data.pop(cart["path"], None)
                _shared_refs.pop(cart["path"], None)
                log.error(
                    f"INTEGRITY CHECK FAILED for auto-mount '{cart['name']}': {verify_msg}"
                )
                log.error(f"  path: {cart['path']}")
                log.error("  Refusing to start. The cart does not match its manifest — "
                          "it is corrupted, was edited without regenerating the manifest, "
                          "or was tampered with.")
                log.error(f"  If the manifest is merely stale, re-save it (see "
                          f"scripts/rebuild_manifests.py), or start with "
                          f"--allow-unverified-cart {cart['name']!r} to excuse THIS cart "
                          f"while every other cart stays gated.")
                sys.exit(3)
            if not ok:
                # Explicitly accepted. Say so at ERROR so it cannot be mistaken for a
                # clean boot in the log.
                log.error(f"INTEGRITY CHECK FAILED for '{cart['name']}': {verify_msg} — "
                          f"mounting anyway, excused by {_bypass_why}.")
            # ⭐ GATE 2, the seal. ⛔ Not excusable by --allow-unverified-cart: that flag
            #   exists for a STALE manifest, and a broken seal is not staleness.
            _seal_ok, _seal_msg, _ = seal.mount_gate(cart["path"], data.get(LOADED_FP_KEY))
            if not _seal_ok:
                _shared_release(state, sid)
                _shared_cart_data.pop(cart["path"], None)
                _shared_refs.pop(cart["path"], None)
                log.error(f"SEAL CHECK FAILED for auto-mount '{cart['name']}': {_seal_msg}")
                log.error("  Refusing to start. A sealed cart that does not verify is not "
                          "loaded, and no flag excuses it. See seal.py verify.")
                sys.exit(3)
            if _seal_msg:
                log.info(f"auto-mount '{cart['name']}': {_seal_msg}")

            state["embeddings"] = data["embeddings"]
            state["texts"] = data["texts"]
            state["cartridge_name"] = cart["name"]
            state["cartridge_path"] = cart["path"]
            state["signatures"] = None
            state["hippocampus"] = data.get("hippocampus")
            state["per_pattern_meta"] = data.get("per_pattern_meta")
            # ⭐ Same reason as the other mount path: the raw rows are what a
            #   lossless resave needs. Both sites must set these or a cart mounted
            #   through this one silently loses them on save.
            state["hippocampus_raw"] = data.get("hippocampus_raw")
            state["pattern0"] = data.get("pattern0")
            state["cart_version"] = data.get("version")
            state["modified"] = False
            if len(data["embeddings"]) > 0:
                if data.get("_derived_sign_bits") is None:
                    data["_derived_sign_bits"] = (
                        pack_sign_bits(data["embeddings"])
                        if data["embeddings"].shape[1] == 768
                        else (data["embeddings"] > 0).astype(np.uint8)
                    )
                state["binary_corpus"] = data["_derived_sign_bits"]
            else:
                state["binary_corpus"] = None
            _shared_register(state, sid, cart["path"])
            # Verified above, before any of this was assigned.
            log.info(f"Auto-mounted '{cart['name']}': {len(data['texts'])} memories, "
                     f"integrity={verify_msg}")
        else:
            # Same reasoning as the integrity failure: --mount is an instruction, and
            # a process that starts while silently ignoring it reports health it does
            # not have. Creation was already attempted above, so reaching here means
            # the cart could be neither found nor made.
            log.error(f"Auto-mount failed: '{cart_name}' still not found after creation")
            log.error("  Refusing to start. Remove --mount to run without a cartridge.")
            sys.exit(4)

    # ⛔ The read-only gate, on EVERY transport, stdio included (2026-12-28, GitHub issue #13).
    #   "Public and keyless" uses the same test as the A1 refusal below: HTTP, not loopback, no key.
    install_read_only_gate(public_keyless=(
        args.transport != "stdio"
        and not _bind_is_loopback(args.host)
        and not os.environ.get("MEMBOT_API_KEY")))

    # Setup HTTP middleware if not in stdio mode
    if args.transport != "stdio":
        api_key = os.environ.get("MEMBOT_API_KEY")

        # ⛔ A1 (FINDING-A1-membot-faces-the-network-2026-10-17): port 8200 ran
        # --transport http --writable on 0.0.0.0 with auth opt-in and no key set,
        # so anyone who could reach it could call writable tools as any seat.
        # Identity is self-asserted. Only the Windows firewall was stopping it —
        # incidental, not architectural.
        #
        # ⚠ THE CONDITION IS NETWORK-REACHABLE + WRITABLE + NO KEY, not merely
        # "writable + no key". Three real configurations have to keep working and
        # each one rules out a simpler rule:
        #   - the public demo is --read-only on 0.0.0.0 with no key, deliberately,
        #     serving public-domain carts. "Require a key for HTTP" would break it.
        #   - the local sidecar is --writable with no key, and now binds loopback.
        #     "Require a key when writable" would refuse to start it.
        #   - the dangerous one is writable AND reachable AND unauthenticated.
        # On loopback the OS is the auth boundary; off it, nothing is.
        #
        # ⭐ Composes with the --host default, which is now 127.0.0.1: reaching the
        # refused state takes TWO deliberate acts, typing --host 0.0.0.0 and
        # --writable. Exposure is no longer something you get by default.
        bind_loopback = _bind_is_loopback(args.host)
        _writable = not _server_config["read_only"]
        if _writable and not bind_loopback and not api_key:
            log.error("REFUSING TO START: writable + reachable from the network + no key.")
            log.error(f"  --host {args.host} accepts connections from other machines,")
            log.error("  --writable enables memory_store and save_cartridge,")
            log.error("  and MEMBOT_API_KEY is not set, so callers are unauthenticated.")
            log.error("  Identity is self-asserted here: anyone who reaches this port")
            log.error("  could write as any seat. Pick one:")
            log.error("    set MEMBOT_API_KEY=<secret>   (authenticate callers)")
            log.error("    --host 127.0.0.1              (loopback only; the default)")
            log.error("    drop --writable               (read-only, like the public demo)")
            sys.exit(5)

        _setup_http_middleware(api_key)
        log.info(f"HTTP server starting on {args.host}:{args.port}")
        if bind_loopback:
            log.info("Bound to loopback — not reachable from other machines.")
        elif api_key:
            log.info("Bound to a public interface, API key required.")
        else:
            log.info("Bound to a public interface, read-only, no key (public demo mode).")
        if _server_config["read_only"]:
            log.info("Public server mode: write operations blocked")

    if args.transport == "stdio":
        # ⛔⛔ show_banner=False IS NOT COSMETIC. It is the difference between a
        #   working stdio server and one that cannot complete a handshake.
        #
        # Found 2026-12-06 by ChatGPT Codex, which could not see any Membot tool
        # and then diagnosed its own failure from the traceback:
        #
        #     run_stdio_async -> log_server_banner -> console.print
        #       -> rich _write_buffer -> legacy_windows_render
        #       -> LegacyWindowsTerm.write_text -> OSError: [Errno 22]
        #
        #   ⇒ fastmcp prints a Rich banner at stdio startup. Rich inspects what
        #     stderr IS and, on Windows, may choose `legacy_windows_render`,
        #     which drives the Win32 console API. Under a client that hands the
        #     child a handle that is not a real console, that write fails and
        #     the server dies BEFORE answering `initialize`. The client reports
        #     "handshaking with MCP server failed: connection closed" and simply
        #     omits every tool -- no error the user can see.
        #
        # ⚠ IT IS NOT A CORRUPTED CHANNEL. fastmcp uses Console(stderr=True), so
        #   the banner never touched stdout and the protocol framing was always
        #   clean. This is a CRASH in some Windows console environments, not a
        #   protocol fault -- worth stating, because the obvious guess is wrong.
        #
        # ⚠ AND IT IS WHY A PIPED SMOKE TEST PASSES. With stderr on a pipe Rich
        #   renders plainly and never reaches the Win32 path. ⇒ A harness that
        #   supplies its own pipes has substituted the very thing under test.
        #   See tests and codex-testbed/smoke-test-stdio.py, which proved the
        #   confinement and could not have caught this.
        #
        # ⇒ The right scope is stdio ONLY, and the reason is not "avoid a
        #   Windows bug". On stdio the client is a PROGRAM: a decorative banner
        #   has no audience, nothing reads it, so it is pure risk. On HTTP the
        #   banner has a person in a terminal looking at it and stays.
        mcp.run(transport="stdio", show_banner=False)
    else:
        # ⭐ The key guards EVERY HTTP route, not only MCP tool calls: http_auth.py.
        #   Without this, /api and /v1 answered without a key on a server that had one,
        #   and the A1 startup refusal above was satisfied by a key that guarded nothing
        #   a client of those routes would call.
        _http_middleware = []
        _key = os.environ.get("MEMBOT_API_KEY")
        if _key:
            from starlette.middleware import Middleware as _ASGIMiddleware
            import http_auth
            _http_middleware.append(_ASGIMiddleware(http_auth.ApiKeyMiddleware, api_key=_key))
            log.info("HTTP auth: every route requires the key except "
                     + ", ".join(sorted(http_auth.OPEN_PATHS)) + " and CORS preflights.")
        mcp.run(transport=args.transport, host=args.host, port=args.port,
                middleware=_http_middleware or None)
