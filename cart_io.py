"""Cartridge loading + integrity verification. NO MCP DEPENDENCY, DELIBERATELY.

WHY THIS MODULE EXISTS (2026-08-01)
------------------------------------
Companion to `embed.py`, and the second half of the same fix. This code lived in
`membot_server.py`, which begins `from fastmcp import FastMCP` — so `multi_cart.mount()`
reaching in for `load_cartridge_safe` / `verify_manifest` made the MOUNT path require the
MCP server package in the caller's interpreter.

HUB reported it on 2026-07-28, measured on the box that PUBLISHES the fleet cartridge:

    | interpreter                  | mount            | search                       |
    | membot/.venv/bin/python      | 80 patterns      | 3 hits                       |
    | system python3               | status: "error"  | ModuleNotFoundError: fastmcp |
    | ~/.web4/venv/bin/python      | status: "error"  | ModuleNotFoundError: fastmcp |

Reproduced locally before this change, at `multi_cart.py:140`.

Moving `embed_text` alone fixed SEARCH and left MOUNT broken — a half-fix that would have
looked complete from the changelog. Both paths had to come out.

A rejected alternative, recorded so it is not re-proposed: make `fastmcp` optional in
`membot_server` with no-op decorator stand-ins. That is ~10 lines instead of ~280, but it
makes the server importable and HOLLOW — `@mcp.tool` silently registers nothing. A mechanism
that appears present and does nothing is the exact failure class this codebase spent
2026-07-30/31 removing.

**Keep this module free of `membot_server` imports.** If one appears, the read path silently
reacquires the server's dependency tree and the HUB table goes red again.

Requires: numpy + stdlib. No MCP, no fastmcp, no sentence-transformers.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
import struct
import zlib
from pathlib import Path

import numpy as np

log = logging.getLogger("membot")

# ⚠ A relative MEMBOT_DATA_DIR is resolved ONCE, here, so it does not move with a later
#   chdir. That hardening is the fleet's (`1e154b1`, from legion's review of #15).
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ═════════════════════════════════════════════════════════════════════════════
# WHERE THIS SERVER WRITES — MEMBOT_DATA_DIR
# ═════════════════════════════════════════════════════════════════════════════
#
# ⭐⭐ ADOPTED FROM THE FLEET, 2026-11-30: `dp-web4` / seat `sprout-claude`, commits
#   `7206b08`, `1e154b1`, `58c6b77`, reviewed twice (legion on #15, a second review
#   finding on #16). Their motivation is not ours and that is the point:
#
#     MEMBOT_DATA_DIR    -- "where may I WRITE?"  An instance whose code copy is
#                           read-only, or owned by another account, could not start
#                           because the log, saved carts, mempacks and sync files were
#                           all written beside `membot_server.py`. (SAGE #834: an
#                           entity's own memory server, from a root-owned code copy.)
#     MEMBOT_CARTRIDGE_DIRS -- "what may I SEE?"  The trust boundary, below.
#
# ⇒ TWO QUESTIONS, TWO KNOBS. Collapsing them would be wrong in both directions, and
#   our own 2026-12-07 fix had collapsed them: it resolved the write target from
#   `CARTRIDGE_DIRS[0]`, which under this model can legitimately be a READ-ONLY
#   directory shipped beside the code.
#
# ⭐⭐⭐ AND THEY COMPOSE WITHOUT A PRECEDENCE RULE, which is why this shape was worth
#   taking rather than inventing one:
#
#     MEMBOT_CARTRIDGE_DIRS set -> it REPLACES this list, so `CARTRIDGE_DIRS[0]` is the
#                                  sandbox and writes land there. The security boundary
#                                  wins BY CONSTRUCTION.
#     MEMBOT_DATA_DIR set       -> DATA_DIR's own directories come FIRST below, so
#                                  `CARTRIDGE_DIRS[0]` is `DATA_DIR/cartridges`.
#     neither                   -> byte-for-byte what it was before.
#
#   ⇒ Nobody has to remember which knob wins. Ordering does it.
DATA_DIR = os.path.abspath(os.environ["MEMBOT_DATA_DIR"].strip()) \
    if os.environ.get("MEMBOT_DATA_DIR", "").strip() else BASE_DIR

# ----------------------------------------------------------------------------------
# ⭐⭐ THE LIMITS LIVE IN THE GATE, NOT HERE. `cart_gauntlet.Limits` is the single
# source of truth, because two modules each holding their own copy of a threshold is
# a drift bug waiting for the day someone retunes one of them.
#
# ⚠ The import is SOFT, and that is a deployment decision rather than a preference:
# `cart_io` is deployed to the droplet, and a hard import would mean a push that
# shipped the reader without the gate took the server down instead of degrading.
# ⛔ But a soft import must never be a silent one. `_MANIFEST_LIMIT_SOURCE` travels
# into every surface result, so a caller can tell a bound enforced by the gate's own
# numbers from a bound enforced by this module's fallback copy. ⇒ Same rule as
# everywhere else today: report what was CHECKED, including by whom.
#
# `tests/test_gauntlet_limits_do_not_drift.py` fails if the fallback stops matching.
# ----------------------------------------------------------------------------------
_MANIFEST_FALLBACK_BYTES = 1 << 20
_MANIFEST_FALLBACK_DEPTH = 32
try:
    from cart_gauntlet import Limits as _GauntletLimits
    _MANIFEST_BYTE_LIMIT = _GauntletLimits.MAX_MANIFEST_BYTES
    _MANIFEST_DEPTH_LIMIT = _GauntletLimits.MAX_MANIFEST_DEPTH
    _MANIFEST_LIMIT_SOURCE = "cart_gauntlet.Limits"
except ImportError:
    _MANIFEST_BYTE_LIMIT = _MANIFEST_FALLBACK_BYTES
    _MANIFEST_DEPTH_LIMIT = _MANIFEST_FALLBACK_DEPTH
    _MANIFEST_LIMIT_SOURCE = "cart_io fallback (cart_gauntlet not importable)"


def _bracket_depth(blob: bytes) -> int:
    """Nesting depth straight off the bytes, quote- and escape-aware.

    ⛔ Runs BEFORE `json.loads`, because `json.loads` recurses and the recursion is the
    attack. 400 KB of `[[[[...` exhausts the C stack at a size no byte bound would
    stop. A depth check that runs after parsing has already lost.
    """
    depth = maxd = 0
    in_str = esc = False
    for byte in blob:
        c = chr(byte)
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c in "[{":
            depth += 1
            maxd = max(maxd, depth)
        elif c in "]}":
            depth -= 1
    return maxd


def _manifest_too_big(man_path: str, man_bytes: int):
    """Return a `claims` dict explaining the refusal, or None when it is safe to parse."""
    if man_bytes > _MANIFEST_BYTE_LIMIT:
        return {"oversized": "%d bytes exceeds the %d-byte limit; NOT PARSED"
                             % (man_bytes, _MANIFEST_BYTE_LIMIT)}
    try:
        with open(man_path, "rb") as fh:
            blob = fh.read(_MANIFEST_BYTE_LIMIT + 1)
    except OSError as e:
        return {"unreadable": str(e)}
    depth = _bracket_depth(blob)
    if depth > _MANIFEST_DEPTH_LIMIT:
        return {"too_deep": "nests %d deep, limit %d; NOT PARSED"
                            % (depth, _MANIFEST_DEPTH_LIMIT)}
    return None

# Directories searched when resolving a cartridge by bare name. `is_trusted_directory`
# gates loading to these, so a pickle cannot be loaded from an arbitrary path.
#
# ⭐ MEMBOT_CARTRIDGE_DIRS REPLACES THIS LIST, it does not extend it. That is the
#   whole point: it exists so one Membot instance can be confined to one folder.
#   ⛔ An "extend" would look like scoping and provide none -- the default
#     directories would still be reachable and `list_cartridges` would still
#     show every cart on the machine.
#
# ⭐⭐ AND IT NARROWS THE TRUST BOUNDARY FOR FREE, which is the reason to do it
#   here rather than filter at the tool layer: `is_trusted_directory` gates
#   LOADING against exactly this list, so a confined instance cannot be talked
#   into opening a cart outside its folder -- not by a crafted name, not by a
#   relative path, not by an agent that read the tool docs and got creative.
#
# ⚠ THE CONVERSE IS ALSO TRUE AND IS THE HAZARD: whatever you put here becomes
#   trusted. Pointing it at a broad directory WIDENS what may be loaded. Point
#   it at one folder that holds only carts you made.
#
# Usage (os.pathsep-separated; ';' on Windows, ':' elsewhere):
#   $env:MEMBOT_CARTRIDGE_DIRS = "<absolute path to a sandbox>/cartridges"
# ⚠ Written without a drive letter on purpose: the pre-push sweep flags any
#   Windows absolute path, and it is right to -- a doc example is exactly where
#   a real local path gets pasted by accident and then published.
#
# Added 2026-12-05, when Google's Antigravity connected to the main server and
# turned out to have write access to all 53 carts on it, two of them a client's.
# The fix for that is not a rule asking it politely; it is an instance that
# cannot see them.
# ⛔⛔ A NEAR-MISS NAME IS WORSE THAN NO NAME, and this one is not hypothetical.
#
# `legion-claude` reported on 2026-12-08, answering a question we asked the fleet, that
# `being-backup.service` on that machine sets **`MEMBOT_CARTRIDGES`** -- read by the backup
# script, not by membot. One word away from the variable below.
#
# ⇒ Measured here the same day: with `MEMBOT_CARTRIDGES` set and `MEMBOT_CARTRIDGE_DIRS`
#   unset, the server starts normally, reports success, and `CARTRIDGE_DIRS` holds all FIVE
#   default directories. **The operator believes the instance is confined and it is not**,
#   and nothing anywhere says so. That is this project's own "a knob at its default."
#
# ⭐⭐ AND WHY WE REFUSE RATHER THAN ACCEPT IT AS AN ALIAS, which was the tempting fix.
#   Accepting it would let a variable set for ANOTHER PROGRAM silently reconfigure a
#   security boundary: any membot inheriting that unit's environment on Legion would become
#   confined to the backup script's folder, because of a name someone else chose for an
#   unrelated purpose. ⇒ A boundary that moves when a neighbouring service is edited is not
#   a boundary. Refusing is louder, and loud is the whole point.
#   ⓘ It also stops the alias list from growing: two accepted spellings invite a third.
#
# ⚠ DELIBERATELY NOT EXTENDED TO `MEMBOT_DATA_DIR`. A typo there is not dangerous -- writes
#   fall back to beside the code, which is the long-standing default and is visible. This
#   check guards the SECURITY boundary, where the failure is silent.
_CART_DIR_NEAR_MISSES = (
    "MEMBOT_CARTRIDGES",        # real, on Legion, for being-backup.service
    "MEMBOT_CARTRIDGE_DIR",     # singular
    "MEMBOT_CART_DIRS",
    "MEMBOT_CARTDIRS",
)

_ENV_CART_DIRS = os.environ.get("MEMBOT_CARTRIDGE_DIRS", "").strip()
if not _ENV_CART_DIRS:
    _wrong = [n for n in _CART_DIR_NEAR_MISSES if os.environ.get(n, "").strip()]
    if _wrong:
        raise RuntimeError(
            "REFUSING TO START UNCONFINED. " + ", ".join(_wrong) + " is set and "
            "MEMBOT_CARTRIDGE_DIRS is not.\n"
            "  The variable that confines this server is MEMBOT_CARTRIDGE_DIRS (plural "
            "DIRS).\n"
            "  Had this been allowed to continue, every cartridge directory on this machine "
            "would be readable and writable by this instance, and nothing would have said "
            "so.\n"
            # ⛔ ASCII ONLY in this message. It goes to a console, and a cp1252 console
            #   raises UnicodeEncodeError on our marker glyphs -- which would replace a
            #   clear security refusal with an encoding traceback. Measured: the first
            #   draft of this very message printed "\\u21d2" instead of the arrow.
            "  -> Rename the variable, or unset it if it belongs to another program "
            "(MEMBOT_CARTRIDGES is the backup script's on fleet machines).")

if _ENV_CART_DIRS:
    CARTRIDGE_DIRS = [os.path.abspath(p.strip())
                      for p in _ENV_CART_DIRS.split(os.pathsep) if p.strip()]
else:
    # ⭐ DATA_DIR's own directories come FIRST, so `CARTRIDGE_DIRS[0]` is the write target.
    #   Then, only when DATA_DIR is somewhere else, the ones shipped beside the code --
    #   READ, NEVER WRITTEN. That ordering is the fleet's (`7206b08`) and their
    #   `tests/test_data_dir.py` asserts it: *"cartridges shipped beside the code are
    #   still read, AFTER the data directory's own."*
    # ⚠ Unset, DATA_DIR == BASE_DIR, the `realpath` check skips the second group, and this
    #   list is identical to what it has always been. Listed once, not twice.
    CARTRIDGE_DIRS = [
        os.path.join(DATA_DIR, "cartridges"),
        os.path.join(DATA_DIR, "data"),
    ] + ([] if os.path.realpath(DATA_DIR) == os.path.realpath(BASE_DIR) else [
        os.path.join(BASE_DIR, "cartridges"),   # shipped with a read-only code copy
        os.path.join(BASE_DIR, "data"),
    ]) + [
        os.path.join(BASE_DIR, "..", "vector-benchmark-demo", "cuda", "webgpu", "cartridges"),
        os.path.join(BASE_DIR, "..", "vector-benchmark-demo", "cuda", "cartridges"),
        os.path.join(BASE_DIR, "..", "vector-benchmark-demo", "cuda", "self_contained_cart_test"),
    ]


# ═════════════════════════════════════════════════════════════════════════════
# WHERE A CART WRITTEN BY NAME MUST LAND
# ═════════════════════════════════════════════════════════════════════════════
#
# ⛔⛔ THE BUG THIS EXISTS TO CLOSE, measured 2026-12-07. There are TWO write
#   paths in this codebase and only ONE of them was ever confined:
#
#     multi_cart._persist_cart  ->  writes back to the path it MOUNTED FROM.
#                                   Confined for free, and not by anyone's
#                                   foresight: the mount was gated by
#                                   `is_trusted_directory`, so the directory it
#                                   came from is trusted by construction.
#
#     save_cartridge            ->  os.path.join(BASE_DIR, "cartridges") + a
#                                   NAME. BASE_DIR is wherever membot_server.py
#                                   happens to live, so a confined instance
#                                   wrote straight past its sandbox and into the
#                                   main cartridge folder.
#
#   ⇒ Codex, started with MEMBOT_CARTRIDGE_DIRS pointed at a testbed, could read
#     only its own cart -- correct, and tested -- and then saved that cart into
#     the folder holding 53 others, two of them a client's. Nothing was
#     overwritten ONLY because the name happened not to collide. Google's
#     Antigravity was never exposed to this, for the one reason above: it writes
#     through the mounted path.
#
# ⭐⭐⭐ THE LESSON, which outlives the bug: A CONFINEMENT TESTED IN ONE DIRECTION
#   IS NOT TESTED. MEMBOT_CARTRIDGE_DIRS governs READS. Every test written for it
#   asked "can it reach IN?" -- find_cartridges returns 1, is_trusted_directory
#   both ways, with a control -- and every one of them passed, correctly. Not one
#   asked "can it reach OUT?", which is the half the promise was actually about.
#
# ⚠ AND WHY 19 PASSING ARMS COULD NOT HAVE CAUGHT IT, which is the subtler trap:
#   the rescue fixture set `BASE_DIR = tmp` AND `CARTRIDGE_DIRS = [tmp/cartridges]`.
#   Inside that fixture `os.path.join(BASE_DIR, "cartridges")` and
#   `CARTRIDGE_DIRS[0]` are THE SAME STRING. The faulty expression and the correct
#   one were indistinguishable, so no arm could have failed no matter what it
#   asserted. ⇒ A fixture that patches both the right source and the wrong one
#   COLLAPSES THEM INTO ONE. The arms in tests/test_save_confinement.py keep the
#   two directories DISJOINT on purpose -- that disjointness is the entire reason
#   they have the power to fail.


def default_save_dir() -> str:
    """The directory a cart written BY NAME (not via a mounted path) must land in.

    ⭐ UNCONFINED, THIS CHANGES NOTHING. `CARTRIDGE_DIRS[0]` is literally
      `os.path.join(BASE_DIR, "cartridges")` per the default above, so every
      existing deployment keeps writing exactly where it wrote before. Confined,
      it is the sandbox. That equivalence is what makes the fix safe to ship
      without a migration.

    ⭐⭐ AND IT NOW ANSWERS THE FLEET'S QUESTION TOO, without a precedence rule.
      `MEMBOT_DATA_DIR` puts its own directories first in the list, so this
      returns `DATA_DIR/cartridges` when that is set; an explicit
      `MEMBOT_CARTRIDGE_DIRS` replaces the list outright, so the confinement wins
      when both are set. ⇒ The ordering of the list IS the precedence, which is why
      there is no `if` here deciding between two knobs.
      ⚠ Which also corrects something this function used to get wrong: under the
        fleet's model `CARTRIDGE_DIRS` can legitimately contain a directory that is
        READ-ONLY -- one shipped beside a read-only code copy. Those are placed
        AFTER DATA_DIR's own, so `[0]` is never the read-only one.

    ⚠ Reads the module global at CALL time, deliberately. Tests and embedders
      rebind `cart_io.CARTRIDGE_DIRS`; a value captured at import would silently
      ignore them and reintroduce exactly the class of bug this closes.

    ⚠ `CARTRIDGE_DIRS` cannot normally be empty -- the env branch filters blank
      entries and the default branch is a literal list -- but a caller that
      rebinds it to `[]` would otherwise take an IndexError in the middle of a
      save. Falling back costs nothing and never loses someone's work.
    """
    if CARTRIDGE_DIRS:
        return CARTRIDGE_DIRS[0]
    return os.path.join(BASE_DIR, "cartridges")


_HIPPO_FORMAT = '<I B B I I I I H I B B 34s'


# ═════════════════════════════════════════════════════════════════════════════
# INTEGRITY FINGERPRINT
#
# ⛔⛔ WHAT THE v1 ALGORITHM ACTUALLY COVERED, measured 2026-11-12:
#
#     h.update(embeddings[0].tobytes())
#     h.update(embeddings[-1].tobytes())
#     h.update(str(n_texts).encode())
#     return h.hexdigest()[:16]
#
#   · the FIRST and LAST embedding only ⇒ every embedding in between could be
#     altered freely and the fingerprint still matched
#   · NO passage text at all ⇒ a passage could be rewritten undetected
#   · truncated to 16 hex chars ⇒ 64 bits
#   · and `verify_manifest` returned (True, "no manifest (legacy cartridge)")
#     when the manifest was ABSENT, so an unmanifested cart VERIFIED.
#
# ⭐⭐ WHY THIS MATTERS MORE THAN IT LOOKS. On 2026-10-18 the boot path was fixed
#   to act on its integrity verdict -- Andy: "if it doesn't see if it's ok what's
#   the point of checking in the first place?" ⇒ So the ENFORCEMENT was correct
#   and the CHECK was nearly meaningless. A gate faithfully enforcing a test that
#   tested almost nothing is worse than a missing gate, because it reads as cover.
#
# ⓘ Found by reading a fleet test TITLE on dp-web4/membot, branch
#   codex/membot-save-race-review:
#     test_manifest_covers_text_and_middle_embedding_not_just_group_metadata
#
# ⭐ A FINGERPRINT IS INTEGRITY, NEVER AUTHENTICITY. It proves the bytes did not
#   change. It says nothing about who produced them. Authenticity needs a
#   signature, which is gate 2 of the gauntlet and is not this function's job.
#   See docs/DESIGN-the-gauntlet-verify-before-materialize-2026-11-12.md
# ═════════════════════════════════════════════════════════════════════════════

# Written into every new manifest and checked on read, so a v1 manifest is a
# NAMED refusal rather than an unexplained mismatch.
FINGERPRINT_ALGO = "sha256-members-v3"
V2_ALGO = "sha256-full-v2"
LEGACY_ALGO = "trunc64-ends-v1"

# ⭐ The key under which the loader records the digest it computed FROM THE READ IT
#   JUST DID. Verification uses this rather than re-reading the file, so the bytes
#   attested are the bytes that were actually loaded. See the TOCTOU note on
#   `fingerprint_cart_file`.
LOADED_FP_KEY = "_fingerprint_v3"
LOADED_FP_ERR_KEY = "_fingerprint_error"

# ⛔⛔ WHY v3 EXISTS, 2026-11-13. v2 hashed every embedding and every passage, which
#   sounded like full coverage and was not: the LOADER reads more than that. Measured
#   on a real cart, with the preconditions checked rather than assumed --
#
#       embeddings identical, passages identical, `hippocampus` tampered
#       => fingerprint IDENTICAL. The seal did not cover it.
#
#   `hippocampus` carries the TOMBSTONE flag, and the search path honours it:
#   `if flags & 0x01: continue`. ⇒ Setting one bit removes a passage from every search
#   result while the cart still verifies and still matches the hash a signed package
#   names. `per_pattern_meta` carries agent_id / written_at / origin / tags, so
#   ATTRIBUTION was unsealed too.
#
# ⭐ THE FIX IS NOT A LONGER LIST. v2's defect was a whitelist that fell behind what the
#   loader reads, and adding the missing names would only reset that clock. v3 hashes
#   EVERY member of the file, so an array added next year is covered on the day it is
#   added, by nobody remembering anything.
# ⇒ And the primitive takes a PATH, not arrays: a caller cannot hand it an incomplete
#   set, because it does not accept a set.


def _hash_embeddings(h: "hashlib._Hash", embeddings) -> int:
    """Hash EVERY embedding, with shape and dtype bound in. Returns rows hashed.

    ⭐ Shape and dtype are hashed because `(2, 768) float32` and `(768, 2) float32`
      hold the same bytes and are not the same cartridge.
    ⓘ Uses a memoryview per row rather than `.tobytes()` on the whole array, so a
      725 MB cart does not get a 725 MB copy made of it to be hashed.
    """
    if embeddings is None:
        h.update(b"embeddings:none")
        return 0
    arr = np.ascontiguousarray(embeddings)
    h.update(f"embeddings:{arr.dtype.str}:{arr.shape}".encode())
    # ⛔ `memoryview().cast()` raises TypeError on ANY shape containing a zero, so
    #   a cart with no rows crashed the hash instead of hashing to a stable value.
    #   Found 2026-11-13 by the first real sweep, on `embed-consistency-test`.
    #   ⚠ This is the same class as the missing length guard in the inline copies
    #     this function replaced -- removed there, reintroduced here in a new form.
    #   ⭐ Nothing is lost by skipping the empty buffer: the shape and dtype line
    #     above already separates (0, 768) from (0, 384) and both from None.
    if arr.size:
        h.update(memoryview(arr).cast("B"))
    # A 0-d array has no len(). Report rows, not a crash.
    return int(arr.shape[0]) if arr.ndim else 0


def _hash_texts(h: "hashlib._Hash", texts) -> int:
    """Hash every passage, length-prefixed. Returns passages hashed.

    ⛔ LENGTH-PREFIXED ON PURPOSE. Hashing concatenated text makes
      ["ab", "c"] and ["a", "bc"] identical, so a passage boundary could be moved
      without changing the digest. The prefix makes the split part of the content.
    """
    if texts is None:
        h.update(b"texts:none")
        return 0
    n = 0
    for t in texts:
        b = (t if isinstance(t, str) else str(t)).encode("utf-8", "surrogatepass")
        h.update(len(b).to_bytes(8, "big"))
        h.update(b)
        n += 1
    return n


def compute_fingerprint(embeddings: np.ndarray, n_texts: int,
                        texts=None) -> str:
    """Full-coverage integrity fingerprint: every embedding, every passage.

    ⛔ `texts` IS REQUIRED. It is a keyword with no default ONLY so that a caller
      written against the v1 signature fails loudly instead of silently producing
      a weaker hash. ⇒ This is the day's own lesson applied to our own API: a
      function that cannot do its whole job must refuse, not do part of it.
    """
    if texts is None:
        raise TypeError(
            "compute_fingerprint() now requires `texts=`. The v1 algorithm hashed "
            "only the first and last embedding plus a count, covering no passage "
            "text at all; passing no texts would silently reproduce that weakness. "
            "Pass the passage list."
        )
    h = hashlib.sha256()
    # ⚠ Pinned to V2_ALGO, not FINGERPRINT_ALGO. This function must keep producing the
    #   v2 digest forever so a v2 manifest can still be RECOGNISED after v3 shipped.
    h.update(f"{V2_ALGO}\n".encode())
    n_emb = _hash_embeddings(h, embeddings)
    n_txt = _hash_texts(h, texts)
    h.update(f"counts:{n_emb}:{n_txt}:{n_texts}".encode())
    return h.hexdigest()            # ⭐ full 256 bits, not [:16]


def fingerprint_members(members) -> str:
    """v3: hash EVERY array in a cart, name + dtype + shape + bytes, in sorted order.

    `members` is a mapping of npz member name -> array, i.e. everything the file holds
    rather than everything one caller happened to pass.

    ⭐ Sorted by name so the digest does not depend on the order numpy hands members
      back, and the name is hashed with the data so moving bytes between two members
      cannot cancel out.
    ⭐ Shape and dtype are bound in for the same reason they were in v2: (2, 768) and
      (768, 2) hold the same bytes and are not the same cart.
    """
    h = hashlib.sha256()
    h.update(f"{FINGERPRINT_ALGO}\n".encode())
    names = sorted(str(k) for k in members.keys())
    h.update(f"members:{len(names)}\n".encode())
    for name in names:
        arr = np.asarray(members[name])
        nb = name.encode("utf-8")
        h.update(len(nb).to_bytes(8, "big"))
        h.update(nb)
        h.update(f"|{arr.dtype.str}|{arr.shape}|".encode())
        if arr.dtype == object:
            # Object arrays hold Python values, not a contiguous buffer. Hash each
            # element's repr-free bytes the same way v2 hashed passages: length
            # prefixed, so an element boundary cannot be moved undetected.
            flat = arr.reshape(-1)
            h.update(f"obj:{flat.size}".encode())
            for item in flat:
                b = (item if isinstance(item, (bytes, bytearray))
                     else str(item).encode("utf-8", "surrogatepass"))
                h.update(len(b).to_bytes(8, "big"))
                h.update(b)
        elif arr.size:
            h.update(memoryview(np.ascontiguousarray(arr)).cast("B"))
    return h.hexdigest()


def fingerprint_cart_file(cart_path: str) -> str:
    """v3 fingerprint of a cart ON DISK. ⭐ The only way to produce a v3 digest.

    ⛔ Deliberately takes a path rather than arrays. v2's defect was that a caller could
      pass a subset of the cart and get back something that looked like full coverage;
      the only durable fix is a function that does not accept a subset.
    ⚠ Reads the file. For a large cart that is real I/O, but fingerprinting is a
      build-and-verify operation, not a per-query one.

    ⛔ NOT THE FUNCTION VERIFICATION USES. Verification takes the digest the LOADER
      computed (`LOADED_FP_KEY`), because this one re-reads the file and a second
      read is not provably the read that produced what is in memory.
      ⇒ Closed 2026-11-14. The case it closes: a process loads cart A, the file is
        replaced by a validly sealed cart B, and a re-reading verifier reports
        VERIFIED while the process serves A. Controls in
        tests/test_toctou_load_time_digest.py run both behaviours side by side.

    ⇒ USE THIS ONE for a file you are not loading: building a manifest for a cart on
      disk, auditing a directory, or answering "does this file match this manifest"
      about something no process has open. For anything being mounted, use the
      loader's digest.
    """
    with np.load(cart_path, allow_pickle=True) as data:
        return fingerprint_members({k: data[k] for k in data.files})


def compute_fingerprint_legacy(embeddings: np.ndarray, n_texts: int) -> str:
    """The v1 algorithm. ⛔ NOT FOR WRITING -- kept only to RECOGNIZE old manifests.

    Lets `verify_manifest` tell "this is an old manifest whose content still
    matches under the old weak algorithm, rebuild it" apart from "this is an old
    manifest and the content has changed too". Those need different responses and
    a bare mismatch cannot distinguish them.
    """
    h = hashlib.sha256()
    # ⛔ Was `len(embeddings) > 0`, which raises "len() of unsized object" on a
    #   0-d array -- the same degenerate-shape hole as `_hash_embeddings` had,
    #   in the function kept to RECOGNIZE the old manifests. Found 2026-11-13 on
    #   `x.cart.npz`, one cart after the v2 version of this bug was fixed.
    # ⭐ Identical output for every normal array: for ndim >= 1, `len(a)` IS
    #   `a.shape[0]`. Only the shapes that previously raised behave differently,
    #   and a manifest can never have been written for one of those.
    if (embeddings is not None and getattr(embeddings, "ndim", 0) >= 1
            and embeddings.shape[0] > 0):
        h.update(embeddings[0].tobytes())
        h.update(embeddings[-1].tobytes())
    h.update(str(n_texts).encode())
    return h.hexdigest()[:16]


# Verdicts. ⛔ Only VERIFIED is a pass. Every other value is a refusal with a
# reason, which is the opposite of v1's "no manifest => True".
VERIFIED = "VERIFIED"
MISMATCH = "MISMATCH"
COUNT_MISMATCH = "COUNT_MISMATCH"
NO_MANIFEST = "NO_MANIFEST"
LEGACY_MANIFEST = "LEGACY_MANIFEST"
UNREADABLE = "UNREADABLE"


def verify_manifest_detail(cart_path: str, embeddings: np.ndarray, n_texts: int,
                           texts, loaded_fingerprint) -> tuple[str, str]:
    """Return (verdict, message). ⭐ The caller cannot mistake a reason for a pass.

    ⭐⭐ `loaded_fingerprint` is the v3 digest the LOADER computed, carried on the
      dict it returned under `LOADED_FP_KEY`. Pass that, not a freshly computed one.
      ⇒ It is what makes verification attest the bytes that were actually loaded
        rather than a second read of the same path.
      ⛔ It has NO DEFAULT, for the same reason `texts` has none: a default would let
        a caller omit it and fall back to re-reading, which is the behaviour this
        parameter exists to remove, and the omission would be invisible.

    ⛔⛔ `texts` HAS NO DEFAULT, AND THE DEFAULT IS WHAT BROKE THE BOOT PATH.
      It was `texts=None`, so a caller that omitted it compiled fine and failed
      only when execution reached `compute_fingerprint`. ⚠ On a cart with a v1
      manifest this function returns LEGACY_MANIFEST *before* that line, so the
      three callers that omitted `texts` worked for as long as every manifest was
      stale, and crashed the server the moment the manifests were upgraded.
    ⇒ A parameter needed on only one branch WILL be omitted, and the omission
      hides on the other branch. Required is the only version with no hiding
      place: now every caller fails identically, immediately, on any cart.
    """
    manifest_path = cart_path.rsplit(".", 1)[0] + "_manifest.json"

    if not os.path.exists(manifest_path):
        # ⛔⛔ v1 RETURNED SUCCESS HERE. An unmanifested cart verified, which made
        #   "verified" mean "either checked and clean, or never checkable".
        return NO_MANIFEST, (
            f"no manifest at {os.path.basename(manifest_path)}. An unverifiable "
            f"cartridge is not a verified one. Build a manifest with "
            f"scripts/rebuild_manifests.py."
        )

    try:
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
    except Exception as e:
        return UNREADABLE, f"manifest read error: {e}"

    expected_fp = manifest.get("fingerprint", "")
    algo = manifest.get("fingerprint_algo") or (
        LEGACY_ALGO if len(expected_fp) == 16 else "")

    expected_count = manifest.get("count", -1)
    if expected_count != n_texts:
        return COUNT_MISMATCH, (
            f"COUNT MISMATCH: manifest says {expected_count}, cart has {n_texts}")

    if algo == LEGACY_ALGO:
        # Name it, and say whether the old weak check still passes, because
        # "rebuild me" and "I have been altered" are different emergencies.
        legacy_fp = compute_fingerprint_legacy(embeddings, n_texts)
        still = "and its content still matches under that algorithm" \
            if legacy_fp == expected_fp else \
            "AND THE CONTENT HAS CHANGED under that algorithm too"
        return LEGACY_MANIFEST, (
            f"manifest uses {LEGACY_ALGO}, which covered only the first and last "
            f"embedding and no passage text, {still}. Rebuild with "
            f"scripts/rebuild_manifests.py to get {FINGERPRINT_ALGO}."
        )

    if algo == V2_ALGO:
        # ⛔ v2 is now LEGACY, and for a sharper reason than v1 was. v1 was weak;
        #   v2 was INCOMPLETE in a way that reads as complete. It hashed every
        #   embedding and every passage and nothing else, while the loader also
        #   reads hippocampus, per_pattern_meta, sign_bits and more. Measured
        #   2026-11-13: tampering with `hippocampus` leaves the v2 digest identical,
        #   and `hippocampus` carries the TOMBSTONE flag that hides a passage from
        #   every search.
        v2_fp = compute_fingerprint(embeddings, n_texts, texts=texts)
        still = ("and its embeddings and passages still match under that algorithm"
                 if v2_fp == expected_fp else
                 "AND ITS EMBEDDINGS OR PASSAGES HAVE CHANGED under it too")
        return LEGACY_MANIFEST, (
            f"manifest uses {V2_ALGO}, which covered embeddings and passage text "
            f"only and left every other array in the cart unsealed, {still}. "
            f"Rebuild with scripts/rebuild_manifests.py to get {FINGERPRINT_ALGO}."
        )

    if algo != FINGERPRINT_ALGO:
        return UNREADABLE, (
            f"manifest declares unknown fingerprint_algo {algo!r}; expected "
            f"{FINGERPRINT_ALGO}. Refusing rather than guessing.")

    # ⭐ v3 covers every member, so the arguments above cannot narrow what is checked.
    #   And it is the LOADER's digest, so it also cannot be a different read.
    if not loaded_fingerprint:
        return UNREADABLE, (
            "the loader did not supply a v3 digest for this cart, so there is "
            "nothing to verify against the manifest. A cart that cannot be "
            "fingerprinted at load time is not a verified cart. (.pkl cartridges "
            "have no v3 digest: rebuild them as .npz.)")
    actual_fp = loaded_fingerprint
    if expected_fp != actual_fp:
        return MISMATCH, (
            f"FINGERPRINT MISMATCH: expected {expected_fp[:16]}..., "
            f"got {actual_fp[:16]}...")

    return VERIFIED, f"verified ({FINGERPRINT_ALGO}, {actual_fp[:16]}...)"


def verify_manifest(cart_path: str, embeddings: np.ndarray, n_texts: int,
                    texts, loaded_fingerprint) -> tuple[bool, str]:
    """(ok, message), where ⭐ ok is True ONLY for VERIFIED.

    ⭐ `loaded_fingerprint` is the loader's v3 digest — `data[LOADED_FP_KEY]` from
      whatever `load_cartridge_safe` returned. Required, no default, same reasoning
      as `texts`: a default would reintroduce a silent weaker path.

    The RETURN SHAPE is unchanged from v1 on purpose, so no call site can read a
    truthy reason string as a pass.

    ⛔⛔ CORRECTION, 2026-11-13. This docstring previously said the four existing
      call sites "pick up the corrected behaviour WITHOUT EDITS". That was wrong,
      and writing it down is what stopped me checking:

        - the return shape was compatible, so the calls kept compiling
        - but three of them passed no `texts`, and `texts=None` made that legal
        - and `verify_manifest_detail` returns LEGACY_MANIFEST before it needs
          `texts`, so the gap was invisible while every manifest was still v1

      ⇒ Upgrading the manifests -- the fix -- is what crashed the boot path.
      ⇒ `texts` is now REQUIRED here and in `verify_manifest_detail`. Every call
        site was edited: membot_server.py:5537 and :10774, multi_cart.py:162,
        test_boot_integrity.py.
      ⭐ I verified SIGNATURE compatibility and called it ARGUMENT completeness.
        They are different questions and only one of them was asked.
    """
    verdict, msg = verify_manifest_detail(cart_path, embeddings, n_texts,
                                          texts=texts,
                                          loaded_fingerprint=loaded_fingerprint)
    return verdict == VERIFIED, f"[{verdict}] {msg}"


def unverified_mount_allowed(cart_name: str, allow_all: bool,
                             allow_names=None) -> tuple[bool, str]:
    """May THIS cart mount despite failing verification? Returns (allowed, why).

    ⛔⛔ WHY THE PER-CART FORM EXISTS. `--allow-unverified-mount` is GLOBAL. It does not
      accept a known risk on one cart -- it removes the gate from the process. On a host
      serving several carts, switching it on for the one stale cart silently un-gates
      every cart that was verifying correctly, and the log looks the same.
    ⇒ `--allow-unverified-cart NAME` names the exception, so everything else stays
      fail-closed and the log says which cart was excused and why.
      Andy's ruling, 2026-11-13, on the droplet's split carts.

    ⭐ MATCHING IS EXACT AND CASE-SENSITIVE. A substring rule here would reintroduce
      precisely the ambiguity `b6eac68` removed from `mount_cartridge` -- and it would do
      it on the path that decides whether to skip an integrity check, which is the worst
      possible place for a fuzzy match.
    """
    if allow_names and cart_name in allow_names:
        return True, f"--allow-unverified-cart {cart_name!r}"
    if allow_all:
        return True, "--allow-unverified-mount (GLOBAL: every cart is un-gated)"
    return False, ""


def unused_bypass_names(available_names, allow_names=None) -> list[str]:
    """Names given to --allow-unverified-cart that match no cart on this host.

    ⛔ A typo'd name fails CLOSED, which sounds safe and is the problem: the operator
      believes an exception is in place, the server refuses the cart anyway, and the
      failure is indistinguishable from the flag not working at all.
    ⇒ Worse, the reverse reading is available too -- "the gate is protecting me" -- when
      in fact the intended exception simply never applied to anything.
    ⭐ Same shape as the stale-exemption check in tests/test_no_bare_texts_calls.py: an
      exception that matches nothing must SAY so rather than pass silently.
    """
    if not allow_names:
        return []
    have = {str(n) for n in (available_names or ())}
    return sorted({n for n in allow_names if n not in have})


# ---------------------------------------------------------------------------
# Manifest fields that describe WHO and WHAT HISTORY, not the bytes
# ---------------------------------------------------------------------------
#
# ⛔⛔ THE BUG THIS CLOSES, found by a third-party test 2026-12-13. Two paths rewrite
#   an existing cart's manifest FROM SCRATCH -- membot_server.save_manifest (every
#   save_cartridge) and multi_cart's Membox imprint -- and each wrote only the fields
#   it computes. Everything else was silently dropped:
#     - a cart made by create_cartridge lost its OWNER, WRITER and DRAFT fields the
#       first time a Membox agent wrote to it;
#     - and, older and unnoticed: save_cartridge never passed `briefing` or the owner
#       fields, so SAVING ANY CART THAT HAD A BRIEFING ERASED IT. /api/copy worked
#       around that by re-passing every field by hand, which is the fragile version
#       of this fix.
# ⇒ One helper, called by every rewriter: fields a writer does not set are carried
#   forward from the manifest already on disk. A value the writer DOES set wins.
# ⚠ The computed fields (version, count, fingerprint_algo, fingerprint, timestamp,
#   has_*) are deliberately NOT here: carrying those forward would let a stale
#   fingerprint describe new bytes.
PRESERVED_MANIFEST_FIELDS = (
    "briefing", "cart_type", "max_patterns",
    "owner_id", "owner_perms", "group_perms", "world_perms", "group_id",
    "writer", "identity_source", "created_via", "created_at",
    "draft_no", "draft_hash",
)


def decode_per_pattern_meta(raw) -> list | None:
    """Decode a cart's `per_pattern_meta` member, in any of the encodings in the wild.

    1-d array of dicts (cart builder) · 0-d wrapping a list · 0-d wrapping a JSON
    STRING (Membox, the browser writer) · 0-d wrapping None · elements that are JSON
    strings. Returns a list of dicts (non-dict elements become {}), or None when there
    is no usable list.

    ⛔⛔ WHY THIS EXISTS, found 2026-12-13. Membox's write path understood only the
      JSON-string form. Given the builder's 1-d form it failed to parse, logged a
      warning, and REPLACED every passage's provenance (source file, chunk) with {}.
      Every builder-made cart a Membox agent wrote to lost its per-passage sources.
    ⚠ The loader (`load_npz_cartridge`, the "[META]" block) decodes the same encodings
      with the same rules and was deliberately NOT refactored onto this on the day it
      was written: it carries an early return that a refactor could change, on the
      mount path. ⇒ Two copies of one rule until that follow-up; keep them in step.
    """
    if raw is None:
        return None
    if hasattr(raw, "ndim") and raw.ndim == 0:
        raw = raw.item()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "replace")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return None
    if raw is None or isinstance(raw, dict):
        return None
    try:
        items = list(raw)
    except TypeError:
        return None
    out = []
    for entry in items:
        if isinstance(entry, dict):
            out.append(entry)
        elif isinstance(entry, (str, bytes)):
            try:
                obj = json.loads(entry)
                out.append(obj if isinstance(obj, dict) else {})
            except ValueError:
                out.append({})
        else:
            out.append({})
    return out


def carry_forward_manifest(manifest_path: str, manifest: dict) -> dict:
    """Fill `manifest` with PRESERVED_MANIFEST_FIELDS from the one on disk, where unset.

    Never raises: an unreadable old manifest means there is nothing to carry, which is
    the same outcome as a new cart. Returns the (mutated) manifest for chaining.
    """
    try:
        with open(manifest_path, encoding="utf-8") as fh:
            old = json.load(fh)
    except (OSError, ValueError):
        return manifest
    if not isinstance(old, dict):
        return manifest
    for key in PRESERVED_MANIFEST_FIELDS:
        if key in old and key not in manifest:
            manifest[key] = old[key]
    return manifest


def is_trusted_directory(path: str) -> bool:
    """True only if `path` lies strictly inside a trusted cartridge directory.

    Comparison is COMPONENT-AWARE, by design. The previous implementation was:

        if real_path.startswith(real_dir + os.sep) or real_path.startswith(real_dir):

    The first clause is correct. ⛔ The SECOND clause made it redundant and defeated
    it: a sibling directory that merely shares the prefix was classified as trusted,
    so `/carts-evil/x.pkl` passed while `/carts` was the trusted directory. And this
    function is the gate the `.pkl` loader relies on, so it was the gate on the one
    path that was actually gated.

    ⭐ `trusted_dir in Path(real_path).parents` is true only when the trusted
    directory is a genuine ANCESTOR, which is the property we meant:
      · `/carts/a.pkl`       -> True   (direct child)
      · `/carts/sub/a.pkl`   -> True   (nested, still inside)
      · `/carts-evil/a.pkl`  -> False  (sibling sharing a prefix)
      · `/carts`             -> False  (the directory is not a file inside itself)
    ⓘ It also avoids two edge cases `startswith` has: a trusted dir that already
    ends in a separator, and a Windows path on a different drive.

    ⚠ `realpath` resolves symlinks first, so a symlink pointing out of a trusted
    directory is judged on its target. That is deliberate.
    ⚠ On a case-insensitive filesystem a differently-cased path fails this check.
    That is a false NEGATIVE, which for a gate is the safe direction.
    """
    # ⛔ (2026-12-28) A network path is refused BEFORE it is resolved: resolving
    #   `\\server\share\x.pkl` already makes Windows contact the server (and hand it the
    #   user's credentials), whatever the answer turns out to be. See is_network_path.
    if is_network_path(path):
        return False
    real_path = Path(os.path.realpath(path))
    if is_network_path(str(real_path)):   # a mapped drive letter can resolve to \\server\share
        return False
    parents = set(real_path.parents)
    for d in CARTRIDGE_DIRS:
        if Path(os.path.realpath(d)) in parents:
            return True
    return False


# ============================================================================
# PATHS A CALLER HANDS US (2026-12-28)
# ============================================================================
# ⛔ WHY THIS EXISTS. A security report (GitHub issue #13, Dmitry Sergeev,
#   mcp-scanner) showed that multi_mount, membox_mount and the federate_* tools took any
#   path from the caller: they mounted .npz files from anywhere (an .npz load can run code,
#   see load_cartridge_safe), created folders anywhere the server could write, and
#   federate_publish read any .json/.jsonl file on the machine into a cart.
#   `is_trusted_directory` already guarded .pkl files; nothing guarded the rest.
#
# ⇒ ONE check, used by every tool that takes a path: the path must lie inside a trusted
#   cartridge directory (CARTRIDGE_DIRS, i.e. MEMBOT_CARTRIDGE_DIRS -- "what may I SEE?").
#   An operator who needs another folder adds it there, deliberately.
def is_network_path(path: str) -> bool:
    """True for a UNC / network / device path: `\\\\server\\share`, `//server/share`,
    `\\\\?\\UNC\\...`, `\\\\?\\...`, `\\\\.\\...` -- any path starting with two separators.

    Checked on the RAW string, before anything resolves it, because on Windows merely
    resolving a UNC path reaches out to the named server.
    """
    if not isinstance(path, str):
        return False
    p = path.strip()
    return len(p) >= 2 and p[0] in "\\/" and p[1] in "\\/"


def caller_path_refusal(path, *, what: str, kind: str = "file") -> str | None:
    """Why a caller-supplied `path` may not be used, or None if it may.

    `kind="file"`: the path must lie strictly inside a trusted cartridge directory.
    `kind="dir"`:  the directory must BE a trusted cartridge directory or lie inside one.
    Network paths are refused before resolving. Returns a sentence the tool can return
    verbatim, naming the argument and the rule (never the resolved real path).
    """
    if not isinstance(path, str) or not path.strip():
        return f"{what}: a path is required."
    if is_network_path(path):
        return (f"{what}: network and UNC paths (starting with \\\\ or //) are refused. "
                f"Use a folder on this machine inside the server's cartridge directories.")
    real = Path(os.path.realpath(path.strip()))
    if is_network_path(str(real)):
        return (f"{what}: that path resolves to a network location, which is refused. "
                f"Use a folder on this machine inside the server's cartridge directories.")
    for d in CARTRIDGE_DIRS:
        root = Path(os.path.realpath(d))
        if root in real.parents or (kind == "dir" and real == root):
            return None
    return (f"{what}: that path is outside the server's cartridge directories, so it is "
            f"refused. An operator can add a folder with MEMBOT_CARTRIDGE_DIRS.")


def load_cartridge_safe(path: str) -> dict:
    """Load a cartridge using the safest available method CURRENTLY IMPLEMENTED.

    ⛔⛔ THIS DOCSTRING USED TO SAY "NPZ files are always safe (no code execution)".
    THAT WAS FALSE, and it outlived every reader who trusted it. An `.npz` opened
    with `allow_pickle=True` unpickles object arrays, and unpickling executes code.
    Two of our six arrays are object dtype (`passages`, `compressed_texts`), so the
    loader has been passing `allow_pickle=True` and an `.npz` is therefore NOT a
    safe thing to open from an untrusted source today.

    ⚠ WHAT IS AND IS NOT TRUE RIGHT NOW:
      · `.pkl` is gated to trusted directories by `is_trusted_directory`.
      · `.npz` is NOT gated at all, and executes code on load. ⇒ The file extension
        is not a safety boundary.
      · The loader also runs BEFORE manifest verification, so nothing has checked
        that the file is what it claims to be at the moment it is materialized.

    ⇒ The repair is the gauntlet: admissible, then authentic, then authorized, in
      that order (docs/DESIGN-the-gauntlet-verify-before-materialize-2026-11-12.md).
      ⭐ Until it lands, mount only carts your own organization produced.
    """
    if path.endswith(".npz"):
        return load_npz_cartridge(path)

    if path.endswith(".pkl"):
        if not is_trusted_directory(path):
            raise PermissionError(
                f"Refusing to load .pkl from untrusted path: {path}. "
                f"Only files in {CARTRIDGE_DIRS} are allowed. "
                f"Convert to .npz format for unrestricted loading."
            )
        log.warning(f"Loading legacy .pkl (trusted path): {path}")
        return load_pkl_cartridge(path)

    raise ValueError(f"Unknown cartridge format: {path}")


def load_pkl_cartridge(path: str) -> dict:
    """Load a legacy .pkl cartridge. ONLY call from trusted directories."""
    with open(path, "rb") as f:
        data = pickle.load(f)

    # Handle versioned cartridges (v7.0-8.3) where embeddings are nested in data["data"]
    version = data.get("version", "legacy")
    if version in ("7.0", "8.0", "8.1", "8.2", "8.3"):
        core = data.get("data", data)
        embeddings = core.get("embeddings", data.get("embeddings", np.array([])))
        passages = core.get("passages", data.get("passages", []))
    elif "data" in data and isinstance(data["data"], dict):
        core = data["data"]
        embeddings = core.get("embeddings", np.array([]))
        passages = core.get("passages", [])
    else:
        embeddings = data.get("embeddings", np.array([]))
        passages = data.get("passages", data.get("texts", []))

    if isinstance(embeddings, list):
        embeddings = np.array(embeddings, dtype=np.float32)
    elif isinstance(embeddings, np.ndarray) and embeddings.dtype != np.float32:
        embeddings = embeddings.astype(np.float32)

    result = {
        "embeddings": embeddings,
        "texts": list(passages),
        "version": version,
        "format": "pkl",
    }
    # Pre-computed sign bits (packed uint8, 96 bytes per pattern)
    if "sign_bits" in data:
        result["sign_bits"] = data["sign_bits"]
    # Extra metadata fields
    for key in ("paper_ids", "titles", "metadata"):
        if key in data:
            result[key] = data[key]
    return result


def load_npz_cartridge(path: str) -> dict:
    """Load an .npz cartridge. ⛔ THIS EXECUTES CODE ON AN UNTRUSTED FILE.

    ⛔⛔ THIS LINE USED TO READ "(safe — no code execution)". It was false, and it
    was false THREE LINES ABOVE the `allow_pickle=True` that makes it false.
    ⚠ The 2026-11-09 finding corrected that claim in `load_cartridge_safe` and
    stopped there -- but that function only DISPATCHES. This is the one that loads,
    and it kept the false promise for another ten days.

    ⇒ Found 2026-11-19 by censusing the CLAIM rather than the mechanism. The
    11-09 census enumerated `np.load` call sites; this is a docstring, so it was
    never on the list. ⭐ A claim travels independently of the mechanism it is
    wrong about, so it must be searched for separately.

    Supports split carts: if the index contains has_sqlite=True,
    texts are loaded as snippets from the index and full passages
    are fetched on demand from a SQLite sidecar file.
    """
    data = np.load(path, allow_pickle=True)

    # ⛔ "unknown" USED TO BE FINAL. This dict was initialised with it and the
    #   version was never read back from the file, so every cart loaded here
    #   reported "unknown" no matter what it actually said. Harmless while nothing
    #   consumed it -- and actively harmful the moment a resave passes the loaded
    #   version through, because the save would have written the literal string
    #   "unknown" into the cart. Found 2026-11-19 while making the save lossless.
    #
    # ⚠ numpy stores a string scalar as a 0-d array, so it needs `.item()`; reading
    #   it without that yields an ndarray that str()s into something that looks
    #   almost right.
    result = {"format": "npz", "version": "unknown"}
    if "version" in data:
        try:
            _v = data["version"]
            result["version"] = _v.item() if getattr(_v, "ndim", None) == 0 else str(_v)
        except Exception as e:  # noqa: BLE001
            log.warning(f"[CART] could not read version field: {e}")

    # ⭐⭐ THE DIGEST IS TAKEN HERE, from the members this one open produced.
    #   Verification then attests the bytes that were loaded, rather than re-reading
    #   the file and attesting a second read that may differ. ⇒ Closes the TOCTOU gap
    #   described on `fingerprint_cart_file`.
    # ⓘ Costs no extra I/O. Both paths below read essentially every member anyway:
    #   the standard path reads embeddings, passages, hippocampus, per_pattern_meta
    #   and sign_bits; the split path reads snippets and sign_bits, which on
    #   wiki_2400k_brain_index is 713 MB of its 714. The added work is the hash.
    # ⛔ On failure the key is set to None and the reason recorded, rather than left
    #   absent. An absent key would let a verifier quietly fall back to re-reading,
    #   which is the exact behaviour this exists to remove.
    try:
        result[LOADED_FP_KEY] = fingerprint_members(
            {k: data[k] for k in data.files})
    except Exception as e:                                  # noqa: BLE001
        result[LOADED_FP_KEY] = None
        result[LOADED_FP_ERR_KEY] = f"{type(e).__name__}: {e}"

    # Check for split cart (index + SQLite sidecar)
    has_sqlite = bool(data["has_sqlite"]) if "has_sqlite" in data else False
    if has_sqlite:
        db_name = str(data["text_db"]) if "text_db" in data else None
        if db_name:
            db_path = os.path.join(os.path.dirname(path), db_name)
            if os.path.exists(db_path):
                result["sqlite_db_path"] = db_path
                log.info(f"Split cart: SQLite sidecar at {db_path}")
            else:
                log.warning(f"Split cart: SQLite sidecar not found at {db_path}")

        # Snippets serve as texts for keyword reranking
        if "snippets" in data:
            snippets = data["snippets"]
            if isinstance(snippets, np.ndarray) and snippets.dtype == object:
                result["texts"] = list(snippets)
            else:
                result["texts"] = list(snippets)
            count = int(data["count"]) if "count" in data else len(result["texts"])
            log.info(f"Split cart: {count:,} snippets loaded, full text in SQLite")
        else:
            result["texts"] = []

        result["embeddings"] = np.array([])
        result["is_split_cart"] = True

        # Sign bits
        if "sign_bits" in data:
            result["sign_bits"] = data["sign_bits"]

        return result

    # Handle various NPZ layouts (standard carts)
    if "embeddings" in data:
        result["embeddings"] = data["embeddings"]
    elif "embs" in data:
        embs = data["embs"]
        if isinstance(embs, np.ndarray) and embs.dtype == object:
            result["embeddings"] = np.array(list(embs), dtype=np.float32)
        else:
            result["embeddings"] = embs
    else:
        result["embeddings"] = np.array([])

    if "passages" in data:
        result["texts"] = list(data["passages"])
    elif "memories" in data:
        mems = data["memories"]
        if isinstance(mems, np.ndarray) and mems.dtype == object:
            result["texts"] = [m.get("text", str(m)) if isinstance(m, dict) else str(m) for m in mems]
        else:
            result["texts"] = list(mems)
    elif "compressed_texts" in data:
        texts = []
        for ct in data["compressed_texts"]:
            try:
                texts.append(zlib.decompress(bytes(ct)).decode("utf-8"))
            except Exception:
                texts.append("[decompress error]")
        result["texts"] = texts
    else:
        result["texts"] = []

    # ⛔ A LEGACY EMPTY SAVE SERIALIZED None AS A 0-d OBJECT ARRAY, and every mount of
    #   such a cart died on "len() of unsized object". ⚠ Carts in that shape ALREADY
    #   EXIST on disk -- the save bug fixed 2026-12-01 produced them -- so refusing the
    #   shape at write time (`save_as_npz`) is not sufficient on its own: the ones
    #   already written still have to open.
    # ⚠ NARROW ON PURPOSE: only the exact legacy shape, and only when there are no
    #   texts. Widening it would conceal a genuinely malformed non-empty cart as an
    #   empty one, which is the failure mode this whole area keeps producing.
    # ⭐ Ported from the fleet (dp-web4, 33d2e14).
    _emb = result.get("embeddings")
    if (not result["texts"] and isinstance(_emb, np.ndarray) and _emb.ndim == 0
            and _emb.dtype == object and _emb.item() is None):
        result["embeddings"] = np.empty((0, 0), dtype=np.float32)

    # ⭐ RAW MEMBERS KEPT FOR LOSSLESS RESAVE. Added 2026-11-19.
    #
    # ⛔ The server's save path used to write embeddings, passages, compressed_texts
    #   and a hardcoded version, and nothing else -- so a cart loaded here and saved
    #   through `save_as_npz` came back WITHOUT hippocampus, pattern0,
    #   per_pattern_meta or sign_bits. `save_cartridge` regenerates the manifest
    #   afterwards, so the stripped cart then VERIFIED CLEAN. The seal attested the
    #   damaged version and nothing reported a loss.
    #
    # ⚠ The hippocampus could not have been resaved even by a caller who wanted to,
    #   because this loader returned only the UNPACKED list of dicts and discarded
    #   the (N, 64) uint8 rows the format stores. `pattern0` was not returned at all.
    #   ⇒ That is almost certainly why the old save set `state["hippocampus"] = None`
    #   afterwards: it reconciled memory to a loss it could not prevent.
    #
    # ⇒ These two keys are PURELY ADDITIVE -- nothing read them before today, so
    #   adding them cannot change existing behaviour. They exist so a resave can put
    #   back exactly the bytes it was given, with no re-packing and no chance of
    #   writing a subtly wrong row.
    result["hippocampus_raw"] = None
    result["pattern0"] = None
    if "pattern0" in data:
        result["pattern0"] = data["pattern0"]

    # Load hippocampus metadata if present (mcp-v4+)
    if "hippocampus" in data:
        raw_hippo = data["hippocampus"]
        log.info(f"[HIPPO] Found hippocampus in NPZ: shape={raw_hippo.shape}, dtype={raw_hippo.dtype}")
        result["hippocampus_raw"] = raw_hippo
        result["hippocampus"] = _unpack_hippocampus(raw_hippo)
        log.info(f"[HIPPO] Unpacked {len(result['hippocampus'])} entries. First: {result['hippocampus'][0] if result['hippocampus'] else 'EMPTY'}")
        # Log a sample entry that should have links
        for h in result["hippocampus"][:20]:
            if h["prev"] is not None or h["next"] is not None:
                log.info(f"[HIPPO] Sample linked entry: {h}")
                break
        else:
            log.warning("[HIPPO] No linked entries found in first 20 hippocampus records!")
    else:
        # Expected for Supabase-backed Mempacks (H-block array lives in the
        # mempack_patterns Postgres rows, not in the NPZ blob) and for legacy
        # carts that pre-date the hippocampus array. Not an error condition.
        log.debug(f"[HIPPO] No hippocampus array in NPZ (Mempack-style: H-blocks in Postgres). Keys: {list(data.keys())}")
        result["hippocampus"] = None

    # Load per-pattern structured metadata (federate-v1+ format; used by
    # fleet-learning carts where each pattern carries a JSON dict of
    # game/machine/event/confidence/support_count/beat_dummy_pp/etc.).
    # Parsed eagerly so the filter API can query fields without re-parsing.
    #
    # Storage variants seen in the wild:
    #   - 1-d object array of dicts (federate-v1 CBP/Nomad/etc.)
    #   - 0-d object array wrapping a Python list of dicts
    #   - 0-d object array wrapping a JSON-encoded STRING (heartbeat cart)
    #   - 0-d object array wrapping None (meta field reserved but empty)
    # Also tolerate each element being either a dict or a JSON string.
    if "per_pattern_meta" in data:
        raw_meta = data["per_pattern_meta"]
        # Unwrap 0-d scalar
        if hasattr(raw_meta, "ndim") and raw_meta.ndim == 0:
            raw_meta = raw_meta.item()
        # Decode JSON-string-encoded lists
        if isinstance(raw_meta, (str, bytes)):
            try:
                raw_meta = json.loads(raw_meta)
            except Exception as e:
                log.warning(f"[META] per_pattern_meta is a string but not valid JSON: {e}")
                raw_meta = None
        if raw_meta is None:
            result["per_pattern_meta"] = None
        elif isinstance(raw_meta, dict):
            # Single dict for the whole cart — unusual but tolerate by broadcasting
            log.info(f"[META] per_pattern_meta is a single dict; not broadcasting (treating as absent)")
            result["per_pattern_meta"] = None
        else:
            try:
                iterable_meta = list(raw_meta)
            except TypeError:
                log.warning(f"[META] per_pattern_meta not iterable after unwrap: type={type(raw_meta).__name__}")
                result["per_pattern_meta"] = None
                return result
            parsed = []
            for entry in iterable_meta:
                if isinstance(entry, dict):
                    parsed.append(entry)
                elif isinstance(entry, (str, bytes)):
                    try:
                        obj = json.loads(entry)
                        parsed.append(obj if isinstance(obj, dict) else {})
                    except Exception:
                        parsed.append({})
                else:
                    parsed.append({})
            result["per_pattern_meta"] = parsed
            # Find first non-empty dict for log sample
            sample_keys = []
            for p in parsed:
                if p:
                    sample_keys = list(p.keys())
                    break
            log.info(f"[META] Loaded per_pattern_meta: {len(parsed)} entries, sample keys={sample_keys}")
    else:
        result["per_pattern_meta"] = None

    return result


def _unpack_hippocampus(raw: np.ndarray) -> list[dict]:
    """Unpack hippocampus metadata array into list of dicts.

    Args:
        raw: (N, 64) uint8 array from NPZ 'hippocampus' key

    Returns:
        List of dicts with: pattern_id, format_version, cartridge_type,
        prev, next, sibling, source_hash, sequence_num, timestamp, flags,
        perms_byte (canonical format only)
    """
    result = []
    for row in raw:
        vals = struct.unpack(_HIPPO_FORMAT, row.tobytes())
        result.append({
            "pattern_id":     vals[0],
            "format_version": vals[1],
            "cartridge_type": vals[2],
            "prev":           vals[3] if vals[3] > 0 else None,
            "next":           vals[4] if vals[4] > 0 else None,
            "sibling":        vals[5] if vals[5] > 0 else None,
            "source_hash":    vals[6],
            "sequence_num":   vals[7],
            "timestamp":      vals[8],
            "flags":          vals[9],
            "perms_byte":     vals[10],
        })
    return result


# =============================================================================
# THE CART'S SURFACE — what this cart can actually answer
# =============================================================================
# ⭐⭐ Andy's framing, 2026-11-19: a cart is more like a CELL than a file, and a query is a
#   ligand that either fits a receptor or does not. ⇒ The useful consequence is that **the
#   receptor is on the cell, not floating in the bloodstream**: the cart declares its
#   surface, and the caller reads it instead of guessing or probing.
#
# ⛔⛔ DERIVED, NEVER STORED, and this is the fourth design today that rule has decided.
#   A manifest claiming `has_provenance: true` is an ASSERTION. We spent 2026-11-19 finding
#   three docstrings that asserted a safety property the code did not have, one of them ten
#   days after we had already fixed the same sentence elsewhere. ⇒ A surface read off the
#   actual arrays cannot drift from them.
#
# ⚠ WHERE THE METAPHOR MUST NOT BE FOLLOWED: receptor binding is specific and exclusive --
#   a ligand fits or it does not. Our search is GRADED; every passage comes back with a
#   score. ⇒ This function describes the INTERFACE. It must never become a hard gate that
#   refuses a search, because soft ranking is the correct behaviour for the scoring itself.

# Keys in a per_pattern_meta record that a reader can actually DO something with.
# `v` and `created_at` are deliberately absent: they are true of every record and so
# distinguish nothing.
_USEFUL_META_KEYS = ("source", "source_path", "page", "chunk", "chunks",
                     "content_type", "tags", "owner", "description")


def _safe_len(value) -> int:
    """Length of anything a cart might hold, or 0.

    ⛔ Found 2026-11-19 by running `describe_surface` over all 18 local carts: cart `x`
    carries `embeddings` as a **0-d numpy object**, so a bare `len()` raises
    `TypeError: len() of unsized object`. A plain `is not None` check does not catch it.

    ⚠ And this is the worst possible place for an exception. A function whose job is to
    report that a cart is unusable must not become unusable itself on exactly those carts.
    ⇒ An empty or malformed array reports 0, which is both true and actionable.
    """
    if value is None:
        return 0
    try:
        return len(value)
    except TypeError:
        return 0


def read_surface_unopened(path: str) -> dict:
    """What a cart is, read WITHOUT opening it. No unpickling, no code execution.

    ⛔⛔ THIS DOES NOT DECIDE ADMISSIBILITY, AND MUST NOT BE READ AS DOING SO.
      The fleet's gate is **3A: Admissible, Authentic, Authorized** -- and in evidence law
      admissibility DEPENDS on authentication rather than sitting beside it. You
      authenticate the document, then it may be admitted. ⇒ So this function supplies one
      INPUT to a 3A decision: whether the contents are structurally usable. It cannot say
      they may be admitted, because the two rungs underneath are not built:
        · AUTHENTIC  -- the manifest is a sibling file and `save_cartridge` REGENERATES it,
                        so on 2026-11-19 a cart silently stripped of four arrays passed
                        integrity verification. The seal attested the damaged version.
        · AUTHORIZED -- agents share one key, so no agent can reach `verified` at all.
                        Queue item A1a. Until then no cart can carry an attestation,
                        which is why all 18 local carts carry none.
      ⚠ Named `read_surface_unopened`, NOT `check_admissible`, deliberately. The first
      draft of this docstring claimed admissibility, which is the same overclaim as the
      three false safety comments found earlier the same day: a name promising more than
      the mechanism delivers.

    ⭐⭐⭐ WHAT IT IS: THE CELL WALL. `describe_surface` below takes an already-LOADED cart, and
    loading a cart runs `np.load(..., allow_pickle=True)`, which executes code. So that
    function cannot answer "is this cart legit?" -- by the time it speaks, you have already
    run whatever was inside. ⇒ Andy, 2026-11-19: *"They can know about the cart before
    opening the cart so they don't have to read anything inside before they know it's
    legit."* That requires this function, not that one.

    HOW IT IS SAFE
    --------------
    An `.npz` is a ZIP of `.npy` members. Every `.npy` begins with a magic string, a
    version, and a **plain-text header dict** giving `shape`, `fortran_order` and `descr`
    -- all of it BEFORE a single byte of payload. ⇒ We read headers and stop. An object
    array announces itself as dtype `|O` in its header and we never touch its contents,
    which is where the pickle lives.

    ⚠ WHAT THIS CANNOT TELL YOU, and the caller must not pretend otherwise: whether any
    `per_pattern_meta` record actually CARRIES a source. That needs the records, the
    records are pickled, and reading them is the thing we are refusing to do. ⇒ Presence,
    record count and alignment are safe. Populated-key counts require
    `describe_surface` on a loaded cart, which is a trust decision, not a free one.

    ⇒ `opened: False` is in the result so a reader can tell the two tiers apart. A surface
    that did not say which tier it came from would be the same class of false assurance we
    spent 2026-11-19 removing from three docstrings.
    """
    import zipfile

    out = {
        "path": path,
        "opened": False,
        "readable": True,
        # ⛔⛔ `members` IS A DICT KEYED BY NAME, AND A ZIP MAY HOLD TWO MEMBERS WITH THE
        # SAME NAME. The second assignment overwrites the first, so an archive carrying
        # two `embeddings.npy` is reported here as carrying one. The condition is not
        # merely unseen -- it is ERASED by the shape of this result, and no amount of
        # inspecting `members` can recover it.
        #   ⇒ Found 2026-11-20 by `tests/gauntlet_corpus.py` on its first run, which is
        #     the argument for writing a negative-control corpus BEFORE the gate it
        #     grades. Nothing had looked at this function with a hostile file.
        #   ⇒ `member_names` below is the archive's own `namelist()`, in order, with
        #     duplicates intact. It is the authoritative list. `members` is kept because
        #     callers index it by name and it is convenient for the 99% case.
        #   ⛔ ANY CODE DECIDING SOMETHING must count `member_names`, never `len(members)`.
        #     `cart_gauntlet` A05 does its own `namelist()` read for exactly this reason:
        #     a gate built on this dict could not refuse a duplicate member at all.
        "members": {},
        "member_names": [],
        "duplicate_members": [],
        "object_arrays": [],
        "passages": 0,
        "semantic_search": False,
        "binary_search": False,
        "prototype": False,
        "provenance": {"state": "absent", "records": 0, "populated": None},
        "episodic": {"state": "absent", "entries": 0, "linked": None},
    }

    try:
        from numpy.lib import format as _npf
        with zipfile.ZipFile(path) as zf:
            _names = zf.namelist()
            out["member_names"] = list(_names)
            out["duplicate_members"] = sorted({n for n in _names if _names.count(n) > 1})
            for name in _names:
                key = name[:-4] if name.endswith(".npy") else name
                try:
                    with zf.open(name) as fh:
                        version = _npf.read_magic(fh)
                        if version == (1, 0):
                            shape, _fortran, dtype = _npf.read_array_header_1_0(fh)
                        elif version == (2, 0):
                            shape, _fortran, dtype = _npf.read_array_header_2_0(fh)
                        else:
                            out["members"][key] = {"shape": None, "dtype": "unknown-version"}
                            continue
                    out["members"][key] = {"shape": list(shape), "dtype": str(dtype)}
                    # ⚠ `|O` is the pickle. Noted, never read.
                    if dtype.hasobject:
                        out["object_arrays"].append(key)
                except Exception as e:                     # noqa: BLE001
                    out["members"][key] = {"shape": None, "dtype": f"header-unreadable: {e}"}
    except (OSError, zipfile.BadZipFile) as e:
        out["readable"] = False
        out["error"] = str(e)
        return out

    # ------------------------------------------------------------------
    # ⭐⭐ THE MANIFEST IS A CLAIM. THE HEADERS ARE THE FACT.
    # ------------------------------------------------------------------
    # The manifest is a sibling .json -- plain text, no pickle -- so it is safe to read
    # here. ⇒ And because it STATES a count and which members exist, we can compare its
    # claim against what the headers actually say, without opening anything.
    #
    # ⛔⛔ `written_at` IS NOT A BUILD DATE, and must never be labelled one.
    #   `save_cartridge` REGENERATES the manifest. On 2026-11-19 that is exactly how a cart
    #   stripped of four arrays passed integrity verification -- the seal attested the
    #   damaged version. ⇒ So this timestamp says when the SEAL was last written. A cart
    #   resaved today carries today's date over last month's content, and a field called
    #   `built_at` would make that lie for us.
    #
    # ⚠ `consistent` is a WEAK authenticity signal, not a strong one. It catches a manifest
    #   that disagrees with its own cart. It cannot catch a manifest regenerated over
    #   altered content, because that one agrees perfectly. ⇒ Partial credit on the
    #   Authentic rung of 3A; a signature is still missing and no cart has one.
    man = {"present": False, "written_at": None, "claims": {}, "consistent": None}
    man_path = path[:-4] + "_manifest.json" if path.endswith(".npz") else path + "_manifest.json"
    try:
        if os.path.exists(man_path):
            # ----------------------------------------------------------------------
            # ⛔ BOUND THE READ BEFORE PARSING IT. Added 2026-11-20 after the gauntlet
            # corpus built an 8 MB manifest and this function loaded it without
            # complaint. Real manifests measured across 43 cartridges that day run
            # 0.1 KB to 1.0 KB, so the bound has ~1,000x headroom and no real cart is
            # near it.
            #
            # ⭐ TWO DIFFERENT OBLIGATIONS, AND THEY MUST NOT BE CONFUSED:
            #   · the GATE's job is to REFUSE an oversized manifest -- `cart_gauntlet`
            #     A13 does that, and it is the thing a load path must consult.
            #   · this function's job is to DESCRIBE, so it must not raise and must not
            #     pretend. It records `oversized` and declines to parse.
            # ⇒ A reader that hands an unbounded file to `json.load` has a crash bug
            #   whether or not a gate stands in front of it. Fixing only the gate would
            #   leave every direct caller of this function exposed.
            #
            # ⚠ `json.load` also RECURSES, so depth is an attack independent of size:
            #   400 KB of `[[[[...` exhausts the C stack well under the byte bound. The
            #   depth check therefore runs on the BYTES, before parsing. A depth check
            #   that runs after parsing has already lost.
            # ----------------------------------------------------------------------
            man_bytes = os.path.getsize(man_path)
            man["present"] = True
            man["bytes"] = man_bytes
            man["limit_source"] = _MANIFEST_LIMIT_SOURCE
            refusal = _manifest_too_big(man_path, man_bytes)
            if refusal is not None:
                # ⛔ NOT PARSED, and the result says so by name rather than by an empty
                # `claims`. `{}` would be indistinguishable from a manifest that parsed
                # and happened to claim nothing -- the same distinction as reporting
                # `populated: None` instead of `{}` elsewhere in this function:
                # *not knowable by this method* is not *checked and empty*.
                man["claims"] = refusal
            else:
                with open(man_path, "rb") as fh:
                    raw = json.loads(fh.read(_MANIFEST_BYTE_LIMIT + 1).decode("utf-8"))
                man["written_at"] = raw.get("timestamp")
                man["claims"] = {
                    "count": raw.get("count"),
                    "version": raw.get("version"),
                    "has_hippocampus": raw.get("has_hippocampus"),
                    "has_per_pattern_meta": raw.get("has_per_pattern_meta"),
                }
    except (OSError, ValueError) as e:
        man["present"] = True
        man["written_at"] = None
        man["claims"] = {"unreadable": str(e)}
    out["manifest"] = man

    def rows(key):
        m = out["members"].get(key)
        return int(m["shape"][0]) if m and m.get("shape") else 0

    n = rows("passages") or rows("texts")
    out["passages"] = n
    out["semantic_search"] = rows("embeddings") > 0 and rows("embeddings") == n
    out["binary_search"] = "sign_bits" in out["members"]
    out["prototype"] = "pattern0" in out["members"]

    if "per_pattern_meta" in out["members"]:
        recs = rows("per_pattern_meta")
        out["provenance"] = {
            "state": "aligned" if (n and recs == n) else "misaligned",
            "records": recs,
            # ⛔ None, NOT {}. An empty dict would read as "checked, found nothing."
            #   None means "not knowable without opening this cart."
            "populated": None,
        }
    if "hippocampus" in out["members"]:
        ent = rows("hippocampus")
        out["episodic"] = {
            "state": "aligned" if (n and ent == n) else "misaligned",
            "entries": ent,
            "linked": None,
        }

    # ⇒ Now cross the claim against the fact. ⭐ Each disagreement is NAMED rather than
    #   collapsed into a boolean, because "the manifest says 143 and the cart holds 116" and
    #   "the manifest promises provenance the cart does not carry" call for different
    #   responses.
    if man["present"] and "unreadable" not in man["claims"]:
        c = man["claims"]
        problems = []
        if c.get("count") is not None and n and int(c["count"]) != n:
            problems.append(f"manifest claims {c['count']} passages, headers say {n}")
        if c.get("has_per_pattern_meta") and "per_pattern_meta" not in out["members"]:
            problems.append("manifest claims per_pattern_meta, the cart has none")
        if c.get("has_hippocampus") and "hippocampus" not in out["members"]:
            problems.append("manifest claims a hippocampus, the cart has none")
        man["consistent"] = not problems
        if problems:
            man["disagreements"] = problems
    return out


def describe_surface(cart: dict) -> dict:
    """What this cart can answer, read off its contents rather than off a claim.

    ⭐ `provenance.populated` is the load-bearing field, and it is a COUNT PER KEY, never a
    boolean. The boolean is what I tried to write first, and it cannot tell these apart:

      · a cart with no `per_pattern_meta` at all                  -> absent
      · a cart whose array is the wrong length                    -> misaligned (unusable:
        readers index it BY PASSAGE POSITION, so a short one misattributes silently)
      · ⚠ a cart with a correctly sized array of EMPTY dicts      -> aligned, populated {}

    That third case is real: `heartbeat` carries 7,283 records of which 7,281 are `{}`.
    A boolean would have said "yes, provenance" and every lookup would have returned None.
    ⇒ A count says "aligned, nothing in it", which is the truth and is actionable.
    """
    n = _safe_len(cart.get("texts") if cart.get("texts") is not None
                  else cart.get("passages"))
    n_emb = _safe_len(cart.get("embeddings"))

    # --- provenance ---------------------------------------------------------
    ppm = cart.get("per_pattern_meta")
    prov = {"state": "absent", "records": 0, "populated": {}}
    if isinstance(ppm, list):
        prov["records"] = len(ppm)
        if n and len(ppm) == n:
            prov["state"] = "aligned"
            counts = {}
            for rec in ppm:
                if isinstance(rec, dict):
                    for key in _USEFUL_META_KEYS:
                        if rec.get(key) not in (None, "", [], {}):
                            counts[key] = counts.get(key, 0) + 1
            prov["populated"] = counts
        else:
            # ⛔ NOT "partial". Unusable. Position-indexed and the wrong length means every
            #   lookup past the first divergence names a stranger.
            prov["state"] = "misaligned"

    # --- episodic -----------------------------------------------------------
    hippo = cart.get("hippocampus")
    epi = {"state": "absent", "entries": 0, "linked": 0}
    if isinstance(hippo, list) and hippo:
        epi["state"] = "aligned" if len(hippo) == n else "misaligned"
        epi["entries"] = len(hippo)
        # ⚠ Present is not the same as USEFUL. An unlinked hippocampus is a table of zero
        #   rows wearing the right shape -- the same trap as the empty provenance dicts.
        epi["linked"] = sum(1 for h in hippo
                            if isinstance(h, dict)
                            and (h.get("prev") is not None or h.get("next") is not None))

    return {
        "version": cart.get("version"),
        "passages": n,
        "split_cart": bool(cart.get("is_split_cart")),
        # Receptors a query can bind to:
        "semantic_search": n_emb > 0 and n_emb == n,
        "binary_search": cart.get("sign_bits") is not None,
        "prototype": cart.get("pattern0") is not None,
        "provenance": prov,
        "episodic": epi,
    }


def can_score_expect_ref(surface: dict) -> tuple:
    """Can an expectation naming a filename be scored by rank against this cart?

    Returns (bool, reason). ⭐ The reason is not decoration: a caller that cannot offer
    `expect_ref` should be able to say WHY, because "this cart was never built with
    provenance" and "this cart's provenance is the wrong length" call for different
    responses -- a rebuild versus an investigation.

    ⛔ Returns False rather than falling back silently. The `cart#addr` fallback keeps a
    search scoreable, but nobody predicts an address, so offering `expect_ref` on a cart
    with no sources invites a prediction that can only ever miss.
    """
    prov = surface.get("provenance") or {}
    state = prov.get("state")
    if state == "absent":
        return False, "no per_pattern_meta: this cart was built before provenance, or from no files"
    if state == "misaligned":
        return False, (f"per_pattern_meta has {prov.get('records')} records for "
                       f"{surface.get('passages')} passages -- unusable, not partial")
    sources = (prov.get("populated") or {}).get("source", 0)
    if not sources:
        return False, "provenance is aligned but no record carries a source"
    return True, f"{sources} of {surface.get('passages')} passages name a source file"
