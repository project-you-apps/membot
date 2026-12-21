"""
Membot Cartridge Builder
========================
Build brain cartridges from local documents.

Reads .txt, .md, .pdf, and .docx files from a folder (or single file),
embeds them with Nomic, optionally trains the lattice for physics search,
and outputs a complete cartridge package ready for Membot.

Usage:
  # Basic: embed only (fast, no GPU needed)
  python cartridge_builder.py ./my-docs/ --name my-knowledge

  # Full: embed + train brain + capture signatures (GPU required)
  python cartridge_builder.py ./my-docs/ --name my-knowledge --train

  # Single file
  python cartridge_builder.py notes.txt --name my-notes

  # Custom chunk size for long documents
  python cartridge_builder.py ./papers/ --name papers --chunk-size 500

Output:
  cartridges/my-knowledge.cart.npz          # Embeddings + text
  cartridges/my-knowledge_brain.npy         # Hebbian weights (if --train)
  cartridges/my-knowledge_signatures.npz    # L2 signatures (if --train)
  cartridges/my-knowledge_manifest.json     # SHA256 integrity manifest
"""

# Verify TLS against the OS certificate store, before anything opens a connection.
#
# This module fetches the embedding model from huggingface.co on first use, which fails on
# any machine whose HTTPS is intercepted by security software. Norton Web/Mail Shield
# presents a CA certificate whose Basic Constraints extension is not marked critical;
# OpenSSL 3.x rejects it, browsers accept it via the OS verifier. Symptom:
#
#     SSLError: CERTIFICATE_VERIFY_FAILED: unable to get local issuer certificate
#
# Decided 2026-07-30 (Andy: "go with truststore if any of this code is going to touch VPS,
# Membot, or any of our future apps"). It reached droplet_sync.py and membot_server.py and
# was logged as a follow-up here -- then on 2026-08-04 this exact module failed a cart build
# for exactly this reason, and the workaround was HF_HUB_OFFLINE=1. Closing it properly.
#
# Verification stays ON. This changes the SOURCE of trust, not whether trust is checked.
try:
    import truststore as _truststore
    _truststore.inject_into_ssl()
except Exception as _e:                                  # noqa: BLE001
    print(f"[cartridge_builder] truststore unavailable ({type(_e).__name__}); using the "
          f"certifi bundle. If model downloads fail with CERTIFICATE_VERIFY_FAILED, your "
          f"machine is likely intercepting TLS: pip install truststore")

import os
import sys
import time
import hashlib
import json
import argparse
import zlib
import numpy as np

# Optional PDF/DOCX support
try:
    import PyPDF2
except ImportError:
    PyPDF2 = None

try:
    import docx
except ImportError:
    docx = None


# ============================================================
# DOCUMENT READING
# ============================================================

# ⭐ ONE LIST, so a caller's error message cannot disagree with what is actually
# read. It said "(.txt, .md, .pdf, .docx)" in main() while the set here also held
# .json and .jsonl -- a user handed a folder of .jsonl and told it was unsupported
# would believe the message, which is the expensive kind of wrong.
SUPPORTED_EXTS = {".txt", ".md", ".pdf", ".docx", ".json", ".jsonl", ".csv"}

# Rows per CSV passage. 40 keeps a passage inside the embedding model's useful
# window once the header line is added, and keeps a 4,000-row export to 100
# passages rather than one unsearchable block.
CSV_ROWS_PER_PASSAGE = 40


# ============================================================================
# ⛔⛔ INGEST REDACTION — wired 2026-11-23. See SPEC-ingest-redaction-tiers-1-and-2.
# ============================================================================
# WHAT WAS WRONG. `memory_store` has redacted since it was written: it calls
# `redact.redact_text`, REFUSES the store if the scan errors, and writes a review
# log. **This builder did not redact at all.** Measured 2026-11-23: `scan_bytes`,
# `redact_bytes` and `classify_origin` were called from nowhere in the product.
#
# ⇒ So we had wired the SMALL write path and left the BULK one open.
#   `memory_store` adds passages one at a time; this builder ingests entire
#   document trees and transcript archives. ⛔ And the bulk route is the one that
#   caused 2026-09-15, when a tool result carrying real OAuth tokens was ingested
#   and the tokens ended up inside a PICKLE, where every grep said only
#   "Binary file matches."
#
# ⚠ Which made redact's own header false for the path that mattered:
#   "credentials structurally cannot enter the memory" — the sentence the whole
#   feature is sold on.
#
# ⭐ THE SPEC NAMES THE PRIORITY AND IT IS NOT THE CLEVER TIER:
#   "Tier 1 · Provenance — the only layer that does not decay. It does not look
#    at content at all, so no new secret format defeats it. This alone would have
#    caught 2026-09-15 outright, because the tool result carried the path.
#    Build it first and alone if nothing else gets built."
#
# ⇒ `read_file` is where tier 1 belongs, and it is why the wiring goes here
#   rather than at `chunk_text` or `save_cartridge`: THIS IS THE ONLY PLACE THAT
#   STILL KNOWS THE PATH. Four lines down the call stack the bytes are anonymous.
#
# ⛔ NEVER TOUCHES THE SOURCE FILE. Andy's ruling, 2026-11-23: we copy into the
#   cart, redacting in transit, and the original is left exactly as it was. The
#   builder calls no model and nothing leaves the machine, so the source stays
#   the user's. ⚠ Consequence worth knowing: re-ingesting from source is the ONLY
#   way to tighten an existing cart, so clone-to-tighten needs the sources.
# ============================================================================

try:
    import redact as _redact
    _REDACT_AVAILABLE = True
except Exception:  # pragma: no cover
    _redact = None
    _REDACT_AVAILABLE = False

# ⭐ Mode, per Andy's ruling 2026-11-23. The DEFAULT REFUSES TO BUILD, so the
#   first build forces a choice rather than inheriting one.
#   ⇒ It is not "voluntary" — it is mandatory with a deliberate opt-out, which is
#     the root rule: make the safe thing structural and the unsafe thing require
#     an act. Andy: "I don't volunteer for a default, it's just there already."
#
# ⛔ "ask me per hit" IS DELIBERATELY ABSENT. A 40,000-passage build with 200 hits
#   is 200 prompts, the user clicks through, and afterwards BELIEVES THEY
#   REVIEWED IT — strictly worse than accepting everything knowingly. Clearance
#   is time-boxed instead, which is the same shape as prepush_sweep's `until=`.
# ⭐⭐ THE POLICY LIVES IN `ingest_mode`, NOT HERE -- moved 2026-11-23, the same
#   day the session-transcript door was wired. Two doors meant two copies of the
#   mode names, the env var, the exception type and the remedy text, and two
#   copies of a POLICY drift worse than two copies of a number: both doors still
#   refuse, they just refuse differently, and a user who sets the variable one
#   door documents gets no protection from the other.
# ⇒ Re-exported under the names this module has always used, so every existing
#   caller and `tests/test_builder_redacts_at_ingest.py` keep working unchanged.
from ingest_mode import (  # noqa: E402
    DEFAULT_MODE,
    IngestRefused,
    REDACT_MODE_ENV,
    REDACT_MODES,
    how_to_proceed as _how_to_proceed,
    mode as _redact_mode,
)


def _redact_on_read(path: str, text: str) -> str:
    """Run both tiers over one file's content, keyed on its PATH as origin.

    Returns the text to ingest. Raises IngestRefused in `refuse` mode when
    anything is found.
    """
    if not _REDACT_AVAILABLE:
        # ⛔ FAILS CLOSED. If the redaction module cannot be imported we do not
        #   quietly ingest unfiltered bytes -- that is the exact shape of a gate
        #   nothing calls. Contrast 0009's rate limiter, which fails OPEN on
        #   purpose because it is a noise control; this is not.
        raise IngestRefused(
            f"{path}: the ingest redaction module could not be imported, so this "
            f"build is refused rather than run unfiltered. Fix the import or set "
            f"{REDACT_MODE_ENV}=allow deliberately."
        )

    mode = _redact_mode()
    if mode == "allow":
        # ⚠ Recorded, not silent. The user chose this; the cart should still be
        #   able to say so later.
        return text

    # ⭐⭐ TIER 1 RUNS ON THE PATH ALONE, BEFORE AND INDEPENDENTLY OF ANY CONTENT.
    #
    # ⛔ The first version of this function returned early when `text` was empty,
    #   which quietly defeated tier 1 for exactly the files that matter most.
    #   `read_file` dispatches on EXTENSION, and a credential file usually has
    #   none -- `id_rsa`, `.netrc`, `.pgpass`, `credentials`. Those were "skipped
    #   as unsupported", returned "", and never reached the scanner.
    #
    # ⚠ Nothing was ingested from them, so it was SAFE -- by accident, not by
    #   design, and with no record that the builder had been pointed at `.ssh/`.
    #
    # ⇒ Which is the spec's own argument arriving in my implementation:
    #     "Tier 1 does not look at content at all, so no new secret format ever
    #      defeats it."
    #   A provenance check conditioned on content being parseable is not a
    #   provenance check. Found by the test, not by review.
    # ⭐ Reuses `redact_text` with whatever content we have -- including none.
    #   Verified 2026-11-23: with text="" and a credential origin it still returns
    #   the tier-1 finding, and with a benign origin it returns nothing. ⇒ So the
    #   provenance check needs no separate code path, and there is one place that
    #   knows how a finding is shaped.
    # ⚠ An earlier draft called `classify_origin` directly and passed its result
    #   to `append_review_log`. That returns a {flagged, tier, rules, origin}
    #   dict, NOT a list of findings, so the log call raised. Fixed by reusing the
    #   function that already composes them.
    try:
        clean, findings = _redact.redact_text(text or "", origin=path)
    except Exception as e:
        raise IngestRefused(
            f"{path}: the ingest redaction scan FAILED ({type(e).__name__}: {e}), "
            f"so nothing from this file was ingested. A scan that errored is not a "
            f"scan that passed."
        ) from e

    if not findings:
        return clean

    _redact.append_review_log(findings, origin=path, label="cartridge_builder")

    # ⚠ EMPTY IN, EMPTY OUT -- and this one is easy to get wrong. With no content
    #   and a credential origin, `redact_text` returns the marker string itself,
    #   so a file the builder SKIPPED as unsupported would otherwise ingest
    #   "[REDACTED:credential-surface:...]" as a junk passage. There was nothing
    #   to redact: the file was never read. ⇒ Log it, refuse it in refuse mode,
    #   but never invent a passage out of it.
    if not text:
        if mode == "refuse":
            why = "; ".join(sorted({f.get("why", "") for f in findings}))
            # ⛔ ASCII ONLY IN A REFUSAL MESSAGE. An exception message is console
            #   output, and the Windows console is cp1252: a marker glyph here
            #   either prints as `⇒` or kills the process while it is trying
            #   to explain itself. The glyphs stay in the comments, which nothing
            #   prints.
            raise IngestRefused(
                f"{path}: the ORIGIN of this file is a credential surface.\n"
                f"  {why}\n"
                f"  => Tier 1 does not read the contents -- the path alone IS the "
                f"finding, which is the check that would have caught 2026-09-15.\n"
                f"  NOTE: this file was also unreadable to the builder (no "
                f"supported extension), so nothing would have been ingested "
                f"either way -- but you should know the build was pointed at it.\n"
                + _how_to_proceed(str(_redact.review_log_path()))
            )
        print(f"  TIER 1: {os.path.basename(path)} is a credential surface, "
              f"and was unreadable anyway -- nothing ingested")
        return ""

    if mode == "refuse":
        kinds = ", ".join(sorted({f.get("kind", "?") for f in findings}))
        # ⭐ The remedy text comes from `ingest_mode.how_to_proceed`, not from a
        #   copy here. Two doors telling a user to do two different things is
        #   worse than two doors behaving differently -- they follow one and
        #   conclude the other is broken.
        raise IngestRefused(
            f"{path}: {len(findings)} credential finding(s) [{kinds}].\n"
            + _how_to_proceed(str(_redact.review_log_path()))
        )

    print(f"  REDACTED {len(findings)} credential(s) from {os.path.basename(path)}")
    return clean


def read_file(path: str) -> str:
    """Read a single file and return its text content.

    ⛔ Every return goes through `_redact_on_read` with the PATH as origin, which
    is what makes tier 1 work. ⚠ Adding a new branch below without routing its
    return through `_read_and_redact` reopens the hole this closed.
    """
    return _redact_on_read(path, _read_raw(path))


def _read_raw(path: str) -> str:
    """The original reader. ⚠ Returns UNFILTERED text -- call read_file instead."""
    ext = os.path.splitext(path)[1].lower()

    if ext in (".txt", ".md"):
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()

    elif ext == ".pdf":
        if PyPDF2 is None:
            print(f"  Skipping {path} (install PyPDF2: pip install PyPDF2)")
            return ""
        with open(path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            pages = [p.extract_text() or "" for p in reader.pages]
            return "\n".join(pages)

    elif ext == ".docx":
        if docx is None:
            print(f"  Skipping {path} (install python-docx: pip install python-docx)")
            return ""
        d = docx.Document(path)
        return "\n".join(p.text for p in d.paragraphs)

    elif ext == ".json":
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            data = json.load(f)
        # Expect list of objects with 'text' or 'content' field
        if isinstance(data, list):
            passages = []
            for item in data:
                if isinstance(item, dict):
                    text = item.get("text") or item.get("content", "")
                    if text:
                        passages.append(str(text))
                elif isinstance(item, str):
                    passages.append(item)
            return "\n\n---PASSAGE_BREAK---\n\n".join(passages)
        return str(data)

    elif ext == ".jsonl":
        passages = []
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    text = obj.get("text") or obj.get("content", str(obj))
                    passages.append(str(text))
                except json.JSONDecodeError:
                    passages.append(line)  # treat as plain text
        return "\n\n---PASSAGE_BREAK---\n\n".join(passages)

    elif ext == ".csv":
        # Rows are grouped into passages with the HEADER REPEATED on each, then
        # joined with the PASSAGE_BREAK sentinel so chunk_text respects those
        # boundaries -- the same path .json and .jsonl already take.
        #
        # ⛔ WHY NOT JUST READ IT AS TEXT AND LET chunk_text SPLIT IT. Word-based
        # chunking cuts wherever the budget runs out: mid-row, with the header on
        # the first chunk only. Every later passage is then a block of bare numbers
        # with no column names, which to a reader is indistinguishable from corrupt
        # data -- and to the embedder is nearly contentless, so it ranks badly for
        # the queries it should answer. Repeating the header costs one line per
        # passage and makes each one independently readable.
        import csv as _csv
        with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            sample = fh.read(8192)
            fh.seek(0)
            try:
                dialect = _csv.Sniffer().sniff(sample, delimiters=",;\t|")
            except _csv.Error:
                # A single-column file, or one row, sniffs as nothing. Comma is the
                # right guess and a wrong guess here costs formatting, not data.
                dialect = _csv.excel
            rows = [r for r in _csv.reader(fh, dialect) if any(c.strip() for c in r)]

        if not rows:
            return ""

        def _row_line(cells: list) -> str:
            return " | ".join(str(c).strip() for c in cells)

        header_line = _row_line(rows[0])
        body = rows[1:]
        if not body:
            # Header only. Still worth one passage: it documents the schema, which
            # is a real question an auditor asks ("what columns does this export
            # have?"). Returning "" would drop the file silently.
            return header_line

        base = os.path.basename(path)
        passages = []
        for start in range(0, len(body), CSV_ROWS_PER_PASSAGE):
            block = body[start:start + CSV_ROWS_PER_PASSAGE]
            lines = [
                f"{base} rows {start + 1}-{start + len(block)} of {len(body)}",
                header_line,
            ]
            lines.extend(_row_line(r) for r in block)
            passages.append("\n".join(lines))
        return "\n\n---PASSAGE_BREAK---\n\n".join(passages)

    else:
        print(f"  Skipping unsupported file: {path}")
        return ""


def read_folder(folder: str, recursive: bool = False) -> list[tuple[str, str]]:
    """Read all supported documents from a folder.

    Returns list of (filename, text) tuples.
    """
    supported = SUPPORTED_EXTS
    results = []

    if recursive:
        for root, dirs, files in os.walk(folder):
            for f in sorted(files):
                if os.path.splitext(f)[1].lower() in supported:
                    path = os.path.join(root, f)
                    text = read_file(path)
                    if text.strip():
                        rel_path = os.path.relpath(path, folder)
                        results.append((rel_path, text))
    else:
        for f in sorted(os.listdir(folder)):
            if os.path.splitext(f)[1].lower() in supported:
                path = os.path.join(folder, f)
                if os.path.isfile(path):
                    text = read_file(path)
                    if text.strip():
                        results.append((f, text))

    return results


def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    """Split text into overlapping word-based chunks.

    If the text contains ---PASSAGE_BREAK--- sentinels (from JSON/JSONL
    ingestion), split on those instead of by word count. This preserves
    pre-chunked passages from structured data sources.

    Args:
        text: Input text
        chunk_size: Target words per chunk
        overlap: Words of overlap between chunks
    """
    # Pre-chunked input from JSON/JSONL — respect passage boundaries
    if "---PASSAGE_BREAK---" in text:
        passages = [p.strip() for p in text.split("---PASSAGE_BREAK---")]
        return [p for p in passages if p]

    # ⚠ LINE-AWARE. Boundaries fall BETWEEN lines so markdown survives -- headings, bullets
    # and GFM tables are all line-based, and the passage viewer renders with react-markdown +
    # remark-gfm. The previous `" ".join(text.split())` flattened every newline, which is why
    # the redwood demo carts came out as a wall of text: 1709 of 1712 passages with zero
    # newlines (2026-08-16). `build_office.py` puts this directory on sys.path and imports
    # THIS module, not the studio's.
    #
    # ⚠ INLINE COPY. The canonical implementation is
    # `vector-plus-studio-repo/api/cartbuilder/parsers.py::chunk_lines`; membot has no
    # parsers.py to import from. There are NINE cartridge_builder.py files in this tree and
    # four live ones carried the flattening version -- if you change the algorithm, grep for
    # the others rather than assuming this is the only one.
    if len(text.split()) <= chunk_size:
        return [text.strip()]

    lines = text.split("\n")
    line_wc = [len(l.split()) for l in lines]
    n = len(lines)
    chunks = []
    i = 0
    while i < n:
        j = i
        budget = 0
        while j < n and (budget == 0 or budget + line_wc[j] <= chunk_size):
            budget += line_wc[j]
            j += 1
        chunk = "\n".join(lines[i:j]).strip()
        if chunk:
            chunks.append(chunk)
        if j >= n:
            break
        back = j
        overlap_wc = 0
        while back > i + 1 and overlap_wc < overlap:
            back -= 1
            overlap_wc += line_wc[back]
        i = back
    return chunks


def _chunk_text_legacy_word_based(text, chunk_size=300, overlap=50):
    """The pre-2026-08-16 word-flattening chunker. Kept only for A/B measurement of the
    embedding impact -- delete once that question is settled."""
    words = text.split()
    if len(words) <= chunk_size:
        return [text.strip()]

    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk.strip())
        start += chunk_size - overlap

    return chunks


# ============================================================
# HIPPOCAMPUS METADATA
# ============================================================

# 64-byte struct matching hippocampus_header.py layout:
# pattern_id(I) + format_version(B) + cartridge_type(B) +
# parent_ptr(I) + child_ptr(I) + sibling_ptr(I) +
# source_hash(I) + sequence_num(H) + timestamp(I) + flags(B) + reserved(35s)
import struct

# H-block (NPZ-stored hippocampus) — one 64-byte struct per pattern in the
# cart NPZ's `hippocampus` array. Distinct from the lattice-encoded H-row
# (a 64-BIT physics-layer header on row 63). Full spec: docs/PATTERN-ANATOMY.md
# §3 "The Hippocampus: H-row and H-block".
#
# CANONICAL FORMAT (12 fields, with perms_byte at offset 29). Mirrored from
# vector-plus-studio-repo/api/cartridge_io.py. Migration from legacy 11-field
# format completed 2026-05-13. Legacy unpacking lives in the one-shot migration
# script tools/migrate_droplet_mempacks_to_supabase.py; new writes always use
# canonical format. format_version (offset 4) discriminates if mixed carts
# are ever encountered.
HIPPO_FORMAT = '<I B B I I I I H I B B 34s'
HIPPO_SIZE = 64  # struct.calcsize(HIPPO_FORMAT)

# format_version values
FORMAT_VERSION_LEGACY    = 1  # legacy 11-field carts, no perms_byte
FORMAT_VERSION_CANONICAL = 2  # canonical 12-field carts with perms_byte

# Flag bits (byte at offset 28)
FLAG_TOMBSTONE  = 0x01
FLAG_PINNED     = 0x02
FLAG_HAS_PARENT = 0x04
FLAG_HAS_CHILD  = 0x08
FLAG_HAS_SIBLING = 0x10

# Perms bits (byte at offset 29 — canonical format only)
PERM_R = 0x01  # readable — included in search results
PERM_W = 0x02  # writable — tombstoneable, restoreable, updateable in place
PERM_X = 0x04  # reserved for future executable / lambda-passage feature
PERM_DEFAULT = PERM_R | PERM_W  # 0x03 — read+write default for new patterns
# Perishability: bits 5-6 encode decay class
# 00 = volatile (algorithmic time decay, pruneable)
# 01 = replaceable (superseded by newer version)
# 10 = archival (permanent, always accessible)
# 11 = reserved
FLAG_PERISH_MASK = 0x60
FLAG_PERISH_VOLATILE    = 0x00  # default — routine entries
FLAG_PERISH_REPLACEABLE = 0x20  # superseded on update
FLAG_PERISH_ARCHIVAL    = 0x40  # permanent (reflections, discoveries, proven mechanics)


def _source_hash(filename: str) -> int:
    """Deterministic 32-bit hash of a source filename."""
    return int(hashlib.md5(filename.encode()).hexdigest()[:8], 16)


SOURCE_DETAIL_CHOICES = ("filename", "relative", "absolute")


def build_per_pattern_meta(doc_map: list[tuple[str, int, int]],
                           source_root: str = None,
                           source_detail: str = "relative",
                           created_at: float = None) -> list[dict]:
    """One per-passage provenance record per entry, in the canonical cart shape.

    WHY THIS EXISTS. `/v1/search` has returned `source_file` and `locator.page`
    since the API contract was written, and both read from `per_pattern_meta`.
    This builder never wrote that array, so both fields came back null on every
    cart it produced -- including a demo cart whose API reference shows a
    filename as its example value. The field existed, was documented to a
    consuming application, and read a structure nothing created. Verified
    2026-11-18 by opening the demo evidence cart: six arrays, no
    per_pattern_meta.

    THE SHAPE IS NOT NEW. It matches what `api/cartbuilder/builder.py` and the
    browser writer in `cart-builder-v2/writer/npz.ts` already emit, field for
    field, so a mounted cart looks identical whichever builder made it. Do not
    "improve" the field names here; three writers and one reader agree on them.

    ⭐ `source` IS ALWAYS THE BARE FILENAME, and that is deliberate.
      `/v1/search` maps `source_file` straight from it, so keeping it a filename
      means (a) the field starts working the moment this array exists, with no
      API change, and (b) no deployment can leak a directory layout by accident
      through a field whose name does not suggest it holds one. The richer value
      goes in `source_path`, which a caller has to ask for.

    ⚠ `source_detail` CONTROLS WHAT IS STORED, NOT WHAT IS SHOWN. The two are
      different switches and both are needed:
        - stored:  once a cart is built with `filename`, the path is gone. You
                   cannot widen later without rebuilding, and a cart is a file we
                   hand to customers, so an absolute path inside it travels.
        - returned: the read layer can narrow what it discloses per deployment,
                   per cartridge or per role, and can only narrow -- it cannot
                   invent a path the cart does not carry.
      Default is `relative`: it proves the structure *within the evidence set*
      (FY26-Q3/ITGC-01/export.pdf) without disclosing where that set lived on
      somebody's disk (/home/<user>/clients/...).
      ⇒ And the placeholder is in angle brackets on purpose. The first version of
        this line used a real username while explaining why real paths should not
        be disclosed, and `tools/prepush_sweep.py` caught it on a published commit.

    ⓘ `page` is None for every entry. This builder flattens a PDF's pages into one
      string before chunking, so page numbers are genuinely not known here -- and
      None is the honest answer. `/v1/search` omits `locator` entirely when page is
      None rather than reporting page 0, which would be a fact we made up.
      Populating it means per-page extraction in read_file, which changes passage
      boundaries for every existing PDF cart. Separate change, deliberately.

    Args:
        doc_map: (filename, chunk_index, total_chunks) per entry, as built in
            main(). `filename` is already relative to `source_root` when the
            folder was read recursively, and a bare name otherwise.
        source_root: the folder or file the cart was built from, used to resolve
            an absolute path. None means absolute detail degrades to relative.
        source_detail: one of SOURCE_DETAIL_CHOICES.
        created_at: unix seconds stamped on every record; defaults to now.

    Returns:
        A list of dicts, one per entry, parallel to `entries`.
    """
    if source_detail not in SOURCE_DETAIL_CHOICES:
        raise ValueError(
            f"source_detail must be one of {SOURCE_DETAIL_CHOICES}, got {source_detail!r}"
        )
    ts = time.time() if created_at is None else created_at

    out = []
    for filename, chunk_idx, total_chunks in doc_map:
        base = os.path.basename(filename)

        if source_detail == "filename":
            source_path = base
        elif source_detail == "relative":
            # `filename` already IS the relative path under a recursive read.
            source_path = filename.replace(os.sep, "/")
        else:  # absolute
            if source_root:
                abs_path = os.path.abspath(os.path.join(source_root, filename))
                source_path = abs_path.replace(os.sep, "/")
            else:
                source_path = filename.replace(os.sep, "/")

        out.append({
            "v": 1,
            "content_type": "document",
            "source": base,
            "source_path": source_path,
            "source_detail": source_detail,
            "page": None,
            "chunk": chunk_idx,
            "chunks": total_chunks,
            "tags": [],
            "created_at": ts,
            "tombstone": False,
            # Written even when empty, because the other two builders write them
            # and readers are entitled to rely on the keys existing.
            "owner": "",
            "description": "",
        })
    return out


def build_metadata(entries: list[str], doc_map: list[tuple[str, int, int]],
                   cart_name: str = "", creator: str = "") -> tuple[list[bytes], bytes]:
    """Build hippocampus metadata for all entries plus a Pattern 0 header.

    Args:
        entries: List of passage texts (the actual cart content)
        doc_map: List of (filename, chunk_index, total_chunks) per entry,
                 tracking which document each entry came from
        cart_name: Cartridge name for Pattern 0
        creator: Creator identifier for Pattern 0

    Returns:
        (metadata_list, pattern0_bytes):
            metadata_list: List of 64-byte packed structs, one per entry
            pattern0_bytes: 4096-byte Pattern 0 header (if available) or None
    """
    n = len(entries)
    now_ts = int(time.time())
    meta = []

    # --- Group entries by source document ---
    doc_groups: dict[str, list[int]] = {}
    for i, (filename, chunk_idx, total_chunks) in enumerate(doc_map):
        doc_groups.setdefault(filename, []).append(i)

    # --- Build per-entry metadata ---
    for i in range(n):
        filename, chunk_idx, total_chunks = doc_map[i]
        src_hash = _source_hash(filename)

        # Find prev/next within same document
        group = doc_groups[filename]
        pos_in_group = group.index(i)
        prev_ptr = group[pos_in_group - 1] + 1 if pos_in_group > 0 else 0  # +1 because Pattern 0 is header
        next_ptr = group[pos_in_group + 1] + 1 if pos_in_group < len(group) - 1 else 0

        flags = 0
        if prev_ptr > 0:
            flags |= FLAG_HAS_PARENT
        if next_ptr > 0:
            flags |= FLAG_HAS_CHILD

        packed = struct.pack(
            HIPPO_FORMAT,
            i + 1,                       # pattern_id (1-based, 0 = header)
            FORMAT_VERSION_CANONICAL,    # format_version
            0,                           # cartridge_type = knowledge
            prev_ptr,                    # parent_ptr (PREV)
            next_ptr,                    # child_ptr (NEXT)
            0,                           # sibling_ptr
            src_hash,                    # source_hash
            chunk_idx,                   # sequence_num (0-based chunk position)
            now_ts,                      # timestamp
            flags,                       # flags
            PERM_DEFAULT,                # perms_byte (R+W default)
            b'\x00' * 34,                # reserved
        )
        meta.append(packed)

    # --- Pattern 0 header (simplified — just pack into metadata format) ---
    # Full CartridgeHeader uses 4096 bytes across all rows.
    # Here we store a lightweight 64-byte version in the metadata array
    # so the hippocampus struct is consistent. The full Pattern 0 header
    # is a separate concern for GPU-trained cartridges.
    pattern0 = struct.pack(
        HIPPO_FORMAT,
        0,                           # pattern_id = 0 (header)
        FORMAT_VERSION_CANONICAL,    # format_version
        0,                           # cartridge_type = knowledge
        0,                           # parent_ptr (none)
        1 if n > 0 else 0,           # child_ptr → first real pattern
        0,                           # sibling_ptr
        0,                           # source_hash (N/A for header)
        0,                           # sequence_num
        now_ts,                      # timestamp
        FLAG_PINNED,                 # flags: pinned (never evict)
        PERM_R,                      # perms_byte (R only — header is system-managed)
        b'\x00' * 34,                # reserved
    )

    return meta, pattern0


# ============================================================
# EMBEDDING
# ============================================================

_embed_model = None

def get_embedder():
    """Lazy-load SentenceTransformer (same model as Membot and Studio)."""
    global _embed_model
    if _embed_model is None:
        print("Loading Nomic embedder (first run downloads ~270 MB)...")
        from sentence_transformers import SentenceTransformer
        _embed_model = SentenceTransformer(
            "nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True
        )
        print("Embedder ready.")
    return _embed_model


def embed_texts(texts: list[str], batch_size: int = 32,
                cooldown_every: int = 500, cooldown_secs: float = 3.0) -> np.ndarray:
    """Embed a list of texts using Nomic with GPU cooldown pauses.

    Truncates passages to ~8000 chars (~2000 tokens) to stay within
    Nomic's 2048-token context and avoid GPU OOM on long poetry passages.

    Processes in macro-batches of `cooldown_every` entries, pausing
    `cooldown_secs` between each to let the GPU cool down.

    Args:
        texts: List of text passages to embed
        batch_size: SentenceTransformer internal batch size (default: 32)
        cooldown_every: Entries between cooldown pauses (default: 500)
        cooldown_secs: Seconds to pause for GPU cooling (default: 3.0)
    """
    model = get_embedder()
    prefixed = [f"search_document: {t[:8000]}" for t in texts]

    # Small enough to do in one shot — no cooldown needed
    if len(prefixed) <= cooldown_every:
        embeddings = model.encode(prefixed, batch_size=batch_size,
                                  show_progress_bar=True, convert_to_numpy=True)
        return embeddings.astype(np.float32)

    # Large corpus: process in macro-batches with cooldown pauses.
    # CHUNK-FLUSH: write each batch to a temp file and clear RAM to prevent
    # the deceleration bug (163/sec → 6/sec from growing numpy arrays).
    import tempfile, glob

    n = len(prefixed)
    t0 = time.time()
    flush_dir = tempfile.mkdtemp(prefix="cartridge_embed_")
    shard_paths = []

    for start in range(0, n, cooldown_every):
        end = min(start + cooldown_every, n)
        batch = prefixed[start:end]
        embs = model.encode(batch, batch_size=batch_size,
                            show_progress_bar=False, convert_to_numpy=True)

        # Flush to disk immediately — don't accumulate in RAM
        shard_path = os.path.join(flush_dir, f"shard_{start:08d}.npy")
        np.save(shard_path, embs.astype(np.float32))
        shard_paths.append(shard_path)
        del embs  # free CPU memory
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # force PyTorch to release GPU memory blocks
        import gc
        gc.collect()  # force garbage collection

        elapsed = time.time() - t0
        rate = end / elapsed if elapsed > 0 else 0
        eta = (n - end) / rate if rate > 0 else 0
        print(f"  Embedded {end}/{n} ({rate:.0f}/sec, ETA {eta:.0f}s)")

        # Cooldown pause (skip after last batch)
        if end < n:
            print(f"  Cooling down {cooldown_secs}s...")
            time.sleep(cooldown_secs)

    # Reassemble from shards
    print(f"  Reassembling {len(shard_paths)} shards ...")
    all_embeddings = [np.load(p) for p in shard_paths]
    result = np.vstack(all_embeddings).astype(np.float32)

    # Cleanup temp files
    for p in shard_paths:
        os.remove(p)
    os.rmdir(flush_dir)

    return result


# ============================================================
# CARTRIDGE SAVING
# ============================================================

def save_cartridge(output_dir: str, name: str, embeddings: np.ndarray, texts: list[str],
                   metadata: list[bytes] = None, pattern0: bytes = None,
                   per_pattern_meta: list[dict] = None, extra_members: dict = None):
    """Save cartridge as secure NPZ with integrity manifest and hippocampus metadata.

    ⭐ `per_pattern_meta` is written as a 1-D object array of dicts. cart_io's
      loader accepts four encodings (1-D object array of dicts, a 0-D array
      wrapping a list, a 0-D array wrapping a JSON string, and per-element JSON
      strings) and this is the first of them -- the one that needs no unwrap and no
      json.loads on the way back in. The browser writer uses the JSON-string form
      because a ZIP of .npy files cannot hold a pickled dict; this path can, so it
      stores the structure directly rather than a string of it.
    """
    os.makedirs(output_dir, exist_ok=True)
    cart_path = os.path.join(output_dir, f"{name}.cart.npz")

    # Compress texts
    compressed_texts = []
    for t in texts:
        compressed_texts.append(np.void(zlib.compress(t.encode("utf-8"), level=9)))

    save_kwargs = dict(
        embeddings=embeddings,
        passages=np.array(texts, dtype=object),
        compressed_texts=np.array(compressed_texts, dtype=object),
        version="mcp-v4",
    )

    # Add hippocampus metadata if provided
    if metadata is not None:
        # Pack as a 2D byte array: (n_passages, 64)
        meta_array = np.frombuffer(b''.join(metadata), dtype=np.uint8).reshape(-1, HIPPO_SIZE)
        save_kwargs["hippocampus"] = meta_array
    if pattern0 is not None:
        save_kwargs["pattern0"] = np.frombuffer(pattern0, dtype=np.uint8)
    if per_pattern_meta is not None:
        if len(per_pattern_meta) != len(texts):
            # ⛔ A meta array shorter than the passage list is worse than none at
            #   all: `_v1_match` indexes it by passage position, so a mismatch
            #   silently attributes passage N's text to passage N's neighbour's
            #   file. Provenance that is confidently wrong is the one failure this
            #   whole change exists to prevent, so refuse to write it.
            raise ValueError(
                f"per_pattern_meta has {len(per_pattern_meta)} records for "
                f"{len(texts)} passages; they are indexed positionally and must match"
            )
        save_kwargs["per_pattern_meta"] = np.array(per_pattern_meta, dtype=object)
    if extra_members:
        # ⛔ Additive only. A caller must not be able to replace a member this function
        #   writes itself, or "extra" becomes a way to swap the embeddings under a manifest
        #   that describes something else.
        clash = sorted(set(extra_members) & set(save_kwargs))
        if clash:
            raise ValueError(f"extra_members may not replace built-in members: {clash}")
        save_kwargs.update(extra_members)

    # ⛔ A rebuild never lands on a sealed cart (seal.py). Raises seal.SealRefusal.
    import seal
    seal.refuse_if_sealed(cart_path, "rebuilding it")
    np.savez_compressed(cart_path, **save_kwargs)

    # Integrity manifest
    # ⛔⛔ WAS AN INLINE COPY of cart_io's v1 fingerprint (first + last
    #   embedding + count, truncated to 64 bits, no passage text). One of SIX
    #   implementations of one algorithm found on 2026-11-12. ⇒ Call the real one.
    from cart_io import fingerprint_cart_file, FINGERPRINT_ALGO
    # ⛔ v3 fingerprints the FILE, not the arrays this function happens to hold.
    #   v2 covered embeddings and passages and left hippocampus, per_pattern_meta
    #   and sign_bits unsealed -- all of which the loader reads. Passing a subset
    #   is impossible here because the function takes a path.
    fingerprint = fingerprint_cart_file(cart_path)

    manifest = {
        "version": "mcp-v4",
        "count": len(texts),
        "has_hippocampus": metadata is not None,
        # ⭐ So "does this cart carry provenance?" is answerable by reading a small
        #   JSON file, not by loading a 700 MB npz. That question cost us a
        #   customer-facing documentation error; it should be cheap to ask.
        "has_per_pattern_meta": per_pattern_meta is not None,
        "fingerprint_algo": FINGERPRINT_ALGO,
        "fingerprint": fingerprint,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    manifest_path = os.path.join(output_dir, f"{name}.cart_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    size_mb = os.path.getsize(cart_path) / (1024 * 1024)
    return cart_path, size_mb, fingerprint


# ============================================================
# HIPPOCAMPUS READING
# ============================================================

def read_metadata(cart_data: dict) -> list[dict]:
    """Unpack hippocampus metadata from a loaded cartridge NPZ.

    Args:
        cart_data: Dict-like from np.load() of a .cart.npz file

    Returns:
        List of metadata dicts (one per passage), or empty list if no metadata.
        Each dict has: pattern_id, format_version, cartridge_type, prev, next,
        sibling, source_hash, sequence_num, timestamp, flags
    """
    if "hippocampus" not in cart_data:
        return []

    raw = cart_data["hippocampus"]  # shape: (n, 64) uint8
    result = []
    for row in raw:
        vals = struct.unpack(HIPPO_FORMAT, row.tobytes())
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
        })
    return result


# ============================================================
# LATTICE TRAINING (OPTIONAL — REQUIRES GPU)
# ============================================================

def train_and_sign(output_dir: str, name: str, embeddings: np.ndarray, texts: list[str],
                   train_frames: int = 5, settle_frames: int = 2):
    """Train lattice on embeddings and capture L2 signatures.

    Requires CUDA GPU and lattice_cuda_v7.dll/.so.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, base_dir)

    from multi_lattice_wrapper_v7 import MultiLatticeCUDAv7

    brain_path = os.path.join(output_dir, f"{name}_brain.npy")
    sig_path = os.path.join(output_dir, f"{name}_signatures.npz")

    n = len(embeddings)
    ml = MultiLatticeCUDAv7(lattice_size=4096, verbose=0)

    # Phase 1: Train
    print(f"\nTraining lattice on {n} patterns ({train_frames} frames)...")
    t0 = time.time()
    for i, emb in enumerate(embeddings):
        ml.reset()
        ml.imprint_vector(emb.astype(np.float32))
        ml.settle(frames=train_frames, learn=True)
        if (i + 1) % 100 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (n - i - 1) / rate
            print(f"  Trained {i+1}/{n} ({rate:.1f}/sec, ETA {eta:.0f}s)")

    print(f"  Training done: {time.time()-t0:.1f}s")
    ml.save_brain(brain_path)
    brain_mb = os.path.getsize(brain_path) / (1024 * 1024)
    print(f"  Brain saved: {brain_mb:.1f} MB")

    # Phase 2: Capture L2 signatures
    print(f"\nCapturing L2 signatures ({settle_frames} frames)...")
    signatures = np.zeros((n, 4096), dtype=np.float32)
    t0 = time.time()
    for i, emb in enumerate(embeddings):
        ml.reset()
        ml.imprint_vector(emb.astype(np.float32))
        ml.settle(frames=settle_frames, learn=False)
        signatures[i] = ml.recall_l2().flatten()
        if (i + 1) % 100 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (n - i - 1) / rate
            print(f"  Captured {i+1}/{n} ({rate:.1f}/sec, ETA {eta:.0f}s)")

    print(f"  Capture done: {time.time()-t0:.1f}s")

    # Save signatures
    titles = [t[:50] for t in texts]
    np.savez_compressed(
        sig_path,
        pattern_ids=np.arange(n, dtype=np.int32),
        signatures=signatures,
        titles=np.array(titles, dtype=object),
        n_patterns=n,
        signature_dim=4096,
        signature_method="l2",
        settle_frames=settle_frames,
    )
    sig_mb = os.path.getsize(sig_path) / (1024 * 1024)
    print(f"  Signatures saved: {sig_mb:.1f} MB")

    return brain_path, sig_path


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Build brain cartridges from local documents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cartridge_builder.py ./my-docs/ --name my-knowledge
  python cartridge_builder.py ./my-docs/ --name my-knowledge --train
  python cartridge_builder.py notes.txt --name my-notes
  python cartridge_builder.py ./papers/ --name papers --chunk-size 500 --recursive
        """
    )
    parser.add_argument("source", help="File or folder to read")
    parser.add_argument("--name", required=True, help="Cartridge name")
    parser.add_argument("--output-dir", default="cartridges", help="Output directory (default: cartridges/)")
    parser.add_argument("--chunk-size", type=int, default=300, help="Words per chunk for long documents (default: 300)")
    parser.add_argument("--overlap", type=int, default=50, help="Word overlap between chunks (default: 50)")
    parser.add_argument("--no-chunk", action="store_true", help="Don't chunk — one entry per file")
    parser.add_argument("--no-prefix", action="store_true", help="Don't prepend filename to passages (cleaner embeddings for conversational data)")
    parser.add_argument("--recursive", action="store_true", help="Recurse into subdirectories")
    parser.add_argument("--source-detail", choices=SOURCE_DETAIL_CHOICES, default="relative",
                        help="How much of each file's location to STORE in the cart: "
                             "filename (name only), relative (path within the ingested "
                             "folder, the default), absolute (full path on this machine). "
                             "A cart is a file you may hand to a customer, and an absolute "
                             "path inside it travels with it. The read layer can narrow "
                             "what it discloses but cannot recover what was never stored.")
    parser.add_argument("--train", action="store_true", help="Train lattice + capture signatures (requires GPU)")
    parser.add_argument("--train-frames", type=int, default=5, help="Training settle frames (default: 5)")
    parser.add_argument("--settle-frames", type=int, default=2, help="Signature capture settle frames (default: 2)")
    parser.add_argument("--batch-size", type=int, default=64, help="Embedding batch size (default: 64)")
    parser.add_argument("--cooldown-every", type=int, default=500, help="Entries between GPU cooldown pauses (default: 500)")
    parser.add_argument("--cooldown-secs", type=float, default=3.0, help="Seconds to pause for GPU cooling (default: 3.0)")

    args = parser.parse_args()

    # 1. Read documents
    print(f"\n{'='*60}")
    print(f"Membot Cartridge Builder")
    print(f"{'='*60}\n")

    source = os.path.abspath(args.source)

    if os.path.isfile(source):
        print(f"Reading file: {source}")
        text = read_file(source)
        if not text.strip():
            print("Error: File is empty or unsupported.")
            return
        docs = [(os.path.basename(source), text)]
    elif os.path.isdir(source):
        print(f"Reading folder: {source}")
        docs = read_folder(source, recursive=args.recursive)
        if not docs:
            # Derived from the one set, so it cannot drift from what is actually read.
            print(f"Error: No supported files found ({', '.join(sorted(SUPPORTED_EXTS))})")
            return
    else:
        print(f"Error: {source} not found")
        return

    print(f"  Found {len(docs)} documents")

    # 2. Chunk (tracking document origins for hippocampus linking)
    entries = []
    doc_map = []  # (filename, chunk_index, total_chunks) per entry
    for filename, text in docs:
        if args.no_chunk:
            if args.no_prefix:
                entries.append(text)
            else:
                entries.append(f"{filename}\n{text}")
            doc_map.append((filename, 0, 1))
        else:
            chunks = chunk_text(text, chunk_size=args.chunk_size, overlap=args.overlap)
            for i, chunk in enumerate(chunks):
                if args.no_prefix:
                    entries.append(chunk)
                elif len(chunks) > 1:
                    entries.append(f"{filename} (part {i+1}/{len(chunks)})\n{chunk}")
                else:
                    entries.append(f"{filename}\n{chunk}")
                doc_map.append((filename, i, len(chunks)))

    print(f"  Chunked into {len(entries)} entries ({args.chunk_size} words/chunk)")

    # 3. Embed (with GPU cooldown pauses for large corpora)
    print(f"\nEmbedding {len(entries)} entries (cooldown: {args.cooldown_secs}s every {args.cooldown_every})...")
    t0 = time.time()
    embeddings = embed_texts(entries, batch_size=args.batch_size,
                             cooldown_every=args.cooldown_every,
                             cooldown_secs=args.cooldown_secs)
    embed_time = time.time() - t0
    print(f"  Embedded in {embed_time:.1f}s ({len(entries)/embed_time:.1f} entries/sec)")

    # 4. Build hippocampus metadata
    print(f"\nBuilding hippocampus metadata...")
    metadata, pattern0 = build_metadata(entries, doc_map, cart_name=args.name)
    n_docs = len(set(fn for fn, _, _ in doc_map))
    n_linked = sum(1 for m in metadata if struct.unpack_from('<I', m, 6)[0] > 0 or struct.unpack_from('<I', m, 10)[0] > 0)
    print(f"  {len(metadata)} entries from {n_docs} documents, {n_linked} with PREV/NEXT links")

    # 4b. Per-passage provenance. This is what /v1/search reads to populate
    #     `source_file` and `locator.page`; without it both are null on every
    #     result, which is how a documented field went a long time unnoticed.
    #     `source` is a file when a single file was given, so resolve the root
    #     accordingly -- joining a file path with a basename yields nonsense.
    source_root = source if os.path.isdir(source) else os.path.dirname(source)
    ppm = build_per_pattern_meta(doc_map, source_root=source_root,
                                 source_detail=args.source_detail)
    if ppm:
        print(f"  provenance: {len(ppm)} records, source_detail={args.source_detail}")
        print(f"    sample: source={ppm[0]['source']!r} source_path={ppm[0]['source_path']!r}")

    # 5. Save cartridge
    print(f"\nSaving cartridge...")
    cart_path, size_mb, fingerprint = save_cartridge(
        args.output_dir, args.name, embeddings, entries,
        metadata=metadata, pattern0=pattern0, per_pattern_meta=ppm,
    )
    print(f"  {cart_path} ({size_mb:.1f} MB, {fingerprint})")

    # 6. Train (optional)
    if args.train:
        try:
            brain_path, sig_path = train_and_sign(
                args.output_dir, args.name, embeddings, entries,
                train_frames=args.train_frames,
                settle_frames=args.settle_frames,
            )
        except ImportError:
            print("\nError: GPU training requires lattice_cuda_v7.dll/.so and multi_lattice_wrapper_v7.py")
            print("Cartridge saved without brain/signatures (embedding-only search will work).")
        except Exception as e:
            print(f"\nTraining failed: {e}")
            print("Cartridge saved without brain/signatures (embedding-only search will work).")

    # 7. Summary
    print(f"\n{'='*60}")
    print(f"CARTRIDGE READY")
    print(f"  Name:       {args.name}")
    print(f"  Entries:    {len(entries)}")
    print(f"  Dimensions: {embeddings.shape[1]}")
    print(f"  Documents:  {n_docs}")
    print(f"  Linked:     {n_linked} entries with PREV/NEXT navigation")
    print(f"  Cartridge:  {cart_path}")
    if args.train:
        print(f"  Brain:      {args.output_dir}/{args.name}_brain.npy")
        print(f"  Signatures: {args.output_dir}/{args.name}_signatures.npz")
    print(f"  Manifest:   {args.output_dir}/{args.name}.cart_manifest.json")
    print(f"\nDrop into membot's cartridges/ folder and mount it!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
