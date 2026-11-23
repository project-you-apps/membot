#!/usr/bin/env python3
"""prepush_sweep.py -- enumerate an outgoing commit's SURFACES before it is published.

A push is a one-way door. Forks and caches mean a later force-push does not
guarantee removal, so the residual risk after any scan is unquantifiable rather
than zero. This script exists to make the scan cover more than one surface, and to
say out loud which surfaces it did not cover.

WHY IT EXISTS, precisely
------------------------
On 2026-11-20 a public push carried 1,742 bytes of Adobe XMP inside a PNG,
including an absolute local path to a directory that is not in the repository. Two
separate failures put it there, and this script addresses both:

  1. A TEXT SCAN ONLY FINDS WHAT IS IN TEXT. The leak was structured metadata
     inside a compressed container. Grepping the file reads deflate bytes.
       -> So this script enumerates SURFACES first and scans each one, rather than
          lengthening a list of search terms. A clean text scan on a repository
          containing binaries is not a clean repository.

  2. THE FILE WAS SCANNED; THE COMMIT WAS PUSHED. The fix was made on disk six
     minutes AFTER the push, and the clean working-tree copy was then reported as
     though it were the published object. Two different objects.
       -> So this script reads blobs out of a git ref with `git show <ref>:<path>`
          and NEVER looks at the working tree. If you want to check what you are
          about to publish, you must ask git what you are about to publish.

WHAT IT REFUSES TO DO
---------------------
  * It will not run with an empty term list. A sweep with no terms reports clean,
    which is the same fails-open shape as a gate that passes when it cannot
    evaluate. No terms is a refusal.
  * It will not open a serialized object to inspect it. Unpickling is code
    execution; the PRESENCE of such a file in a published tree is the finding.
  * It will not print a high-entropy match in full. A console is an ingest route:
    anything printed can be copied into a chat window. Credential-shaped matches
    are reported by location and shape, never by value.

WHY NO CUSTOMER NAMES ARE IN THIS FILE
--------------------------------------
`membot/tools/` is tracked and published to a public remote. A scrub script with
the term list baked in would publish the exact names it exists to find. So the
terms are loaded from a file OUTSIDE the repository and this script contains only
generic patterns -- absolute paths, key shapes -- that are safe to publish.

  -> `--terms <path>`, else $MEMBOT_PREPUSH_TERMS, else `../prepush_terms.txt`
     relative to the repo root. See `prepush_terms.example.txt`.

TRUSTWORTHINESS
---------------
`--self-test` builds a throwaway repository with a planted leak on every surface
and asserts each one is found. A sweep that has never been shown to detect
anything is not evidence. Run it after changing this file.

ADJUDICATION
------------
Some findings are correct and still fine to push -- a credited collaborator, a
fabricated key shape in a doc. `--adjudications` points at a file of signed
decisions, kept OUTSIDE the repository, one per line, keyed by a hash of the
finding's content.

  -> It NEVER SUPPRESSES. An adjudicated finding still prints, with the name,
     the date and the reason, and the verdict carries the count.
  -> The key is content-bound, so a decision cannot outlive the thing it was
     about: change the file and the id changes and the finding blocks again.
  -> A line with no name or no reason is refused at load, and an entry that
     matches nothing is reported rather than ignored.

No adjudication file means every finding blocks, which is the correct default.
See tools/prepush_adjudications.example.txt.

Stdlib only. Python 3.8+.
"""

import argparse
import datetime
import hashlib
import os
import re
import struct
import subprocess
import sys
import tempfile
import zipfile

# ----------------------------------------------------------------------------------
# Console output is ASCII only. A cp1252 console raises UnicodeEncodeError on
# marker glyphs and would take the sweep down partway through, reporting nothing
# while appearing to have run.
# ----------------------------------------------------------------------------------

TEXT_EXT = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".md", ".txt", ".json", ".yml", ".yaml",
    ".toml", ".cfg", ".ini", ".sql", ".sh", ".ps1", ".html", ".css", ".csv", ".tsv",
    ".xml", ".rst", ".c", ".h", ".cpp", ".hpp", ".cu", ".rs", ".go", ".java", ".env",
}
BINARY_META_EXT = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".tif", ".tiff", ".ico"}
OFFICE_EXT = {".docx", ".xlsx", ".pptx", ".dotx", ".potx", ".xltx"}
SERIALIZED_EXT = {".npz", ".npy", ".pkl", ".pickle", ".joblib", ".pt", ".pth", ".cart"}
PDF_EXT = {".pdf"}

# Generic and safe to publish. These are shapes, not secrets.
#
# The drive-letter pattern needs the negative lookbehind. Without it, `[A-Za-z]:[\\/]`
# matches the `s://` inside `https://`, and the first real run produced 49 findings
# that were almost all URLs. A sweep that cries wolf is a sweep nobody runs when
# they are in a hurry, which is the only time it matters. A Windows drive is exactly
# one letter, and one letter means nothing alphanumeric may precede it.
PATH_PATTERNS = [
    (re.compile(rb"(?<![A-Za-z0-9])[A-Za-z]:[\\/](?:[^\x00-\x1f<>:\"|?*]{1,80}[\\/]){1,8}"),
     "windows absolute path"),
    (re.compile(rb"/(?:Users|home)/[A-Za-z0-9._-]{2,40}/"), "unix home path"),
    # A bare IPv4 is a shape, not a secret, so it belongs here rather than in
    # anybody's term list. Loopback, any-address, the documentation ranges and
    # the private ranges are excluded: a repo full of 127.0.0.1 and 192.168.x is
    # normal, and a sweep that flags normal things is a sweep people turn off.
    # The well-known public resolvers are excluded too. `s.connect(("8.8.8.8", 80))`
    # is the standard idiom for discovering your own LAN address without sending
    # a packet, and flagging it teaches people to skim the output.
    (re.compile(rb"(?<![\d.])(?!127\.|0\.0\.0\.0|10\.|192\.168\.|169\.254\.|172\.(?:1[6-9]|2\d|3[01])\.|"
                rb"192\.0\.2\.|198\.51\.100\.|203\.0\.113\.|22[4-9]\.|23\d\.|"
                rb"8\.8\.8\.8|8\.8\.4\.4|1\.1\.1\.1|1\.0\.0\.1|9\.9\.9\.9)"
                rb"(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"), "public IPv4 address"),
]
SECRET_PATTERNS = [
    (re.compile(rb"(?:sk|pk|rk)-[A-Za-z0-9_\-]{20,}"), "api key shape"),
    (re.compile(rb"eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"), "jwt shape"),
    (re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "private key block"),
    (re.compile(rb"(?i)(?:password|passwd|secret|token)\s*[:=]\s*['\"][^'\"]{8,}['\"]"), "inline credential"),
]

SURFACES = [
    "text",
    "paths and filenames",
    "container metadata",
    "serialized objects",
    "commit messages",
    "new files",
]
NOT_COVERED = [
    "PDF object streams (the info dictionary is read; embedded streams are not)",
    "encrypted or password-protected archives",
    "any payload whose compression is not zip or zlib",
    "steganography, and coincidental byte runs that happen to spell a term",
    "whatever is in a surface nobody has thought of yet -- this list is the point",
]


class Finding(object):
    def __init__(self, surface, where, what, detail, redacted=False):
        self.surface = surface
        self.where = where
        self.what = what
        self.detail = detail
        self.redacted = redacted


def git(args, repo, binary=False):
    p = subprocess.run(["git"] + args, cwd=repo, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise RuntimeError("git %s failed: %s" % (" ".join(args),
                                                  p.stderr.decode("utf-8", "replace")[:200]))
    return p.stdout if binary else p.stdout.decode("utf-8", "replace")


def load_terms(repo, explicit):
    """Terms from outside the repo. An empty list is a refusal, never a clean pass."""
    candidates = []
    if explicit:
        candidates.append(explicit)
    if os.environ.get("MEMBOT_PREPUSH_TERMS"):
        candidates.append(os.environ["MEMBOT_PREPUSH_TERMS"])
    candidates.append(os.path.join(repo, "..", "prepush_terms.txt"))

    for c in candidates:
        if c and os.path.exists(c):
            terms = []
            with open(c, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        terms.append(line)
            if not terms:
                raise SystemExit(
                    "REFUSED: the term list at %s is empty.\n"
                    "A sweep with no terms reports clean, which is worse than no sweep." % c)
            return terms, os.path.abspath(c)
    raise SystemExit(
        "REFUSED: no term list found. Tried --terms, $MEMBOT_PREPUSH_TERMS, and\n"
        "  %s\n"
        "Copy prepush_terms.example.txt to a location OUTSIDE this repository and fill\n"
        "it in. It must never be committed: a scrub list names what it protects."
        % os.path.abspath(os.path.join(repo, "..", "prepush_terms.txt")))


# ----------------------------------------------------------------------------------
# Surface readers. Each takes raw blob bytes and yields (what, detail).
# ----------------------------------------------------------------------------------

def png_ancillary(blob):
    """Decode PNG ancillary chunk payloads, inflating zTXt/iCCP.

    A chunk whose first letter is lowercase is ancillary: no decoder needs it, so
    it can be removed with the pixels provably untouched. iTXt/tEXt/zTXt/eXIf/tIME
    are where authoring tools write document history, and that history is where the
    2026-11-20 absolute path came from.
    """
    out = []
    if blob[:8] != b"\x89PNG\r\n\x1a\n":
        return out
    i = 8
    while i + 8 <= len(blob):
        try:
            (ln,) = struct.unpack(">I", blob[i:i + 4])
        except struct.error:
            break
        typ = blob[i + 4:i + 8]
        data = blob[i + 8:i + 8 + ln]
        if typ[:1].islower():                      # ancillary
            payload = data
            if typ in (b"zTXt", b"iCCP"):
                nul = data.find(b"\x00")
                if nul >= 0:
                    import zlib
                    try:
                        payload = data[:nul] + b" " + zlib.decompress(data[nul + 2:])
                    except Exception:              # noqa: BLE001
                        payload = data
            out.append((typ.decode("latin1"), payload))
        i += 8 + ln + 4
        if typ == b"IEND":
            break
    return out


def office_docprops(blob):
    """.docx/.xlsx/.pptx are zips. docProps carries author, company and revision."""
    out = []
    import io
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            for name in zf.namelist():
                if name.startswith("docProps/") or name.endswith(".rels"):
                    try:
                        out.append((name, zf.read(name)))
                    except Exception:              # noqa: BLE001
                        pass
    except Exception:                              # noqa: BLE001
        pass
    return out


def pdf_info(blob):
    """The info dictionary only. Object streams are NOT inspected; see NOT_COVERED."""
    out = []
    for m in re.finditer(rb"/(?:Author|Creator|Producer|Title|Subject|Keywords)\s*\(([^)]{0,300})\)",
                         blob):
        out.append(("pdf info", m.group(0)))
    return out


def looks_textual(path, blob):
    ext = os.path.splitext(path)[1].lower()
    if ext in TEXT_EXT:
        return True
    if ext:
        return False
    return b"\x00" not in blob[:4096]


def scan_bytes(data, terms):
    """Returns (what, detail, redacted) triples."""
    hits = []
    low = data.lower()
    for t in terms:
        tb = t.encode("utf-8", "replace").lower()
        idx = low.find(tb)
        if idx >= 0:
            ctx = data[max(0, idx - 40):idx + len(tb) + 40]
            hits.append(("term", "%r near %r" % (t, _printable(ctx)), False))
    for rx, label in PATH_PATTERNS:
        m = rx.search(data)
        if m:
            hits.append((label, _printable(m.group(0)), False))
    for rx, label in SECRET_PATTERNS:
        m = rx.search(data)
        if m:
            # Never the value. A console is an ingest route.
            hits.append((label, "%d bytes at offset %d, value withheld"
                         % (len(m.group(0)), m.start()), True))
    return hits


def _printable(b, limit=120):
    s = b.decode("utf-8", "replace")
    s = "".join(ch if 32 <= ord(ch) < 127 else "." for ch in s)
    return s[:limit]


# ----------------------------------------------------------------------------------

def sweep(repo, local_ref, remote_ref, terms):
    findings = []
    covered = {s: 0 for s in SURFACES}

    local_files = [f for f in git(["ls-tree", "-r", "--name-only", local_ref], repo).splitlines() if f]
    try:
        remote_files = set(f for f in git(["ls-tree", "-r", "--name-only", remote_ref], repo).splitlines() if f)
        remote_known = True
    except RuntimeError:
        remote_files, remote_known = set(), False

    # ---- new files -------------------------------------------------------------
    # Diff the FILE LIST, not just contents. A file NEW to a published tree has
    # never been reviewed for publication; an edited one has been seen before.
    new_files = [f for f in local_files if f not in remote_files] if remote_known else []
    for f in new_files:
        findings.append(Finding("new files", f, "never published before",
                                "review this file on its own terms"))
    covered["new files"] = len(local_files)

    # ---- commit messages -------------------------------------------------------
    # Published with the code and NOT fixable by editing files, which is what
    # forced a squash on 2026-11-20.
    if remote_known:
        try:
            log = git(["log", "--format=%H%x00%B%x1e", "%s..%s" % (remote_ref, local_ref)], repo)
            for rec in log.split("\x1e"):
                if "\x00" not in rec:
                    continue
                sha, body = rec.split("\x00", 1)
                covered["commit messages"] += 1
                for what, detail, red in scan_bytes(body.encode("utf-8"), terms):
                    findings.append(Finding("commit messages", sha.strip()[:10], what, detail, red))
        except RuntimeError:
            pass

    # ---- per-file surfaces -----------------------------------------------------
    for path in local_files:
        ext = os.path.splitext(path)[1].lower()

        for what, detail, red in scan_bytes(path.encode("utf-8"), terms):
            findings.append(Finding("paths and filenames", path, what, detail, red))
        covered["paths and filenames"] += 1

        if ext in SERIALIZED_EXT:
            # Presence IS the finding. Opening it would be code execution.
            findings.append(Finding("serialized objects", path, "serialized object in a published tree",
                                    "not opened on purpose; unpickling is execution"))
            covered["serialized objects"] += 1
            continue

        try:
            blob = git(["show", "%s:%s" % (local_ref, path)], repo, binary=True)
        except RuntimeError:
            continue

        if looks_textual(path, blob):
            covered["text"] += 1
            for what, detail, red in scan_bytes(blob, terms):
                findings.append(Finding("text", path, what, detail, red))
            continue

        covered["container metadata"] += 1
        chunks = []
        if ext in BINARY_META_EXT:
            chunks += png_ancillary(blob)
            for m in re.finditer(rb"Exif\x00\x00", blob):
                chunks.append(("exif marker", blob[m.start():m.start() + 2048]))
        if ext in OFFICE_EXT:
            chunks += office_docprops(blob)
        if ext in PDF_EXT:
            chunks += pdf_info(blob)
        if not chunks:
            # No structured container we know. Still sweep the raw bytes, which
            # catches an uncompressed run and nothing more -- stated as such.
            chunks = [("raw bytes", blob)]
        for label, payload in chunks:
            for what, detail, red in scan_bytes(payload, terms):
                findings.append(Finding("container metadata", "%s [%s]" % (path, label),
                                        what, detail, red))

    return findings, covered, remote_known, new_files


def key_of(f):
    """Identity for comparing a finding across two refs.

    Includes `detail`, so an edited file whose context changed counts as
    introduced. Conservative in the direction that blocks.
    """
    return (f.surface, f.where, f.what, f.detail)


def classify(local_findings, remote_findings, remote_known):
    """Split findings into what THIS PUSH introduces and what is already published.

    *** THIS IS WHAT MAKES THE TOOL USABLE. *** The first real run reported
    "DO NOT PUSH, 11 findings" against a commit whose only change was REMOVING a
    leak, because a whole-tree sweep re-reports everything already on the remote.
    A verdict that blocks on findings the push did not introduce gets the tool
    switched off, and a tool that is off protects nothing.

      -> Same discipline as everywhere else: the verdict has to be computed about
         the right population. Rule 5 says diff the FILE LIST; this is that rule
         applied to the findings themselves.

    Pre-existing findings are still printed, because "already published" is not
    "fine" -- it is a backlog. They just do not block THIS push.

    If the remote ref could not be read, nothing can be shown to be pre-existing,
    so everything is treated as introduced. Fails closed.
    """
    if not remote_known:
        return list(local_findings), []
    already = {key_of(f) for f in remote_findings}
    introduced = [f for f in local_findings if key_of(f) not in already]
    pre_existing = [f for f in local_findings if key_of(f) in already]
    return introduced, pre_existing


# ----------------------------------------------------------------------------------
# Adjudication.
#
# *** AN ADJUDICATION RECORDS A DECISION. IT IS NOT AN IGNORE RULE. ***
#
# The need is real: some findings are correct and still fine to push. A collaborator
# credit is a term hit by construction. A documentation example contains a key
# SHAPE on purpose. Without somewhere to put those, the only options are editing
# the term list -- which blinds the sweep everywhere -- or ignoring the verdict,
# which is how a tool stops being read.
#
#   -> So the design constraint is the one `classify` taught: a verdict that blocks
#      on something a human has already decided about gets the tool switched off,
#      and a tool that is off protects nothing.
#
# FOUR THINGS THAT MAKE THIS A RECORD RATHER THAN A MUTE BUTTON:
#
#  1. IT NEVER SUPPRESSES. An adjudicated finding is printed, in its own section,
#     with who decided, when, and why. The verdict line carries the count. There
#     is no state of this tool in which a finding is known and not shown.
#
#  2. THE KEY IS CONTENT-BOUND. The id is a hash of (surface, where, what,
#     detail) -- the same tuple `key_of` uses. Change the file's content around
#     the hit and the id changes and the adjudication stops applying. An
#     adjudication therefore cannot outlive the thing it was about, which is the
#     failure mode of every ignore list ever written.
#
#  3. WHO AND WHY ARE REQUIRED. A line missing either is a refusal at load time,
#     not a warning. An unsigned, unexplained adjudication is a suppression with
#     paperwork, and six months later nobody can tell it from a mistake.
#
#  4. UNUSED ADJUDICATIONS ARE REPORTED. An entry matching nothing means either
#     the leak was fixed -- good, delete the line -- or the content drifted and
#     you believe you adjudicated something you did not. Both need saying; the
#     second is dangerous and is otherwise completely silent.
#
# AND IT LIVES OUTSIDE THE REPOSITORY, for the same reason the term list does,
# plus one more: because the file stores a HASH and never the matched text, it is
# not a second copy of the thing being protected. That is deliberate. A plaintext
# adjudication file would be a list of this project's secrets with reasons.
#
# ONE LINE PER DECISION:
#   <12-hex id> | <who> | <YYYY-MM-DD> | <reason>            (no expiry)
#   <12-hex id> | <who> | <YYYY-MM-DD> | until=YYYY-MM-DD | <reason>
#
# An `until` in the past does NOT stop blocking. It is reported as expired, which
# is the only honest reading of a decision whose own author put a date on it.
# ----------------------------------------------------------------------------------


def finding_id(f):
    """Short, stable, content-bound id for one finding.

    Hashed rather than written out so the adjudication file never contains the
    matched text. Twelve hex characters is 48 bits -- a collision needs ~16M
    findings at even odds, and this tool reports tens.
    """
    k = "\x1f".join([f.surface, f.where, f.what, f.detail])
    return hashlib.sha256(k.encode("utf-8")).hexdigest()[:12]


def load_adjudications(repo, explicit):
    """Decisions from outside the repo.

    *** AN ABSENT FILE IS NOT A REFUSAL, and this is the one place that differs
    from `load_terms`. *** No term list means the sweep reports clean while
    measuring nothing, which is worse than not running it. No adjudication file
    means every finding blocks -- the safe direction, and the correct starting
    state. Demanding one would make a first run impossible.
    """
    candidates = []
    if explicit:
        candidates.append(explicit)
    if os.environ.get("MEMBOT_PREPUSH_ADJUDICATIONS"):
        candidates.append(os.environ["MEMBOT_PREPUSH_ADJUDICATIONS"])
    candidates.append(os.path.join(repo, "..", "prepush_adjudications.txt"))

    path = None
    for c in candidates:
        if c and os.path.exists(c):
            path = c
            break
    if path is None:
        return {}, None

    out = {}
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 4:
                raise SystemExit(
                    "REFUSED: %s line %d is not an adjudication.\n"
                    "  want: <12-hex id> | <who> | <YYYY-MM-DD> | <reason>\n"
                    "  got : %s" % (path, n, line))
            fid, who, when = parts[0].lower(), parts[1], parts[2]
            until = None
            rest = parts[3:]
            if rest and rest[0].lower().startswith("until="):
                until = rest[0].split("=", 1)[1].strip()
                rest = rest[1:]
            reason = " | ".join(rest).strip()

            # Each of these is a refusal rather than a skip. A malformed line
            # that is quietly dropped is an adjudication the author believes is
            # in force, and they will not look again.
            if not re.match(r"^[0-9a-f]{12}$", fid):
                raise SystemExit("REFUSED: %s line %d: '%s' is not a 12-hex finding id."
                                 % (path, n, parts[0]))
            if not who:
                raise SystemExit("REFUSED: %s line %d has no name. An unsigned decision is"
                                 " not a decision." % (path, n))
            if not reason:
                raise SystemExit("REFUSED: %s line %d has no reason. The reason is the whole"
                                 " point: it is what the next person reads." % (path, n))
            for label, val in (("decided", when), ("until", until)):
                if val:
                    try:
                        datetime.date.fromisoformat(val)
                    except ValueError:
                        raise SystemExit("REFUSED: %s line %d: %s date '%s' is not YYYY-MM-DD."
                                         % (path, n, label, val))
            if not when:
                raise SystemExit("REFUSED: %s line %d has no date." % (path, n))
            if fid in out:
                raise SystemExit("REFUSED: %s line %d adjudicates %s twice. Two decisions about"
                                 " one finding means one of them is stale." % (path, n, fid))
            out[fid] = {"who": who, "when": when, "until": until, "reason": reason}
    return out, os.path.abspath(path)


def adjudicate(introduced, pre_existing, adj, today=None):
    """Split the blocking findings by whether a human has signed for them.

    Returns (blocking, signed, expired, unused_ids).

    `pre_existing` is passed in only so an adjudication of an already-published
    finding counts as USED. Without that, adjudicating a backlog item would
    report the entry as unused and invite someone to delete it.
    """
    today = today or datetime.date.today()
    blocking, signed, expired = [], [], []
    seen = set()
    for f in introduced:
        a = adj.get(finding_id(f))
        if a is None:
            blocking.append(f)
            continue
        seen.add(finding_id(f))
        if a["until"] and datetime.date.fromisoformat(a["until"]) < today:
            # Still blocks. The author set the date; honouring it is the point.
            expired.append((f, a))
            blocking.append(f)
        else:
            signed.append((f, a))
    for f in pre_existing:
        if finding_id(f) in adj:
            seen.add(finding_id(f))
    unused = sorted(set(adj) - seen)
    return blocking, signed, expired, unused


def report(findings, covered, terms_path, n_terms, remote_known, local_ref, remote_ref,
           adj=None, adj_path=None):
    print("PRE-PUSH SURFACE SWEEP")
    print("  pushing : %s" % local_ref)
    print("  onto    : %s%s" % (remote_ref, "" if remote_known else "   (NOT FETCHED - see below)"))
    print("  terms   : %d from %s" % (n_terms, terms_path))
    adj = adj or {}
    if adj_path:
        print("  signed  : %d adjudication(s) from %s" % (len(adj), adj_path))
    else:
        print("  signed  : no adjudication file - every finding blocks")
    print()
    if not remote_known:
        # The missing argument here printed a literal '%s' for as long as this
        # function has existed. Same shape as a RAISE bug found the same week in
        # a Postgres migration elsewhere: a format string promising a value
        # nobody passed, in SQL rather than in Python, and neither warns.
        #
        # ⚠ Another project's name was in this comment until the sweep flagged
        #   it on this file's own first publication. Fixed rather than
        #   adjudicated: a tool that leaks someone else's project name while
        #   explaining how not to leak things has no business shipping.
        #
        # ⭐ And a scrub names the ARTIFACT, never the RELATIONSHIP. The first
        #   rewrite of this comment said "a client migration", which scrubbed
        #   the name and then asserted something untrue about who that party is.
        #   ⇒ "a Postgres migration" is always safe and always correct;
        #     "client", "partner" and "customer" are claims that need checking.
        print("  WARNING: %s could not be read. New-file and commit-message surfaces were"
              % remote_ref)
        print("           NOT covered. Run `git fetch` first: a local ref cannot tell")
        print("           'unchanged' from 'not fetched'.")
        print()

    introduced, pre_existing = findings
    by_surface = {}
    for f in introduced:
        by_surface.setdefault(f.surface, []).append(f)

    print("SURFACES SCANNED")
    for s in SURFACES:
        n = len(by_surface.get(s, []))
        print("  %-22s %5d objects   %s" % (s, covered.get(s, 0),
                                            ("%d introduced" % n) if n else "nothing introduced"))
    print()
    print("SURFACES NOT COVERED - say this out loud instead of saying 'clean'")
    for s in NOT_COVERED:
        print("  - %s" % s)
    print()

    # Adjudication applies only to findings that would otherwise block. New
    # files are not a term hit and never blocked; signing for one would be
    # meaningless, so they are kept out of the split entirely.
    real_all = [f for f in introduced if f.surface != "new files"]
    pre_real = [f for f in pre_existing if f.surface != "new files"]
    real, signed, expired, unused = adjudicate(real_all, pre_real, adj)
    signed_ids = {finding_id(f) for f, _a in signed}

    if introduced:
        print("INTRODUCED BY THIS PUSH - these are the ones that matter")
        for s in SURFACES:
            for f in by_surface.get(s, []):
                tag = "[redacted]" if f.redacted else ""
                mark = "  SIGNED" if finding_id(f) in signed_ids else ""
                print("  %-22s %s   #%s%s" % (s, f.where, finding_id(f), mark))
                print("      %s: %s %s" % (f.what, f.detail, tag))
        print()

    if pre_existing:
        print("ALREADY PUBLISHED - a backlog, not a blocker for this push")
        for f in pre_existing:
            print("  %-22s %s   (%s)  #%s"
                  % (f.surface, f.where, f.what, finding_id(f)))
        print()

    # *** PRINTED, NEVER SUPPRESSED. *** This section is the whole difference
    # between an adjudication and an ignore rule, so it is not conditional on
    # anything except there being one.
    if signed:
        print("ADJUDICATED - decided by a person, still shown, not blocking")
        for f, a in signed:
            print("  #%s  %-22s %s" % (finding_id(f), f.surface, f.where))
            print("      %s / %s%s" % (a["who"], a["when"],
                                       ("  until " + a["until"]) if a["until"] else ""))
            print("      %s" % a["reason"])
        print()

    if expired:
        print("ADJUDICATION EXPIRED - these BLOCK again, and that is the author's doing")
        for f, a in expired:
            print("  #%s  %-22s %s" % (finding_id(f), f.surface, f.where))
            print("      %s put an expiry of %s on this. It has passed."
                  % (a["who"], a["until"]))
            print("      Decide it again, or fix it. Extending the date is a decision too.")
        print()

    if unused:
        # Either the leak is gone -- delete the line -- or the content drifted
        # and the author thinks a decision is in force that is not. The second
        # is the dangerous one and nothing else in this tool can see it.
        print("ADJUDICATIONS THAT MATCHED NOTHING - read these, do not ignore them")
        for fid in unused:
            a = adj[fid]
            print("  #%s  %s / %s" % (fid, a["who"], a["when"]))
            print("      %s" % a["reason"])
        print("  An id matches nothing when the finding is GONE (delete the line) or when")
        print("  the content around it CHANGED (the decision is no longer in force and the")
        print("  finding is blocking somewhere above under a new id).")
        print()

    new_only = [f for f in introduced if f.surface == "new files"]
    print("VERDICT")
    if real:
        print("  DO NOT PUSH. %d findings INTRODUCED across %d surfaces."
              % (len(real), len({f.surface for f in real})))
    elif new_only:
        # *** NOT "no hits introduced" IF ANY WERE SIGNED. *** `real` being empty
        # used to mean nothing was found. It can now also mean everything found
        # was adjudicated, and printing the old sentence in that case would be a
        # false statement in the output -- the exact failure this tool exists to
        # catch, committed by the tool.
        if signed:
            print("  %d new files. %d term or pattern hit(s) WERE introduced and every one"
                  % (len(new_only), len(signed)))
            print("  is adjudicated above. Nothing is unaccounted for; nothing is hidden.")
        else:
            print("  %d new files, and no term or pattern hits introduced." % len(new_only))
        print("  Review the new files on their own terms -- a file new to a published tree")
        print("  has never been looked at for publication -- then push.")
    elif signed:
        print("  %d term or pattern hit(s) were introduced, and all %d are adjudicated"
              % (len(signed), len(signed)))
        print("  above with a name, a date and a reason. Nothing blocks this push and")
        print("  nothing has been suppressed. If a reason reads thin to you now, it will")
        print("  read thinner to whoever finds the file published.")
    else:
        print("  Nothing introduced on the surfaces listed above. That is not the same as")
        print("  clean: the push is a one-way door, forks and caches outlive a force-push,")
        print("  and residual risk is unquantifiable rather than zero.")
    if unused:
        print()
        print("  %d adjudication(s) matched nothing. That does not block the push and it is"
              % len(unused))
        print("  not a clean bill either -- see the section above.")
    if pre_existing:
        print()
        print("  %d finding(s) are already on %s. They do not block this push and they are"
              % (len(pre_existing), remote_ref))
        print("  not resolved either. An ignore rule never untracked anything.")
    return 1 if real else 0


# ----------------------------------------------------------------------------------
# The control. A sweep that has never been shown to detect anything is not
# evidence, which is the same argument as the gauntlet's negative-control corpus.
# ----------------------------------------------------------------------------------

def self_test():
    import shutil
    d = tempfile.mkdtemp(prefix="prepush-selftest-")
    ok = []

    def check(label, cond):
        print("  [%s] %s" % ("PASS" if cond else "FAIL", label))
        ok.append(bool(cond))

    try:
        repo = os.path.join(d, "repo")
        os.makedirs(repo)
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.email", "t@t.test"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)

        # a baseline commit, so there is a "remote" to diff against
        with open(os.path.join(repo, "readme.md"), "w", encoding="utf-8") as fh:
            fh.write("nothing here\n")
        subprocess.run(["git", "add", "readme.md"], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=repo, check=True)
        subprocess.run(["git", "branch", "-q", "pretend-remote"], cwd=repo, check=True)

        # 1 - text
        with open(os.path.join(repo, "notes.md"), "w", encoding="utf-8") as fh:
            fh.write("a note about CANARYNAME and nothing else\n")
        # 2 - a path in a filename
        os.makedirs(os.path.join(repo, "CANARYNAME-dir"))
        with open(os.path.join(repo, "CANARYNAME-dir", "x.md"), "w", encoding="utf-8") as fh:
            fh.write("clean\n")
        # 3 - container metadata: a PNG whose iTXt holds the canary and a path
        png = _tiny_png_with_itxt(b"Description",
                                  b"saved D:\\Secret Dir\\CANARYNAME\\thing.png")
        with open(os.path.join(repo, "icon.png"), "wb") as fh:
            fh.write(png)
        # 4 - a serialized object
        with open(os.path.join(repo, "data.npz"), "wb") as fh:
            fh.write(b"PK\x03\x04not-really")
        subprocess.run(["git", "add", "notes.md", "CANARYNAME-dir/x.md", "icon.png", "data.npz"],
                       cwd=repo, check=True)
        # 5 - a commit message
        subprocess.run(["git", "commit", "-q", "-m", "work for CANARYNAME"], cwd=repo, check=True)

        terms_file = os.path.join(d, "terms.txt")
        with open(terms_file, "w", encoding="utf-8") as fh:
            fh.write("# test\nCANARYNAME\n")
        terms, tpath = load_terms(repo, terms_file)

        findings, covered, remote_known, newf = sweep(repo, "HEAD", "pretend-remote", terms)
        surfaces_hit = {f.surface for f in findings}

        print()
        print("SELF-TEST: a planted leak on every surface must be found")
        check("text", "text" in surfaces_hit)
        check("paths and filenames", "paths and filenames" in surfaces_hit)
        check("container metadata (PNG iTXt, which a text grep cannot reach)",
              "container metadata" in surfaces_hit)
        check("serialized objects (by presence, never opened)",
              "serialized objects" in surfaces_hit)
        check("commit messages", "commit messages" in surfaces_hit)
        check("new files", "new files" in surfaces_hit)
        check("the windows path inside the PNG was decoded",
              any("windows absolute path" == f.what for f in findings))
        check("remote ref was readable, so new-file diffing really ran", remote_known)

        # The refusal control: an empty term list must not report clean.
        empty = os.path.join(d, "empty.txt")
        with open(empty, "w", encoding="utf-8") as fh:
            fh.write("# only comments\n")
        refused = False
        try:
            load_terms(repo, empty)
        except SystemExit:
            refused = True
        check("CONTROL: an empty term list is REFUSED, not treated as clean", refused)

        # And a clean tree must come back with no term hits, or the sweep is just
        # shouting at everything.
        clean_repo = os.path.join(d, "clean")
        os.makedirs(clean_repo)
        subprocess.run(["git", "init", "-q"], cwd=clean_repo, check=True)
        subprocess.run(["git", "config", "user.email", "t@t.test"], cwd=clean_repo, check=True)
        subprocess.run(["git", "config", "user.name", "t"], cwd=clean_repo, check=True)
        with open(os.path.join(clean_repo, "a.md"), "w", encoding="utf-8") as fh:
            fh.write("ordinary prose\n")
        subprocess.run(["git", "add", "a.md"], cwd=clean_repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "ordinary commit"], cwd=clean_repo, check=True)
        cf, _cov, _rk, _nf = sweep(clean_repo, "HEAD", "HEAD", terms)
        check("CONTROL: a clean tree yields no term or pattern hits",
              not [f for f in cf if f.surface != "new files"])

        print()
        print("  introduced vs already-published, which is what the verdict turns on")
        base, _c, _r, _n = sweep(repo, "pretend-remote", "pretend-remote", terms)
        base = [f for f in base if f.surface != "new files"]
        intro, pre = classify([f for f in findings if f.surface != "new files"], base, True)
        check("the planted leaks are INTRODUCED, not written off as pre-existing",
              any(f.surface == "container metadata" for f in intro))
        check("and the baseline's own findings are not re-reported as introduced",
              not [f for f in intro if key_of(f) in {key_of(b) for b in base}])

        # A finding present on BOTH refs must be classified pre-existing, or a
        # commit that only removes a leak gets blocked by the rest of the tree --
        # which is exactly what the first real run did.
        same, _c2, _r2, _n2 = sweep(repo, "HEAD", "HEAD", terms)
        same = [f for f in same if f.surface != "new files"]
        intro2, pre2 = classify(same, same, True)
        check("CONTROL: a ref compared against ITSELF introduces nothing", not intro2)
        check("CONTROL: and reports those findings as already published", len(pre2) == len(same))

        # Fails closed when the remote is unreadable: nothing may be called
        # pre-existing on the strength of a ref we could not read.
        intro3, pre3 = classify(same, [], False)
        check("CONTROL: an unreadable remote treats everything as introduced",
              len(intro3) == len(same) and not pre3)

        # ------------------------------------------------------------------
        print()
        print("  adjudication - a record, and the controls that keep it one")
        real = [f for f in findings if f.surface != "new files"]
        if not real:
            check("FIXTURE: there is at least one blocking finding to adjudicate", False)
        else:
            target = real[0]
            tid = finding_id(target)
            check("a finding has a 12-hex id", bool(re.match(r"^[0-9a-f]{12}$", tid)))
            check("the id is stable across calls", tid == finding_id(target))

            good = {tid: {"who": "Andy", "when": "2026-11-22", "until": None,
                          "reason": "a credited collaborator, not a customer"}}
            blk, sgn, exp, unused = adjudicate(real, [], good)
            check("an adjudicated finding stops blocking", tid not in {finding_id(f) for f in blk})
            check("and the others still block", len(blk) == len(real) - 1)
            # *** The claim in the header is "it never suppresses". Asserted,
            #     not asserted-in-prose: the finding must come back in `signed`.
            check("NEVER SUPPRESSED: it comes back in the signed list",
                  len(sgn) == 1 and finding_id(sgn[0][0]) == tid)
            check("with the name and the reason attached",
                  sgn[0][1]["who"] == "Andy" and "collaborator" in sgn[0][1]["reason"])
            check("and it is not reported unused", not unused)

            # *** THE CONTROL THAT MATTERS. *** An adjudication keyed loosely is
            # a blanket off-switch. One byte of changed context must break it.
            drifted = Finding(target.surface, target.where, target.what,
                              target.detail + "x", target.redacted)
            check("CONTROL: one changed byte of detail changes the id",
                  finding_id(drifted) != tid)
            blk2, sgn2, _e2, un2 = adjudicate([drifted], [], good)
            check("CONTROL: so the adjudication STOPS APPLYING and it blocks again",
                  len(blk2) == 1 and not sgn2)
            check("CONTROL: and the now-dangling entry is reported as unused", un2 == [tid])

            # An expiry the author set must be honoured, or the date is decoration.
            stale = {tid: dict(good[tid], until="2026-01-01")}
            blk3, sgn3, exp3, _u3 = adjudicate(real, [], stale,
                                               today=datetime.date(2026, 11, 22))
            check("CONTROL: an EXPIRED adjudication does not suppress - it blocks",
                  tid in {finding_id(f) for f in blk3} and not sgn3)
            check("and is reported as expired rather than as unsigned", len(exp3) == 1)
            future = {tid: dict(good[tid], until="2027-01-01")}
            blk4, sgn4, exp4, _u4 = adjudicate(real, [], future,
                                               today=datetime.date(2026, 11, 22))
            check("CONTROL: an unexpired one does apply, so the date is read either way",
                  len(sgn4) == 1 and not exp4 and len(blk4) == len(real) - 1)

            # An adjudication of a backlog item counts as used, or the report
            # would invite deleting a decision that is doing its job.
            _b5, _s5, _e5, un5 = adjudicate([], real, good)
            check("adjudicating an already-published finding counts as USED", not un5)

            # Load-time refusals. Each one is a line someone would otherwise
            # believe was in force.
            def refuses(body, label):
                p = os.path.join(d, "adj-%d.txt" % len(ok))
                with open(p, "w", encoding="utf-8") as fh:
                    fh.write(body)
                try:
                    load_adjudications(repo, p)
                except SystemExit:
                    check(label, True)
                    return
                check(label, False)

            refuses("%s | | 2026-11-22 | a reason\n" % tid, "REFUSES an unsigned adjudication")
            refuses("%s | Andy | 2026-11-22 |\n" % tid, "REFUSES one with no reason")
            refuses("%s | Andy | 22-11-2026 | a reason\n" % tid, "REFUSES a non-ISO date")
            refuses("notahash | Andy | 2026-11-22 | a reason\n", "REFUSES a malformed id")
            refuses("%s | A | 2026-11-22 | r\n%s | B | 2026-11-22 | r2\n" % (tid, tid),
                    "REFUSES the same finding adjudicated twice")
            refuses("%s | Andy | 2026-11-22 | until=nope | a reason\n" % tid,
                    "REFUSES a malformed until= date")

            # And the one case that must NOT refuse.
            # *** The env var is cleared for this check. *** Without that, a
            # machine with MEMBOT_PREPUSH_ADJUDICATIONS set loads the REAL file
            # and this control fails for a reason that has nothing to do with
            # the code -- a test whose result depends on the tester's shell.
            p = os.path.join(d, "adj-none.txt")
            saved_env = os.environ.pop("MEMBOT_PREPUSH_ADJUDICATIONS", None)
            try:
                loaded, lp = load_adjudications(repo, p)
            finally:
                if saved_env is not None:
                    os.environ["MEMBOT_PREPUSH_ADJUDICATIONS"] = saved_env
            check("CONTROL: an ABSENT adjudication file is not a refusal - it blocks all",
                  loaded == {} and lp is None)
            p2 = os.path.join(d, "adj-ok.txt")
            with open(p2, "w", encoding="utf-8") as fh:
                fh.write("# comment\n\n%s | Andy Grossberg | 2026-11-22 | until=2027-01-01 | "
                         "reason with | a pipe in it\n" % tid)
            loaded2, _lp2 = load_adjudications(repo, p2)
            check("a well-formed file loads, including until= and a pipe in the reason",
                  loaded2[tid]["until"] == "2027-01-01"
                  and loaded2[tid]["reason"] == "reason with | a pipe in it"
                  and loaded2[tid]["who"] == "Andy Grossberg")
    finally:
        shutil.rmtree(d, ignore_errors=True)

    print()
    print("SELF-TEST VERDICT: %s  (%d/%d)"
          % ("PASS" if all(ok) else "FAIL", sum(1 for x in ok if x), len(ok)))
    return 0 if all(ok) else 1


def _tiny_png_with_itxt(key, text):
    import zlib

    def chunk(typ, data):
        return (struct.pack(">I", len(data)) + typ + data
                + struct.pack(">I", zlib.crc32(typ + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    raw = b"\x00\xff\xff\xff"
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"iTXt", key + b"\x00\x00\x00\x00\x00" + text)
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", default=".", help="repository to sweep")
    ap.add_argument("--local", default="HEAD", help="the ref you are about to push")
    ap.add_argument("--remote", default="origin/main", help="the ref you are pushing onto")
    ap.add_argument("--terms", default=None, help="term list OUTSIDE the repo")
    ap.add_argument("--adjudications", default=None,
                    help="signed decisions, OUTSIDE the repo. Absent is fine and means"
                         " every finding blocks.")
    ap.add_argument("--self-test", action="store_true", help="prove the sweep can detect")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    repo = os.path.abspath(args.repo)
    terms, tpath = load_terms(repo, args.terms)
    adj, apath = load_adjudications(repo, args.adjudications)
    local_findings, covered, remote_known, _new = sweep(repo, args.local, args.remote, terms)
    remote_findings = []
    if remote_known:
        # The remote ref is swept too, so "already published" is measured rather
        # than assumed. Its own new-file surface is meaningless here and dropped.
        remote_findings, _c, _rk, _n = sweep(repo, args.remote, args.remote, terms)
        remote_findings = [f for f in remote_findings if f.surface != "new files"]
    split = classify(local_findings, remote_findings, remote_known)
    return report(split, covered, tpath, len(terms), remote_known, args.local, args.remote,
                  adj=adj, adj_path=apath)


if __name__ == "__main__":
    sys.exit(main())
