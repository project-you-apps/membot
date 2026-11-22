"""THE GAUNTLET -- gate 1, Admissible. Verify before materialize.

DESIGN-the-gauntlet-verify-before-materialize-2026-11-12.md, section 3:

    | 1 | Admissible  | is this FILE safe to open? | headers, shape and size BEFORE
                                                     allocation, duplicate and
                                                     overlapping members, bounded
                                                     JSON, allocation bounds |
    | 2 | Authentic   | is it what it claims to be? | not built: needs a signature, OPEN Q1
    | 3 | Authorized  | may THIS CALLER open it?    | not built: needs A1 identity

Andy's ruling, 2026-11-12: *"everything needs to pass through it for security, so it
should be its own module."* That is the architectural reason and not a naming one -- a gate
everything passes through cannot also be a thing with reasons to let you by.

WHY THIS FILE IMPORTS NOTHING
-----------------------------
Stdlib only. In particular it does NOT import numpy, and it does not import `cart_io`.

  * Not numpy, because `np.load` is the mechanism we are standing in front of, and because
    a gate with no third-party dependency can be vendored into all five products --
    membot, vector-plus-studio-repo, desktop-builder, report-builder, membot_vendored --
    without dragging a version matrix along with it. An `.npy` header is a magic string, a
    version, a length and a plain-text Python dict literal. Reading that needs `struct` and
    `ast.literal_eval`. Constructing a dtype is not required and is therefore not done.

  * Not `cart_io`, because a gate built on a reader inherits the reader's result shape.
    Measured 2026-11-20: `read_surface_unopened` returns `members` as a dict keyed by member
    name, so an archive carrying two members called `embeddings.npy` is reported as carrying
    one. The condition is not merely unseen, it is ERASED. A gate that asked that function
    what the members were could not refuse A05 at all.
      -> `membot_vendored` is a reader, not the gate. Neither is `cart_io`. The gate reads
         the archive itself.

THERE IS NO WAY TO TURN THIS OFF
--------------------------------
No `on_untrusted="allow"`, no `strict=False`, no environment variable. The fleet's
`UnanswerableFilter` raises only when a caller opts in via `on_unanswerable="raise"`, which
is defensible for a FILTER and unacceptable for a GATE, per Andy's ruling that security has
to be automatic as part of making a cart because anything optional is off in the field.

Two consequences, both deliberate:

  * `admit()` RAISES rather than returning a bool. A bool can be ignored by writing
    `admit(p)` on a line by itself and reading on. An exception cannot.
  * A check that cannot be evaluated raises `CannotEvaluate`, which is a refusal. We do not
    have a "could not tell" outcome, because every fails-open bug we have found this month
    was a check that answered "fine" when it could not actually check:
    `provenance_link` degrading when an import was missing, `is_trusted_directory` with a
    second clause that defeated the first, `verify_manifest` returning success when the
    manifest was ABSENT, and the vendored filters returning everything for an unparsed key.
    One shape, four modules, three authors.

WHAT A PASS FROM THIS GATE DOES NOT MEAN
----------------------------------------
It means: opening this archive's headers did not require trusting it, and nothing in its
structure will execute code or exhaust memory when it is opened WITHOUT pickle.

It does NOT mean the cart is genuine, undamaged, or yours to read:

  * An ABSENT manifest passes gate 1. That is correct -- a missing sidecar does not make a
    file dangerous to open -- and it is recorded as `skipped`, never as a pass. `verify_
    manifest` returning True for "no manifest (legacy cartridge)" is the exact bug this
    distinction exists to avoid repeating one layer up.
  * A manifest that AGREES with its cart proves nothing about authorship. `save_cartridge`
    regenerates the manifest, so a cart altered and resaved agrees perfectly. That is gate 2
    and it needs a signature, which needs OPEN Q1.
  * Who is asking is gate 3, which needs A1 identity. Agents share one key today, so no
    caller is distinguishable from another.

THE LIMITS ARE MEASURED, NOT GUESSED
------------------------------------
Every threshold below was set against 43 distinct real cartridges measured 2026-11-20, and
the margin to both the real maximum and the hostile control is stated at the constant. A
threshold with no measurement behind it is a guess wearing a number.

  *** 22 of those 43 carts (51%) carry object arrays -- `passages` in 21, `compressed_texts`
      in 20, `per_pattern_meta` in 5. So A10 refuses half of everything we own. That is not
      a reason for an exception mechanism. It is Andy's "rebuild, do not convert" ruling
      arriving with a number attached: the refusal list IS the rebuild backlog, and
      `scan()` prints it. Enforcing this gate on the load path waits for that rebuild; the
      gate being correct does not.
"""

import ast
import json
import os
import stat
import struct
import zipfile

__all__ = [
    "admit", "report", "scan", "Limits",
    "GauntletRefusal", "NotAdmissible", "CannotEvaluate",
]


# ----------------------------------------------------------------------------------
# Limits. Each one states the real maximum it must not refuse and the hostile value
# it must refuse, so a future reader can retune it against evidence rather than feel.
# ----------------------------------------------------------------------------------

class Limits(object):
    # Largest real cart measured: longmemeval-s at 701.2 MB. 8 GiB leaves an order of
    # magnitude for a corpus several times larger than anything we have built.
    MAX_FILE_BYTES = 8 * (1 << 30)

    # Largest real declared total: 599.8 MB. The absurd-allocation control declares
    # 8,192 GiB from a 0.4 KB file. 16 GiB sits ~27x above the real max and 512x below
    # the control, so neither side is close to the line.
    MAX_DECLARED_BYTES = 16 * (1 << 30)

    # Same bound applied per member, so one array cannot consume the whole budget.
    MAX_MEMBER_DECLARED_BYTES = 16 * (1 << 30)

    # Real declared/file ratios run 0.03x to 9.87x (median 0.96x) -- embeddings are
    # near-incompressible, so a real cart barely expands. The decompression-bomb control
    # declares 1,017x. 200x is 20x above the real maximum and 5x below the control.
    MAX_EXPANSION_RATIO = 200

    # Real member counts run 2 to 31 (the 31 is papers_with_figures, which carries
    # images). 128 is 4x the observed maximum.
    MAX_MEMBERS = 128

    # An .npy header is a one-line dict literal; real ones are well under 1 KB. 64 KiB is
    # absurdly generous and still bounds what ast.literal_eval is handed.
    MAX_HEADER_BYTES = 64 * 1024

    # Real manifests measured 0.1 KB to 1.0 KB. The oversized-JSON control is 8 MB.
    # 1 MiB is 1,000x the real maximum and 8x below the control.
    MAX_MANIFEST_BYTES = 1 << 20

    # json.load recurses, so depth is a C-stack attack independent of size. Real
    # manifests are flat: depth 2.
    MAX_MANIFEST_DEPTH = 32


# ----------------------------------------------------------------------------------
# Refusals. Each carries the gate and the check id, because a run that reports
# "9 rejected" without saying why cannot distinguish a working gate from a gate
# that rejects everything.
# ----------------------------------------------------------------------------------

class GauntletRefusal(Exception):
    gate = 0

    def __init__(self, check, detail):
        self.check = check
        self.detail = detail
        super(GauntletRefusal, self).__init__(
            "gate %d refused at %s: %s" % (self.gate, check, detail))


class NotAdmissible(GauntletRefusal):
    """Gate 1. This file is not safe to open."""
    gate = 1


class CannotEvaluate(GauntletRefusal):
    """A check could not be performed. That is a refusal, not an unknown."""
    gate = 1


# ----------------------------------------------------------------------------------
# .npy header parsing, as text. No dtype is ever constructed.
# ----------------------------------------------------------------------------------

_MAGIC = b"\x93NUMPY"

# Bytes per element, by dtype kind character. 'U' is UCS-4 in numpy, so 4 bytes per
# character. 'O' is a POINTER, which is the entire problem: its 8 bytes say nothing
# about the pickle behind them, so an object array's declared size is meaningless and
# A10 refuses it before any size check could be misled by that.
_WIDTH_PER_CHAR = {"U": 4}


def _itemsize(descr):
    """Bytes per element from a descr string like '<f8', '|O', '<U12'.

    Returns None when the descr is a structured/unparseable form, which is a
    CannotEvaluate rather than a zero.
    """
    if not isinstance(descr, str) or not descr:
        return None
    body = descr.lstrip("<>=|")
    if not body:
        return None
    kind, rest = body[0], body[1:]
    if kind == "O":
        return 8                      # a pointer; A10 refuses these outright
    try:
        n = int(rest) if rest else 1
    except ValueError:
        return None
    return n * _WIDTH_PER_CHAR.get(kind, 1)


def _is_object_descr(descr):
    return isinstance(descr, str) and descr.lstrip("<>=|").startswith("O")


def _read_npy_header(fh, member):
    """Magic, version, header length, then a dict literal. Nothing after it is read.

    Returns None for a member that is not an .npy at all, which the caller treats as a
    non-array member rather than an error.
    """
    head = fh.read(8)
    if len(head) < 8 or head[:6] != _MAGIC:
        return None
    major = head[6]
    if major == 1:
        raw = fh.read(2)
        if len(raw) < 2:
            raise CannotEvaluate("A09", "%s: truncated header length" % member)
        (hlen,) = struct.unpack("<H", raw)
    elif major in (2, 3):
        raw = fh.read(4)
        if len(raw) < 4:
            raise CannotEvaluate("A09", "%s: truncated header length" % member)
        (hlen,) = struct.unpack("<I", raw)
    else:
        raise NotAdmissible("A09", "%s: unknown .npy version %d" % (member, major))

    if hlen > Limits.MAX_HEADER_BYTES:
        raise NotAdmissible(
            "A09", "%s: header is %d bytes, limit %d" % (member, hlen, Limits.MAX_HEADER_BYTES))

    body = fh.read(hlen)
    if len(body) < hlen:
        raise CannotEvaluate("A09", "%s: header truncated at %d of %d"
                             % (member, len(body), hlen))
    try:
        d = ast.literal_eval(body.decode("latin1").strip())
    except (ValueError, SyntaxError, MemoryError, RecursionError) as e:
        # literal_eval evaluates literals only -- it cannot call anything -- but it
        # still parses, and parsing is a stack. A refusal, never a traceback.
        raise NotAdmissible("A09", "%s: unparseable header (%s)" % (member, type(e).__name__))
    if not isinstance(d, dict) or "descr" not in d or "shape" not in d:
        raise NotAdmissible("A09", "%s: header is not an .npy header dict" % member)
    return d


def _declared_bytes(header, member):
    descr, shape = header.get("descr"), header.get("shape")
    if not isinstance(shape, (tuple, list)):
        raise NotAdmissible("A11", "%s: shape is %r" % (member, type(shape).__name__))
    size = _itemsize(descr)
    if size is None:
        raise CannotEvaluate("A11", "%s: cannot size descr %r" % (member, descr))
    count = 1
    for dim in shape:
        if not isinstance(dim, int) or dim < 0:
            raise NotAdmissible("A11", "%s: shape dimension %r" % (member, dim))
        count *= dim
        if count * size > Limits.MAX_MEMBER_DECLARED_BYTES:
            # Checked INSIDE the loop, so a shape of (2**40, 2**40) is refused without
            # multiplying it out. Headers before allocation means headers before
            # arithmetic that can itself be the attack.
            raise NotAdmissible(
                "A11", "%s: declares more than %d bytes" % (member, Limits.MAX_MEMBER_DECLARED_BYTES))
    return count * size


# ----------------------------------------------------------------------------------
# Member-name safety.
# ----------------------------------------------------------------------------------

def _unsafe_name(name):
    if not name or name != name.strip():
        return "empty or padded"
    if any(ord(c) < 32 or ord(c) == 127 for c in name):
        return "control character"
    if "\\" in name:
        return "backslash separator"
    if name.startswith("/") or (len(name) > 1 and name[1] == ":"):
        return "absolute path"
    parts = name.split("/")
    if ".." in parts:
        return "parent traversal"
    if any(p in ("", ".") for p in parts[:-1]):
        return "empty or dot path component"
    return None


# ----------------------------------------------------------------------------------
# The gate.
# ----------------------------------------------------------------------------------

def report(path):
    """Run gate 1 and return what was CHECKED. Raises on refusal.

    The returned dict names the checks that actually ran, never the checks that were
    configured. A debug field that echoes the request is indistinguishable from one that
    reports the truth, which is the idiom taken from the fleet's split of `filter_applied`
    from `filter_requested`.
    """
    ran = []
    facts = {"path": path, "gate": 1, "checks_run": ran, "skipped": {}, "members": []}

    def done(check):
        ran.append(check)

    # ---- A01 the path -------------------------------------------------------------
    try:
        st = os.lstat(path)
    except OSError as e:
        raise CannotEvaluate("A01", "cannot stat: %s" % e)
    if stat.S_ISLNK(st.st_mode):
        raise NotAdmissible("A01", "path is a symlink")
    if not stat.S_ISREG(st.st_mode):
        raise NotAdmissible("A01", "not a regular file")
    done("A01")

    # ---- A02 file size ------------------------------------------------------------
    on_disk = st.st_size
    if on_disk == 0:
        raise NotAdmissible("A02", "file is empty")
    if on_disk > Limits.MAX_FILE_BYTES:
        raise NotAdmissible("A02", "%d bytes exceeds %d" % (on_disk, Limits.MAX_FILE_BYTES))
    facts["file_bytes"] = on_disk
    done("A02")

    # ---- A03 is it a zip at all ---------------------------------------------------
    try:
        zf = zipfile.ZipFile(path)
    except zipfile.BadZipFile as e:
        raise NotAdmissible("A03", "not a zip archive: %s" % e)
    except OSError as e:
        raise CannotEvaluate("A03", "cannot open: %s" % e)
    done("A03")

    try:
        try:
            infos = zf.infolist()
            names = zf.namelist()
        except (zipfile.BadZipFile, OSError, ValueError) as e:
            raise NotAdmissible("A03", "central directory unreadable: %s" % e)

        # ---- A04 member count -----------------------------------------------------
        if len(names) > Limits.MAX_MEMBERS:
            raise NotAdmissible("A04", "%d members exceeds %d" % (len(names), Limits.MAX_MEMBERS))
        if not names:
            raise NotAdmissible("A04", "archive has no members")
        facts["member_count"] = len(names)
        done("A04")

        # ---- A05 duplicate names --------------------------------------------------
        # Counted from namelist(), NOT from a dict keyed by name. A dict cannot hold
        # the condition, which is how it got erased in the reader.
        if len(names) != len(set(names)):
            dupes = sorted({n for n in names if names.count(n) > 1})
            raise NotAdmissible("A05", "duplicate member name(s): %s" % ", ".join(dupes))
        done("A05")

        # ---- A06 / A07 local headers, offsets and overlap -------------------------
        # Read every local header for real. Three distinct attacks live here: two
        # central entries pointing at one local header, a local header whose name
        # disagrees with the central directory's, and data ranges that overlap.
        ranges = []
        with open(path, "rb") as raw:
            for zi in infos:
                raw.seek(zi.header_offset)
                lh = raw.read(30)
                if len(lh) < 30 or lh[:4] != b"PK\x03\x04":
                    raise NotAdmissible(
                        "A06", "%s: no local header at offset %d" % (zi.filename, zi.header_offset))
                n_len, e_len = struct.unpack("<HH", lh[26:30])
                local_name = raw.read(n_len)
                try:
                    local_name = local_name.decode("utf-8")
                except UnicodeDecodeError:
                    local_name = local_name.decode("latin1")
                if local_name != zi.filename:
                    raise NotAdmissible(
                        "A06", "central directory says %r, local header says %r"
                        % (zi.filename, local_name))
                start = zi.header_offset + 30 + n_len + e_len
                end = start + zi.compress_size
                if end > on_disk:
                    raise NotAdmissible(
                        "A06", "%s: data runs %d bytes past end of file" % (zi.filename, end - on_disk))
                ranges.append((start, end, zi.filename))
        done("A06")

        ranges.sort()
        for i in range(1, len(ranges)):
            prev_start, prev_end, prev_name = ranges[i - 1]
            start, _end, name = ranges[i]
            if start < prev_end:
                raise NotAdmissible(
                    "A07", "%s and %s share bytes %d..%d" % (prev_name, name, start, prev_end))
        done("A07")

        # ---- A08 member names -----------------------------------------------------
        for n in names:
            why = _unsafe_name(n)
            if why is not None:
                raise NotAdmissible("A08", "member name %r: %s" % (n, why))
        done("A08")

        # ---- A09 / A10 / A11 headers, object arrays, declared sizes ---------------
        total_declared = 0
        object_members = []
        for zi in infos:
            try:
                fh = zf.open(zi)
            except (zipfile.BadZipFile, OSError, RuntimeError) as e:
                raise NotAdmissible("A09", "%s: cannot read member (%s)" % (zi.filename, e))
            try:
                header = _read_npy_header(fh, zi.filename)
            finally:
                fh.close()
            if header is None:
                facts["members"].append({"name": zi.filename, "npy": False})
                continue
            descr = header.get("descr")
            if _is_object_descr(descr):
                object_members.append(zi.filename)
            nbytes = _declared_bytes(header, zi.filename)
            total_declared += nbytes
            facts["members"].append({
                "name": zi.filename, "npy": True, "descr": descr,
                "shape": list(header.get("shape") or ()), "declared_bytes": nbytes,
            })
        done("A09")

        # A10 is the actual bug. An object array is a pickle, and a pickle is code.
        if object_members:
            raise NotAdmissible(
                "A10", "object dtype in %s -- opening this requires allow_pickle=True, "
                       "which executes code" % ", ".join(sorted(object_members)))
        done("A10")

        if total_declared > Limits.MAX_DECLARED_BYTES:
            raise NotAdmissible(
                "A11", "declares %d bytes in total, limit %d"
                % (total_declared, Limits.MAX_DECLARED_BYTES))
        facts["declared_bytes"] = total_declared
        done("A11")

        # ---- A12 expansion ratio --------------------------------------------------
        ratio = total_declared / float(on_disk)
        if ratio > Limits.MAX_EXPANSION_RATIO:
            raise NotAdmissible(
                "A12", "declares %.0fx its own size (%d from %d bytes), limit %dx"
                % (ratio, total_declared, on_disk, Limits.MAX_EXPANSION_RATIO))
        facts["expansion_ratio"] = round(ratio, 3)
        done("A12")
    finally:
        zf.close()

    # ---- A13 the manifest sidecar -------------------------------------------------
    man_path = (path[:-4] + "_manifest.json") if path.endswith(".npz") else (path + "_manifest.json")
    if not os.path.exists(man_path):
        # ABSENT IS NOT A PASS. `verify_manifest` returning True for "no manifest
        # (legacy cartridge)" is the bug this line exists to not repeat. Gate 1 only
        # bounds what is there; whether a manifest is REQUIRED is gate 2's question.
        facts["skipped"]["A13"] = "no manifest sidecar; absence is gate 2's question, not a pass"
    else:
        man_size = os.path.getsize(man_path)
        if man_size > Limits.MAX_MANIFEST_BYTES:
            raise NotAdmissible(
                "A13", "manifest is %d bytes, limit %d" % (man_size, Limits.MAX_MANIFEST_BYTES))
        try:
            with open(man_path, "rb") as fh:
                blob = fh.read(Limits.MAX_MANIFEST_BYTES + 1)
        except OSError as e:
            raise CannotEvaluate("A13", "manifest unreadable: %s" % e)
        depth = _max_bracket_depth(blob)
        if depth > Limits.MAX_MANIFEST_DEPTH:
            # Checked on the BYTES, before json.load, because json.load recurses and
            # the recursion is the attack. A depth check that runs after parsing has
            # already lost.
            raise NotAdmissible(
                "A13", "manifest nests %d deep, limit %d" % (depth, Limits.MAX_MANIFEST_DEPTH))
        try:
            json.loads(blob.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as e:
            raise NotAdmissible("A13", "manifest is not valid JSON: %s" % str(e)[:60])
        facts["manifest_bytes"] = man_size
        done("A13")

    return facts


def _max_bracket_depth(blob):
    """Nesting depth from the raw bytes, without parsing. Quote-aware, escape-aware."""
    depth = maxd = 0
    in_str = esc = False
    for b in blob:
        c = chr(b) if isinstance(b, int) else b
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
            if depth > maxd:
                maxd = depth
        elif c in "]}":
            depth -= 1
    return maxd


def admit(path):
    """Gate 1. Returns the facts that were checked, raises NotAdmissible on refusal.

    There is no boolean form and no way to disable it. A caller who wants to know
    without raising calls `scan`.
    """
    return report(path)


def scan(paths):
    """Grade many carts without raising. Returns (admitted, refused).

    `refused` is a list of (path, check, detail) -- and for the 22 carts measured on
    2026-11-20 as carrying object arrays, that list is the rebuild backlog rather than
    a list of failures.
    """
    admitted, refused = [], []
    for p in paths:
        try:
            admit(p)
            admitted.append(p)
        except GauntletRefusal as e:
            refused.append((p, e.check, e.detail))
    return admitted, refused
