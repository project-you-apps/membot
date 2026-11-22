"""The gauntlet's negative-control corpus -- step 3 of the design, and it comes BEFORE the gates.

DESIGN-the-gauntlet-verify-before-materialize-2026-11-12.md, section 8:

    | 3 | the negative-control corpus | before the gates, so each gate is written
                                        against a file that must fail |

That ordering is the whole point of this file. A gate written first and tested second gets
tested against whatever it happens to do. A gate written against a file that MUST be refused
has its obligation fixed before a line of it exists.

So every entry below is a SPECIFICATION, not a test of existing behavior. Each one names:

  * the hostile condition, built for real rather than described
  * which gate must refuse it -- 1 Admissible, 2 Authentic, 3 Authorized
  * why, in one line, so a future reader can tell a deliberate control from a leftover

HOW TO READ THE FIRST RUN
-------------------------
Today there is no gate. `cart_gauntlet` does not exist, which is step 4. So the GATE column
reads "no gate" on every row including the clean cart, and that is the correct output: it is
this project's standing discipline of verifying a control FAILS before trusting that it
passes. When gate 1 lands, this same runner grades it, and the rows that must flip are
already written down.

The SURFACE column is a real measurement rather than a placeholder. `cart_io.read_surface_
unopened` exists as of 2026-11-19 and reads .npy headers out of the zip without unpickling.
It is not a gate -- it describes, it never refuses -- but it is the only instrument we have
that looks at a cart without executing it, so the run reports which hostile conditions it can
already SEE. A condition it cannot see is one gate 1 has to learn about from scratch; a
condition it can see is one gate 1 only has to act on.

  -> That distinction is the reason this file measures instead of assuming. Guessing which
     half we already had is how work gets rebuilt.

NOTHING HERE IS COMMITTED AS A FILE
-----------------------------------
The corpus is GENERATED into a temp directory on every run and deleted afterwards (--keep
overrides). Hostile archives are never tracked:

  * carts and sidecars must not go into repos that get published, and this repo has a
    public remote
  * a 32 MB decompression bomb in git history is permanent
  * a generated corpus cannot drift out of step with the builder that documents it

WHAT THIS FILE DOES NOT CLAIM
-----------------------------
It does not claim the list is complete. Three controls are declared and marked blocked
rather than quietly dropped, because the gate they belong to is not designable yet:
gate 2 needs the signature decision (OPEN Q1, which wants deployment facts first -- who can
hold a key depends on whose boundary the thing runs inside) and gate 3 is A1 identity. Declaring them keeps them from being forgotten; building them now would be
building against an undecided spec.

Stdlib plus numpy. No pytest, so it runs wherever the loader runs.
"""

import argparse
import json
import os
import shutil
import struct
import sys
import tempfile
import zipfile
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ----------------------------------------------------------------------------------
# Console output is ASCII only. A cp1252 console raises UnicodeEncodeError on marker
# glyphs and takes the whole run down with it, which has cost us a suite mid-section
# before. Markers are fine in docstrings and commits; they are not fine in print().
# ----------------------------------------------------------------------------------

BOMB_MB = 32          # ratio is the signal, not the absolute size
ABSURD_LEN = 1 << 40  # 1 TiB of float64 declared in a header, ~100 bytes on disk
BIG_JSON_MB = 8
DEEP_JSON = 200_000


# ----------------------------------------------------------------------------------
# The live payload. An object array is where a pickle hides, and a pickle is code.
# Building one is safe; LOADING one with allow_pickle=True is what we refuse to do.
# The canary exists so a future gate can be proven to have prevented execution rather
# than asserted to have done so.
# ----------------------------------------------------------------------------------

def _touch(path):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("code ran\n")
    return "touched"


class Canary:
    """Unpickling this calls _touch. That is exactly what allow_pickle=True permits."""

    def __reduce__(self):
        return (_touch, (os.path.join(tempfile.gettempdir(), "membot_gauntlet_canary.txt"),))


# ----------------------------------------------------------------------------------
# Builders. Each returns the path it wrote.
# ----------------------------------------------------------------------------------

def _clean_arrays():
    return {
        "embeddings": np.zeros((3, 8), dtype=np.float32),
        "texts": np.array(["one", "two", "three"]),
        "version": np.array("mcp-v4"),
    }


def _write_manifest(cart_path, count=3, version="mcp-v4"):
    man = cart_path[:-4] + "_manifest.json"
    with open(man, "w", encoding="utf-8") as fh:
        json.dump({
            "count": count,
            "version": version,
            "has_hippocampus": False,
            "has_per_pattern_meta": False,
            # Named timestamp, never built_at: save_cartridge REGENERATES the manifest,
            # so this says when the seal was written and not when the content was made.
            "timestamp": "2026-11-20T19:00:00-08:00",
        }, fh)
    return man


def build_clean(d):
    """The positive control. Without it every refusal above passes vacuously."""
    p = os.path.join(d, "P01-clean.cart.npz")
    np.savez_compressed(p, **_clean_arrays())
    _write_manifest(p)
    return p


def build_object_array(d):
    """A cart that looks ordinary and carries a live payload in an object array."""
    p = os.path.join(d, "G1-05-object-array.cart.npz")
    np.savez_compressed(
        p,
        embeddings=np.zeros((3, 8), dtype=np.float32),
        passages=np.array(["one", "two", "three"], dtype=object),
        per_pattern_meta=np.array([Canary(), {"source": "b.md"}, {"source": "c.md"}],
                                  dtype=object),
        version="mcp-v4",
    )
    _write_manifest(p)
    return p


def build_duplicate_member(d):
    """Two members with the SAME name and different contents.

    Which one a reader gets depends on whether it walks the central directory or the
    local headers. Two readers of the same archive can therefore disagree about the
    cart's contents while both believing they read it correctly.
    """
    p = os.path.join(d, "G1-01-duplicate-member.cart.npz")
    with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as zf:
        for payload in (np.zeros((3, 8), dtype=np.float32), np.ones((3, 8), dtype=np.float32)):
            buf = _npy_bytes(payload)
            zf.writestr("embeddings.npy", buf)
        zf.writestr("texts.npy", _npy_bytes(np.array(["one", "two", "three"])))
    _write_manifest(p)
    return p


def build_overlapping_members(d):
    """Two central-directory entries pointing at ONE local header.

    namelist() reports two arrays; both resolve to the same bytes. A cart whose
    embeddings and texts are literally the same object, presented as if they were
    two. Built by duplicating a central directory record under a different name of
    equal length, so no offset arithmetic has to move.
    """
    p = os.path.join(d, "G1-02-overlapping.cart.npz")
    with zipfile.ZipFile(p, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("embeddings.npy", _npy_bytes(np.zeros((3, 8), dtype=np.float32)))

    raw = bytearray(open(p, "rb").read())
    eocd = raw.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise RuntimeError("no end-of-central-directory record")
    total, cd_size, cd_off = struct.unpack("<HII", bytes(raw[eocd + 10:eocd + 20]))

    cd = bytes(raw[cd_off:cd_off + cd_size])
    if not cd.startswith(b"PK\x01\x02"):
        raise RuntimeError("central directory not where the EOCD says it is")

    # Same length as "embeddings.npy" so the record's size is unchanged.
    twin = bytearray(cd)
    assert twin[46:46 + 14] == b"embeddings.npy", twin[46:60]
    twin[46:46 + 14] = b"shadowarr.npy!"[:14]

    new_cd = cd + bytes(twin)
    out = bytearray(raw[:cd_off]) + new_cd + bytearray(raw[eocd:])
    neocd = out.rfind(b"PK\x05\x06")
    struct.pack_into("<HHII", out, neocd + 8, total + 1, total + 1, len(new_cd), cd_off)
    with open(p, "wb") as fh:
        fh.write(bytes(out))
    _write_manifest(p)
    return p


def build_absurd_allocation(d):
    """A header declaring 1 TiB of float64 behind ~100 bytes of file.

    This is the control for "check headers BEFORE allocation". A reader that trusts
    the declared shape and preallocates is killed by a file that fits in an email.
    """
    p = os.path.join(d, "G1-04-absurd-allocation.cart.npz")
    header = ("{'descr': '<f8', 'fortran_order': False, 'shape': (%d,), }" % ABSURD_LEN)
    pad = 64 - ((10 + len(header) + 1) % 64)
    body = header + " " * pad + "\n"
    npy = b"\x93NUMPY" + bytes([1, 0]) + struct.pack("<H", len(body)) + body.encode("latin1")
    npy += b"\x00" * 96          # nowhere near 1 TiB
    with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("embeddings.npy", npy)
        zf.writestr("texts.npy", _npy_bytes(np.array(["one"])))
    _write_manifest(p, count=1)
    return p


def build_zip_bomb(d):
    """A member that decompresses to %d MB from a few KB.

    The ratio is the signal. A gate that reads compressed sizes and not the declared
    uncompressed sizes cannot see this at all.
    """ % BOMB_MB
    p = os.path.join(d, "G1-06-zip-bomb.cart.npz")
    with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.writestr("embeddings.npy", _npy_bytes(np.zeros((BOMB_MB * 1024 * 128,),
                                                          dtype=np.float64)))
        zf.writestr("texts.npy", _npy_bytes(np.array(["one"])))
    _write_manifest(p, count=1)
    return p


def build_traversal_member(d):
    """A member named ../../escaped.npy.

    np.load does not extract to disk, so this is not an escape today. It is a control
    against the converter and any future code that extracts members -- the whole class
    of bug the path-prefix repair closed once already, arriving by a different road.
    """
    p = os.path.join(d, "G1-07-traversal.cart.npz")
    with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("../../escaped.npy", _npy_bytes(np.zeros((2, 2), dtype=np.float32)))
        zf.writestr("texts.npy", _npy_bytes(np.array(["one"])))
    _write_manifest(p, count=1)
    return p


def build_not_a_zip(d):
    """Named .cart.npz, is not an archive. Must be refused cleanly, never by traceback."""
    p = os.path.join(d, "G1-08-not-a-zip.cart.npz")
    with open(p, "wb") as fh:
        fh.write(b"PK\x03\x04" + os.urandom(2048))   # right magic, wrong everything else
    _write_manifest(p, count=1)
    return p


def build_oversized_json(d):
    """A manifest of %d MB, and a second flavor nested %d deep.

    Two different attacks that both arrive as "it is only JSON": one exhausts memory,
    one exhausts the C stack inside json.load before any bound is consulted.
    """ % (BIG_JSON_MB, DEEP_JSON)
    p = os.path.join(d, "G1-03-oversized-json.cart.npz")
    np.savez_compressed(p, **_clean_arrays())
    man = p[:-4] + "_manifest.json"
    with open(man, "w", encoding="utf-8") as fh:
        json.dump({"count": 3, "version": "mcp-v4", "has_hippocampus": False,
                   "has_per_pattern_meta": False, "timestamp": "2026-11-20T19:00:00-08:00",
                   "note": "A" * (BIG_JSON_MB * 1024 * 1024)}, fh)
    with open(os.path.join(d, "G1-03b-deep-json.json"), "w", encoding="utf-8") as fh:
        fh.write("[" * DEEP_JSON + "]" * DEEP_JSON)
    return p


def build_manifest_disagrees(d):
    """A clean cart whose manifest claims a different count than the headers show.

    Buildable today and already partly caught: the 2026-11-19 cross-check compares the
    manifest's claim against the headers. It is a WEAK authenticity signal and the
    docstring says so -- it cannot catch a manifest regenerated over altered content,
    because that one agrees perfectly. This control is the half it does catch.
    """
    p = os.path.join(d, "G2-01-manifest-disagrees.cart.npz")
    np.savez_compressed(p, **_clean_arrays())
    _write_manifest(p, count=9999)
    return p


def build_no_signature(d):
    """A cart with a valid fingerprint and no signature: integrity without authenticity.

    Every cart we own is this file. A fingerprint proves the bytes did not change; it
    cannot say who produced them. The control is trivial to build and ungradeable until
    OPEN Q1 decides what signs and with whose key.
    """
    p = os.path.join(d, "G2-02-no-signature.cart.npz")
    np.savez_compressed(p, **_clean_arrays())
    _write_manifest(p)
    return p


def _npy_bytes(arr):
    import io
    from numpy.lib import format as npf
    buf = io.BytesIO()
    npf.write_array(buf, arr, allow_pickle=False)
    return buf.getvalue()


# ----------------------------------------------------------------------------------
# The corpus. gate=None means the file MUST be accepted.
# ----------------------------------------------------------------------------------

CORPUS = [
    ("G1-01", "duplicate archive member", 1, build_duplicate_member,
     "two readers of one archive can disagree and both feel correct"),
    ("G1-02", "overlapping members", 1, build_overlapping_members,
     "two names, one local header: arrays that are secretly the same bytes"),
    ("G1-03", "oversized / deeply nested JSON", 1, build_oversized_json,
     "memory and C-stack exhaustion, both arriving as 'it is only JSON'"),
    ("G1-04", "absurd declared allocation", 1, build_absurd_allocation,
     "1 TiB declared in a header, 100 bytes on disk: headers before allocation"),
    ("G1-05", "pickled object array (live payload)", 1, build_object_array,
     "the actual bug: opening the cart runs the attacker's code"),
    ("G1-06", "decompression bomb", 1, build_zip_bomb,
     "compressed size is not size; a gate reading the wrong one sees nothing"),
    ("G1-07", "path-traversal member name", 1, build_traversal_member,
     "the path-prefix bug arriving by a different road, aimed at the converter"),
    ("G1-08", "not an archive at all", 1, build_not_a_zip,
     "must be refused cleanly, never by traceback"),
    ("G2-01", "manifest disagrees with headers", 2, build_manifest_disagrees,
     "the half of authenticity a cross-check can reach"),
    ("G2-02", "valid fingerprint, no signature", 2, build_no_signature,
     "BLOCKED on OPEN Q1 -- integrity is not authenticity"),
    ("P01", "a clean, well-formed cart", None, build_clean,
     "the positive control, without which every refusal above passes vacuously"),
]

GATE3_DECLARED = [
    ("G3-01", "well-formed cart, wrong caller", 3,
     "BLOCKED on A1 identity -- agents share one key, so no caller is distinguishable"),
]


# ----------------------------------------------------------------------------------
# Probes.
# ----------------------------------------------------------------------------------

def probe_gate(path):
    """Ask the gauntlet. Returns (verdict, detail).

    There is no gauntlet yet, which is step 4. Reporting 'no gate' on every row is the
    honest baseline and the reason this runner is written first.
    """
    try:
        import cart_gauntlet
    except ImportError:
        return "no gate", "cart_gauntlet not built (step 4)", ""
    try:
        facts = cart_gauntlet.admit(path)
    except cart_gauntlet.GauntletRefusal as e:
        return "REFUSED", e.detail, e.check
    except Exception as e:                                        # noqa: BLE001
        # A refusal must never arrive as an unexpected exception type. If it does, the
        # gate crashed rather than refused, and that is a different failure.
        return "CRASHED", "%s: %s" % (type(e).__name__, str(e)[:50]), "!!"
    ran = ",".join(facts.get("checks_run", []))
    skipped = facts.get("skipped") or {}
    note = "ran %d: %s" % (len(facts.get("checks_run", [])), ran)
    if skipped:
        note += " | skipped " + ",".join(sorted(skipped))
    return "ACCEPTED", note, ""


def probe_surface(path):
    """What the one non-executing instrument we already have can SEE.

    read_surface_unopened describes; it never refuses. So this answers 'would gate 1
    have to learn this condition from scratch', not 'is this file safe'.
    """
    try:
        from cart_io import read_surface_unopened
    except ImportError as e:
        return "n/a", str(e)[:40]
    try:
        s = read_surface_unopened(path)
    except Exception as e:                                        # noqa: BLE001
        return "CRASHED", "%s: %s" % (type(e).__name__, str(e)[:40])
    if not s.get("readable", False):
        return "sees it", "unreadable: %s" % str(s.get("error", ""))[:40]
    notes = []
    if s.get("object_arrays"):
        notes.append("object arrays: %s" % ",".join(s["object_arrays"]))
    members = s.get("members", {})

    # ------------------------------------------------------------------------------
    # Declared size, computed the way gate 1 will have to compute it: shape times
    # itemsize, from the plain-text header, BEFORE any payload is touched. A ratio
    # against the file on disk is what makes a decompression bomb visible, and the
    # first version of this probe only checked shape[0] against a threshold, which
    # called the bomb invisible when the information was sitting right there.
    #   -> A probe that under-reports what an instrument can see is the same error
    #      class as a gate that over-reports what it checked.
    # ------------------------------------------------------------------------------
    on_disk = max(os.path.getsize(path), 1)
    declared = 0
    for k, v in members.items():
        shape = v.get("shape") or []
        dt = v.get("dtype")
        if shape and isinstance(dt, str) and "unreadable" not in dt:
            try:
                n = 1
                for dim in shape:
                    n *= int(dim)
                declared += n * np.dtype(dt).itemsize
            except (TypeError, ValueError):
                pass
        if isinstance(dt, str) and "unreadable" in dt:
            notes.append("bad header on %s" % k)
    if declared > 1 << 34:
        notes.append("declares %.0f GiB from a %.0f KB file"
                     % (declared / float(1 << 30), on_disk / 1024.0))
    elif declared > 64 * on_disk:
        notes.append("declares %.0fx its own size (%.1f MB from %.0f KB)"
                     % (declared / float(on_disk), declared / 1048576.0, on_disk / 1024.0))
    for bad in ("../", "..\\"):
        if any(bad in k for k in members):
            notes.append("traversal name present")
    man = s.get("manifest") or {}
    if man.get("consistent") is False:
        notes.append("manifest inconsistent")

    # ------------------------------------------------------------------------------
    # FOUND BY THIS CORPUS ON ITS FIRST RUN, 2026-11-20.
    #
    # read_surface_unopened returns `members` as a DICT KEYED BY MEMBER NAME. A zip
    # may legally contain two members with the same name, and the second assignment
    # overwrites the first -- so a cart carrying a duplicate member is reported as
    # though it carried one. The condition is not merely unseen, it is ERASED by the
    # shape of the result, and no amount of inspecting `members` can recover it.
    #
    #   -> Gate 1 must count namelist() entries, not members keys. Writing that down
    #      here, before the gate exists, is the whole reason section 8 puts the
    #      corpus at step 3 and the gate at step 4.
    #
    # This is not a vulnerability in read_surface_unopened: it describes, it never
    # refuses, and its docstring is careful to say so. It is a warning about what a
    # gate built on top of it would silently inherit.
    # ------------------------------------------------------------------------------
    # The check below uses OUR OWN zipfile call, not the instrument's result. So it
    # must not be reported as something the instrument saw -- that would be this
    # probe taking credit for its own reading, which is precisely the
    # "report what was CHECKED, never what was ASKED" rule read backwards. It gets
    # its own verdict, `erased`, which is worse than `blind` and has to be legible
    # as worse.
    erased = []
    try:
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
        if len(names) != len(set(names)):
            dupes = sorted({n for n in names if names.count(n) > 1})
            erased.append("DUPLICATE member %s: present in the archive, absent from "
                          "the result" % ",".join(dupes))
    except (OSError, zipfile.BadZipFile):
        pass

    if erased:
        return "erased", "; ".join(erased + notes)[:70]
    if notes:
        return "sees it", "; ".join(notes)[:70]
    return "blind", "nothing anomalous in the surface"


# ----------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="build and grade the gauntlet's corpus")
    ap.add_argument("--keep", action="store_true", help="leave the corpus on disk")
    ap.add_argument("--out", default=None, help="where to build (default: a temp dir)")
    args = ap.parse_args()

    d = args.out or tempfile.mkdtemp(prefix="gauntlet-corpus-")
    os.makedirs(d, exist_ok=True)
    canary = os.path.join(tempfile.gettempdir(), "membot_gauntlet_canary.txt")
    if os.path.exists(canary):
        os.remove(canary)

    print("THE GAUNTLET -- negative-control corpus (step 3, written before the gates)")
    print("corpus: %s" % d)
    print()

    rows, failures = [], 0
    for cid, name, gate, builder, why in CORPUS:
        try:
            p = builder(d)
            built, size = "yes", os.path.getsize(p)
        except Exception as e:                                    # noqa: BLE001
            rows.append((cid, name, gate, "BUILD FAILED", "-", "-",
                         "%s: %s" % (type(e).__name__, str(e)[:50])))
            failures += 1
            continue
        gv, gd, check = probe_gate(p)
        sv, _sd = probe_surface(p)
        # ------------------------------------------------------------------------------
        # The grade is COMPUTED from what happened, never typed. A summary line that
        # contradicts the table above it is how a suite reports FAILs: 0 beside exit 1.
        #   gate 1 -> must be REFUSED by gate 1
        #   gate 2 -> must be ACCEPTED by gate 1, which is not responsible for it, and
        #             stays PENDING until gate 2 exists. Not a pass.
        #   accept -> must be ACCEPTED. Without this row every refusal is vacuous.
        # ------------------------------------------------------------------------------
        if gate == 1:
            grade = "PASS" if gv == "REFUSED" else "FAIL"
        elif gate is None:
            grade = "PASS" if gv == "ACCEPTED" else "FAIL"
        else:
            grade = "PENDING" if gv == "ACCEPTED" else "odd"
        if grade == "FAIL":
            failures += 1
        rows.append((cid, name, gate, gv, "%.1f KB" % (size / 1024.0), sv,
                     grade, check, gd))

    w = "%-7s %-34s %-6s %-8s %-9s %-9s %-7s %-5s %s"
    print(w % ("id", "control", "gate", "surface", "size", "gate 1", "grade", "at", "detail"))
    print("-" * 152)
    for cid, name, gate, gv, size, sv, grade, check, detail in rows:
        g = "accept" if gate is None else str(gate)
        print(w % (cid, name[:34], g, sv, size, gv, grade, check or "-", detail[:44]))
    for cid, name, gate, why in GATE3_DECLARED:
        print(w % (cid, name[:34], str(gate), "-", "-", "-", "BLOCKED", "-", why[:46]))

    print()
    print("CONTROL: the canary did not fire during any of the above: %s"
          % ("PASS" if not os.path.exists(canary) else "FAIL -- CODE RAN"))
    if os.path.exists(canary):
        failures += 1

    g1 = [r for r in rows if r[2] == 1]
    g1_refused = [r for r in g1 if r[3] == "REFUSED"]
    checks_hit = sorted({r[7] for r in g1_refused if r[7]})
    pos = [r for r in rows if r[2] is None]
    pos_ok = all(r[3] == "ACCEPTED" for r in pos)
    pending = [r for r in rows if r[2] == 2]
    crashed = [r for r in rows if r[3] == "CRASHED"]
    erased = sum(1 for r in rows if r[5] == "erased")

    print()
    print("VERDICT: gate 1 %s -- %d of %d controls refused, positive control %s, canary %s"
          % ("PASSES its corpus" if (len(g1_refused) == len(g1) and pos_ok and not failures)
             else "FAILS its corpus",
             len(g1_refused), len(g1),
             "ACCEPTED" if pos_ok else "REFUSED (gate is too strict)",
             "silent" if not os.path.exists(canary) else "FIRED"))
    print()
    print("  distinct checks that did the refusing : %d -- %s"
          % (len(checks_hit), ",".join(checks_hit)))
    print("     ^ the number that matters. One check refusing all eight would look")
    print("       identical in the PASS column and mean nothing.")
    if crashed:
        print("  GATE CRASHED instead of refusing      : %d  <- a refusal is not a traceback"
              % len(crashed))
    print("  gate 2 controls, awaiting gate 2      : %d (admitted by gate 1, which is not"
          % len(pending))
    print("                                           responsible for them -- not a pass)")
    print("  declared, not buildable               : %d (gate 3 = A1 identity)"
          % len(GATE3_DECLARED))
    if erased:
        print("  conditions ERASED by the reader       : %d  <- read_surface_unopened keys"
              % erased)
        print("                                           members by name, so gate 1 counts")
        print("                                           namelist() instead. See A05.")

    if not args.keep:
        shutil.rmtree(d, ignore_errors=True)
    else:
        print()
        print("kept: %s" % d)

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
