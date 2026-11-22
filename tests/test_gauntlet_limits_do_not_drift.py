"""The reader's bounds must stay the gate's bounds, and the reader must stop blowing up.

Two things are checked here, and they are different obligations on purpose:

  * `cart_gauntlet.Limits` is the single source of truth for every threshold. `cart_io`
    imports it SOFTLY so that deploying the reader without the gate degrades instead of
    taking the server down -- and a soft import that drifts silently is worse than a hard
    one, so these tests fail the moment the fallback copy stops matching.

  * `read_surface_unopened` DESCRIBES and must never refuse, but it must also never hand
    an unbounded file to `json.load`. A reader with a crash bug is still a crash bug when
    a gate stands in front of it, because direct callers skip the gate.

No pytest, so it runs wherever the loader runs. ASCII output only: a cp1252 console
raises on marker glyphs and takes the run down mid-section.
"""

import json
import os
import shutil
import sys
import tempfile
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cart_gauntlet                      # noqa: E402
import cart_io                            # noqa: E402

FAILS = []


def ok(label, cond, note=""):
    print("  [%s] %s%s" % ("PASS" if cond else "FAIL", label, (" -- " + note) if note else ""))
    if not cond:
        FAILS.append(label)


def section(t):
    print()
    print(t)
    print("-" * len(t))


def _npy(arr):
    import io
    from numpy.lib import format as npf
    buf = io.BytesIO()
    npf.write_array(buf, arr, allow_pickle=False)
    return buf.getvalue()


def main():
    d = tempfile.mkdtemp(prefix="gauntlet-drift-")
    try:
        section("A - the reader's fallback bounds have not drifted from the gate's")
        ok("byte limit matches cart_gauntlet.Limits",
           cart_io._MANIFEST_FALLBACK_BYTES == cart_gauntlet.Limits.MAX_MANIFEST_BYTES,
           "reader fallback %d vs gate %d" % (cart_io._MANIFEST_FALLBACK_BYTES,
                                              cart_gauntlet.Limits.MAX_MANIFEST_BYTES))
        ok("depth limit matches cart_gauntlet.Limits",
           cart_io._MANIFEST_FALLBACK_DEPTH == cart_gauntlet.Limits.MAX_MANIFEST_DEPTH,
           "reader fallback %d vs gate %d" % (cart_io._MANIFEST_FALLBACK_DEPTH,
                                              cart_gauntlet.Limits.MAX_MANIFEST_DEPTH))
        ok("the live limit came from the gate, not the fallback",
           cart_io._MANIFEST_LIMIT_SOURCE == "cart_gauntlet.Limits",
           cart_io._MANIFEST_LIMIT_SOURCE)

        section("B - a clean cart still reads, and says where its bound came from")
        clean = os.path.join(d, "clean.cart.npz")
        np.savez_compressed(clean, embeddings=np.zeros((3, 8), dtype=np.float32),
                            texts=np.array(["one", "two", "three"]))
        with open(clean[:-4] + "_manifest.json", "w", encoding="utf-8") as fh:
            json.dump({"count": 3, "version": "mcp-v4", "timestamp": "2026-11-20T21:00:00-08:00"}, fh)
        s = cart_io.read_surface_unopened(clean)
        ok("readable", s["readable"] is True)
        ok("manifest parsed", s["manifest"]["claims"].get("count") == 3)
        ok("limit_source is reported in the result",
           s["manifest"].get("limit_source") == "cart_gauntlet.Limits",
           str(s["manifest"].get("limit_source")))
        ok("gate admits it", _admits(clean))

        section("C - an oversized manifest is NOT PARSED, and does not raise")
        big = os.path.join(d, "big.cart.npz")
        np.savez_compressed(big, embeddings=np.zeros((3, 8), dtype=np.float32))
        with open(big[:-4] + "_manifest.json", "w", encoding="utf-8") as fh:
            json.dump({"count": 3, "note": "A" * (cart_gauntlet.Limits.MAX_MANIFEST_BYTES + 4096)}, fh)
        try:
            s = cart_io.read_surface_unopened(big)
            raised = None
        except Exception as e:                                    # noqa: BLE001
            s, raised = None, e
        ok("the reader did not raise", raised is None, str(raised)[:60])
        if s is not None:
            ok("it reports oversized BY NAME", "oversized" in s["manifest"]["claims"],
               str(list(s["manifest"]["claims"]))[:50])
            ok("claims is not an empty dict (which would look like 'parsed, claims nothing')",
               s["manifest"]["claims"] != {})
            ok("written_at is None rather than invented", s["manifest"]["written_at"] is None)
        ok("the GATE refuses it at A13", _refuses_at(big, "A13"))

        section("D - a deeply nested manifest is refused before json.loads recurses")
        deep = os.path.join(d, "deep.cart.npz")
        np.savez_compressed(deep, embeddings=np.zeros((3, 8), dtype=np.float32))
        nest = cart_gauntlet.Limits.MAX_MANIFEST_DEPTH + 50
        with open(deep[:-4] + "_manifest.json", "w", encoding="utf-8") as fh:
            fh.write("[" * nest + "]" * nest)
        try:
            s = cart_io.read_surface_unopened(deep)
            raised = None
        except Exception as e:                                    # noqa: BLE001
            s, raised = None, e
        ok("the reader did not raise", raised is None, str(raised)[:60])
        if s is not None:
            ok("it reports too_deep BY NAME", "too_deep" in s["manifest"]["claims"],
               str(list(s["manifest"]["claims"]))[:50])
        ok("the GATE refuses it at A13", _refuses_at(deep, "A13"))
        ok("depth is measured on bytes, so quotes do not fool it",
           cart_io._bracket_depth(b'{"a": "[[[[[[[[["}') == 1,
           "got %d" % cart_io._bracket_depth(b'{"a": "[[[[[[[[["}'))
        ok("an escaped quote inside a string does not end it",
           cart_io._bracket_depth(b'{"a": "x\\" [[["}') == 1,
           "got %d" % cart_io._bracket_depth(b'{"a": "x\\" [[["}'))

        section("E - the ERASURE: a duplicate member is now representable")
        dupe = os.path.join(d, "dupe.cart.npz")
        with zipfile.ZipFile(dupe, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("embeddings.npy", _npy(np.zeros((3, 8), dtype=np.float32)))
            zf.writestr("embeddings.npy", _npy(np.ones((3, 8), dtype=np.float32)))
            zf.writestr("texts.npy", _npy(np.array(["one"])))
        s = cart_io.read_surface_unopened(dupe)
        ok("member_names keeps all three entries", len(s["member_names"]) == 3,
           str(s["member_names"]))
        ok("members dict still collapses to two -- the bug is NOT fixed there, by design",
           len(s["members"]) == 2, "len(members)=%d" % len(s["members"]))
        ok("so len(member_names) != len(members), which is the signal",
           len(s["member_names"]) != len(s["members"]))
        ok("duplicate_members names the offender",
           s["duplicate_members"] == ["embeddings.npy"], str(s["duplicate_members"]))
        ok("the GATE refuses it at A05", _refuses_at(dupe, "A05"))

        section("F - CONTROL: these checks fail against the old behaviour")
        # Without member_names, the only thing a caller could have inspected is the
        # members dict -- and this is what it would have told them. The control exists
        # because a test that cannot fail is not evidence.
        ok("members alone reports 2 of 3 entries, i.e. the archive looks clean",
           len(s["members"]) == 2 and "embeddings" in s["members"])
        ok("and nothing in members distinguishes it from a one-copy cart",
           s["members"]["embeddings"].get("shape") == [3, 8])

        section("G - the gate has no off switch (checked on the AST, not the text)")
        # The first version of this section grepped the source for 'strict=' and
        # 'environ' and reported two failures. Both were this module's OWN DOCSTRING,
        # which exists to forbid exactly those things.
        #   -> A text scan cannot tell a prohibition from an implementation. Same shape
        #      as the metadata sweep that read deflate bytes looking for names: the
        #      instrument has to match the thing being asked about. Parameters and
        #      attribute access are syntax, so the question belongs to the parser.
        import ast as _ast
        import inspect
        gate_src = inspect.getsource(cart_gauntlet)
        tree = _ast.parse(gate_src)

        for fn in (cart_gauntlet.admit, cart_gauntlet.report):
            params = list(inspect.signature(fn).parameters)
            ok("%s takes only the path: %s" % (fn.__name__, params), params == ["path"])

        FORBIDDEN = {"strict", "force", "allow", "allow_untrusted", "on_untrusted",
                     "unsafe", "skip_checks", "bypass", "trusted"}
        offenders = []
        for node in _ast.walk(tree):
            if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
                a = node.args
                names = [x.arg for x in list(a.posonlyargs) + list(a.args) + list(a.kwonlyargs)]
                if a.vararg:
                    names.append(a.vararg.arg)
                if a.kwarg:
                    names.append(a.kwarg.arg)
                for n in names:
                    if n in FORBIDDEN:
                        offenders.append("%s(%s=)" % (node.name, n))
        ok("no function in the module accepts a bypass parameter", not offenders,
           str(offenders))

        env_reads = []
        for node in _ast.walk(tree):
            if isinstance(node, _ast.Attribute) and node.attr == "environ":
                env_reads.append("os.environ")
            if isinstance(node, _ast.Call) and isinstance(node.func, _ast.Attribute) \
                    and node.func.attr in ("getenv",):
                env_reads.append("getenv()")
        ok("the module never reads an environment variable", not env_reads,
           "an env var is an off switch that does not look like one: %s" % set(env_reads))

        # The control: the AST check must be able to FAIL, or it is not evidence.
        probe = _ast.parse("import os\ndef admit(path, strict=False):\n"
                           "    return os.environ.get('SKIP')\n")
        probe_params, probe_env = [], []
        for node in _ast.walk(probe):
            if isinstance(node, _ast.FunctionDef):
                probe_params += [x.arg for x in node.args.args]
            if isinstance(node, _ast.Attribute) and node.attr == "environ":
                probe_env.append("os.environ")
        ok("CONTROL: the same check catches a planted bypass and env read",
           "strict" in probe_params and probe_env == ["os.environ"])

        ok("admit raises rather than returning a bool", _refuses_at(dupe, "A05"))
    finally:
        shutil.rmtree(d, ignore_errors=True)

    print()
    print("VERDICT: %s  (FAILs: %d)" % ("PASS" if not FAILS else "FAIL", len(FAILS)))
    for f in FAILS:
        print("   failed: %s" % f)
    return 1 if FAILS else 0


def _admits(path):
    try:
        cart_gauntlet.admit(path)
        return True
    except cart_gauntlet.GauntletRefusal:
        return False


def _refuses_at(path, check):
    try:
        cart_gauntlet.admit(path)
        return False
    except cart_gauntlet.GauntletRefusal as e:
        return e.check == check


if __name__ == "__main__":
    sys.exit(main())
