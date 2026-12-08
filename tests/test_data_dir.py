#!/usr/bin/env python3
"""MEMBOT_DATA_DIR: where the server writes, so its code can be a read-only copy.

Unset, every path is beside the code, as before. Set, the log, saved cartridges, mempacks and sync
files go under it, the code directory is not written at import, and cartridges that ship beside the
code are still on the read path.

The paths are fixed at import, so every environment runs in a fresh interpreter.

Run from membot/:  python tests/test_data_dir.py
"""
import json
import os
import subprocess
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_MEMBOT_DIR = os.path.dirname(_HERE)

# ⚠ ADDED BY project-you, 2026-12-07, and offered back upstream. Three arms below assert POSIX
#   permission behaviour: 0700 on a new cache directory, 0700 forced on an existing one, and a
#   symlink refused. ⛔ Windows applies none of that -- `geteuid`, `O_DIRECTORY` and `fchmod` do
#   not exist there, and a mode reads back as 0o777 -- so on Windows those three FAILED while the
#   other ten passed, which reads as a broken test rather than an untestable platform.
#   ⇒ They are skipped and SAID TO BE SKIPPED, because a silent skip is worse than a failure.
#   ⭐ 2i is NOT skipped: a file where the directory should be is refused on both platforms,
#     because `makedirs` raises either way. One of the three adversarial checks is free.
_POSIX = os.name != "nt" and hasattr(os, "geteuid")


def skip(label, why):
    print(f"SKIP  {label}\n        {why}")

failures = []


def check(label, ok, detail=""):
    if not ok:
        failures.append(label)
    print(f"{'PASS' if ok else 'FAIL'}  {label}" + (f"\n        {detail}" if detail and not ok else ""))


PROBE = r"""
import json, logging, sys
sys.path.insert(0, %r)
import membot_server as m
logs = [h.baseFilename for h in m.log.handlers if isinstance(h, logging.FileHandler)]
print(json.dumps({"DATA_DIR": m.DATA_DIR, "BASE_DIR": m.BASE_DIR, "CARTRIDGE_DIRS": m.CARTRIDGE_DIRS,
                  "MEMPACK_BASE_DIR": m.MEMPACK_BASE_DIR, "MEMPACK_CACHE_DIR": m.MEMPACK_CACHE_DIR, "logs": logs}))
""" % _MEMBOT_DIR


def probe(cwd=_MEMBOT_DIR, refused=False, **env_overrides):
    env = {k: v for k, v in os.environ.items() if not k.startswith("MEMBOT_")}
    env.update(env_overrides)
    r = subprocess.run([sys.executable, "-c", PROBE], env=env, capture_output=True, text=True,
                       cwd=cwd, timeout=300)
    if refused:                                      # the caller expects the server to refuse to start
        return r.returncode, r.stderr
    if r.returncode != 0:
        raise SystemExit(f"probe failed rc={r.returncode}\n{r.stderr[-2000:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def j(*parts):
    return os.path.join(*parts)


# 1. Unset: everything is beside the code, exactly as before.
d = probe()
check("1. unset: the data directory is the code directory", d["DATA_DIR"] == _MEMBOT_DIR, str(d["DATA_DIR"]))
check("1b. unset: the first two cartridge directories are the code's own, listed once",
      d["CARTRIDGE_DIRS"][:2] == [j(_MEMBOT_DIR, "cartridges"), j(_MEMBOT_DIR, "data")]
      and d["CARTRIDGE_DIRS"].count(j(_MEMBOT_DIR, "cartridges")) == 1, str(d["CARTRIDGE_DIRS"][:4]))
check("1d. unset: the mempack cache is where it always was",
      d["MEMPACK_CACHE_DIR"] == j("/tmp", "mempack_cache"), d["MEMPACK_CACHE_DIR"])
check("1c. unset: mempacks and the log are beside the code",
      d["MEMPACK_BASE_DIR"] == j(_MEMBOT_DIR, "cartridges", "users") and d["logs"] == [j(_MEMBOT_DIR, "membot.log")],
      f"{d['MEMPACK_BASE_DIR']} {d['logs']}")

# 2. Set: writes go under it; the code directory's log is not touched; shipped cartridges stay readable.
with tempfile.TemporaryDirectory() as t:
    data = j(t, "state", "membot")                 # does not exist yet: the server makes it
    code_log = j(_MEMBOT_DIR, "membot.log")
    before = os.stat(code_log).st_mtime_ns if os.path.exists(code_log) else None
    d = probe(MEMBOT_DATA_DIR=data)
    after = os.stat(code_log).st_mtime_ns if os.path.exists(code_log) else None
    check("2. set: the data directory is the one named, and it was made",
          d["DATA_DIR"] == data and os.path.isdir(data), str(d["DATA_DIR"]))
    check("2b. set: the log is under it, and the log beside the code was not written",
          d["logs"] == [j(data, "membot.log")] and os.path.isfile(j(data, "membot.log")) and before == after,
          f"{d['logs']} before={before} after={after}")
    check("2c. set: saved cartridges and mempacks go under it",
          d["CARTRIDGE_DIRS"][0] == j(data, "cartridges") and d["MEMPACK_BASE_DIR"] == j(data, "cartridges", "users"),
          f"{d['CARTRIDGE_DIRS'][0]} {d['MEMPACK_BASE_DIR']}")
    check("2d. set: cartridges shipped beside the code are still read, after the data directory's own",
          d["CARTRIDGE_DIRS"][:4] == [j(data, "cartridges"), j(data, "data"),
                                      j(_MEMBOT_DIR, "cartridges"), j(_MEMBOT_DIR, "data")],
          str(d["CARTRIDGE_DIRS"][:4]))

    # 2e. The mempack cache is under the data directory, closed to other accounts, not the machine-wide /tmp one.
    cache = j(data, "mempack_cache")
    check("2e. set: the mempack cache is under it",
          d["MEMPACK_CACHE_DIR"] == cache, d["MEMPACK_CACHE_DIR"])
    if _POSIX:
        check("2e-posix. set: the mempack cache is mode 0700",
              (os.stat(cache).st_mode & 0o777) == 0o700,
              oct(os.stat(cache).st_mode & 0o777) if os.path.isdir(cache) else "missing")
    else:
        skip("2e-posix. set: the mempack cache is mode 0700",
             "no POSIX modes on this platform; the path itself is per-account here")

    # 2g. A cache directory that was already there with wider permissions is closed, and what is in it is kept.
    if _POSIX:
        data2 = j(t, "older")
        os.makedirs(j(data2, "mempack_cache"), mode=0o755)
        os.chmod(j(data2, "mempack_cache"), 0o755)     # whatever the umask did
        open(j(data2, "mempack_cache", "kept.cart.npz"), "w").write("x")
        probe(MEMBOT_DATA_DIR=data2)
        check("2g. an existing cache directory open to others is closed to 0700, its files kept",
              (os.stat(j(data2, "mempack_cache")).st_mode & 0o777) == 0o700
              and os.path.isfile(j(data2, "mempack_cache", "kept.cart.npz")),
              oct(os.stat(j(data2, "mempack_cache")).st_mode & 0o777))

        # 2h. A link where the cache should be is refused, and what it points at is not touched.
        data3, elsewhere = j(t, "linked"), j(t, "elsewhere")
        os.makedirs(data3)
        os.makedirs(elsewhere)
        os.chmod(elsewhere, 0o755)
        os.symlink(elsewhere, j(data3, "mempack_cache"))
        rc, err = probe(refused=True, MEMBOT_DATA_DIR=data3)
        check("2h. a link in place of the cache directory: the server refuses to start, the target keeps its mode",
              rc != 0 and "must be a real directory" in err and (os.stat(elsewhere).st_mode & 0o777) == 0o755
              and os.path.islink(j(data3, "mempack_cache")), f"rc={rc} {err[-300:]}")
    else:
        skip("2g. an existing cache directory open to others is closed to 0700",
             "needs POSIX modes")
        skip("2h. a link in place of the cache directory: refuses to start",
             "needs POSIX modes and an unprivileged symlink")

    # 2i. A file where the cache should be is refused too.
    data4 = j(t, "filed")
    os.makedirs(data4)
    open(j(data4, "mempack_cache"), "w").write("not a directory")
    rc, err = probe(refused=True, MEMBOT_DATA_DIR=data4)
    check("2i. a file in place of the cache directory: the server refuses to start",
          rc != 0 and open(j(data4, "mempack_cache")).read() == "not a directory", f"rc={rc} {err[-300:]}")

    # 2f. A relative value is made absolute from where the server was started.
    d = probe(cwd=t, MEMBOT_DATA_DIR="rel/state")
    check("2f. relative: made absolute from the starting directory",
          d["DATA_DIR"] == j(os.path.realpath(t), "rel", "state") or d["DATA_DIR"] == j(t, "rel", "state"),
          str(d["DATA_DIR"]))

    # 3. Blank counts as unset.
    d = probe(MEMBOT_DATA_DIR="  ")
    check("3. blank: treated as unset", d["DATA_DIR"] == _MEMBOT_DIR, str(d["DATA_DIR"]))

print(f"\n{'ALL PASS' if not failures else 'FAILED: ' + ', '.join(failures)}")
sys.exit(1 if failures else 0)
