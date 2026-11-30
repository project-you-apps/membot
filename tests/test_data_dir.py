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
                  "MEMPACK_BASE_DIR": m.MEMPACK_BASE_DIR, "logs": logs}))
""" % _MEMBOT_DIR


def probe(**env_overrides):
    env = {k: v for k, v in os.environ.items() if not k.startswith("MEMBOT_")}
    env.update(env_overrides)
    r = subprocess.run([sys.executable, "-c", PROBE], env=env, capture_output=True, text=True,
                       cwd=_MEMBOT_DIR, timeout=300)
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

    # 3. Blank counts as unset.
    d = probe(MEMBOT_DATA_DIR="  ")
    check("3. blank: treated as unset", d["DATA_DIR"] == _MEMBOT_DIR, str(d["DATA_DIR"]))

print(f"\n{'ALL PASS' if not failures else 'FAILED: ' + ', '.join(failures)}")
sys.exit(1 if failures else 0)
