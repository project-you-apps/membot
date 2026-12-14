"""Warming the embedding model at startup: every behavior, in BOTH states.

Andy Grossberg and Claude, Waving Cat Learning Systems, 2026-12-14.

WHY. The model used to load on the first search, and /api/search and /v1/search embed
on the event loop, so that first search stalled every other request while the model
loaded (embed.py, "WARM AT STARTUP"). The server now warms it at startup.

WHAT SETS THE BAR. Each claim is watched both ways: warmed AND disabled, success AND
failure, one load AND (with the lock removed, see MUTATION below) two. No real model:
a fake `sentence_transformers` module counts how often the model is built and can be
made slow, which is what the concurrency arm needs.

MUTATION. Run with  MEMBOT_TEST_MUTATE=no_lock  to replace the lock with a no-op; W5
must then FAIL. If it passes under the mutation, W5 is not testing the lock.

Run from membot/:  python tests/test_warm_embedder.py > <log> 2>&1
NO MARKER GLYPHS IN OUTPUT. This prints to a cp1252 console.
"""
import os
import sys
import threading
import time
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

_fails = []
_passes = 0


def check(name, cond, detail=""):
    global _passes
    if cond:
        _passes += 1
        print(f"PASS  {name}")
    else:
        _fails.append(name)
        print(f"FAIL  {name}  {detail}")


# ---- a fake sentence_transformers that counts constructions -------------------------
class _Fake:
    builds = 0
    encodes = 0
    load_seconds = 0.0
    raise_on_build = False


class FakeST:
    def __init__(self, name, trust_remote_code=False):
        if _Fake.raise_on_build:
            raise RuntimeError("simulated: model could not be loaded")
        time.sleep(_Fake.load_seconds)
        _Fake.builds += 1

    def encode(self, text, convert_to_numpy=True):
        _Fake.encodes += 1
        return np.zeros(768, dtype=np.float32)


_fake_mod = types.ModuleType("sentence_transformers")
_fake_mod.SentenceTransformer = FakeST
sys.modules["sentence_transformers"] = _fake_mod

import embed  # noqa: E402

if os.environ.get("MEMBOT_TEST_MUTATE") == "no_lock":
    class _NoLock:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    embed._embed_model_lock = _NoLock()
    print("MUTATION ACTIVE: no_lock (W5 must FAIL)")


def reset(load_seconds=0.0, raise_on_build=False):
    embed._embed_model = None
    embed._resolved_backend = "st"   # never probe Ollama from a test
    _Fake.builds = 0
    _Fake.encodes = 0
    _Fake.load_seconds = load_seconds
    _Fake.raise_on_build = raise_on_build


# W1: default is ON, and it really loads the model and embeds once ------------------
reset()
r = embed.warm_at_startup(environ={})
check("W1a default warms", r.get("warmed") is True, r)
check("W1b model built exactly once", _Fake.builds == 1, _Fake.builds)
check("W1c one string embedded", _Fake.encodes == 1, _Fake.encodes)
check("W1d reports backend and seconds",
      r.get("backend") == "st" and isinstance(r.get("seconds"), float), r)

# W2: disabled is OFF, and nothing is loaded (the other state of W1) ----------------
for val in ("0", "false", "off", "NO"):
    reset()
    r = embed.warm_at_startup(environ={embed.WARM_ENV: val})
    check(f"W2 {embed.WARM_ENV}={val} does not warm",
          r == {"warmed": False, "reason": "disabled"} and _Fake.builds == 0,
          (r, _Fake.builds))
reset()
r = embed.warm_at_startup(environ={embed.WARM_ENV: "1"})
check("W2z =1 still warms (the switch is not stuck off)", r.get("warmed") is True, r)

# W3: a failure is reported, never raised, and the next search still works ----------
reset(raise_on_build=True)
try:
    r = embed.warm_at_startup(environ={})
    raised = False
except Exception:
    raised = True
check("W3a failure does not raise", not raised)
check("W3b failure is reported", r.get("warmed") is False and r.get("reason") == "failed"
      and "simulated" in r.get("error", ""), r)
_Fake.raise_on_build = False
v = embed.embed_text("after a failed warm", prefix="search_query")
check("W3c first search after a failed warm loads the model", _Fake.builds == 1
      and v.shape == (768,), _Fake.builds)

# W4: after warming, a search does NOT load again -----------------------------------
reset()
embed.warm_at_startup(environ={})
before = _Fake.builds
embed.embed_text("a real query", prefix="search_query")
check("W4a search after warm builds nothing new", _Fake.builds == before == 1,
      (before, _Fake.builds))
reset()
embed.embed_text("cold query", prefix="search_query")
check("W4b control: without warming, the FIRST SEARCH is what builds the model",
      _Fake.builds == 1)

# W5: stdio warms in the background; a search arriving mid-load waits, never loads twice
reset(load_seconds=0.5)
done = {}
t = embed.warm_in_background(on_done=lambda res: done.update(res), environ={})
time.sleep(0.05)                       # the warm thread is now inside the slow load
check("W5a background warm returns immediately (handshake not delayed)",
      t.is_alive())
results = []


def _search():
    results.append(embed.embed_text("arrives mid-load", prefix="search_query"))


searchers = [threading.Thread(target=_search) for _ in range(3)]
for s in searchers:
    s.start()
for s in searchers + [t]:
    s.join(timeout=10)
check("W5b three searches during the load all answered", len(results) == 3, len(results))
check("W5c the model was built ONCE, not once per caller", _Fake.builds == 1, _Fake.builds)
check("W5d background warm reported success", done.get("warmed") is True, done)

# W6: background warm honours the switch too ---------------------------------------
reset()
done = {}
t = embed.warm_in_background(on_done=lambda res: done.update(res),
                             environ={embed.WARM_ENV: "0"})
t.join(timeout=5)
check("W6 background warm disabled loads nothing",
      done.get("reason") == "disabled" and _Fake.builds == 0, (done, _Fake.builds))

# W7: the server actually calls it, per transport (wiring, read from the source) ----
src = open(os.path.join(HERE, "membot_server.py"), encoding="utf-8").read()
i_warm_sync = src.find("embed.warm_at_startup()")
i_warm_bg = src.find("embed.warm_in_background(")
i_listen = src.find("mcp.run(transport=args.transport, host=args.host, port=args.port,")
check("W7a HTTP path warms synchronously", i_warm_sync > 0)
check("W7b stdio path warms in the background", i_warm_bg > 0)
check("W7c both happen before the server starts listening",
      0 < i_warm_sync < i_listen and 0 < i_warm_bg < i_listen,
      (i_warm_sync, i_warm_bg, i_listen))

# W8: strict mode is recognised, and only by its exact value -------------------------
check("W8a 'required' is strict", embed.warm_required({embed.WARM_ENV: "required"}))
check("W8b ' REQUIRED ' is strict", embed.warm_required({embed.WARM_ENV: " REQUIRED "}))
for v in ("1", "0", "", "true", "requires"):
    check(f"W8c {v!r} is not strict", not embed.warm_required({embed.WARM_ENV: v}))
check("W8d unset is not strict", not embed.warm_required({}))
reset()
r = embed.warm_at_startup(environ={embed.WARM_ENV: "required"})
check("W8e 'required' still warms (it is not read as 'off')", r.get("warmed") is True, r)

# W9: a REAL server in strict mode, offline, with NO model -> refuses to start ------
#   and the control: the same strict server WITH the model starts and is healthy.
#   This is the promise made for the offline container: a missing model is a startup
#   failure, not a first-search failure.
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import urllib.request  # noqa: E402

if os.environ.get("MEMBOT_TEST_SKIP_SERVER") != "1":
    empty_cache = tempfile.mkdtemp(prefix="membot-empty-hf-")
    env = dict(os.environ)
    env.update({"MEMBOT_WARM_EMBEDDER": "required", "MEMBOT_EMBED_BACKEND": "st",
                "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "HF_HOME": empty_cache, "HF_HUB_CACHE": empty_cache,
                "SENTENCE_TRANSFORMERS_HOME": empty_cache,
                "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"})
    env.pop("MEMBOT_TEST_MUTATE", None)
    pr = subprocess.run([sys.executable, "membot_server.py", "--transport", "http",
                         "--host", "127.0.0.1", "--port", "8291"],
                        cwd=HERE, env=env, capture_output=True, text=True,
                        encoding="utf-8", errors="replace", timeout=180)
    out = pr.stdout + pr.stderr
    check("W9a strict + offline + no model: the server EXITS with code 6",
          pr.returncode == 6, (pr.returncode, out[-300:]))
    check("W9b and says why", "REFUSING TO START" in out and "required" in out, out[-300:])
    check("W9b2 and does not ALSO say it is running anyway", "Running anyway" not in out)

    env2 = dict(os.environ)
    # Offline, as the container runs. Online, the model library checks huggingface.co for
    # updates first, and on a machine behind TLS interception that check fails and takes
    # the load down with it -- a network failure, not a missing model.
    env2.update({"MEMBOT_WARM_EMBEDDER": "required", "MEMBOT_EMBED_BACKEND": "st",
                 "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                 "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"})
    env2.pop("MEMBOT_TEST_MUTATE", None)
    lf = open(os.path.join(empty_cache, "control.log"), "w", encoding="utf-8")
    p = subprocess.Popen([sys.executable, "membot_server.py", "--transport", "http",
                          "--host", "127.0.0.1", "--port", "8290"],
                         cwd=HERE, env=env2, stdout=lf, stderr=subprocess.STDOUT)
    healthy = False
    t0 = time.time()
    while time.time() - t0 < 180 and p.poll() is None:
        try:
            urllib.request.urlopen("http://127.0.0.1:8290/v1/health", timeout=2).read()
            healthy = True
            break
        except Exception:
            time.sleep(0.5)
    p.terminate()
    try:
        p.wait(timeout=15)
    except Exception:
        p.kill()
    lf.close()
    check("W9c control: strict WITH the model starts and is healthy", healthy)
else:
    print("SKIP  W9 (MEMBOT_TEST_SKIP_SERVER=1)")

print()
print(f"{_passes} passed, {len(_fails)} failed")
if _fails:
    print("FAILED:", ", ".join(_fails))
sys.exit(1 if _fails else 0)
