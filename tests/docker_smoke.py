"""Smoke test for the Docker image: every promise in DOCKER.md, checked on a real container.

Andy Grossberg and Claude, Waving Cat Learning Systems, 2026-12-14.

The main container runs with `--network none`: no network at all, not even a private one.
So everything below that works, works offline -- which is the image's central promise.

  A. healthy, model warmed at startup, key guarding every route, key never logged
  B. end to end, offline: create a cart from a file in the import folder, mount it, search
     it, and get the file's content back
  C. refuses to start without a key (writable + all interfaces)      -> exit 5
  D. refuses to start without the model (strict warm-up)             -> exit 6
  E. runs with a read-only root filesystem: everything it writes is under /data
  F. sealing with NO key mounted: refused by name (key_missing), and verify still answers
  G. sealing with a key mounted read-only at /run/secrets/membot_seal_key, the way
     docker-compose.example.yml does it: seal, verify (intact, this server's key), remount
     the sealed cart, and the refusals (seal twice -> 409, add to it -> 409)

Not named test_*.py on purpose: it needs Docker, so the ordinary suite does not run it.

Run from membot/:  python tests/docker_smoke.py [image]      (default image: membot:dev)
NO MARKER GLYPHS IN OUTPUT. This prints to a cp1252 console.
"""
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

IMG = sys.argv[1] if len(sys.argv) > 1 else "membot:dev"
KEY = secrets.token_hex(16)
TAG = secrets.token_hex(3)
WORD = "quillwort"          # a rare word that must come back from the search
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


def docker(*args, check_rc=False, timeout=300):
    r = subprocess.run(["docker", *args], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout)
    if check_rc and r.returncode != 0:
        raise RuntimeError(f"docker {' '.join(args)} failed: {r.stderr[-400:]}")
    return r


def wait_healthy(name, limit=240):
    t0 = time.time()
    while time.time() - t0 < limit:
        st = docker("inspect", "-f", "{{.State.Status}} {{.State.Health.Status}}", name).stdout.strip()
        if st.startswith("exited"):
            return "exited"
        if st.endswith("healthy") and not st.endswith("unhealthy"):
            return "healthy"
        time.sleep(2)
    return "timeout"


def wait_exit(name, limit=240):
    t0 = time.time()
    while time.time() - t0 < limit:
        st = docker("inspect", "-f", "{{.State.Status}} {{.State.ExitCode}}", name).stdout.split()
        if st and st[0] == "exited":
            return int(st[1])
        time.sleep(2)
    return None


PROBE = r'''
import json, sys, urllib.request, urllib.error
KEY = sys.argv[1]
def call(method, path, body=None, key=None, header="bearer"):
    h = {"Content-Type": "application/json"}
    if key and header == "bearer": h["Authorization"] = "Bearer " + key
    if key and header == "x": h["X-API-Key"] = key
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request("http://127.0.0.1:8000" + path, data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
out = {}
out["health_nokey"] = call("GET", "/v1/health")[0]
out["status_nokey"] = call("GET", "/api/status")[0]
out["status_bearer"] = call("GET", "/api/status", key=KEY)[0]
out["status_xkey"] = call("GET", "/api/status", key=KEY, header="x")[0]
out["status_wrong"] = call("GET", "/api/status", key="wrong")[0]
out["search_nokey"] = call("POST", "/v1/search", {"query": "x"})[0]
c = call("POST", "/v1/cartridges", {"name": "smoke", "files": ["doc.txt"], "session_id": "s1"}, key=KEY)
out["create"] = c
m = call("POST", "/api/mount", {"name": "smoke", "session_id": "s1"}, key=KEY)
out["mount"] = m[0]
s = call("POST", "/v1/search", {"query": "which plant grows in the pond margin", "session_id": "s1", "top_k": 3}, key=KEY)
out["search"] = s
print(json.dumps(out))
'''

SEAL_PROBE = r'''
import json, sys, urllib.request, urllib.error
KEY, NAME, MODE = sys.argv[1], sys.argv[2], sys.argv[3]
def call(method, path, body=None):
    h = {"Content-Type": "application/json", "Authorization": "Bearer " + KEY}
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request("http://127.0.0.1:8000" + path, data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read().decode("utf-8", "replace") or "{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8", "replace") or "{}")
out = {}
if MODE == "create":
    out["create"] = call("POST", "/v1/cartridges", {"name": NAME, "files": ["doc.txt"], "session_id": "s9"})
out["seal"] = call("POST", "/v1/cartridges/%s/seal" % NAME, {"confirm": NAME})
out["verify"] = call("GET", "/v1/cartridges/%s/verify" % NAME)
if MODE == "create":
    out["seal_again"] = call("POST", "/v1/cartridges/%s/seal" % NAME, {"confirm": NAME})
    out["add"] = call("POST", "/v1/cartridges/%s/documents" % NAME, {"files": ["doc.txt"], "session_id": "s9"})
    out["mount"] = call("POST", "/api/mount", {"name": NAME, "session_id": "s9"})
print(json.dumps(out))
'''


def seal_probe(container, name, mode):
    r = docker("exec", container, "python", "-c", SEAL_PROBE, KEY, name, mode)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        print("seal probe output:", r.stdout[-600:], r.stderr[-600:])
        return {}


vols = [f"mbsmoke-carts-{TAG}", f"mbsmoke-rt-{TAG}", f"mbsmoke-imp-{TAG}", f"mbsmoke-carts2-{TAG}",
        f"mbsmoke-rt2-{TAG}"]
names = [f"mbsmoke-a-{TAG}", f"mbsmoke-c-{TAG}", f"mbsmoke-d-{TAG}", f"mbsmoke-e-{TAG}",
         f"mbsmoke-g-{TAG}"]
KEYDIR = tempfile.mkdtemp(prefix="mbsmoke-key-")
try:
    for v in vols:
        docker("volume", "create", v, check_rc=True)
    # Put one document into the import volume, using the image itself (no other image needed).
    docker("run", "--rm", "--user", "0", "--network", "none", "-v", f"{vols[2]}:/data/import",
           "--entrypoint", "python", IMG, "-c",
           "open('/data/import/doc.txt','w').write('Field notes. The " + WORD + " grows along the "
           "pond margin in shallow water, among the sedges. It is easy to miss.')",
           check_rc=True)

    # ---- A + B: the main container, no network at all
    a = names[0]
    docker("run", "-d", "--name", a, "--network", "none",
           "-e", f"MEMBOT_API_KEY={KEY}", "-e", "MEMBOT_ALLOW_CREATE=1",
           "-e", "MEMBOT_PRINCIPAL=Smoke Test Principal",
           "-v", f"{vols[0]}:/data/cartridges", "-v", f"{vols[1]}:/data/runtime",
           "-v", f"{vols[2]}:/data/import:ro", IMG, check_rc=True)
    st = wait_healthy(a)
    check("A1 container becomes healthy with --network none", st == "healthy", st)
    logs = docker("logs", a).stdout + docker("logs", a).stderr
    check("A2 log: model warmed at startup", "warmed at startup" in logs, logs[-400:])
    check("A3 log: the key guards every route", "HTTP auth: every route" in logs)
    check("A4 the key never appears in the log", KEY not in logs)
    if st == "healthy":
        r = docker("exec", a, "python", "-c", PROBE, KEY)
        try:
            out = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:
            out = {}
            print("probe output:", r.stdout[-600:], r.stderr[-600:])
        check("A5 /v1/health open without a key", out.get("health_nokey") == 200, out.get("health_nokey"))
        check("A6 /api/status without a key is 401", out.get("status_nokey") == 401, out.get("status_nokey"))
        check("A7 /api/status with Bearer is 200", out.get("status_bearer") == 200, out.get("status_bearer"))
        check("A8 /api/status with X-API-Key is 200", out.get("status_xkey") == 200, out.get("status_xkey"))
        check("A9 /api/status with a wrong key is 401", out.get("status_wrong") == 401, out.get("status_wrong"))
        check("A10 /v1/search without a key is 401", out.get("search_nokey") == 401, out.get("search_nokey"))
        cs, cb = out.get("create", [0, ""])
        import re
        check("B1 create a cart from the import folder, offline",
              cs == 200 and re.search(r'"draft_no"\s*:\s*1\b', cb) is not None, (cs, cb[:300]))
        check("B2 mount it", out.get("mount") == 200, out.get("mount"))
        ss, sb = out.get("search", [0, ""])
        check("B3 search it, offline, and get the document back", ss == 200 and WORD in sb, (ss, sb[:300]))

        # ---- F: sealing with NO key mounted. The image points MEMBOT_SEAL_KEY_FILE at
        #   /run/secrets/membot_seal_key, and nothing is there in this container.
        f = seal_probe(a, "smoke", "existing")
        fs, fb = f.get("seal", [0, {}])
        check("F1 no key mounted: seal refused by name (key_missing), nothing sealed",
              fb.get("reason") == "key_missing", (fs, fb))
        vs, vb = f.get("verify", [0, {}])
        check("F2 ...and verify still answers: 200, not sealed",
              vs == 200 and vb.get("sealed") is False, (vs, vb))
        ls = docker("exec", a, "ls", "-a", "/opt/membot").stdout
        check("F3 no key was generated inside the container", ".membot" not in ls.split(), ls)

    # ⚠ ONE MODEL IN MEMORY AT A TIME. Container A holds the embedding model (~2 GB) for as
    #   long as it runs, and Docker Desktop's VM on a laptop-sized config has ~4 GB. With A
    #   still up, C, E and G each loaded a second copy and died with exit 139 (a crash, not a
    #   refusal) mid-load -- measured 2026-12-20 with the VM at 4.1 GB. A has finished its
    #   checks here, so stop it before the next container starts.
    docker("rm", "-f", a)

    # ---- C: no key -> refuses to start
    c = names[1]
    docker("run", "-d", "--name", c, "--network", "none",
           "-v", f"{vols[0]}:/data/cartridges", "-v", f"{vols[1]}:/data/runtime", IMG, check_rc=True)
    code = wait_exit(c)
    clog = docker("logs", c).stdout + docker("logs", c).stderr
    check("C1 without MEMBOT_API_KEY it refuses to start (exit 5)", code == 5, (code, clog[-300:]))

    # ---- D: model missing -> refuses to start
    d = names[2]
    docker("run", "-d", "--name", d, "--network", "none", "-e", f"MEMBOT_API_KEY={KEY}",
           "-e", "HF_HOME=/tmp/empty", "-e", "HF_HUB_CACHE=/tmp/empty",
           "-e", "SENTENCE_TRANSFORMERS_HOME=/tmp/empty",
           "-v", f"{vols[0]}:/data/cartridges", "-v", f"{vols[1]}:/data/runtime", IMG, check_rc=True)
    code = wait_exit(d)
    dlog = docker("logs", d).stdout + docker("logs", d).stderr
    check("D1 without the model it refuses to start (exit 6)", code == 6, (code, dlog[-300:]))
    check("D2 and says why", "REFUSING TO START" in dlog)

    # ---- E: read-only root filesystem
    e = names[3]
    docker("run", "-d", "--name", e, "--network", "none", "--read-only", "--tmpfs", "/tmp",
           "-e", f"MEMBOT_API_KEY={KEY}",
           "-v", f"{vols[0]}:/data/cartridges", "-v", f"{vols[1]}:/data/runtime", IMG, check_rc=True)
    st = wait_healthy(e)
    elog = docker("logs", e).stdout + docker("logs", e).stderr
    check("E1 healthy with a read-only root filesystem", st == "healthy", (st, elog[-400:]))
    docker("rm", "-f", e)          # one model in memory at a time (see above)

    # ---- G: sealing with the key mounted read-only, as the compose example does it.
    #   The key is made on the HOST with the repo's own seal.py, exactly as DOCKER.md says.
    keyfile = os.path.join(KEYDIR, "membot_seal_key.pem")
    kg = subprocess.run([sys.executable, os.path.join(HERE, "seal.py"), "keygen", "--out", keyfile],
                        capture_output=True, text=True, cwd=HERE)
    host_key_id = kg.stdout.strip().splitlines()[-1] if kg.stdout.strip() else ""
    check("G0 keygen on the host made a key and printed its id",
          kg.returncode == 0 and host_key_id.startswith("ed25519:"), (kg.returncode, kg.stderr[-300:]))
    g = names[4]
    docker("run", "-d", "--name", g, "--network", "none",
           "-e", f"MEMBOT_API_KEY={KEY}", "-e", "MEMBOT_ALLOW_CREATE=1",
           "-e", "MEMBOT_PRINCIPAL=Smoke Test Principal",
           "-v", f"{keyfile}:/run/secrets/membot_seal_key:ro",
           "-v", f"{vols[3]}:/data/cartridges", "-v", f"{vols[4]}:/data/runtime",
           "-v", f"{vols[2]}:/data/import:ro", IMG, check_rc=True)
    st = wait_healthy(g)
    check("G1 healthy with the key mounted read-only", st == "healthy", st)
    if st == "healthy":
        r = seal_probe(g, "sealme", "create")
        cs, cb = r.get("create", [0, {}])
        check("G2 create a cart to seal", cs == 200, (cs, cb))
        ss, sb = r.get("seal", [0, {}])
        check("G3 seal it: 200, state sealed, by the principal, with the HOST key's id",
              ss == 200 and sb.get("state") == "sealed"
              and sb.get("sealed_by") == "Smoke Test Principal"
              and sb.get("key_id") == host_key_id, (ss, sb))
        vs, vb = r.get("verify", [0, {}])
        check("G4 verify: intact, evidence unchanged, signed by this server's key",
              vs == 200 and vb.get("seal_intact") is True
              and (vb.get("evidence") or {}).get("unchanged") is True
              and (vb.get("signature") or {}).get("trust") == "this_server", (vs, vb))
        s2, b2 = r.get("seal_again", [0, {}])
        check("G5 sealing again: 409 already_sealed", s2 == 409
              and b2.get("reason") == "already_sealed", (s2, b2))
        as_, ab = r.get("add", [0, {}])
        check("G6 adding a document to the sealed cart: 409 sealed", as_ == 409
              and ab.get("reason") == "sealed", (as_, ab))
        ms, mb_ = r.get("mount", [0, {}])
        check("G7 the sealed cart mounts (the seal check passes inside the container)",
              ms == 200, (ms, mb_))
        glog = docker("logs", g).stdout + docker("logs", g).stderr
        check("G8 the private key never appears in the log",
              "PRIVATE KEY" not in glog and KEY not in glog)
finally:
    for n in names:
        docker("rm", "-f", n)
    for v in vols:
        docker("volume", "rm", "-f", v)
    shutil.rmtree(KEYDIR, ignore_errors=True)

print()
print(f"{_passes} passed, {len(_fails)} failed")
if _fails:
    print("FAILED:", ", ".join(_fails))
sys.exit(1 if _fails else 0)
