"""`/api/sync` must honour `--read-only`, and must still work when writable.

Reported by us to the fleet on 2026-11-15 and unfixed for a week:

    "/api/sync appends caller-supplied JSON into the cartridge directory, which is where
     the corpus comes from. ⛔ It does not consult --writable, so a read-only server
     still writes through it."

⛔⛔ WHY THIS ONE ROUTE AND NOT ITS NEIGHBOURS. `/api/store` and `/api/save` look equally
exposed and are not: they delegate to `memory_store` and `save_cartridge`, which gate
themselves, so they inherit the refusal. `/api/sync` writes with a bare
`open(path, "a")` and reaches the filesystem without passing through the tool layer at
all. ⇒ That is exactly WHY it escaped — it is the one write route that is not a wrapper,
so centralising the gate into `_write_blocked` on 2026-08-01 fixed its neighbours and
missed it. Measured 2026-11-22.

⚠ WHY A LIVE-SERVER TEST AND NOT A UNIT TEST — the same reason `test_cors_write_gate.py`
gives, and it applies here word for word: the fix is a PER-ROUTE CALL. A unit test on
`_write_blocked` would pass while a route that forgot to call it stayed wide open, which
is the whole failure mode. ⇒ Every arm goes over HTTP to a real listener.

⭐⭐ TWO SERVERS, AND THE SECOND IS NOT OPTIONAL. A fix that refused every sync would pass
arm 1 and silently break Heartbeat, whose capture goes to a `--writable` sidecar on 8200
(startup.bat line 86). A security test with no positive control cannot tell "correctly
refuses a read-only server" from "broken".

    server A  --read-only   arm 1: sync is REFUSED 403        the fix
                            arm 2: the refusal NAMES read-only  not a generic 500
                            arm 3: reads still work              not a dead server
    server B  --writable    arm 4: sync is ACCEPTED              ⭐ HEARTBEAT KEEPS WORKING
                            arm 5: the row actually landed       accepted != written

⚠ Arm 5 exists because arm 4 only proves a 200. A route that returns ok and writes nothing
is a worse outcome than a refusal, because nothing reports it.

Run:  python tests/test_sync_honors_read_only.py
"""
import io
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

MEMBOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = []


def check(label, ok, detail=""):
    RESULTS.append((label, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"   [{detail}]" if detail else ""))


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def post(port, path, body):
    """(status, parsed_body_or_text). Never raises on an HTTP error status.

    ⚠ No Origin header and Content-Type: application/json, so `_refuse_browser_write`
    passes and this test measures the READ-ONLY gate rather than the browser gate.
    Sending a foreign Origin here would produce a 403 from the wrong guard and the arm
    would pass for the wrong reason.
    """
    data = json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read().decode("utf-8", "replace")
            try:
                return r.status, json.loads(raw)
            except Exception:
                return r.status, raw
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, raw
    except Exception as e:
        return None, str(e)


def get(port, path):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=20) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception:
        return None


def wait_up(port, timeout=180):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1)
    return False


def start(port, *flags):
    return subprocess.Popen(
        [sys.executable, "membot_server.py", "--transport", "http",
         "--host", "127.0.0.1", "--port", str(port), *flags],
        cwd=MEMBOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def main():
    machine = "readonly_gate_test"
    sync_file = os.path.join(MEMBOT, "cartridges", f"heartbeat_{machine}.jsonl")
    # ⚠ Removed up front, so "the file does not exist" after the read-only arm cannot be
    #   inherited from a previous run. A stale absence would make arm 1b pass for free.
    if os.path.exists(sync_file):
        os.remove(sync_file)

    body = {"machine": machine, "exchanges": [
        {"turn": 1, "userMessage": "u", "assistantMessage": "a", "timestamp": "t"}]}

    # ---- server A: --read-only (the default; no flag) ----------------------
    pa = free_port()
    print(f"\nserver A on 127.0.0.1:{pa}  (read-only - loads the model, be patient)")
    proc_a = start(pa)
    try:
        if not wait_up(pa):
            print("SERVER A DID NOT COME UP -- nothing below ran.")
            return 2
        print("  up\n")

        status, resp = post(pa, "/api/sync", body)
        check("1  a read-only server REFUSES /api/sync with 403",
              status == 403, f"got {status}")

        # ⭐ The refusal must name the cause. A generic 500 from an unrelated exception
        #   would satisfy arm 1 and tell an operator nothing.
        msg = (resp.get("error", "") if isinstance(resp, dict) else str(resp)).lower()
        check("2  and the refusal names read-only rather than failing generically",
              "read-only" in msg or "read only" in msg, msg[:70])

        check("3  CONTROL: the file was NOT created",
              not os.path.exists(sync_file))

        check("4  CONTROL: reads still work, so the server is not simply dead",
              get(pa, "/api/status") == 200)
    finally:
        proc_a.terminate()
        try:
            proc_a.wait(timeout=20)
        except Exception:
            proc_a.kill()

    # ---- server B: --writable  ⭐ THE POSITIVE CONTROL ----------------------
    pb = free_port()
    print(f"\nserver B on 127.0.0.1:{pb}  (--writable, as startup.bat launches 8200)")
    proc_b = start(pb, "--writable")
    try:
        if not wait_up(pb):
            print("SERVER B DID NOT COME UP -- the positive control did not run.")
            return 2
        print("  up\n")

        status, resp = post(pb, "/api/sync", body)
        check("5  a WRITABLE server ACCEPTS /api/sync - Heartbeat keeps working",
              status == 200, f"got {status}")

        appended = resp.get("appended") if isinstance(resp, dict) else None
        check("6  and reports one exchange appended", appended == 1, f"appended={appended}")

        # ⚠ A 200 is not a write. This is the arm that separates "accepted" from "stored".
        landed = False
        if os.path.exists(sync_file):
            with open(sync_file, encoding="utf-8") as f:
                landed = any('"turn": 1' in ln or '"turn":1' in ln for ln in f)
        check("7  CONTROL: the row actually landed on disk", landed)
    finally:
        proc_b.terminate()
        try:
            proc_b.wait(timeout=20)
        except Exception:
            proc_b.kill()
        if os.path.exists(sync_file):
            os.remove(sync_file)

    fails = [r for r in RESULTS if not r[1]]
    print("")
    print(f"VERDICT: {'PASS' if not fails else 'FAIL'}  ({len(RESULTS) - len(fails)}/{len(RESULTS)})")
    if fails:
        print("")
        print("  A FAIL on arms 1-4 means a read-only server can be written to through")
        print("  /api/sync, which is the hole. A FAIL on arms 5-7 means the fix broke")
        print("  Heartbeat's capture, which is worse than the hole.")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
