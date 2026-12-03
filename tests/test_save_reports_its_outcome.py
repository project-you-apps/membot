"""/api/save must REPORT what save_cartridge did, not just run it. Live server + the rule.

⛔⛔ THE HOLE, measured 2026-12-02 -- and it is the other half of Monday's fix.

`save_cartridge` was corrected on 2026-12-01 so that a save with nothing mounted REFUSES
instead of writing an empty session over a named cart. That fix is correct and shipped.
⇒ But `rest_save` ends with an UNCONDITIONAL envelope:

    return JSONResponse({"status": "ok", "result": result}, headers=_cors_headers())

So the refusal string "No cartridge to save. Mount one first." is handed back inside
`{"status": "ok"}` with HTTP 200. ⚠ Monday's own fix comment says it outright --
"The route reported {"status": "ok"}" -- and that sentence was left true for the REST
surface. A client that checks the envelope, which is the normal thing to check, sees a
refused save as a successful one.

⚠⚠ AND MONDAY'S TEST CANNOT SEE THIS, BY CONSTRUCTION. test_save_refuses_without_a_mount.py
decides the outcome with `"No cartridge to save" in str(result)` -- it SNIFFS FOR THE
FAILURE STRING. It prints `status={s}` into the detail field and never asserts on it. ⇒ It
passes 6/6 against a route that reports every outcome as ok. That is the same lesson as the
rest of this week: sniffing for failure is fragile, and the fix is to sniff for SUCCESS and
default everything else to error -- fail-closed.

⇒ THE RULE UNDER TEST, ported from the fleet (codex/membot-save-outcome, 69db70f):
   an EXPLICIT success prefix is success; everything else is an error. Not the reverse.

⚠ WHY SOME ARMS ARE LIVE-SERVER AND SOME ARE IN-PROCESS. The claim "the route reports it"
is about a ROUTE, so arms 1-5 go over HTTP to a real listener -- a unit test on the mapping
would pass while a route that forgot to call it reported ok forever, which is precisely the
failure being fixed. But the claim "the success test is a PREFIX, not a substring" cannot be
reached over HTTP, because no caller can make save_cartridge return an arbitrary string. ⇒
Arms 6-7 test the rule directly. Both are needed: the route must call the rule, and the rule
must be right.

THE ARMS

    0  control    a real cart mounts                      (precondition for arms 4 and 5)
    1  ⭐ BUG     /api/save, nothing mounted -> body status is NOT "ok"
    2  ⭐ BUG     ... and the HTTP status is NOT 200
    3  control    it is the refusal we think it is, not some unrelated error
    4  ⭐ CONTROL a save that SUCCEEDS still reports ok + 200.
                  ⛔ Without this arm the "fix" could be "every save is an error",
                  which passes 1, 2 and 3 and breaks the product.
    5  ⭐ the fail-closed DEFAULT, over HTTP: an unrecognized result string (a rejected
                  name, which returns a bare ValueError message) maps to error, not ok
    6  ⭐ the success test is a PREFIX, not a substring: "Not Saved 'x'" -> error.
                  ⛔ `in` instead of `startswith` passes every arm above and mislabels this
    7  the two known literals carry their own codes: Saved -> 200, "Save error:" -> 500

Run:  python tests/test_save_reports_its_outcome.py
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
SEAT = "outcometest"
COPY = f"outcomecopy{int(time.time())}"
# A real cart that mount can actually open -- it carries a `texts` array.
# ⚠ NOT an auto_create'd one: /api/mount + auto_create makes an unmountable cart
#   (known, unfixed, 2026-12-01). Using it here would test THAT bug instead.
MOUNTABLE = "embed-consistency-test"
BAD_NAME = "bad@name!"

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
    """Returns (status, parsed_body).

    ⛔ READS THE BODY ON AN ERROR STATUS TOO. urllib raises HTTPError for 4xx/5xx and the
    response body is still there on the exception object. A helper that returns
    (code, None) instead cannot tell "refused, and here is why" from "no reply at all" --
    and once this fix lands and /api/save answers 409, that is every refusal.
    """
    data = json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read().decode("utf-8", "replace")
            status = r.status
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace") if e.fp is not None else ""
        status = e.code
    except Exception as e:                                          # noqa: BLE001
        return None, {"_transport_error": str(e)}
    try:
        return status, json.loads(raw)
    except Exception:                                               # noqa: BLE001
        return status, None


def wait_up(port, timeout=240):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:                                           # noqa: BLE001
            time.sleep(1)
    return False


def main():
    port = free_port()
    copy_path = os.path.join(MEMBOT, "cartridges", f"{COPY}.cart.npz")
    print(f"starting a server on 127.0.0.1:{port} (loads the embedding model, be patient)")
    proc = subprocess.Popen(
        [sys.executable, "membot_server.py", "--transport", "http",
         "--host", "127.0.0.1", "--port", str(port), "--writable"],
        cwd=MEMBOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        if not wait_up(port):
            print("SERVER DID NOT COME UP -- cannot test. Nothing below ran.")
            return 2
        print("  server up\n")

        print("THE ROUTE -- what /api/save tells the caller")

        # ------------------------------------------------ 0 · precondition for 4 and 5
        s, body = post(port, "/api/mount", {"name": MOUNTABLE, "session_id": SEAT})
        # ⛔ WAS `"ailed to mount" not in result`, which is FAIL-OPEN. That string is the
        #   generic exception handler (membot_server.py), but an integrity refusal answers
        #   `SECURITY: ... Refusing to mount.` and contains no such substring. ⇒ The old
        #   check reported "mounted" for a cart refused on security grounds. Sniff for
        #   SUCCESS -- the same rule this file's own subject applies to /api/save.
        mounted = str((body or {}).get("result", "")).startswith("Mounted")
        check("0 · control: a real cart mounts", mounted,
              f"status={s} result={str((body or {}).get('result', ''))[:60]}")

        # ----------------------------------------------- 1 and 2 · THE BUG, both halves
        # A seat with nothing mounted. save_cartridge REFUSES (Monday's fix); the question
        # is only whether the route says so.
        s, body = post(port, "/api/save", {"name": "whatever", "session_id": "nobody"})
        envelope = (body or {}).get("status")
        result = str((body or {}).get("result", ""))
        check("1 · ⭐ a refused save does NOT report status 'ok'",
              envelope != "ok", f"status field={envelope!r} http={s}")
        check("2 · ⭐ ... and the HTTP status is not 200",
              s != 200, f"http={s}")
        check("3 · control: it is the no-mount refusal, not an unrelated error",
              "No cartridge to save" in result, f"result={result[:70]}")

        # ----------------------------------------- 4 · THE CONTROL THAT PROTECTS SUCCESS
        s, body = post(port, "/api/save", {"name": COPY, "session_id": SEAT})
        envelope = (body or {}).get("status")
        made = os.path.exists(copy_path)
        check("4 · ⭐ CONTROL: a save that succeeds still reports ok + 200",
              envelope == "ok" and s == 200 and made,
              f"status field={envelope!r} http={s} file_exists={made}")

        # --------------------------------------- 5 · the fail-closed default, over HTTP
        # A rejected name returns the bare ValueError text, which matches no known prefix.
        s, body = post(port, "/api/save", {"name": BAD_NAME, "session_id": SEAT})
        envelope = (body or {}).get("status")
        result = str((body or {}).get("result", ""))
        check("5 · ⭐ an unrecognized result maps to error, not ok  (fail-closed default)",
              envelope != "ok" and s != 200,
              f"status field={envelope!r} http={s} result={result[:50]}")

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:                                           # noqa: BLE001
            proc.kill()
        try:
            os.remove(copy_path)
        except Exception:                                           # noqa: BLE001
            pass

    # ------------------------------------------------------------------ 6 and 7 · the rule
    print("\nTHE RULE ITSELF -- reachable only in-process")
    try:
        sys.path.insert(0, MEMBOT)
        import membot_server as ms
        rule = getattr(ms, "_save_outcome", None)
        if rule is None:
            check("6 · ⭐ the success test is a prefix, not a substring", False,
                  "membot_server._save_outcome does not exist")
            check("7 · the two known literals carry their own codes", False,
                  "membot_server._save_outcome does not exist")
        else:
            not_saved = rule("Not Saved 'x': nothing happened")
            check("6 · ⭐ the success test is a PREFIX, not a substring",
                  not_saved[0] != "ok" and not_saved[1] != 200,
                  f"'Not Saved ...' -> {not_saved}")
            ok = rule("Saved 'demo': 3 memories, 0.1 MB, manifest written")
            err = rule("Save error: disk full")
            check("7 · the two known literals carry their own codes",
                  ok == ("ok", 200) and err[0] == "error" and err[1] == 500,
                  f"saved -> {ok}, save-error -> {err}")
    except Exception as e:                                          # noqa: BLE001
        check("6 · ⭐ the success test is a prefix, not a substring", False, f"{type(e).__name__}: {e}")
        check("7 · the two known literals carry their own codes", False, f"{type(e).__name__}: {e}")

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\n{'=' * 64}\n{passed}/{len(RESULTS)} passed")
    if passed != len(RESULTS):
        print("\nFAILED:")
        for label, ok, detail in RESULTS:
            if not ok:
                print(f"  - {label}   [{detail}]")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
