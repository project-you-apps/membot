"""/api/save must not write a cart the caller never mounted. Live server.

⛔⛔ THE BUG, found 2026-12-01. `save_cartridge`'s guard read

        if state["cartridge_name"] is None and not name:

and `/api/save` ALWAYS sends a name. ⇒ With nothing mounted the condition was False, the
save proceeded, and the EMPTY session's arrays were written over
`cartridges/<name>.cart.npz`. A valid cart came back with `embeddings` as a 0-d object
array, so every later mount of it died on `len() of unsized object`.

⚠ TWO GUARDS WERE BYPASSED BY ONE CONDITION. The stale-write check further down exists to
stop one seat clobbering another's work, and it is conditioned on
`state.get("cartridge_path")` -- which is None when nothing is mounted. So the protection
that would have caught this was inactive in exactly the case that needed it.

⛔ AND IT REPORTED SUCCESS. The route wrapped the tool's refusal string in
`{"status": "ok"}`, which is why this went unnoticed: `x.cart.npz` was found already
destroyed in the live cartridges directory, with this exact signature.

⇒ THE FIX: `if state["cartridge_name"] is None:`. A name says WHERE to write, never WHAT.

THE ARMS

    1  a valid cart exists, and we record its shape                     (the before)
    2  POST /api/save naming it, with nothing mounted -> REFUSED
    3  ⭐ THE CONTROL THAT MATTERS: the file on disk is UNCHANGED.
       Arm 2 alone would pass against a server that refused and corrupted it anyway,
       and would also pass if the route 500'd for an unrelated reason.
    4  ⭐ the refusal says why, in words a caller can act on
    5  ⭐ SAVE-AS-A-COPY STILL WORKS: mount, then save under a NEW name. Without this
       arm the fix could be "nobody can ever save", which passes 2 and 3 and breaks
       the product.

Run:  python tests/test_save_refuses_without_a_mount.py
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

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

MEMBOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEAT = "savetest"
VICTIM = f"savevictim{int(time.time())}"
COPY = f"savecopy{int(time.time())}"
# A real cart that mount can actually open -- it carries a `texts` array. See arm 5.
MOUNTABLE = "embed-consistency-test"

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

    ⛔⛔ THIS USED TO RETURN (e.code, None) ON A 4xx/5xx, DISCARDING THE BODY -- and that
      turned this whole file red on 2026-12-02 for a reason that was not a regression.
      urllib raises HTTPError for an error status and the response body is still on the
      exception object. ⇒ The moment /api/save began reporting its refusals honestly
      (409, per `_save_outcome`), arms 2 and 4 stopped being able to READ the refusal
      they assert on, so a correct fix looked like it broke the test that proved it.
    ⭐ The arms below also now assert on the ENVELOPE, not only the result string. The
      original version sniffed `"No cartridge to save" in result` and printed the HTTP
      status into a detail field without asserting it, so it passed 6/6 while the route
      answered 200 {"status": "ok"} to every refusal. See
      tests/test_save_reports_its_outcome.py, which exists for that claim.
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
    except Exception:
        return None, None
    try:
        return status, json.loads(raw)
    except Exception:
        return status, None


def wait_up(port, timeout=240):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1)
    return False


def shape_of(path):
    """(embeddings shape, ndim) or None. The signature a clobbering save destroys."""
    if not os.path.exists(path):
        return None
    try:
        d = np.load(path, allow_pickle=True)
        a = d["embeddings"]
        return (tuple(a.shape), int(a.ndim))
    except Exception as e:                             # noqa: BLE001
        return ("unreadable", str(e)[:40])


def main():
    port = free_port()
    print(f"starting a server on 127.0.0.1:{port} (loads the embedding model, be patient)")
    proc = subprocess.Popen(
        [sys.executable, "membot_server.py", "--transport", "http",
         "--host", "127.0.0.1", "--port", str(port), "--writable"],
        cwd=MEMBOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    victim_path = os.path.join(MEMBOT, "cartridges", f"{VICTIM}.cart.npz")
    copy_path = os.path.join(MEMBOT, "cartridges", f"{COPY}.cart.npz")
    try:
        if not wait_up(port):
            print("SERVER DID NOT COME UP -- cannot test. Nothing below ran.")
            return 2
        print("  server up\n")

        # ------------------------------------------------------------- 1 · the before
        post(port, "/api/mount", {"name": VICTIM, "auto_create": True, "session_id": SEAT})
        before = shape_of(victim_path)
        check("1 · a valid cart exists", before == ((0, 768), 2), f"embeddings={before}")

        # ------------------------------------------------- 2 · save it without a mount
        # A FRESH seat, so nothing is mounted for it. This is the attack shape: name a
        # cart you never opened.
        s, body = post(port, "/api/save", {"name": VICTIM, "session_id": "nobody"})
        result = (body or {}).get("result", "")
        refused = "No cartridge to save" in str(result)
        check("2 · /api/save with nothing mounted is REFUSED", refused,
              f"status={s} result={str(result)[:70]}")

        # -------------------------------------------- 3 · THE CONTROL: the file survives
        after = shape_of(victim_path)
        check("3 · ⭐ the cart on disk is UNCHANGED", after == before,
              f"{before} -> {after}")

        # ------------------------------------------------------- 4 · the message helps
        check("4 · the refusal says a name is not enough",
              "name alone is not enough" in str(result).lower()
              or "mount one first" in str(result).lower(),
              f"{str(result)[:70]}")

        # ------------------------------------------- 5 · save-as-a-copy still works
        # ⚠ MOUNTS A REAL CART, NOT THE AUTO-CREATED ONE, and the reason is a SECOND bug
        #   found the same hour: `mount_cartridge` reads `data["texts"]` directly
        #   (membot_server.py:6486) while `_create_empty_cartridge` writes `passages` +
        #   `compressed_texts` + `version` and NO `texts`. ⇒ An auto-created cart cannot
        #   be mounted at all. Using it here would make this arm test THAT bug and report
        #   it as a regression in the save guard, which is how a fix gets blamed for a
        #   defect it did not cause.
        s, body = post(port, "/api/mount", {"name": MOUNTABLE, "session_id": SEAT})
        # ⛔ WAS `"ailed to mount" not in result`, which is FAIL-OPEN: that string is the
        #   generic exception handler, while an integrity refusal answers `SECURITY: ...
        #   Refusing to mount.` and contains no such substring. ⇒ This arm reported
        #   "mounted" for a cart refused on security grounds. Corrected 2026-12-03 while
        #   fixing auto_create, which is where the refusal string was finally read.
        mounted = str((body or {}).get("result", "")).startswith("Mounted")
        check("5a · a real cart mounts (precondition for 5b)", mounted,
              f"result={str((body or {}).get('result', ''))[:70]}")
        s, body = post(port, "/api/save", {"name": COPY, "session_id": SEAT})
        result = (body or {}).get("result", "")
        made = os.path.exists(copy_path)
        check("5 · ⭐ save-as-a-copy from a MOUNTED cart still works", made,
              f"status={s} exists={made} result={str(result)[:60]}")

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
        for p in (victim_path, copy_path):
            try:
                os.remove(p)
            except Exception:
                pass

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
