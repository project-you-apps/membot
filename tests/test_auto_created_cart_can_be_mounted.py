"""A cart made by `/api/mount` with auto_create=true must then be mountable. Live server.

⛔⛔ THE BUG, in a client's hands since 2026-12-01. `/api/mount` with `auto_create=true`
reports success and writes a .cart.npz, and the cart then CANNOT BE MOUNTED. A caller
following the documented path gets a working-looking creation and a dead artifact.

⚠⚠ AND THE RECORDED ROOT CAUSE WAS WRONG, which is why this file starts with a
measurement rather than a fix. The note of 2026-12-01 said `mount_cartridge` reads
`data["texts"]` while `_create_empty_cartridge` writes `passages` + `compressed_texts` and
no `texts`. ⇒ Measured 2026-12-03: `mount_cartridge` loads through `_shared_load` ->
`load_cartridge_safe` -> `load_npz_cartridge`, and that loader MAPS `passages` to `texts`.
A cart written exactly as `_create_empty_cartridge` writes it loads fine, with
`texts` present and `embeddings` at (0, 768).

⭐ THE ACTUAL CAUSE: `_create_empty_cartridge` writes the cartridge and NO MANIFEST, and
`mount_cartridge` correctly refuses an unverifiable cart:

    verify_manifest -> False | [NO_MANIFEST] no manifest at <name>_manifest.json.
                       An unverifiable cartridge is not a verified one.

⇒ So the gate is RIGHT and the creator is INCOMPLETE. That distinction decides the fix:
write the manifest at creation. ⛔ It does NOT mean relaxing the gate, and arm 5 exists to
make that non-negotiable.

⚠ A THIRD FINDING, about tests rather than product. Two existing files decide a successful
mount with `"ailed to mount" not in result`. That string is the generic exception handler
at membot_server.py:6767 -- but an integrity refusal returns `SECURITY: ... Refusing to
mount.` instead, which does NOT contain it. ⇒ Both files report "mounted" for a cart that
was refused on security grounds. **This file sniffs for SUCCESS**, the same fail-closed rule
`_save_outcome` now applies to /api/save.

THE ARMS

    0  control      a KNOWN-GOOD cart mounts, asserted by `startswith("Mounted")`
    1  create       /api/mount with auto_create=true reports success for a new name
    2  create       ... and the .cart.npz is on disk
    3  ⭐ BUG       ... and a manifest is on disk beside it
    4  ⭐⭐ BUG     ... and a FRESH session can mount it. Asserted as success, and
                    separately asserted NOT to be a SECURITY refusal, because those two
                    failures want different fixes
    5  ⭐⭐⭐ CONTROL  a cart whose manifest has been TAMPERED is still REFUSED.
                    ⛔ Without this arm the cheapest way to pass arms 1-4 is to stop
                    verifying, which would turn a usability bug into a security hole
    6  ⭐ usable     after mounting, store + save round-trips. Mountable is not the goal;
                    usable is

Run:  python tests/test_auto_created_cart_can_be_mounted.py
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
STAMP = int(time.time())
NEWCART = f"autocreate{STAMP}"
SEAT_A = f"autoseatA{STAMP}"
SEAT_B = f"autoseatB{STAMP}"
TAMPERED = f"autotamper{STAMP}"
SEAT_T = f"autoseatT{STAMP}"
# A real cart that is known to mount, for the arm-0 control.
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
    """Returns (status, parsed_body). ⛔ Reads the body on a 4xx/5xx too."""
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


def mounted_ok(body):
    """⭐ SNIFF FOR SUCCESS. A successful mount answers `Mounted '<name>': ...`.
    Absence of one known failure string is not success -- see the module docstring."""
    return str((body or {}).get("result", "")).startswith("Mounted")


def paths_for(name):
    d = os.path.join(MEMBOT, "cartridges")
    return (os.path.join(d, f"{name}.cart.npz"),
            os.path.join(d, f"{name}.cart_manifest.json"))


def main():
    port = free_port()
    cart_p, man_p = paths_for(NEWCART)
    tam_p, tam_man_p = paths_for(TAMPERED)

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

        # ------------------------------------------------------ 0 · the harness works
        s, body = post(port, "/api/mount", {"name": MOUNTABLE, "session_id": SEAT_A})
        check("0 · control: a known-good cart mounts (success asserted, not absence-of-failure)",
              mounted_ok(body),
              f"http={s} result={str((body or {}).get('result', ''))[:60]}")

        # --------------------------------------------------------- 1 and 2 · creation
        s, body = post(port, "/api/mount",
                       {"name": NEWCART, "auto_create": True, "session_id": SEAT_A})
        created_result = str((body or {}).get("result", ""))
        # ⚠ THIS ARM WAS WRONG ON ITS FIRST WRITING and the first run caught it: it read
        #   `status == "ok"`, which the route returned even while `result` carried
        #   `SECURITY: ... Refusing to mount.` ⇒ An arm that passes on the bug it is
        #   testing is worse than no arm. Assert the envelope AND that it is not a refusal.
        check("1 · auto_create both creates and mounts, and says so honestly",
              mounted_ok(body) and "SECURITY" not in created_result,
              f"http={s} status={(body or {}).get('status')!r} result={created_result[:70]}")
        check("2 · the .cart.npz is on disk", os.path.exists(cart_p),
              os.path.basename(cart_p))

        # --------------------------------------------------------------- 3 · THE BUG
        check("3 · ⭐ a manifest exists beside it", os.path.exists(man_p),
              f"expected {os.path.basename(man_p)}")

        # ------------------------------------------------ 4 · THE BUG THAT MATTERS
        # A FRESH seat, so nothing is cached and the verify path actually runs.
        s, body = post(port, "/api/mount", {"name": NEWCART, "session_id": SEAT_B})
        result = str((body or {}).get("result", ""))
        check("4 · ⭐⭐ a fresh session can MOUNT the auto-created cart",
              mounted_ok(body), f"http={s} result={result[:90]}")
        check("4b · ... and it is not refused on integrity grounds",
              "SECURITY" not in result and "NO_MANIFEST" not in result,
              f"{result[:90]}")

        # ------------------------- 5 · THE CONTROL: the gate must still be a gate
        # ⚠⚠ THE FIRST VERSION OF THIS ARM TESTED THE WRONG THING, and the run said so:
        #   it created the cart with auto_create (which MOUNTS it as a side effect, so the
        #   payload is in `_shared_cart_data`), then tampered with the manifest, then
        #   mounted again -- which took a CACHE HIT and answered
        #   `integrity=shared payload (verified at first load)`. Verification never ran.
        #
        # ⓘ And the product is defensible there: if the arrays in RAM are the ones that
        #   were verified, altering the manifest afterwards gains an attacker nothing,
        #   because the mount still hands back those same arrays. ⇒ But it does mean
        #   **the integrity check is per-payload-load, not per-mount**, which is worth
        #   knowing rather than discovering.
        #
        # ⇒ So force a FRESH LOAD: copy a validly-created cart to a name that has never
        #   been mounted, tamper THAT copy's manifest, and mount it. No cache entry
        #   exists for the new path, so the verify branch actually runs.
        try:
            import shutil
            shutil.copyfile(cart_p, tam_p)
            shutil.copyfile(man_p, tam_man_p)
            with open(tam_man_p, "r", encoding="utf-8") as fh:
                man = json.load(fh)
            man["count"] = 999                      # claim passages that are not there
            with open(tam_man_p, "w", encoding="utf-8") as fh:
                json.dump(man, fh)
            s, body = post(port, "/api/mount",
                           {"name": TAMPERED, "session_id": SEAT_T})
            result = str((body or {}).get("result", ""))
            check("5 · ⭐⭐⭐ CONTROL: a TAMPERED manifest is REFUSED on a fresh load",
                  not mounted_ok(body), f"http={s} result={result[:80]}")
            # ⭐ The built-in app does `if(d.error){toast(...)}`, so a refusal with no
            #   `error` key renders as silence. Asserted rather than commented.
            check("5b · ⭐ ... and the refusal sets `error`, which the built-in UI reads",
                  bool((body or {}).get("error")),
                  f"error={str((body or {}).get('error', '(ABSENT)'))[:60]}")
        except Exception as e:                                      # noqa: BLE001
            check("5 · ⭐⭐⭐ CONTROL: a TAMPERED manifest is REFUSED on a fresh load", False,
                  f"could not run: {type(e).__name__}: {e}")

        # ---------------------------------------------- 6 · mountable is not enough
        s, body = post(port, "/api/store",
                       {"content": "auto-created cart round-trip", "tags": "test",
                        "session_id": SEAT_B})
        stored = "Stored memory" in str((body or {}).get("result", ""))
        s, body = post(port, "/api/save", {"name": NEWCART, "session_id": SEAT_B})
        saved = (body or {}).get("status") == "ok"
        check("6 · ⭐ store + save round-trips on the new cart", stored and saved,
              f"stored={stored} saved={saved} result={str((body or {}).get('result',''))[:50]}")

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:                                           # noqa: BLE001
            proc.kill()
        for p in (cart_p, man_p, tam_p, tam_man_p):
            try:
                os.remove(p)
            except Exception:                                       # noqa: BLE001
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
