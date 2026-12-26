"""Every REST write route must leave a tamper-evident record, tested against a RUNNING server.

⛔⛔ THE HOLE, measured 2026-12-01. `_journal_event()` exists, is hash-chained, carries a
high-water mark against tail deletion, and records HOW the writer's identity was
established. It has THREE call sites in a 12,000-line server -- `note`, `perm_change`, and
one more. ⇒ **None of the REST write routes journals anything.**

So `/api/store`, `/api/save` and `/api/mount` mutate durable cart state and the only trace
is `_log_rest()`, which writes to a bounded in-memory deque that does not survive a
restart. The 2026-11-01 audit (docs/AUDIT-membot-mutation-paths-2026-11-01.md) put it
exactly: **26 mutation paths, 0 producing a tamper-evident record.**

⚠ WHY THIS IS A LIVE-SERVER TEST AND NOT A UNIT TEST, same reason as
test_cors_write_gate.py: the claim is about what a ROUTE does. A unit test on
`_journal_event` would pass while a route that forgot to call it recorded nothing -- which
is the whole failure mode, because journaling has to be wired per route. ⇒ Every arm goes
over HTTP to a real listener and then reads the journal sidecar off disk.

⭐ THE GATES ARE NOT THE SUBJECT. `_refuse_browser_write` (2026-11-16) and `_write_blocked`
on /api/sync (2026-11-22) already closed the browser and read-only vectors; that is
test_cors_write_gate.py's job. This asks the different question: when a write is ALLOWED,
is there a record of it that an auditor could accept?

THE ARMS

    0  setup          a fresh cart exists and its journal is readable        (control)
    1  /api/store     the call SUCCEEDS                                      ⭐ asserted
                      separately, because a 400 from a bad body and a missing journal
                      entry look identical from the journal's side
    2  /api/store     ... and a journal entry appeared for it
    3  /api/save      the call succeeds
    4  /api/save      ... and a journal entry appeared for it
    5  /api/mount     the call succeeds
    6  /api/mount     ... and a PLAIN mount adds NO entry (changed 2026-12-25: the journal
                      records mutations only; a creating mount journals `create`, arm 0b)
    7  every entry carries `identity_source`                                 ⭐ the field
                      that separates a verified seat from a string somebody typed
    8  ⭐ CONTROL: a REFUSED write adds NO entry. Without this the journal could be
                      recording ATTEMPTS, and a count that rises either way measures
                      nothing.
    9  ⭐ the chain still VERIFIES after all of it -- the new appends must not break the
                      property the journal exists to provide

Run:  python tests/test_rest_writes_are_journaled.py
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
sys.path.insert(0, MEMBOT)

FOREIGN = "https://evil.example"
# One seat for every call, so the mount this test makes is the mount the later writes see.
# Unreserved on purpose: `user_` and `anon_` are refused as impersonation.
SEAT = "jtest"
CART = f"journaltest{int(time.time())}"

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


def post(port, path, body, content_type="application/json", origin=None):
    """Returns (status, parsed_json_or_None). Never raises on an HTTP error status."""
    data = json.dumps(body).encode() if isinstance(body, (dict, list)) else body
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method="POST")
    if content_type is not None:
        req.add_header("Content-Type", content_type)
    if origin is not None:
        req.add_header("Origin", origin)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read().decode("utf-8", "replace")
            try:
                return r.status, json.loads(raw)
            except Exception:
                return r.status, None
    except urllib.error.HTTPError as e:
        return e.code, None
    except Exception:
        return None, None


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


def entries(cart_path):
    """Journal entries for a cart, or [] when there is no journal yet.

    ⚠ Imported here rather than at module scope so the failure mode of a missing journal
      module is a clear ImportError at the one place that needs it.
    """
    import journal
    jp = journal.journal_path_for(cart_path)
    if not os.path.exists(jp):
        return []
    try:
        return journal.replay(jp, strict=False)
    except Exception:
        return []


def ops_of(rows):
    return [r.get("op", "") for r in rows]


def main():
    port = free_port()
    print(f"starting a server on 127.0.0.1:{port} (loads the embedding model, be patient)")
    proc = subprocess.Popen(
        [sys.executable, "membot_server.py", "--transport", "http",
         "--host", "127.0.0.1", "--port", str(port), "--writable"],
        cwd=MEMBOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    cart_path = os.path.join(MEMBOT, "cartridges", f"{CART}.cart.npz")
    try:
        if not wait_up(port):
            print("SERVER DID NOT COME UP -- cannot test. Nothing below ran.")
            return 2
        print("  server up\n")

        # ---------------------------------------------------------------- 0 · setup
        print("SETUP -- a fresh cart to write into")
        s, body = post(port, "/api/mount",
                       {"name": CART, "auto_create": True, "session_id": SEAT})
        created = bool(body and body.get("created"))
        check("0 · /api/mount auto_create made a cart", s == 200 and os.path.exists(cart_path),
              f"status={s} created={created} exists={os.path.exists(cart_path)}")
        baseline = len(entries(cart_path))
        print(f"       baseline journal entries: {baseline}\n")
        # ⭐ (2026-12-25) A mount that CREATES a cart is a mutation, so it journals `create`.
        check("0b · ... and the creation was journaled", "create" in ops_of(entries(cart_path)),
              f"ops={ops_of(entries(cart_path))}")

        # ---------------------------------------------------------------- 1,2 · store
        print("/api/store")
        s, body = post(port, "/api/store",
                       {"content": "journal test passage", "tags": "test",
                        "session_id": SEAT})
        ok_call = s == 200 and bool(body) and body.get("status") == "ok"
        check("1 · the call succeeds", ok_call, f"status={s} body={str(body)[:90]}")
        rows = entries(cart_path)
        check("2 · ... and a journal entry appeared", len(rows) > baseline,
              f"{len(rows)} entries, ops={ops_of(rows)[-4:]}")
        after_store = len(rows)

        # ---------------------------------------------------------------- 3,4 · save
        print("\n/api/save")
        s, body = post(port, "/api/save", {"name": CART, "session_id": SEAT})
        ok_call = s == 200 and bool(body) and body.get("status") == "ok"
        check("3 · the call succeeds", ok_call, f"status={s} body={str(body)[:90]}")
        rows = entries(cart_path)
        check("4 · ... and a journal entry appeared", len(rows) > after_store,
              f"{len(rows)} entries, ops={ops_of(rows)[-4:]}")
        after_save = len(rows)

        # ---------------------------------------------------------------- 5,6 · mount
        print("\n/api/mount (a second mount of the same cart)")
        s, body = post(port, "/api/mount", {"name": CART, "session_id": SEAT})
        ok_call = s == 200 and bool(body) and body.get("status") == "ok"
        check("5 · the call succeeds", ok_call, f"status={s} body={str(body)[:90]}")
        rows = entries(cart_path)
        # ⛔ CHANGED 2026-12-25. This arm first asserted a plain mount journals an entry. The
        #   journal's own design is MUTATIONS ONLY (DESIGN-WAL-2026-09-02 §1; journal.py): a
        #   mount that reads an existing cart changes nothing, and a ledger of reads is mostly
        #   noise. A mount that CREATES a cart journals `create` (arm 0b). So a plain mount
        #   must add NOTHING, and this is now the control that the journal is not an access log.
        check("6 · ... and a plain mount (a read) added no entry", len(rows) == after_save,
              f"{len(rows)} entries, ops={ops_of(rows)[-4:]}")
        after_mount = len(rows)

        # ---------------------------------------------------------------- 7 · provenance
        print("\nPROVENANCE on every entry")
        rows = entries(cart_path)
        new_rows = rows[baseline:]
        missing = [r.get("op") for r in new_rows
                   if "identity_source" not in (r.get("payload") or {})]
        check("7 · every new entry carries identity_source", new_rows and not missing,
              f"{len(new_rows)} new, missing on {missing}" if new_rows else "no new entries")

        # ---------------------------------------------------------------- 8 · control
        print("\n⭐ CONTROL -- a REFUSED write must add NOTHING")
        s, _ = post(port, "/api/store",
                    {"content": "should never land", "session_id": SEAT},
                    "application/json", FOREIGN)
        rows = entries(cart_path)
        check("8 · foreign-origin write was refused", s == 403, f"got {s}")
        check("8b · ... and added no journal entry", len(rows) == after_mount,
              f"{after_mount} -> {len(rows)}")

        # ---------------------------------------------------------------- 9 · the chain
        print("\n⭐ THE CHAIN still holds after those appends")
        try:
            import journal
            v = journal.verify(journal.journal_path_for(cart_path))
            check("9 · verify() reports an intact chain", bool(v.get("ok")),
                  json.dumps({k: v[k] for k in list(v)[:5]})[:120])
        except Exception as e:                         # noqa: BLE001
            check("9 · verify() reports an intact chain", False, f"raised {e}")

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()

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
