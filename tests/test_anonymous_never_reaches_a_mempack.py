"""A caller nobody has verified must never reach anybody's Mempack.

WHY THIS TEST EXISTS (2026-12-25). Two earlier rounds closed parts of this and
left the rest open:
  - 2026-05-15 scoped SIGNED-IN callers to their own Mempacks, but an anonymous
    /api/mount still took `owner_id` from the request body, and with none at
    all, mount_cartridge called find_mempacks(None). That is the admin branch:
    every user's Mempacks, read with the service-role key.
  - The search and passage ownership checks ran only `if user_id`, so the
    anonymous caller, the one they most needed to stop, skipped them.
A local probe (Supabase stubbed) mounted another user's Mempack both ways.

Each arm comes with a POSITIVE CONTROL that takes the allowed path through the
same patched seam, so a fixture that patched the wrong thing would fail the
control instead of passing everything (see the 12-07 confinement lesson).

Supabase is stubbed throughout; nothing leaves the machine.
Run: python tests/test_anonymous_never_reaches_a_mempack.py
"""
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import membot_server as ms  # noqa: E402

VICTIM = "11111111-1111-4111-8111-111111111111"
OTHER = "22222222-2222-4222-8222-222222222222"
PACK = {"name": "victim-notes", "path": "x.cart", "owner_id": VICTIM,
        "mempack_id": "mp-1", "format": "cart"}

lookups = []          # every owner_id find_mempacks was asked for
reached = []          # owners whose blob mount_cartridge tried to fetch


def fake_find_mempacks(owner_id=None):
    lookups.append(owner_id)
    if owner_id is None:                       # the admin branch: everyone's
        return [PACK]
    return [PACK] if owner_id == VICTIM else []


class _Reached(Exception):
    pass


def fake_fetch(cart):
    reached.append(cart["owner_id"])
    raise _Reached(cart["owner_id"])


class _FakeRequest:
    def __init__(self, body=None, query=None):
        self.method = "POST"
        self._body = body or {}
        self.query_params = query or {}
        self.path_params = {}
        self.headers = {}
        self.cookies = {}
        self.client = None
        self.url = type("U", (), {"path": "/api/test"})()

    async def json(self):
        return self._body


ms.find_mempacks = fake_find_mempacks
ms._ensure_mempack_cached = fake_fetch
ms.find_cartridges = lambda *a, **k: []
_mount = getattr(ms.mount_cartridge, "fn", ms.mount_cartridge)

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def reset():
    lookups.clear()
    reached.clear()


# ── 1. mount_cartridge: no owner named ⇒ no Mempack lookup at all ─────────────
reset()
out = _mount("victim-notes", session_id="t-anon", owner_id="")
check("mount with no owner does no Mempack lookup", lookups == [] and reached == [],
      f"lookups={lookups} reached={reached}")
check("mount with no owner reports not found", "not found" in out, out[:80])

# control: the owner, named, still reaches their own pack through the same seam
reset()
_mount("victim-notes", session_id="t-own", owner_id=VICTIM)
check("CONTROL: the owner's own mount reaches the pack", reached == [VICTIM],
      f"reached={reached}")

# a different named owner does not
reset()
_mount("victim-notes", session_id="t-other", owner_id=OTHER)
check("another owner does not reach it", reached == [], f"reached={reached}")


# ── 2. /api/mount: an anonymous body owner_id is ignored ──────────────────────
def run_rest_mount(user_id, body):
    real = (ms._get_user_id_from_request, ms._refuse_browser_write)
    ms._get_user_id_from_request = lambda request: user_id
    ms._refuse_browser_write = lambda request: None
    try:
        return asyncio.run(ms.rest_mount(_FakeRequest(body)))
    finally:
        ms._get_user_id_from_request, ms._refuse_browser_write = real


reset()
run_rest_mount(None, {"name": "victim-notes", "owner_id": VICTIM})
check("anonymous /api/mount naming the victim's id does not reach the pack",
      reached == [] and VICTIM not in lookups, f"lookups={lookups} reached={reached}")

reset()
run_rest_mount(None, {"name": "victim-notes"})
check("anonymous /api/mount with no id does not reach the pack",
      reached == [] and None not in lookups, f"lookups={lookups} reached={reached}")

# control: the signed-in owner reaches it through the same route
reset()
run_rest_mount(VICTIM, {"name": "victim-notes"})
check("CONTROL: signed-in owner's /api/mount reaches the pack", reached == [VICTIM],
      f"reached={reached}")

# a different signed-in user, even naming the victim, does not
reset()
run_rest_mount(OTHER, {"name": "victim-notes", "owner_id": VICTIM})
check("another signed-in user naming the victim does not reach it", reached == [],
      f"reached={reached}")


# ── 3. search and passage refuse a seat holding someone's Mempack ─────────────
HELD = {"cartridge_name": "victim-notes", "mempack_id": "mp-1", "owner_id": VICTIM,
        "texts": ["secret"], "embeddings": None}


def run_read(handler, user_id, body=None, query=None):
    real = (ms._get_user_id_from_request, ms._get_session, ms._rest_seat)
    ms._get_user_id_from_request = lambda request: user_id
    ms._get_session = lambda sid: dict(HELD)
    ms._rest_seat = lambda request, fallback="": "seat-under-test"
    try:
        resp = asyncio.run(handler(_FakeRequest(body, query)))
    finally:
        ms._get_user_id_from_request, ms._get_session, ms._rest_seat = real
    return resp.status_code, json.loads(resp.body)


for label, handler, body, query in [
        ("search", ms.rest_search, {"query": "secret", "top_k": 1}, None),
        ("passage", ms.rest_passage, None, {"idx": "0"})]:
    code, payload = run_read(handler, None, body, query)
    check(f"anonymous {label} of a held Mempack is refused (403)", code == 403,
          f"{code} {str(payload)[:70]}")
    code, payload = run_read(handler, OTHER, body, query)
    check(f"another user's {label} of a held Mempack is refused (403)", code == 403,
          f"{code} {str(payload)[:70]}")
    code, payload = run_read(handler, VICTIM, body, query)
    check(f"CONTROL: owner's {label} passes the ownership gate", code != 403,
          f"{code} {str(payload)[:70]}")

passed = sum(results)
print(f"\n{passed}/{len(results)} passed")
sys.exit(0 if passed == len(results) else 1)
