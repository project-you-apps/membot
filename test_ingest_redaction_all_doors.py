"""Every door that writes text redacts credentials -- not only memory_store.

Andy Grossberg and Claude, 2026-12-25.

⛔⛔ WHY THIS FILE EXISTS. The census of 2026-12-25 found memory_store, the builder and agent cart
creation redacting, and five doors that did not: Pattern I (the MCP tool and its REST twin), a new
Mempack's starter briefing and Pattern I, Membox imprints, note bodies, and correction bodies.
test_ingest_redaction_wired.py proves memory_store is wired; it says nothing about the others.

⇒ Each test drives a door's REAL code from its first line, and replaces only the final storage call
  with a recorder. It asserts the fake credential is NOT in what reached storage, and that something
  DID reach it (a door that refused everything would otherwise pass). The last test is the control:
  with the filter neutered, the same doors let the key through, so these assertions can fail.

Run: python -m pytest -q test_ingest_redaction_all_doors.py
"""

import asyncio
import sys
import types

import numpy as np

import membot_server as ms

# A fake Anthropic-shaped key. Constructed here, contains FAKE, never a real credential.
FAKE_KEY = "sk-ant-api03-" + "FAKE" + ("q7Zx" * 20) + "AA"
DIRTY = f"we set the key to {FAKE_KEY} and deploys started working"
SESSION = "redaction-all-doors-probe"


def _mounted_state(**extra):
    ms._server_config["read_only"] = False
    state = ms._get_session(SESSION)
    state.update({"cartridge_name": "probe", "cartridge_path": "probe.cart.npz",
                  "mount_read_only": False, "mempack_id": None,
                  "texts": ["passage zero", "passage one"], "embeddings": None,
                  "binary_corpus": None})
    state.update(extra)
    return state


def _fn(tool):
    return getattr(tool, "fn", tool)


def _check(seen, door):
    joined = "\n".join(str(x) for x in seen)
    assert seen, f"{door}: nothing reached storage, so this test proved nothing"
    assert FAKE_KEY not in joined, f"{door}: the credential reached storage"
    assert "[REDACTED:" in joined, f"{door}: no redaction marker, so the text was not scanned"
    assert "deploys started working" in joined, f"{door}: the surrounding context was destroyed"


# ---------------------------------------------------------------- the doors

def door_note_add(seen):
    _mounted_state()
    real = ms.note_store.add_note
    ms.note_store.add_note = lambda path, key, kind, body, **kw: (seen.append(body), {"id": "n1", "scope": "private"})[1]
    try:
        _fn(ms.note_add)(idx=1, kind="note", body=DIRTY, session_id=SESSION)
    finally:
        ms.note_store.add_note = real


def door_propose_correction(seen):
    _mounted_state()
    fake = types.ModuleType("proposal_store")
    fake.propose = lambda path, key, kind, body, by=None, suggested_text="": (
        seen.extend([body, suggested_text]), {"id": "p1"})[1]
    real = sys.modules.get("proposal_store")
    sys.modules["proposal_store"] = fake
    real_has = ms.HAS_OVERLAYS
    ms.HAS_OVERLAYS = True
    try:
        _fn(ms.propose_correction)(idx=1, kind="wrong", body=DIRTY, suggested_text=DIRTY,
                                   session_id=SESSION)
    finally:
        ms.HAS_OVERLAYS = real_has
        if real is not None:
            sys.modules["proposal_store"] = real
        else:
            del sys.modules["proposal_store"]


def door_membox_imprint(seen):
    real = ms._mb.imprint
    ms._mb.imprint = lambda cart_id, text, agent_id, tags="", reasoning="", origin="agent", timeout_ms=0: (
        seen.extend([text, reasoning]), {"ok": True, "local_addr": 1, "written_at": "now"})[1]
    try:
        _fn(ms.membox_imprint)(cart_id="box", text=DIRTY, agent_id="probe", reasoning=DIRTY)
    finally:
        ms._mb.imprint = real


class _Stop(Exception):
    pass


def door_mempack_update_pattern_i(seen):
    _mounted_state(cart_type=ms.CART_TYPE_AGENT_MEMORY, mempack_id="00000000-0000-0000-0000-000000000001")
    real_embed, real_sb = ms.embed_text, ms._supabase_available
    def spy(text, prefix="search_document"):
        seen.append(text)
        raise _Stop()                 # the text has been captured at the first step after the door
    ms.embed_text, ms._supabase_available = spy, (lambda: True)
    try:
        _fn(ms.mempack_update_pattern_i)(text=DIRTY, session_id=SESSION)
    finally:
        ms.embed_text, ms._supabase_available = real_embed, real_sb


class _FakeRequest:
    def __init__(self, body, path_params=None):
        self.method = "POST"
        self.path_params = path_params or {}
        self._body = body
        self.headers = {}
    async def json(self):
        return self._body


def door_rest_pattern_i(seen):
    real_owner, real_replace = ms._require_mempack_owner, ms._mempack_replace_blobless
    ms._require_mempack_owner = lambda request, mempack_id: ("u1", {}, None)
    def replace(mempack_id, idx, new_text, agent_label):
        seen.append(new_text)
        raise _Stop()
    ms._mempack_replace_blobless = replace
    try:
        asyncio.run(ms.rest_mempack_pattern_i_update(
            _FakeRequest({"text": DIRTY}, {"mempack_id": "00000000-0000-0000-0000-000000000001"})))
    except _Stop:
        pass
    finally:
        ms._require_mempack_owner, ms._mempack_replace_blobless = real_owner, real_replace


def door_rest_mempack_create(seen):
    uid = "00000000-0000-0000-0000-00000000000a"
    real = (ms._require_authenticated, ms._supabase_available, ms._build_starter_mempack_bytes,
            ms._get_user_claims_from_request)
    ms._require_authenticated = lambda request: (uid, None)
    ms._supabase_available = lambda: True
    ms._get_user_claims_from_request = lambda request: {}
    def build(**kw):
        seen.extend([kw.get("briefing"), kw.get("pattern_i_text")])
        raise _Stop()
    ms._build_starter_mempack_bytes = build
    # The route asks Supabase whether the name is taken before it builds anything.
    fake_sbs = types.ModuleType("supabase_storage")
    fake_sbs.get_mempack_by_name = lambda owner_id, name: None
    real_sbs = sys.modules.get("supabase_storage")
    sys.modules["supabase_storage"] = fake_sbs
    try:
        asyncio.run(ms.rest_mempack_create(_FakeRequest(
            {"name": "probe", "owner_id": uid, "briefing": DIRTY, "pattern_i": DIRTY})))
    except _Stop:
        pass
    finally:
        (ms._require_authenticated, ms._supabase_available, ms._build_starter_mempack_bytes,
         ms._get_user_claims_from_request) = real
        if real_sbs is not None:
            sys.modules["supabase_storage"] = real_sbs
        else:
            del sys.modules["supabase_storage"]


DOORS = {
    "note_add": door_note_add,
    "propose_correction": door_propose_correction,
    "membox_imprint": door_membox_imprint,
    "mempack_update_pattern_i": door_mempack_update_pattern_i,
    "REST /api/mempack/{id}/pattern-i": door_rest_pattern_i,
    "REST /api/mempack/create": door_rest_mempack_create,
}


def _run(door):
    seen = []
    DOORS[door](seen)
    return [x for x in seen if x]


def test_note_add():
    _check(_run("note_add"), "note_add")


def test_propose_correction():
    _check(_run("propose_correction"), "propose_correction")


def test_membox_imprint():
    _check(_run("membox_imprint"), "membox_imprint")


def test_mempack_update_pattern_i():
    _check(_run("mempack_update_pattern_i"), "mempack_update_pattern_i")


def test_rest_pattern_i():
    _check(_run("REST /api/mempack/{id}/pattern-i"), "REST pattern-i")


def test_rest_mempack_create():
    _check(_run("REST /api/mempack/create"), "REST mempack/create")


def test_a_failed_scan_refuses_at_every_door():
    """Fails closed: if the scan raises, nothing reaches storage at any door."""
    real = ms.redact.redact_text
    def boom(text, origin=""):
        raise RuntimeError("scan broke")
    ms.redact.redact_text = boom
    try:
        for door in DOORS:
            assert not _run(door), f"{door}: stored text although the scan failed"
    finally:
        ms.redact.redact_text = real


def test_the_check_is_not_identical_in_both_states():
    """⛔ THE CONTROL. With the filter neutered, every door must let the key through; if a door
    still hid it, the tests above could not tell a wired door from one whose storage we never saw."""
    real = ms.redact.redact_text
    ms.redact.redact_text = lambda text, origin="": (text, [])
    try:
        for door in DOORS:
            got = "\n".join(str(x) for x in _run(door))
            assert FAKE_KEY in got, f"{door}: the key did not reach storage even unfiltered"
    finally:
        ms.redact.redact_text = real


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
