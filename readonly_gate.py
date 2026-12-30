"""The read-only gate: ONE place that decides which MCP tools may run on a read-only server.

⛔ WHY THIS EXISTS (2026-12-28). A security report (GitHub issue #13, Dmitry Sergeev, found with
  mcp-scanner) showed that read-only mode did not block every tool that writes. Each tool was
  supposed to call `_write_blocked` itself, and membox_imprint, membox_mount and the federate_*
  tools did not, so on a server started read-only (the default, and the public demo's mode) an
  anonymous caller could add text to a cart and save it, and create files in any folder the server
  could write to. Our own map that day found more ungated writers than the report named
  (subcart_create, subcart_delete, rescue_unsaved, mempack_update_pattern_i...).

⇒ The fix is structural, not one more check per tool: this gate runs in front of EVERY tool call,
  on every transport (stdio as well as HTTP), and it REFUSES BY DEFAULT. A tool runs on a read-only
  server only if it is listed below as allowed. A new tool nobody has classified is refused until
  someone decides, so it cannot miss the check by being new. The per-tool `_write_blocked` checks
  stay as a second line.

What read-only means here: no cartridge and no file outside Membot's own bookkeeping is written.
  - READ tools run everywhere.
  - NOTE and SEAT tools write only to Membot's own stores (notes, corrections, a seat's hidden list
    and watches), never to a cart. AGENTS.md promises notes work on a read-only server, so they are
    allowed there, but NOT on a public server without a key, where the caller is anonymous.
  - POOL and PATH tools touch the server-wide shared pool or take a filesystem path. They are
    allowed on a local read-only server (paths are checked against the cartridge directories in the
    tool itself), and refused on a public server without a key, where one anonymous caller could
    otherwise unmount or replace what everyone else is searching.
  - WRITE tools change a cart or a file. Refused whenever the server is read-only.

THREE MODES (2026-12-30, Andy's ruling; 0.9.0):
  - no flag (the default): carts are read-only; notes and a seat's own state are allowed, so a
    local agent can leave a "why" without turning on cart writes. Forcing --writable just to
    comment would mean unlocking the dangerous thing to do the safe one.
  - --read-only, typed on purpose: STRICT. Nothing is written, notes and seat state included. The
    flag now asserts what it says; before 0.9.0 it was the default and was never read.
  - --writable: everything is allowed (path tools still checked against the cartridge folders).
  A public server without a key is strict whatever the flags say, on MCP and HTTP alike.
"""
from __future__ import annotations

# Pure reads. Safe everywhere, including a public server without a key.
READ = frozenset({
    "list_cartridges", "mount_cartridge", "unmount", "get_status",
    "memory_search", "walk_associate", "get_passage", "get_pattern_meta", "passage_links",
    "notes", "proposals", "what_changed", "cartridge_drafts", "verify_cartridge",
    "subcart_list", "seat_hidden", "seat_hot_stack", "firm_hot_stack",
    "mempack_read_pattern_i",
    "multi_list", "multi_search",
    "membox_list", "membox_search", "membox_lock_holder", "membox_status",
})

# Write only to Membot's own stores (notes, corrections, a seat's own state), never a cart.
NOTE_AND_SEAT = frozenset({
    "note_add", "note_share", "propose_correction",
    "seat_hide", "watch", "unwatch",
})

# The shared pool, or a filesystem path from the caller (checked in the tool).
POOL_AND_PATH = frozenset({
    "multi_mount", "multi_mount_directory", "multi_unmount",
    "membox_mount", "membox_unmount",
    "federate_load",
})

# Change a cart or a file. Never on a read-only server.
WRITE = frozenset({
    "memory_store", "save_cartridge", "rescue_unsaved",
    "create_cartridge", "add_to_cartridge",
    "subcart_create", "subcart_export", "subcart_delete",
    "mempack_update_pattern_i",
    "membox_imprint", "membox_acquire_lock", "membox_release_lock",
    "federate_publish", "federate_consolidate", "federate_migrate_jsonl",
})

CLASSIFIED = READ | NOTE_AND_SEAT | POOL_AND_PATH | WRITE


def refusal(tool: str, *, read_only: bool, public_keyless: bool,
            strict: bool = False) -> str | None:
    """Why `tool` may not run on this server, or None if it may.

    `read_only`: the server was started without --writable.
    `public_keyless`: HTTP, bound to a non-loopback address, and no MEMBOT_API_KEY, so every
    caller is anonymous. (Membot refuses to start writable in that state, so it is always
    read-only too.)
    `strict`: --read-only was typed on purpose, so nothing is written, notes included.
    (Membot refuses to start with --read-only and --writable together.)
    """
    if tool in READ:
        return None
    if public_keyless:
        return (f"'{tool}' is not available on this server: it is public and has no API key, "
                f"so only searching and reading are offered.")
    if not read_only:
        return None
    if tool in NOTE_AND_SEAT and strict:
        return (f"'{tool}' writes Membot's own notes or a seat's state, and this server was "
                f"started with --read-only, which writes nothing. Start it without --read-only "
                f"to allow notes (carts stay read-only), or with --writable.")
    if tool in NOTE_AND_SEAT or tool in POOL_AND_PATH:
        return None
    if tool in WRITE:
        return (f"'{tool}' writes, and this server is read-only. "
                f"Start it with --writable to allow writes.")
    # ⛔ Deny by default: a tool nobody has classified does not run on a read-only server.
    return (f"'{tool}' is not classified for read-only use, so it is refused on this read-only "
            f"server. (Server maintainers: add it to readonly_gate.py on purpose.)")
