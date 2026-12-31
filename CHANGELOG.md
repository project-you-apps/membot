# Changelog

What changed, newest first, for anyone deciding whether to upgrade. One line per change; the
README's "Recent fixes worth pulling" tells the longer story behind the important ones.

⛔ marks a fix for something that could lose data or leave a server more open than it looked.

## 0.9.0 (2026-12-30)
- **Membot has a version number.** `0.9.0` is reported by `get_status`, `/api/status`,
  `/v1/version` and `/v1/health`, and the git tag `v0.9.0` marks this commit. It sits in one place
  (`service_identity.VERSION`) so the tag and a running server cannot disagree. 1.0.0 will be the
  public launch. The `/v1` contract version moves to `2026-12-30`: one field (`version`) added,
  nothing removed.
- ⛔ **`POST /v1/notes` now follows the read-only gate.** The 12-29 gate sat in front of MCP tool
  calls only, and this HTTP route called the note tool directly, so on a public server without a
  key an anonymous caller could still add notes over HTTP, although the entry below says notes
  are refused there. Found by Dmitry Sergeev reading the 12-29 fix. Every other HTTP route that
  writes was checked the same way and already refused.
- ⛔ **`--read-only` now means what it says.** It used to be the default and was never read, so a
  service started with `--read-only --writable` ran writable without a word. Now there are three
  modes, and `get_status` names the one a server is in:
  - no flag (the default): carts are read-only; notes and a seat's own state are allowed, as before;
  - `--read-only`: nothing is written, not even notes or a seat's state;
  - `--writable`: writes allowed.
  `--read-only` together with `--writable` refuses to start (exit code 6). A public server without
  a key stays search-and-read only, over MCP and HTTP alike.
- Test: `tests/test_read_only_modes.py` (21 checks, including that nothing on disk changes under
  `--read-only` after searches, reads and pool mounts).
- New: `docs/REFERENCE-http-api.md`, the HTTP API reference: all 36 routes, the API key, browser
  writes, read-only, seats, and the refusals that still answer 200. Its status codes were checked
  against the running server.

## 2026-12-29
- ⛔ **Read-only mode now blocks every tool that writes, in one place** (GitHub issue #13, a
  private report by Dmitry Sergeev, found with mcp-scanner). Before this, a read-only server
  (the default, and a public demo's mode) still let `membox_imprint` add text to a cart and save
  it, let the `federate_*` tools create files in any folder the server could write to, and let
  `federate_publish` read local `.json`/`.jsonl` files into a cart; several other writers had no
  check either. A new gate (`readonly_gate.py`) now runs in front of every tool call on every
  transport, stdio included, and refuses by default: a tool runs on a read-only server only if it
  is listed as allowed. Reads, notes and a seat's own state stay available, as before.
- ⛔ On a public server without an API key (HTTP, not bound to loopback, no `MEMBOT_API_KEY`)
  only search and read tools are offered or run. Notes, the shared multi-cart pool and every tool
  that takes a path are refused there, because every caller is anonymous.
- ⛔ Every tool that takes a path (`multi_mount`, `multi_mount_directory`, `membox_mount`, the
  `federate_*` tools) accepts only paths inside the cartridge directories (`MEMBOT_CARTRIDGE_DIRS`),
  the same rule `.pkl` files already had. Loading an `.npz` can run code, so `.npz` files now get
  it too. Network and UNC paths (`\\server\share`, `//server/share`) are refused before anything
  resolves them, and `is_trusted_directory` refuses them as well.
- ⛔ `federate_publish` no longer lets a `machine_id` such as `../..` or an absolute path walk out
  of the fleet folder: a machine id must be a plain name.
- Test: `tests/test_read_only_gate_issue13.py` (38 checks; on the previous release it fails,
  showing a read-only server writing a cart outside its folders).
- Thanks to Dmitry Sergeev (https://github.com/SergeevDmitry) for the report, found with
  mcp-scanner (https://github.com/devlab-group/mcp-scanner).

## 2026-12-25
- ⛔ A caller who is not signed in can no longer reach another user's Mempack. On a server with
  Supabase configured, an anonymous `POST /api/mount` could mount someone else's Mempack, either
  by naming their user id in the body or by naming no owner at all (which searched every user's
  Mempacks), and `/api/search` and `/api/passage` checked ownership only for signed-in callers.
  Now an owner comes only from a verified sign-in, a lookup with no owner finds no Mempacks, and
  both reads refuse a Mempack to anyone but its owner. Servers without Supabase were never
  exposed. Test: `tests/test_anonymous_never_reaches_a_mempack.py`.
- **The server is MIT again.** It was under the Business Source License 1.1 from 2026-11-17. Every
  version published under the BSL is now also available under the MIT Licence, so the fixes made
  in that window, including the 2026-12-02 `save_cartridge` guard against overwriting a cart with
  an expired, empty session, can be taken by anyone. The GPU engine in `bin/` stays proprietary.
- ⛔ Credentials are now replaced with a fingerprint at five more doors: Pattern I (the tool and
  `POST /api/mempack/{id}/pattern-i`), a new Mempack's starter briefing and Pattern I, Membox
  imprints (text and reasoning), note bodies, and correction bodies. One shared scan serves every
  door, `memory_store` included. A scan that fails refuses the write.
- Note and correction bodies are filtered by default. `MEMBOT_NOTE_REDACT=off` stores them as typed,
  and then every note reply and `get_status` say so. When a body is redacted, the reply names the kinds.
- Saving a cart and creating one through `/api/mount` with `auto_create` are now journaled (`save`,
  `create`), like stores. A plain mount is a read and stays out of the journal, which records
  mutations only.

## 2026-12-20
- Sealed carts. A seal is an Ed25519 signature over a cart's fingerprint, its journal state and
  the accountable principal. One-way: the documents never change, and the sealer chooses
  `after_seal: nothing` (fully read-only, the default) or `notes_only`. A sealed cart that fails its check
  is not loaded. `python seal.py`, `POST /v1/cartridges/{name}/seal`,
  `GET /v1/cartridges/{name}/verify`, and the `verify_cartridge` tool. See "Sealing a cart".
- `cryptography` is now a declared dependency. It was already installed, through fastmcp.

## 2026-12-14
- ⛔ The API key now guards every HTTP route (`/api`, `/v1`, `/depot`), not only MCP tool calls.
  Send it as `Authorization: Bearer` or `X-API-Key`. **A client calling `/api` or `/v1` on a
  server with a key set must now send it.**
- Docker image: runs offline with the model inside it, writes only under `/data`. See DOCKER.md.
- The embedding model loads at startup, so the first search no longer stalls the server.
  `MEMBOT_WARM_EMBEDDER=0` turns this off; `=required` refuses to start without the model.

## 2026-12-13
- Agents can create carts and add documents to them, with numbered drafts and a hash for each.
  Off unless the server enables it. See "Creating carts from an agent".
- ⛔ `save_cartridge` no longer erases a cart's briefing, owner and history fields, and Membox
  writes no longer drop per-source records.

## 2026-12-12
- Hybrid retrieval: every result reports a BM25 score beside the dense one, with what is needed
  to recompute it. `rank_by` on `/api/search` and `/v1/search` chooses the ordering.

## 2026-12-08
- The server refuses to start when a near-miss of `MEMBOT_CARTRIDGE_DIRS` is set, instead of
  silently ignoring it.

## 2026-12-07
- ⛔ `MEMBOT_CARTRIDGE_DIRS` now confines writes as well as reads; four routes could write
  outside the confined folder.
- `MEMBOT_DATA_DIR` puts everything the server writes under one folder, so its code can be
  read-only.

## 2026-12-06
- ⛔ stdio on Windows: a startup banner could kill the MCP handshake, so the client saw no tools
  and no error.
- ⛔ `rescue_unsaved()`: a stale mount holding unsaved work can be copied out instead of lost.
  `mount_cartridge` and `unmount` now do this automatically before replacing a dirty view.

## 2026-12-05
- Every search opens with a coverage line saying whether it actually searched, and how much.
- `MEMBOT_CARTRIDGE_DIRS` confines an instance to one folder.
- A view behind the file on disk reports `stale_mount`, not `empty_cart`.

## 2026-12-03
- An auto-created cart gets a manifest, and `/api/mount` no longer reports a refusal as success.

## 2026-12-02
- ⛔ `/api/save` reported every outcome as success, refusals included; it now reports what it did.

## 2026-12-01
- ⛔ `/api/save` could overwrite a cart the caller had not mounted.
