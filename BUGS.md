# Membot Bugs

Severity classes:
- **A** — blocks shipping, data loss, security, demo-breaking
- **B** — visible product defect, wrong output, broken UX
- **C** — cosmetic, edge-case, low-traffic

Open bugs listed first. Add new entries at the top of "Open"; move to "Closed" with a date and resolution note when fixed.

---

## Open

### C · A session id longer than 64 characters is silently truncated
**Reported:** 2026-12-06 11:05, found by the first run of `tests/test_rescue_unsaved.py` — 7 of
11 arms failed with `Mounted 'testbrain'` *in the failure message*, because the mount had
succeeded into a different session from the one being asserted on.

**Symptom.** `_resolve_seat` truncates `session_id` to 64 characters and says nothing. A caller
that passes a long id consistently is unaffected — every call truncates the same way — so this
is not a live defect today. ⛔ **Two distinct ids sharing their first 64 characters collapse to
one seat**, and would then share a mount, a store and an activity trail.

**Fix.** Either refuse an over-length id, or hash the tail into the truncated form so distinct
inputs stay distinct. ⚠ Refusing is the safer direction for a tenancy boundary, but it is a
contract change; the hash is non-breaking and keeps the ids legible.

### C · A stray `cartridges/tmp_*.tmp` survives a failed generation bump
**Reported:** 2026-12-06 11:13. `cartridges/tmp_cbha4ja.tmp`, 132 bytes, dated 2026-12-05 11:57
— a sidecar write that got as far as its temp file and not as far as the rename.

**Symptom.** Harmless on its own: `find_cartridges` skips it (no `.npz`/`.pkl` suffix). ⚠ But it
is evidence that `cart_generation`'s atomic write has a path that leaves its temp file behind,
and the leftovers accumulate silently in the same directory as real carts.

**Fix.** Find the failing path — `bump_generation`'s `except` re-raises after unlinking, so the
likely culprit is a crash or a kill between write and rename — and sweep orphaned
`tmp_*.tmp` older than an hour at startup. ⛔ Do not sweep on mount: a concurrent writer's temp
file is not an orphan.

### B · Membox has no `membox_get_passage`, so a truncated hit cannot be read in full
**Reported:** 2026-12-05 22:55. **Found by `gemini-4-neon` (Google Antigravity)** on its own
first Membox search, immediately after the entry below. **Same root cause, second symptom.**

**Symptom.** `membox_search` truncates every hit at 300 characters
(`membot_server.py:9867`, `r['text'][:300]`), and there are **nine `membox_*` tools and no
`membox_get_passage`**. ⇒ A Membox hit cannot be read in full through the surface that returned
it. `get_passage` exists but reads `_sessions` — the **default** mount's store — so it cannot
resolve a Membox `local_addr`.

**⛔ And our own instructions already assume the missing tool.** `AGENTS.md` §3: *"Snippets are
truncated. Call `get_passage` before quoting, summarizing or making a judgment that depends on
wording."* ⇒ On the Membox surface that instruction **cannot be followed**, and an agent that
obeys it either reaches for the wrong store or quotes a truncated passage as if it were whole.
⚠ The second is the dangerous one: a handoff note cut at 300 characters still reads like a
complete sentence.

**⭐⭐ Root cause, shared with the entry below: Membox is a PARALLEL surface that is INCOMPLETE
relative to the original.** The default surface is `memory_search` + `get_passage` + a session
store. Membox has the search and the store and not the fetch. ⇒ Treat these as one piece of
work, not two: **the fix is an audit of which default-surface tools have Membox counterparts**,
not two patches.

**Fix.** `membox_get_passage(cart_id, local_addr)` returning the untruncated text plus its
`membox_meta`. ⚠ Keep the 300-char truncation in `membox_search` — a search that returns full
passages is a different and worse problem — but say in the search output that the text is
truncated and name the tool that completes it.

### B-high · `memory_search` reports `empty_cart` for a cart that is not empty, when its contents were written through Membox
**Reported:** 2026-12-05 22:40. **Found by `gemini-4-neon` (Google Antigravity)** during the first
cross-vendor test on the confined testbed, by following our own `AGENTS.md` correctly.
**Affects:** any cart written through Membox and read through the default surface. Worst for
agents, which have no way to sanity-check the answer against a human's memory of what is in there.

**Symptom.** Immediately after a successful `membox_imprint`:

| surface | reports |
|---|---|
| `membox_status` / `membox_search` | `Patterns: 1`, search returns the passage, `score 0.863`, attributed |
| `get_status` / `memory_search` | ⛔ `Memories: 0`, `search_status: "empty_cart"`, `searched: 0` |

The cart file on disk had already grown 1,053 → 6,134 bytes with `count: 1` and
`rebuilt_by: multi_cart.imprint_with_meta`. **The data was never in doubt; the reporting was.**

**Cause.** Two mount surfaces hold **separate in-memory state** in the same process:
`membot_server.py:454 _sessions` for the default mount, and `multi_cart.py` `_new_cart_state()` /
`get_cart()` for the Membox mount. A Membox imprint updates the second and the file; the first
still holds the arrays it loaded at mount time. ⇒ This is not staleness in the ordinary sense —
it is two views that were never connected.

**⛔ Why this is B-high and not C.** `empty_cart` is in `SEARCH_DID_NOT_LOOK`, so it asserts
**"nothing was searched"** — and a caller is explicitly told that means the store was not
consulted. ⇒ The status is **accurate about the mount and wrong about the cart**, which is the
most expensive way to be wrong: a reader concludes the memory is empty and proceeds to re-derive
or re-write what is already there. ⚠ That is the exact failure the coverage line shipped THIS
MORNING to prevent, arriving through a path the enum did not anticipate.

**✅ Why it is not A.** Not data loss. A `save_cartridge` through the stale default mount is
refused by the generation guard (`_cart_generation.assert_writable`): the mount holds generation
N, Membox wrote N+1, so the save returns `SAVE REFUSED — Nothing was written.`
⚠ **But note the guard is conditioned on `HAS_OVERLAYS and state.get("cartridge_path")`.** With
overlays off there is no such protection, and that combination has not been tested.

**Fix options, preferred first.**
1. ⭐ **A new status, which is the smallest honest change.** `memory_search` should not claim
   `empty_cart` when a Membox mount of the same cart exists, or when the file on disk is
   non-empty. Add something like `wrong_surface` or `stale_mount` to `SEARCH_STATUS` — and
   ⛔ **put it OUTSIDE `SEARCH_DID_NOT_LOOK`**, because the corpus does exist and the caller
   should be told to re-read, not that there is nothing to read.
2. Have the default mount notice a generation bump and refresh, or say it cannot.
3. ⛔ Not recommended: share state between the surfaces. Membox's write-locking exists *because*
   its state is separate; merging them would undo the isolation that makes it safe.

**Repro.** Mount a cart on a server; `membox_mount` + `membox_imprint` the same cart; then
`memory_search` on the default session. Compare with `membox_search`.

**⚠ Documentation was wrong too, and that was ours.** The testbed's `AGENTS.md` told agents to
start with `get_status` + `memory_search` — the wrong surface — so a fresh model following it
would have reported an empty memory while a handoff sat in the cart. Fixed 2026-12-05 22:45.
⭐ That instruction was ours; the catch was not.

### C · Cart-mounting UX: highlight should move immediately + disable search during mount
**Reported:** 2026-05-03 (Andy, post-provenance-shipping)
**Affects:** all carts, demo polish.
**Symptom:** When the user clicks a cart chip to mount it, the active highlight stays on the *previously* mounted cart until the mount completes. The search input remains enabled during mount, allowing queries against an in-flight state.
**Desired behavior:**
1. On click: immediately move the highlight to the clicked cart chip (and remove from prior). Optimistic UI.
2. Disable the search input + Search button while mount is in progress.
3. Re-enable on mount-complete (success or fail). On fail, revert highlight.
**Fix scope:** purely client-side in `mountCart()` in both `_APP_HTML` (membot_server.py) and `membot_app.html`. Toggle a `.mounting` class, set `disabled` on the input + button, restore in the success/error branches. Existing `.cart-chip.mounting` opacity rule already exists; just need to wire the highlight + input disable.

### B-high · Gutenberg-classics chunking: PREV/NEXT passages discontinuous, possible tail truncation
**Reported:** 2026-05-03 (Andy, during membot demo polish session)
**Cart:** `gutenberg-classics.cart.npz`
**Symptom:** Mounting the cart and navigating with PREV/NEXT in the passage modal produces passages that don't flow — there appears to be missing text at the boundaries between sibling chunks. Reads as if the tail of each chunk is being dropped at cart-build time, so consecutive `chunk_n` and `chunk_n+1` aren't actually contiguous in the source text.
**Affects:** Reader trust on the public demo. PREV/NEXT navigation is supposed to read like the original source; right now it reads like glitches between chunks.
**Hypothesis:** `build_gutenberg_cartridge.py` (or the underlying chunker) has an off-by-one or boundary-handling issue — splitting on a delimiter and not rejoining the delimiter character, or computing a chunk end position that excludes the last word/sentence.
**Repro:** Mount `gutenberg-classics`, search any common term, open a result, click PREV/NEXT a few times, compare consecutive passage tails/heads.
**Fix scope:** investigate the chunker; if confirmed, rebuild `gutenberg-classics.cart.npz` with the corrected chunk boundaries. (Not urgent enough to redo today; logging here so it's not forgotten.)

---

## Closed

### A · A stdio server could die before answering `initialize`, and the client showed no error
**Reported:** 2026-12-06 19:55. **Found by ChatGPT Codex**, which could not see a single Membot
tool and then diagnosed its own failure from the traceback. **Fixed:** same evening.

**Symptom, from the client's side:** `handshaking with MCP server failed: connection closed:
initialize response`, and then **every Membot tool simply absent from the session.** ⛔ No error
a user would see — the tool list is just short. ⚠ That is the worst shape a failure can take:
nothing to search for, and the obvious conclusion is "the config is wrong."

**Cause**, and it is in our own startup line, not in the client:

```
run_stdio_async -> log_server_banner -> console.print
  -> rich _write_buffer -> legacy_windows_render
  -> LegacyWindowsTerm.write_text -> OSError: [Errno 22] Invalid argument
```

⇒ `fastmcp` prints a Rich banner at stdio startup. Rich inspects **what stderr is** and on
Windows may choose `legacy_windows_render`, which drives the **Win32 console API**. A client that
hands the child a handle which is not a real console makes that write fail, and the server dies
**before** answering `initialize`.

⚠ **It was NOT a corrupted protocol channel**, which is the obvious guess and is wrong:
`fastmcp` uses `Console(stderr=True)`, so the banner never touched stdout and framing was always
clean. This was a **crash** in some Windows console environments.

**Fix:** `mcp.run(transport="stdio", show_banner=False)` — stdio only.
⭐ And the reason is not "work around a Windows bug": **on stdio the client is a PROGRAM.** A
decorative banner has no audience, nothing reads it, so it is pure risk. On HTTP a person is
looking at a terminal and the banner stays.

### ⛔⛔ WHY NEITHER OUR TESTS NOR OUR OWN DOCUMENTED RULE CAUGHT IT

- **`CONNECT.md`, written the same day, states the rule:** *"on stdio, stdout IS the MCP channel
  — a launcher must print nothing to it."* ⇒ We audited the **launcher** and never asked whether
  the **server** obeyed it. The rule was right and applied one layer too high.
- ⭐⭐ **`codex-testbed/smoke-test-stdio.py` could not have caught it.** It spawns with
  `capture_output=True`, so stderr is a **pipe**; Rich then renders plainly and never reaches the
  Win32 path. ⇒ **A harness that supplies its own pipes has substituted the very thing under
  test.** The environment was part of the subject, and the test replaced it with a friendlier one.
- ⓘ And the banner was degrading that test invisibly: before the fix it returned **1 JSON line
  and no answer to `tools/call`**; after, **4 lines and a full pass**. We had explained the
  missing answer as "the harness closes stdin on EOF." That explanation was wrong.

⭐ **What made the diagnosis possible at all:** the Codex launcher writes its traceback to a file
— *"keep a local diagnostic even when a client hides startup stderr."* Our own `.cmd` sent
diagnostics to stderr, and **Codex Desktop swallows startup stderr**, so the one place we chose
was the one place nobody could read. ⇒ A launcher should persist its own failure to disk.

⚠ **Scope: every Windows client that spawns this server over stdio** — Claude Desktop, OpenClaw,
anything in the fleet on a Windows box. It depends on the console handle the parent supplies, so
it fails for some clients and not others, which is why it survived this long.

### A · `mount_cartridge` and `unmount` destroyed unsaved work with no guard
**Reported:** 2026-12-06 11:10, while building `rescue_unsaved`. **Found by** Dennis Palatov's
correction of our `stale_mount` advice the same morning, then verified in the source rather than
taken on his word. **Fixed:** 2026-12-06 11:30, on Andy's ruling.

**What was wrong.** Both doors out of a mounted cart discarded a dirty view, and neither asked:

| tool | what it did with `state["modified"] == True` |
|---|---|
| `mount_cartridge` | assigned `state["texts"]`, `["embeddings"]`, `["hippocampus_raw"]`, `["pattern0"]` unconditionally, then set `modified = False`. **Nothing checked and nothing said.** |
| `unmount` | cleared the same fields and *then* appended `WARNING: unsaved changes were discarded` — ⚠ **past tense.** By the time anyone could read it the arrays were freed, so it was a receipt for a loss rather than a chance to avoid one. |

⇒ `rescue_unsaved` gave both a safe predecessor and all three messages named it — but **naming an
action is not enforcing one**, and an agent that does not read prose still walked into it.

**The decision, and why it was Andy's.** Three candidate fixes, each a different answer to how
much surprise a shipped tool may add:

1. **Refuse** when dirty unless `force=True` — safest behaviour, ⛔ breaks every caller that
   remounts over a dirty session and succeeds today, including integrations we do not control.
2. **Auto-rescue, then proceed** — breaks no return contract and loses nothing; ⚠ writes a
   cartridge nobody asked for.
3. **Leave it** — relies on the caller reading, which is how we got here.

**⭐ Andy chose 2.** Both tools now call `_auto_rescue_note()` at the last moment the old view
still exists — after the integrity check in `mount_cartridge`, before any field is cleared in
`unmount` — and prepend one line naming the cart the work went to.

**⛔ The property that keeps it from being a new failure mode: it never blocks.** If the rescue
itself fails or hits the per-cart cap, the mount or unmount still does what it was asked and the
reply says the work was lost, with the reason. A mount that refused because its own courtesy
backup failed would trade a data bug for an availability one, which is not an improvement.
Arms 17 and 18 of `tests/test_rescue_unsaved.py` pin exactly that.

⚠ **An explicit rescue deliberately leaves `modified` set**, so a later unmount rescues again and
writes a second near-identical cart. Not optimised away: the only cheap test for "nothing changed
since" is the passage count, and an in-place edit — a tombstone, a Pattern I update — does not
change it. A proxy that can **miss** a change would trade a wasted file for lost work. The note
names the earlier cart so two copies do not read as two different states.

ⓘ Two places correctly need no guard: the **startup auto-mount** (the session is new, so nothing
can be dirty) and any **`read_only` mount** (writes are refused for its whole life).
