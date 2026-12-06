# Membot Bugs

Severity classes:
- **A** — blocks shipping, data loss, security, demo-breaking
- **B** — visible product defect, wrong output, broken UX
- **C** — cosmetic, edge-case, low-traffic

Open bugs listed first. Add new entries at the top of "Open"; move to "Closed" with a date and resolution note when fixed.

---

## Open

### A · `mount_cartridge` and `unmount` destroy unsaved work with no guard — ⬜ NEEDS ANDY'S CALL
**Reported:** 2026-12-06 11:10, while building `rescue_unsaved`. **Found by** Dennis Palatov's
correction of our `stale_mount` advice the same morning, then verified in the source rather than
taken on his word. **Not fixed, deliberately** — every fix changes the behaviour of a shipped
tool, and both a client integration and the fleet call them.

**Symptom.** Both doors out of a mounted cart discard a dirty view, and neither asks:

| tool | what it does with `state["modified"] == True` |
|---|---|
| `mount_cartridge` | assigns `state["texts"]`, `["embeddings"]`, `["hippocampus_raw"]`, `["pattern0"]` unconditionally, then sets `modified = False`. **Nothing is checked and nothing is said.** |
| `unmount` | clears the same fields, and *then* appends `WARNING: unsaved changes were discarded` — ⚠ **past tense.** By the time anyone reads it the arrays are gone, so the sentence is a receipt for a loss rather than a chance to avoid one. |

⇒ `rescue_unsaved` (2026-12-06) gives both of these a safe predecessor, and all three messages
now name it. **But naming an action is not enforcing one**, and an agent that does not read
prose will still walk into this.

**⭐ Why it is filed as A rather than fixed.** Three candidate fixes, and choosing between them
is a product decision about the surprise budget, not a code decision:

1. **Refuse** when dirty, unless `force=True`. Safest; ⛔ **breaks every existing caller** that
   remounts over a dirty session today and currently succeeds, including integrations we do not
   control.
2. **Auto-rescue, then proceed.** Loses nothing and breaks no return contract — the call still
   succeeds, and a file exists afterwards. ⚠ But it writes a cartridge nobody asked for, and on
   a busy agent that is surprise plus disk. The `MEMBOT_RESCUE_MAX_PER_CART` cap bounds it.
3. **Leave as is**, now that the prose names the action. Cheapest; ⛔ relies on the caller
   reading.

**⭐ Recommendation (Claude, code lead): 2, auto-rescue.** It is the only one that is both
non-breaking and lossless, and the cap already exists to bound the cost. A one-line note in the
reply saying a rescue was taken and naming it keeps it from being silent.

⚠ A read-only mount cannot be dirty (writes are refused for the life of the mount), so none of
this applies to the consumer case.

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

(empty)
