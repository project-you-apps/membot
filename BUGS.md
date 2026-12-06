# Membot Bugs

Severity classes:
- **A** — blocks shipping, data loss, security, demo-breaking
- **B** — visible product defect, wrong output, broken UX
- **C** — cosmetic, edge-case, low-traffic

Open bugs listed first. Add new entries at the top of "Open"; move to "Closed" with a date and resolution note when fixed.

---

## Open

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
