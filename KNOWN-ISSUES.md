# Known issues

Current limits, kept here rather than in commit messages so they can be corrected when they
stop being true. Each entry says what the limit is and what it means for you, not when it was
discovered.

⚠ Last reviewed: 2026-12-14.

---

## Ingest

**Tokenization for the identifiers an ERP export actually carries is designed and NOT built.**
Account and routing numbers, SSNs, a credential inside a config export. The cart builder applies
a redaction filter at ingest and defaults to refusing rather than passing something unexamined,
but that is not the same capability.

⇒ Treat Membot as something that will faithfully store whatever it is handed, and scope the
input accordingly.

**A cart cleanup is not a text edit.** Embeddings computed from the original wording still
encode it, so masking strings while keeping the vectors looks clean and is not.

⇒ Cleaning a cart means rebuilding it from source, with a new hash.

---

## Retrieval

**BM25 is raw and not comparable across queries.** So is the `lexical` signal. Both are
unbounded and their scale depends on the query's terms.

⇒ Use either to order results *within* one query. ⛔ Never as a fixed threshold across
different ones, and it does not help an absolute "none found" floor.

**`rank_by` is available on `/api/search` and `/v1/search` only.** The MCP `memory_search`
surface reports `bm25` and the `scoring` constants but takes no `rank_by`.

⇒ The eligibility widening described in the README does not apply there. That surface reports;
it does not reorder.

**On a cartridge above the in-memory index budget, `bm25_full_corpus` is `false`** and BM25
ranks only the dense shortlist.

⇒ There is deliberately **no partial index**: the table is dropped entirely rather than left
covering part of the cartridge, because a half-index would make retrieval silently blind to the
rest while looking complete. Document-sized cartridges are well inside the budget.

**On HTTP, searches run one at a time, and a slow one holds up other requests.** `/api/search`
and `/v1/search` turn the query into a vector on the server's main loop, so while one search
runs, status checks, mounts and other searches wait. The worst case used to be the first search,
which also loaded the model; the model now loads at startup, so that case is gone. An ordinary
search takes milliseconds, so this only shows under heavy concurrent use.

⇒ Mount a cartridge once and search it many times; mounting for every search adds the load to
every search. Moving searches off the main loop is planned, and it has to come with a limit on
how many run at once, so that more throughput does not become an out-of-memory risk.

---

## Creating carts

**The creation limits are a courtesy, not a security boundary.** A local agent with filesystem
access can write a cartridge file directly and never call `create_cartridge`.

⇒ What stops such a file is the integrity check on mount and the trusted cartridge folders.
Rely on those, not on the limits.

**Only carts made with `create_cartridge` are in the local registry.** Carts made with the
command-line builder, with `auto_create` on `/api/mount`, or copied into a folder by hand have
no owner recorded and no draft history.

⇒ `cartridge_drafts` and `add_to_cartridge` refuse them by name, rather than inventing a history.

**Ownership is recorded, not enforced, on local carts.** A created cart's manifest names its
owner and writer, but mounting a local cart does not check them; only hosted (Mempack) carts
are checked. That is why creation writes no permission fields: it would be claiming a control
that does not exist.

**Over HTTP the writer's identity is `claimed`**, as it is for every HTTP write: recorded as the
caller stated it and marked as unchecked.

---

## Sealed carts

**Whoever controls the disk can make a sealed cart look as if it was never sealed.** To do it they
must delete the seal file, remove the seal's entry and everything after it from the cart's
journal, and rewrite the journal's high-water mark. Each of those alone is caught; all three
together leave an ordinary unsealed cart.

⇒ If you rely on seals, set `MEMBOT_REQUIRE_SEAL=sealed` on the server that reads the carts, so
an unsealed cart is refused, and keep sealed carts where they cannot be deleted or replaced, such
as a bucket with a retention lock. The seal says what was promised; storage that cannot be
rewritten is what keeps the promise checkable.

**The principal named in a seal is the server's configured `MEMBOT_PRINCIPAL`.** The seal proves
which KEY signed it, and the server operator chose both the key and the name. It does not prove
that a particular person pressed the button. Over HTTP, the caller who asked is recorded as
`requested_by` with `claimed` identity.

**Hosted carts (Mempacks) cannot be sealed.** Sealing applies to cart files on disk.

**A removed note is caught; an edited note is not.** On a cart sealed `notes_only`, `verify` reports how
many notes were added since sealing and of what kind, and it fails if a note the journal recorded
is missing from the notes file. But the journal records that each note exists, not what it says,
so a note's text changed in place is not detected.

---

## Membox

**`memory_search` reports `empty_cart` for a cart that is not empty**, when its contents were
written through Membox.

**Membox has no `membox_get_passage`**, so a hit truncated at 300 characters cannot be read in
full through the surface that returned it.

---

## Sessions

**A session id longer than 64 characters is silently truncated**, so two long ids sharing a
prefix resolve to the same seat.

⚠ Per-seat separation is a convention rather than a boundary in any case — see AGENTS.md.
