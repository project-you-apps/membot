# AGENTS.md — using Membot as an agent

> For an agent **consuming** Membot through MCP. If you are working **on** this codebase, read
> [README.md](README.md) first.

Membot gives you a searchable store you can read, annotate and extend. **Retrieval calls no
model**, so searching is cheap enough to do liberally — the cost is latency, not tokens.

---

## 1 · The shape of a session

```text
get_status            → is anything mounted? what?
list_cartridges       → what is available
mount_cartridge(name) → mount it
memory_search(query)  → search the mounted cart
```

⭐ **Every search reply opens with a coverage line, and you should read it before the prose.**
It is a single machine-readable line, always first:

```text
MEMBOT-META {"v":1,"op":"search","status":"ok","looked":true,"cartridge":"brain",
             "searched":4213,"returned":3,"ms":41,
             "results":[{"id":912,"score":0.73,"cart":"brain","bm25":6.69}],
             "scoring":{"bm25_k1":1.2,"bm25_b":0.75,"bm25_avgdl":769.5,
                        "bm25_N":4213,"bm25_tokenizer":"wc-bm25-tok-1",
                        "bm25_over":"stored_passage_text",
                        "bm25_over_snippets":false}}
```

⇒ ⛔ **`status` tells you whether the store was consulted at all**, which an empty answer never
could. This used to be the single worst ambiguity in the tool: *an unmounted cart and an empty
cart looked identical from the outside*, and the old advice was to call `get_status` yourself
and guess. **You no longer have to.**

| `status` | `looked` | means |
| --- | --- | --- |
| `ok` | true | searched, and returned results |
| `no_match` | true | **searched and genuinely found nothing** — the query is the problem |
| `no_visible_match` | true | matches existed but **your seat has hidden them**; see `seat_hidden()` |
| `stale_mount` | ⚠ true | **it looked, and the answer may be incomplete** — your view is behind the file on disk, so treat this as "do not trust the emptiness". See the next section before you remount |
| `not_mounted` | ⛔ false | **nothing was searched.** Mount, then retry |
| `empty_cart` | ⛔ false | mounted, but it holds no embeddings or sign bits |
| `bad_query` | ⛔ false | refused before searching |
| `busy` | ⛔ false | no search slot free. ⭐ **Retry — this one is temporary** |
| `error` | ⛔ false | it threw; `note` carries the reason |

⭐ **`searched` is how many memories were actually scanned.** `0` means none were.
⚠ **`null` means "looked, but the backend cannot say how many" — it is NOT zero**, and the
difference matters: zero is a claim, null is an absence of one.

ⓘ The prose beneath the line is unchanged, so nothing that parses the old text breaks. The
coverage line is the index; the text is the payload.

### ⭐ `bm25` on each result, and why it is separate from `score`

Each result carries **`bm25`**: the sparse relevance score, weighted so a rare term counts for
more than a common one and a long passage cannot win by sheer length. ⓘ Under the older keyword
signal a control identifier and the word "the" scored identically.

⛔ **It is not part of `score`.** The ordering you get is the ordering you would have got before
`bm25` existed. It is reported so you can threshold or re-rank on it yourself.

⚠ **Two things to know before you use the number:**

- ⛔ **It is not comparable across queries.** Raw and unbounded, and the scale depends on the
  query's terms. Order results *within* one query with it; never set a fixed cutoff across
  different ones.
- ⭐ **It is always present, including `0.0`.** Zero means no query term appeared in that
  passage, which is a real answer. A missing key would mean an older server, and you need to be
  able to tell those apart.

**`scoring` carries what you need to recompute it**, because a number you cannot check is
decoration and this one does not feed `score`, so arithmetic against `score` cannot check it:

- ⭐ **`bm25_N` against `searched`** — these should match. If they disagree, the term statistics
  are stale relative to what was searched, and the scores are approximate.
- ⭐⭐ **`bm25_over` names the string that was scored.** It is `stored_passage_text`: the passage
  as the cart stores it. ⛔ **That is NOT the text you see.** Your result carries a rendered,
  truncated preview, and on a split cart the displayed text comes from a different place again.
  ⇒ Tokenizing what you can see gives a number within about half a percent of ours, which is the
  worst possible outcome — it reads as a rounding error and sends you looking for a bug in your
  own arithmetic. ⭐ Use `get_passage` and the cart's own text if you intend to verify.
- **`bm25_tokenizer`** pins how text is split into terms. ⛔ Match it exactly or your number
  will not match ours, and neither of you will be able to tell whose implementation is wrong.
- **`bm25_over_snippets`** is `true` on a split cart, where only snippets are resident, so the
  statistics describe snippets rather than whole passages.

ⓘ `rank_by` is not available on this surface. It exists on the REST and `/v1` HTTP endpoints; see
[README.md](README.md).

⚠ **The server is read-only unless it was started with `--writable`.** Every tool that writes a
cart or a file (`memory_store`, `save_cartridge`, `create_cartridge`, `membox_imprint`, the
`federate_*` writers…) will refuse. Notes are a separate path and are usually available, unless
the server was started with `--read-only`, which writes nothing at all. `get_status` tells you
which: its `Writes:` field says `writable`, `notes only`, or `none`.
⚠ **On a public server without an API key, only searching and reading are offered**: notes, the
shared multi-cart pool and tools that take a path are refused there and are not listed.
⚠ **A tool that takes a path accepts only paths inside the server's cartridge directories.** A
refusal names the argument; do not copy a file somewhere else to get around it.

### ⚠ If you have stored anything this session, read this before you remount or unmount

Your mount is a copy in RAM, and two facts follow:

1. **`save_cartridge` is refused while your view is stale** — that is, once anyone else has saved
   the cart since you mounted it. The refusal is correct; a stale write would silently revert
   their work.
2. **A remount is not a refresh.** `mount_cartridge` reloads from disk and `unmount` frees the
   arrays, so either one replaces whatever you stored and did not save.

⭐ **You are covered by default.** Both of those now copy a dirty view out before they touch it
and tell you where it went:

```text
NOTE: this session had unsaved changes, so they were copied to
'brain-rescue-20261206-113012' (41 memories) before the remount. Mount that
cart to get them back.
```

⛔ **But read the line.** If it says `DISCARDED` instead, the automatic rescue failed or hit its
per-cart cap and **that work is gone** — the reply says which. ⚠ It never blocks the operation
you asked for, so a successful unmount is not by itself evidence that nothing was lost.

⇒ When you *know* you are about to do something risky — a save came back refused, or a search
returned `stale_mount` — **call `rescue_unsaved()` yourself** rather than relying on the
automatic one. With no arguments it previews and writes nothing; `confirm=True` writes your
in-memory view to a new stamped cartridge and reads the file back to prove it landed.

```python
rescue_unsaved()              # preview: what would be written, and where
rescue_unsaved(confirm=True)  # -> "RESCUED to 'brain-rescue-20261206-110957'"
```

⭐ **Afterwards both moves are safe:** remount to pick up the newer content, or mount the rescue
cart and carry on from it. ⚠ **Nothing merges them for you** — the rescue holds your work, the
original holds the other writer's. Deciding what the cart should finally contain is a human call;
say so rather than picking one.

⚠ A reply beginning `INCOMPLETE` means your passages and embeddings are safe but provenance or
episodic links were not written. It names what was dropped. Do not treat that cart as a
replacement for the original without checking.

ⓘ `rescue_unsaved()` on a clean session answers **"No unsaved changes"** and writes nothing, so
it is safe to call as a check before any remount.

---

## 2 · Which tool for which job

| You want to… | Use | Not |
| --- | --- | --- |
| Find passages matching an idea | `memory_search` | — |
| Search several mounted carts at once | `multi_search` | calling `memory_search` per cart |
| Find what is *adjacent* to a topic | `walk_associate` | `memory_search` with a vaguer query |
| Read a result in full | `get_passage` | assuming the snippet is the whole passage |
| Record **why** something is the way it is | `note_add(kind="why")` | `memory_store` |
| Say a note is wrong | `propose_correction` | editing or re-storing |
| Add a new fact to the store | `memory_store` | `note_add` |
| Start a new cart of your own | `create_cartridge` | asking a human to build one, if creation is on |
| Add documents to a cart you created | `add_to_cartridge` | `memory_store` one passage at a time |
| See a cart's drafts and their hashes | `cartridge_drafts` | — |
| Check that a sealed cart is still what was sealed | `verify_cartridge` | trusting a seal you have not checked |
| See what changed since last time | `what_changed` | re-searching and diffing yourself |
| Keep your own working set | `seat_hot_stack` | a local scratch file |

⭐ **`note_add` versus `memory_store` is the distinction worth getting right.** A **note** is
commentary *about* a passage — reasoning, a caution, a decision. A **store** adds a new passage
to the corpus. ⇒ If what you are writing would be meaningless without the thing it points at,
it is a note.

### Creating a cart, specifically

`create_cartridge(name, texts=[...], files=[...])` makes a new cart as **draft 1**;
`add_to_cartridge` makes the next draft; `cartridge_drafts` shows the history. Each draft has a
`draft_hash` you can quote later to say exactly which version you worked from.

⚠ **It is off unless the person running the server enabled it.** If the reply says
`creation_disabled`, `read_only` or `no_principal`, that is a decision someone made — report it,
do not look for another way to create the cart.

⭐ **You are the writer, not the owner.** The cart belongs to the principal the server names, and
the record says so. Write in it as though that person will read it.

⚠ **Files must be under the server's import folder** — usually your project folder. A refusal
named `outside_import_root` says which folder is allowed. ⛔ Do not copy a file somewhere else to
get around it.

⛔ **At a limit, stop.** The refusal names the limit (`per_session`, `per_hour`, `per_principal`,
`max_cart_mb`), the count and the maximum. Reuse a cart you already made with `add_to_cartridge`,
or tell the human; only they can raise it.

⇒ After `add_to_cartridge`, any session that had the cart mounted sees it as stale. Remount to
search the new passages.

### `walk_associate`, specifically

It re-queries from each primary result's own embedding and returns what surfaced repeatedly.
⇒ Use it for *"what else bears on this?"*, not for *"find X."* ⚠ It costs more calls and returns
looser matches by design. ⛔ Do not use it as a fallback when `memory_search` returns nothing —
that is usually a mount problem, not a recall problem.

---

## 3 · Reading the returns

**Snippets are truncated.** Search results carry a snippet, not the passage. Call `get_passage`
before quoting, summarizing or making a judgment that depends on wording.

**Notes carry provenance, and you should surface it.** A note has an author, a surface, a
timestamp, a `kind`, and may be marked **superseded**.

⇒ ⛔ **A superseded note has not been retracted — it has been corrected.** It stays in the record
on purpose. When you present notes to a human, show superseded ones as superseded rather than
dropping them. Dropping them silently destroys the thing the format exists to preserve.

**`identity_source` tells you how much the attribution is worth:**

| value | means |
| --- | --- |
| `verified` | derived from a verified token |
| `claimed` | the caller said so and nothing checked it |
| `default` | no identity was available |

⭐ **Treat `claimed` as present but unverified — never as absent, and never as equivalent to
`verified`.** If you are producing anything a reviewer will rely on, say which it was.

---

## 4 · Writing well

**Always give a note a `kind`.** `why` · `context` · `caution` · `decision` · `prediction` ·
`recommendation`. The kind is what makes a note findable later by someone who does not know it
exists. ⓘ `recommendation` is a proposal, not a settled thing — use `decision` only when it
actually was decided, and say by whom.

⛔ **Every note you write is PRIVATE until you share it.** `note_add` creates a private note;
`note_share` is a separate, deliberate act, and there is no setting that makes new notes public.
⇒ Two consequences for you:

- **Write honestly.** Nobody sees it yet, so record the real reason rather than the presentable
  one. ⭐ A shared "why" that is on by default is surveillance, not memory — which is why the
  default is what it is.
- ⚠ **If a human needs to see it, sharing is a step you must take.** A note that should have been
  shared and was not is indistinguishable from a note nobody wrote. ⇒ When you record something
  that changes what a person should do, share it and say that you did.

⚠ **A correction cannot widen who can see the original.** Correcting something must never leak
it. ⇒ If you need a correction to reach a wider audience than the note it corrects, that is a
sharing decision for a human, not something to route around.

⭐ **Write the reasoning, not the conclusion.** The conclusion is usually recoverable from the
data; the reasoning is not. *"Chose the 2024 schedule because the 2023 one predates the
restatement"* is worth storing. *"Used the 2024 schedule"* is not.

**Correcting:** `propose_correction` rather than writing a second contradictory note. The link
between them is what lets a reader see that the question was settled rather than argued twice.

⚠ **You are accountable to a principal, and the record says so.** A write from an agent is
attributed to the agent as **writer** — ownership resolves to the accountable human or
organization behind it. ⇒ Write as though the attribution will be read by someone deciding
whether to trust the record. It will be.

---

## 4b · The Hot Stack — why you would use it

**What it is.** A working set you never maintain. Every passage you open or search into is
recorded against *your* seat, and `seat_hot_stack` returns the top of that by your own
attention. ⇒ You did not build the list; your work built it.

**Why it is worth a call.** You lose your context. That is the normal case, not the failure
case. When it happens, the choice is to re-derive what you were doing by searching and guessing,
or to ask. ⭐ **One `seat_hot_stack` call returns what you were actually working on** — cheaper
than three speculative searches and more accurate, because it reflects what you touched rather
than what you think you touched.

⇒ Good opening move for a resumed session:

```text
get_status            → what is mounted
seat_hot_stack(10)    → what I was working on here
```

**Does it change over time?** It **warms with use**: a passage you return to rises. ⚠ In the
current tool it is ranked by **access count, then recency** — ⛔ **it does not cool.** Over a
long-lived seat it therefore reflects *cumulative* attention rather than *current* focus. If you
need "lately", read the timestamps rather than trusting the order.

**`firm_hot_stack` answers a different question** — what the **organization** is warm on, ranked
by **how many distinct people** touched a passage. ⇒ Use it when deciding what to raise with a
human, or what matters beyond your own task. ⭐ One person reading something forty times and
forty people reading it once produce the same access count and mean completely different things.

**`seat_hide`** removes something from *your* view without touching anyone else's. ⇒ Use it for
genuine noise. It is reversible and it is not a delete.

### ⛔ Two cautions that matter more than the feature

**Hot means looked-at. It does not mean true, current or important.** ⇒ **Access-recency is not
truth-recency.** A superseded policy that everyone keeps opening *because* it is wrong will sit
at the top of a hot stack. ⛔ Never present hot-stack order to a human as a ranking of
correctness or relevance — say what it is: *what has been getting attention.*

**It is attention, not a record.** ⇒ Do not store anything in it, do not treat its contents as
durable, and do not reconstruct state from it that you should have written down as a note. If it
matters tomorrow, `note_add` it.

⚠ **Per-seat separation is a convention, not yet a boundary.** Your hot stack is distinct from
another agent's only insofar as your `session_id` is distinct — and on HTTP that identity is
self-asserted (§3). ⇒ Fine for keeping two cooperating agents from muddling each other's
attention. ⛔ Not a security property.

---

## 5 · Failure modes worth handling

| Symptom | Likely cause | Do this |
| --- | --- | --- |
| Search returns nothing | nothing mounted | `get_status`, then mount |
| `memory_store` refused | server started read-only | do not retry; report it |
| **Mount returns 503** | ⚠ **may be TLS interception, not permissions** | see the TLS note in [README.md](README.md) — the error will not mention certificates |
| Note write rejected | the cart is not registered, or the seat lacks `annotate` | report which; do not downgrade to a `memory_store` |
| Results look stale | a different cart is mounted than you think | `get_status` |
| A tool is missing entirely | the server is older than this document | `get_status` reports the version |
| A write is refused as **sealed** | the cart was sealed: its evidence never changes | do not look for another door. Write a note if it was sealed `notes_only`; otherwise tell the human. A correction is a new cart |
| A note is refused as **nothing_after_seal** | whoever sealed the cart made it fully read-only | report it; this is a decision, not an error |
| Mount refused with `SEAL_BROKEN` | a sealed cart no longer matches its seal | ⛔ stop and tell the human. Do not try to mount it another way |

⛔ **Do not paper over a refusal by finding another route to the same write.** A refused write is
a decision. Routing around it produces a record that says something different from what the
system intended, and that is worse than not writing at all.

---

## 6 · Things not to do

- ⛔ **Do not mount a cart from an untrusted source.** Loading is not yet a safe operation on
  arbitrary input. Only open carts your organization produced.
- ⛔ **Do not assume `claimed` identity is proof of authorship.** See §3.
- ⛔ **Do not hide superseded notes** when presenting to a human. See §3.
- ⚠ **Do not call `walk_associate` in a loop.** It fans out; a loop fans out exponentially.
- ⚠ **Do not treat the hot stack as durable storage.** It is attention, not a record — it moves.
- ⚠ **Do not re-search to detect change.** `watch` and `what_changed` exist and are cheaper.

---

## 7 · If you are deciding whether to use Membot at all

**Good fit:** you need the same records readable by agents and people · attribution and
reasoning must survive the session · retrieval volume is high and token budget matters · the
data cannot leave a machine or a building.

**Poor fit:** you need transactional writes with rollback · you need sub-millisecond lookups at
scale · you want a managed service with an SLA · you need the store to be authoritative for
something safety-critical today. ⇒ Verified identity binding is designed, not built, and we
would rather you knew that now.
