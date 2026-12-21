# Membot

**Long-term memory for AI agents that keeps the reasoning, not just the records. A portable store
that agents and people read through the same tools, with attribution on every write, corrections
that supersede rather than overwrite, and no LLM in the search path.**

Membot is an [MCP](https://modelcontextprotocol.io/) server. Point an agent at it and the agent
gets a searchable store it can read, annotate and extend. Point a person at the same store
through [Vector+ Studio](https://github.com/project-you-apps/vector-plus-studio) and they see the
same records, the same notes, and the same history.

A **cartridge** (a cart) is one file. It holds passages, their embeddings, and a compact binary
signature per passage. You can copy it, back it up, hand it to someone, or keep it on a machine
that never touches the internet. Carts are built either by drag-and-drop in the Vector+ Studio
front end, or with the Desktop Builder for large local builds and OCR. Both ingest your
documents and embed them locally; building a cart does not send anything anywhere.

---

## Why this instead of a vector database

**Retrieval costs no tokens.** Search is a sentence-transformer embedding plus binary matching
plus keyword reranking. No model is called to answer a query. For an agent making hundreds of
retrievals in a run, that is the difference between a background cost and a line item.

**It stores WHY, which almost nothing does.** Every record system stores who touched what and
when. Almost none store **why**, because why has to be captured **at the moment of the decision
and cannot be reconstructed afterward.** Six months on, the document is still in the folder and
the person who chose it has moved on. Membot has a field for the part that leaves with them.

**Your reasoning is yours until you publish it.** A note is born **private**. Nothing else can
see it until you explicitly share it, because a shared "why" that is on by default is
surveillance rather than memory. People write more honestly when there's no audience.

**Every write carries who, where and when.** Not an audit log bolted beside the data but an
invariant in the format. A note written through a web browser and a note written by an agent at
3am are both attributed, and both say which surface they came from.

**Corrections never erase.** When a note is corrected, the old one is marked superseded and
**stays** -- rendered struck through, still attributed. Nothing in the normal path removes a
record. A reader can see that someone was wrong, who said so, and when.

**It is a file.** No cluster, no managed service, no egress. The store is portable by
construction, which matters when the data is not allowed to leave a building.

---

## Quick start

> ⭐ **Attaching a specific client?** [`CONNECT.md`](CONNECT.md) holds the per-platform recipes
> — stdio versus HTTP, and how to confine an instance to a single cartridge so a **writable**
> server cannot reach the rest. ⛔ Read it before pointing an agent at a server that holds
> anything you care about: `--writable` is **server-wide**.

### Prerequisites

- Python 3.10+
- An MCP-compatible client — [Claude Code](https://claude.com/claude-code), Claude Desktop,
  [OpenClaw](https://github.com/openclaw/openclaw), or your own harness

### Install

```bash
git clone https://github.com/project-you-apps/membot.git
cd membot
pip install -r requirements.txt
```

**Or run it in Docker**, beside your own application, with the model inside the image and no
network needed at run time: see [DOCKER.md](DOCKER.md).

### Run

```bash
# Local (stdio) — for agents that launch Membot as a subprocess.
# Read-only by default; add --writable to enable stores and saves.
python membot_server.py

# Remote (HTTP) — for any MCP client over the network.
python membot_server.py --transport http --port 8000

# Writable, for a personal or team server.
python membot_server.py --transport http --port 8000 --writable
```

| Flag | Default | Description |
| --- | --- | --- |
| `--transport` | `stdio` | `stdio`, `http`, or `sse` |
| `--host` | `127.0.0.1` | Bind address (HTTP/SSE) — **loopback only by default.** ⛔ `0.0.0.0` accepts connections from anything that can route to the box. Writable on a non-loopback address refuses to start without `MEMBOT_API_KEY` |
| `--port` | `8000` | Listen port (HTTP/SSE) |
| `--writable` | off | Enables `memory_store` and `save_cartridge` |

**stdio** is JSON-RPC over stdin/stdout. **HTTP** serves Streamable HTTP at
`http://{host}:{port}/mcp`.

**The embedding model loads at startup, not on the first search.** Loading it takes several
seconds (measured on a desktop CPU: about 5), and on HTTP a search that has to load it holds up
every other request while it does. So an HTTP server loads the model before it starts listening,
and its first search is as fast as the rest. Over stdio the model loads in the background
instead, so the agent that launched Membot is not kept waiting for its handshake. The log says
which happened and how long it took. `MEMBOT_WARM_EMBEDDER=0` turns this off, for a test harness
that never searches. `MEMBOT_WARM_EMBEDDER=required` does the opposite: the server refuses to
start if it cannot load the model, which is what an offline container wants (see
[DOCKER.md](DOCKER.md)).

> ⚠ **Read [Security posture](#security-posture) before exposing an HTTP server to anything but
> loopback.** The key covers every route; the rate limit covers MCP tool calls only.

### If HTTPS fails but your browser works

A first search, build, sign-in or mount failing with `CERTIFICATE_VERIFY_FAILED` — while a
browser on the same machine reaches the same address fine — means the machine is **intercepting
TLS**. Consumer antivirus and corporate proxies do this by presenting their own certificate.
Browsers accept it because they verify against the OS trust store; Python verifies against a
bundled CA set that has never heard of it.

`requirements.txt` includes [`truststore`](https://pypi.org/project/truststore/), which routes
verification through the OS store. **Verification stays fully on** — this changes where trust
comes from, not whether it is checked.

⚠ Watch for it when a mount returns **503**: a TLS failure inside an access check is
indistinguishable from a permissions outage, and the error will not mention certificates.
Full diagnosis: [docs/TROUBLESHOOTING-TLS-INTERCEPTION.md](docs/TROUBLESHOOTING-TLS-INTERCEPTION.md)

---

## What you can do with it

Membot exposes about fifty MCP tools. Grouped by the job rather than alphabetically:

| Job | Tools |
| --- | --- |
| **Find things** | `memory_search` · `multi_search` · `walk_associate` · `get_passage` · `passage_links` |
| **Mount and manage carts** | `mount_cartridge` · `unmount` · `list_cartridges` · `multi_mount` · `multi_mount_directory` · `multi_list` · `multi_unmount` · `get_status` |
| **Annotate** | `note_add` · `notes` · `note_share` · `propose_correction` · `proposals` |
| **Write and persist** | `memory_store` · `save_cartridge` · `get_pattern_meta` |
| **Create carts, with hashed drafts** | `create_cartridge` · `add_to_cartridge` · `cartridge_drafts` — off by default; see [Creating carts from an agent](#creating-carts-from-an-agent) |
| **Per-seat attention** | `seat_hot_stack` · `firm_hot_stack` · `seat_hide` · `seat_hidden` |
| **Scoped subsets** | `subcart_create` · `subcart_list` · `subcart_export` · `subcart_delete` |
| **Agent-owned memory (Mempack)** | `mempack_read_pattern_i` · `mempack_update_pattern_i` |
| **Shared writable carts (Membox)** | `membox_mount` · `membox_search` · `membox_imprint` · `membox_acquire_lock` · `membox_release_lock` · `membox_lock_holder` · `membox_list` · `membox_status` · `membox_unmount` |
| **Watch for change** | `watch` · `unwatch` · `what_changed` |
| **Federate across machines** | `federate_publish` · `federate_consolidate` · `federate_load` · `federate_migrate_jsonl` |

⭐ **For agents, there is a companion document:** [AGENTS.md](AGENTS.md) that describes which tool for which
job, what the returns mean, and the failure modes worth handling.

---

## How search works

Four signals. **Three are combined into the score; the fourth is reported and not combined**,
and the difference is deliberate rather than a stage of work we have not finished.

Combined into `score`:

- **Cosine** over sentence-transformer embeddings (Nomic) — semantic similarity.
- **Hamming** over a 768-bit binary signature per passage (96 bytes) — fast, cheap prefiltering
  and a second opinion on ranking.
- **Keyword reranking** — surface matches that embedding geometry misses, like identifiers and
  proper nouns. ⚠ A capped hit count: it saturates at four hits, so five hits and fifty hits
  score the same, and it weighs a control identifier exactly as heavily as the word "the".

Reported, and **not** part of `score`:

- **BM25** — the sparse channel done properly, with **inverse document frequency** so a rare
  term counts for more than a common one, and **length normalization** so a long passage cannot
  win by having more words in it. On a hundred-document corpus where one passage held a unique
  identifier, the identifier scored **8.42** against a filler word's **0.005**. Under the
  keyword signal above, those two tie at 0.03.

### Why BM25 is reported rather than added to the score

Because changing how ranking behaves is a different decision from adding a measurement, and
they should not arrive together. Existing callers see the same order they saw before; anyone who
wants BM25 ordering asks for it with `rank_by`.

⭐ **And because a number you cannot check is decoration.** Every other signal can be verified
by arithmetic — the score is reconstructible from its parts. BM25 cannot be checked that way,
precisely because it does not feed the score. So it carries its own warrant instead: everything
needed to **recompute it independently** comes back with the results.

| returned under `scoring` | what it is for |
| --- | --- |
| `bm25_k1`, `bm25_b` | the two BM25 parameters. 1.2 and 0.75, the conventional defaults |
| `bm25_avgdl`, `bm25_N` | the corpus the weighting was computed over. ⭐ **Compare `bm25_N` against `searched`** — if they disagree, the statistics are stale |
| `bm25_tokenizer` | a version string for how text is split into terms. ⛔ A verifier who tokenizes differently gets a different number and cannot tell our bug from theirs |
| `bm25_over` | **which string was scored.** Currently `stored_passage_text` |
| `bm25_over_snippets` | `true` on a split cart, where only snippets are resident, so the statistics describe snippets rather than whole passages |
| `bm25_full_corpus` | ⭐⭐ `true` when BM25 could see **every passage**; `false` when the cartridge exceeded the in-memory index budget and BM25 could only reorder the passages dense search already surfaced |

⚠ **`bm25_over` deserves the extra sentence.** Search results carry a *rendered* view of a
passage and a truncated snippet, and the score was computed over neither — it was computed over
the passage as the cart stores it. Those differ: on one real passage they were 1138, 1055 and
316 characters, and scoring the rendered form gave 6.735 where the stored form gave 6.695. Both
are arithmetically right; they are of different strings. ⇒ Without that field a reader
reproduces the wrong one, lands within half a percent, and goes hunting for a floating-point bug
that is not there.

⚠ **BM25 is not comparable across queries.** Neither is the keyword signal. Both are raw and
unbounded, and the scale depends on the query's terms. Use either to order results *within* one
query; never as an absolute threshold across different ones.

### Choosing the ordering: `rank_by`

On `/api/search` and `/v1/search`:

| `rank_by` | orders by |
| --- | --- |
| `blend` (default) | the combined score — cosine and Hamming blended, keyword boost added, recency applied |
| `cosine` | semantic similarity alone |
| `hamming` | the binary signature alone |
| `bm25` | the weighted sparse score |

⭐⭐ **`rank_by="bm25"` also widens what is eligible, and that is the point.** Candidates are
otherwise chosen by dense similarity, so every other ordering reshuffles the passages the
embedder already liked — which means a passage carrying your exact term but sitting outside that
shortlist could not be returned at all. Asking for BM25 unions the dense shortlist with the best
BM25 matches **across the whole cartridge**. ⇒ Check `bm25_full_corpus` to know whether that
reached everything.

ⓘ `score` always means the same quantity whatever you order by. **Only the order changes.** A
result whose chosen component is missing sorts last rather than being dropped — on a
signature-only cart every cosine is null, and `rank_by="cosine"` there is a question the cart
cannot answer.

⛔ **`rank_by="lexical"` is refused, and will stay refused.** It would order by the capped
keyword count described above, which saturates, carries no term weighting, and is not comparable
across queries. `bm25` is the option that one was waiting for.

ⓘ **An honest note on "associative" search.** Membot can return neighbours a literal query would
not have found. Having tested it, we attribute that to the **embedding model's** representation
quality rather than to anything downstream of it. We no longer claim an architectural
differentiator in retrieval, and we would rather say so than have you discover it in a bake-off.

The repository includes an optional GPU engine under a separate licence. It is **not required**
and is not part of the retrieval path described above.

### Every search says whether it searched

⭐ A reply tells you **how many memories were scanned, from which cartridge, and whether the
store was consulted at all** — so *"found nothing"* and *"never looked"* are different answers
rather than the same empty list.

- **MCP tools** (`memory_search`, `multi_search`, `membox_search`) prefix one
  `MEMBOT-META {…}` line; the prose beneath it is unchanged.
- **HTTP routes** (`/api/search`, `/v1/search`) carry the same facts as JSON keys.

⇒ `searched: 0` means nothing was examined. ⚠ `searched: null` means it looked but cannot say
how many — **not** zero. The status table is in [AGENTS.md](AGENTS.md).

---

## Notes, attribution and history

The features customers actually asked for, in order of how often they ask:

**Notes on passages.** A note carries a `kind` — why, context, caution, decision, prediction,
recommendation — plus its author, surface and timestamp. Notes live beside the cart in a sidecar
file, not inside it, so annotating does not rewrite the data.

**Private by default, shared on purpose.** `note_add` creates a private note; `note_share` is a
separate, deliberate act. ⛔ There is no setting that makes new notes public. ⚠ And a correction
**cannot widen who can see the original** — correcting something must never leak it.

**Correction without erasure.** A correcting note supersedes its predecessor. The superseded note
renders **struck through**, still attributed. ⛔ Nothing in the normal path deletes a note.

**A hash-chained journal.** Every note event appends a line carrying the previous line's hash, so
an edited, reordered or interior-deleted entry is detectable. A **high-water mark** in a second
file closes trailing deletion, which the chain alone cannot catch.

⭐ **Keep the journal in a repo your reviewer also clones** and the last gap closes too: every
clone is an independent witness, so a rewrite is detectable by anyone holding one.

---

## The Hot Stack

A shared cart does not have *a* hot stack. Two people searching the same store build different
hierarchies over it, and both are correct. So Membot keeps attention per seat, and rolls it up
separately.

**`seat_hot_stack`** returns what **you** have been working on in the mounted cart, ranked by
your own attention. It scores only passages you have actually touched, so a passage another seat
has opened forty times is cold for you if you have never opened it. ⇒ Untouched material is
cold, not absent: a thing you could read but never have simply does not rise.

**`firm_hot_stack`** returns what the **organization** is warm on, which is a different question
and not the sum of the first one. ⭐ The signal that exists only here is **how many distinct
people touched a passage**. One person reading something forty times and forty people reading it
once produce the same access count and mean completely different things about a company.
⇒ Ranked by distinct seats, that difference becomes visible.

**`seat_hide` / `seat_hidden`** let a seat drop something out of its own view without removing it
for anyone else — the free rung of the delete ladder.

ⓘ **What this is and is not.** It is attention over a mounted cart, maintained per seat, and it
works today. ⛔ It is *not* yet a personal memory that follows you across carts: **promotion** —
moving what you worked on in a session into a durable personal or organizational store — is
designed and not built, and a personal cart is not auto-mounted when you sign in. ⇒ Both are on
the roadmap below.

---

## Creating carts from an agent

An agent can create a cartridge, add to it, and read its history, over MCP or HTTP, with no
hosted account. ⭐ That is what lets an agent platform give each agent its own memory without a
person building one for it.

**It is off until the person running the server turns it on**, with three settings, and each
missing one is refused by name:

```bash
python membot_server.py --transport http --port 8000 --writable
# with, in the environment:
MEMBOT_ALLOW_CREATE=1
MEMBOT_PRINCIPAL="Jane Doe"          # who is accountable for what gets created
```

**Who owns what.** Every cart this creates is **owned by the principal** — the person (or
organization) running the server — and records the agent as its **writer**. An agent is never an
owner, and nothing a caller sends can change the principal. ⓘ The reason is accountability: when
something an agent created at 3am needs a decision, someone has to be answerable for it.

**Where the content can come from.** Inline text, and files **under one import folder**. That
folder is the server's working directory at startup unless `MEMBOT_IMPORT_DIR` names another.
⭐ Under stdio MCP, the agent launching the server sets that working directory, so it is the
agent's own project folder. Paths are resolved through links before they are checked, so a
symlink or junction pointing outside the folder is refused. Accepted types: txt, md, pdf, docx,
csv, xlsx — never a cartridge file. Everything passes the same ingest redaction filter as the
cart builder, which refuses by default.

**Drafts.** Creating a cart makes **draft 1**. Each `add_to_cartridge` makes the next draft. Every
draft is recorded in a hash-chained journal together with the hash of the draft before it, so the
chain of drafts can be checked independently of the file. Each draft carries two hashes, and each
names what it is:

| Field | Looks like | What it is |
| --- | --- | --- |
| `draft_hash` | `sha256-members-v3:4ed92e20…` | the cart's **integrity fingerprint**, covering every part of the file. ⭐ The same number the integrity check verifies when the cart is mounted |
| `file_sha256` | `sha256:9c1f…` | a **plain sha256 of the file's bytes** — what anyone can reproduce with a command-line tool |

⚠ They differ on purpose. The fingerprint hashes the cart's contents in a fixed order, so running
`sha256` over the file gives the `file_sha256`, not the `draft_hash`.

**Every Membot write is a draft, whatever door it comes through.** If an agent writes to a
created cart with a Membox imprint, a `save_cartridge` or a copy, that write is recorded as the
next draft, naming its writer and the door it used, and the owner and briefing are kept.
⛔ A change made to the file from *outside* Membot is not: `add_to_cartridge` then refuses the
cart as modified outside the tool, so a person can look before anything builds on it.

**Sources are hashed too.** Each source's own sha256 (of the raw
bytes, and of the text that was ingested) is stored **inside** the cart. Only the latest file is
kept unless `MEMBOT_KEEP_ALL_DRAFTS=1`; every draft's hash is kept regardless.

**Limits**, so a runaway agent is noticed the same day:

| Setting | Default |
| --- | --- |
| `MEMBOT_CREATE_MAX_PER_SESSION` | 5 carts per session |
| `MEMBOT_CREATE_MAX_PER_PRINCIPAL` | 50 carts per principal |
| `MEMBOT_CREATE_MAX_CART_MB` | 200 MB per cart |
| `MEMBOT_CREATE_MAX_PER_HOUR` | 10 per rolling hour |

A refusal at a limit names the limit, the current count and the maximum, and says what to do.
Only the person running the server can raise one.

⛔ **The limits are a courtesy, not a security boundary.** A local agent with access to the
filesystem can write a cartridge file directly and never call these tools. What stops such a file
is the integrity check on mount and the trusted cartridge folders — not the limits.

**HTTP:** `POST /v1/cartridges` · `POST /v1/cartridges/{name}/documents` ·
`GET /v1/cartridges/{name}/drafts`. The two write routes refuse requests from browser pages, like
every other write route.

---

## Sealing a cart

**Why.** A cartridge handed to someone who has to rely on it, such as an auditor, needs two things a
plain file cannot give: proof that its contents have not changed since a given moment, and proof
of *who* vouched for them. A hash gives the first. A signature gives the second. A seal is both.

**What sealing does.** It signs the cart's fingerprint (every array in the file), a plain sha256
of the file's bytes, the state of its journal, the draft history, and the name of the accountable
principal (`MEMBOT_PRINCIPAL`). The seal is a small file beside the cart, `<cart>.seal.json`.

- **It is one-way.** There is no unseal. A correction is a new cart with its own seal.
- **A sealed cart's evidence never changes.** Storing, saving over it, adding a draft and
  rebuilding it are all refused, by name.
- **Whoever seals chooses what may still change, and it is never the documents.**
  By default (`after_seal: nothing`) the cart is fully read-only: nothing at all may change
  after sealing, so "unchanged since sealing" needs no further explaining. `after_seal:
  notes_only` lets notes, which are kept outside the cart and change no passage and no search
  result, still be added; `verify` then reports how many arrived since and of what kind. The
  choice is part of what is signed.
- **A sealed cart that fails its check is not loaded.** Deleting the seal file does not unseal a
  cart: the journal records the seal, and the cart is then refused as tampered with.

**Who seals.** The accountable person, never an agent. At the console:

```bash
MEMBOT_PRINCIPAL="Jane Doe" python seal.py seal cartridges/q3-evidence.cart.npz --confirm q3-evidence
python seal.py verify cartridges/q3-evidence.cart.npz
```

An application acting for the principal can seal over HTTP, `POST /v1/cartridges/{name}/seal`,
but only on a server that requires an API key. No MCP tool seals. Agents can check a seal with
`verify_cartridge`, and anyone can with `GET /v1/cartridges/{name}/verify`.

**The signing key.** Ed25519. With nothing configured, a key is made on the first seal at
`~/.membot/seal_ed25519.pem`, outside every cartridge folder. To choose the file, for example a
secret mounted read-only, set `MEMBOT_SEAL_KEY_FILE`; Membot then never makes a key there and
refuses to seal if the file is missing. **Back the key up:** seals it made stay checkable without
it, but new seals from a new key will not match the old key id. Docker: see DOCKER.md, "Sealing".

**Trust.** A valid signature from an unknown key proves only that a cart agrees with itself.
`verify` says which key signed and whether this server trusts it: its own key, or one listed in
`MEMBOT_SEAL_TRUSTED_KEYS` (key ids are public; `python seal.py key-id` prints this server's).
`MEMBOT_REQUIRE_SEAL=sealed` makes a server load only sealed carts; `=trusted`, only carts sealed
by a trusted key.

⛔ **Tamper-evident, not tamper-proof.** Whoever controls the disk can still delete files. A seal
makes a change detectable; it cannot make one impossible. For records that must survive, keep
sealed carts somewhere that cannot delete them, such as a bucket with a retention lock.

---

## Security posture

Stated plainly, because the previous version of this file was wrong about it.

**What the API key covers.** When `MEMBOT_API_KEY` is set, **every HTTP route requires it**:
`/mcp`, everything under `/api` and `/v1`, and `/depot`. Send it as `Authorization: Bearer <key>`
or `X-API-Key: <key>`; a missing or wrong key gets a 401 with a JSON reason. Only four things
stay open: `/v1/health` (a health check must work without credentials), the viewer page `/app`
(it holds no data, and every call it makes needs the key), the published script under
`/downloads/`, and CORS preflight requests. Anything else, including routes added later, is
guarded by default.

⚠ Until 2026-12-14 the key was checked on MCP tool calls only, so `/api` and `/v1` answered
without it. If you run an older revision with a key set, those routes are open.

**What the rate limit covers.** The 60 requests per minute limit still applies to `/mcp` tool
calls only.

⇒ The key is one shared secret, not per-user access. For anything beyond a private network,
put a reverse proxy with TLS in front of Membot.

**How identity works.** The seat is resolved rather than accepted:

- **stdio** — the claim is trusted. A local pipe *is* the user.
- **a verified token present** — the seat is derived from it, and a disagreeing claim is recorded
  as overridden.
- **no usable identity** — the claim is honored and recorded as `claimed`, except in namespaces
  the server reserves for itself.

⇒ Journal entries carry `identity_source: verified | claimed | default`. ⭐ **A reader should
treat `claimed` as present but unverified, never as equivalent to `verified`.** Binding a write
to an author cryptographically is designed and not built.

**Cartridges are data, and should be treated as data you trust.** Loading a cart from an
untrusted source is not currently a safe operation. ⚠ Hardening the loader so that admissibility
is checked before anything is materialized is in progress; until it lands, **only open carts you
or your organization produced.**

Further hardening is underway; this section will say more as it lands.

---

## Recent fixes worth pulling

The short, dated list of every change is in [CHANGELOG.md](CHANGELOG.md). These are the ones
with a story worth knowing before you decide whether to upgrade.

**2026-12-14 — ⛔ if you run an HTTP server with `MEMBOT_API_KEY` set, pull this one.** The key
was checked only on MCP tool calls. Every route under `/api` and `/v1` answered without it, so a
server that looked protected was open to anyone who could reach the port.

⚠ It also made a safety check misleading. A server that is writable and reachable from the
network refuses to start without a key, and setting a key satisfied that check while leaving the
routes clients actually call unguarded.

⇒ The key is now checked in front of every HTTP route, as `Authorization: Bearer <key>` or
`X-API-Key: <key>`, and a missing or wrong key gets a 401 that says which. Only `/v1/health`, the
viewer page, one published script and CORS preflights stay open. ⚠ **If your client calls `/api`
or `/v1` and you have a key set, it must now send the key.** See
[Security posture](#security-posture).

**2026-12-14 — the first search after a restart no longer stalls the server.** The embedding
model loaded on the first search, which took several seconds (about 5 on a desktop CPU, plus a
download on a new machine). Over HTTP, searches run on the server's main loop, so every other
request waited too: status checks, mounts, other searches. To a client it looked like a hung
server. ⇒ The model now loads at startup.

**2026-12-13 — `save_cartridge` erased a cart's briefing and owner fields.** Saving rewrote the
cart's manifest from scratch, so anything recorded about the cart rather than in it (its
briefing, owner, writer and draft history) was dropped on every save. ⇒ A save now carries those
fields forward. The same fix stopped Membox writes from dropping per-source records.

**2026-12-06 — ⛔ if you run this over stdio on Windows, pull this one.** A stdio server could
die **before answering `initialize`**, and the client would show no error at all — just a tool
list with no Membot tools in it. ⚠ That is the worst shape a failure can take: nothing to search
for, and the natural conclusion is *"my config is wrong."*

The cause was in our own startup line. `fastmcp` prints a Rich banner when stdio starts; Rich
inspects **what stderr is** and on Windows may pick its legacy renderer, which drives the Win32
console API. A client that hands the child a handle that is not a real console makes that write
fail with `OSError: [Errno 22]`, and the process dies mid-handshake.

⇒ Fixed with `mcp.run(transport="stdio", show_banner=False)`. ⭐ And the reason is not "work
around a Windows bug": **on stdio the client is a program.** A decorative banner has no audience,
so it is pure risk. On HTTP a person is looking at a terminal and the banner stays.

⚠ **It depends on the handle the parent supplies, so it fails for some clients and not others** —
which is why it survived this long. ⓘ It was never a corrupted protocol channel: the banner went
to stderr, so framing was always clean. Found by ChatGPT Codex, which could not see a single tool
and then diagnosed its own traceback.

**2026-12-06 — a stale mount holding unsaved work now has a way out that keeps the work.**

⛔ Two doors, and both of them lost it. A save back over the mounted cart is **refused** while
your view is behind the file — correctly, because a silent stale write costs whatever the other
seat deleted. And `mount_cartridge` reloads from disk with **no unsaved-changes guard at all**,
so a remount discards whatever this session stored. ⚠ So the advice both paths gave —
*"remount, then reapply your changes"* — **named the one action that destroys the changes being
reapplied.** Fine for a person who can retype three notes; not an action at all for an agent
that stored fifty passages.

⇒ **`rescue_unsaved()`** writes your in-memory view to a new stamped cartridge. Call it with no
arguments first and it only previews — nothing is written until `confirm=True`.

```python
rescue_unsaved()              # preview: names the destination, writes nothing
rescue_unsaved(confirm=True)  # writes brain-rescue-20261206-110957
```

Afterwards **both** of the moves above are safe: remount to pick up the newer content, or mount
the rescue cart and carry on from there.

⭐ What it deliberately does *not* do:

- **It does not repoint your session.** Saving under a different name was never refused, but it
  also rebinds the session to the copy — so the staleness vanishes without the conflict ever
  being resolved. A rescue leaves `cartridge_path`, the generation and the modified flag alone:
  the work is still unsaved *with respect to the original*, and that stays true until you say
  otherwise.
- **It does not merge.** Same reason the save refuses rather than merging: make the conflict
  visible, lose nothing, let a person decide what the cart should finally contain.
- **It does not claim success without opening the file.** The integrity manifest is computed over
  the arrays in RAM, so on its own it attests the arrays and not the file — which is exactly how
  a save that silently dropped four arrays once passed its own integrity check. A rescue reads
  the cart back and compares the passage count before it says the word "rescued".

⚠ **If the full-fidelity write is refused, it falls back and says so.** Passages and embeddings
are the irreplaceable part; `hippocampus`, `pattern0` and `per_pattern_meta` are not. A session
whose positional metadata has drifted — a half-finished store will do it — used to make the save
refuse outright, which is wrong for the one write that is a last copy. The reply now starts with
`INCOMPLETE` and names what was left behind.

⚠ **There is a cap:** 5 rescues per cartridge, `MEMBOT_RESCUE_MAX_PER_CART`. A rescue is one
call to ask for and a whole cart to store, and an agent in a retry loop will ask repeatedly.

⭐⭐ **And `unmount` and `mount_cartridge` now take the rescue for you.** Naming an action in a
message still relies on the caller reading it, which is how the work was being lost. So both
tools check for unsaved changes at the last moment the old view exists, copy it out, and prepend
one line naming the cart it went to:

```text
NOTE: this session had unsaved changes, so they were copied to
'brain-rescue-20261206-113012' (41 memories) before the remount. Mount that
cart to get them back.
Mounted 'brain': 38 memories, 768-dim, NPZ, integrity=[VERIFIED] ...
```

⚠ `unmount` used to append *"unsaved changes were discarded"* — **past tense**, after the arrays
were already freed. A receipt, not a guard. That line is gone.

⛔ **The auto-rescue never blocks.** If it fails, or hits the per-cart cap, the mount or unmount
still does what it was asked and the reply says the work was lost and why. A mount that refused
because its own courtesy backup failed would trade a data bug for an availability one, and that
is not an improvement.

ⓘ Nothing changes for a `read_only` mount (it cannot be dirty) or at startup (the session is
new). And an explicit `rescue_unsaved(confirm=True)` is still worth calling when you know you
want a checkpoint — it is intentional, and it names the cart in its own reply.

**2026-12-05 — the REST bridge threw on every request, and nobody noticed.**

⛔ `membot_rest_bridge.py` called the MCP tools directly — `mb.memory_search(...)`. Since
`fastmcp` began returning a `FunctionTool` from `@mcp.tool()`, **`callable(memory_search)` is
`False`**, so every endpoint raised `TypeError` before reaching any logic. ⚠ **The code was
correct when it was written and stopped being correct without anyone editing it** — a dependency
moved underneath it.

⇒ Tool lookups now resolve through `.fn` with a fallback, so the bridge works under both the old
and new `fastmcp` behaviour. ⭐ **If anything you run imports Membot's tools by name and calls
them, check it — the same thing will have happened silently.** The same bug had also disabled
`tests/fleet/`, which was failing on its first test, inside its own dispatcher, before reaching
anything under test.

**2026-12-05 — every search now tells you whether it actually searched.**

⛔ **"Found nothing" and "never looked" were indistinguishable**, and that is the expensive kind
of ambiguity: an unnoticed mount failure looks exactly like an empty corpus, and a caller keeps
writing into nothing. The coverage information was not missing so much as **half built** — the
no-match path reported a count but never named the cartridge; the success path named the
cartridge but reported *"N results"*, a different N that reads like a coverage count; and the
paths that mean *nothing was searched* reported neither.

⛔⛔ **Worse on the HTTP routes:** a refusal came back as
`{"status": "ok", "matches": [], "error": "No cartridge mounted"}` — **a refusal to look,
reported as `ok` in a field a machine reads.**

⇒ **Every search reply now carries the same facts, in whichever form the surface already uses.**
The MCP tools return text, so they get one machine-readable line in front of the unchanged prose:

```text
MEMBOT-META {"v":1,"op":"search","status":"ok","looked":true,"cartridge":"brain",
             "searched":4213,"returned":3,"ms":41,"results":[{"id":912,"score":0.731}]}
```

The HTTP routes return JSON, so they get the same facts as keys: `search_status`, `looked`,
`cartridge`, `searched`, `returned`. **Same vocabulary, two renderings.** `status` is an enum —
`ok` · `no_match` · `no_visible_match` · `not_mounted` · `empty_cart` · `bad_query` · `busy` ·
`error` — and the full table is in [AGENTS.md](AGENTS.md).

⭐ **`searched` is the number of memories actually scanned. `0` means none were.** ⚠ **`null`
means "looked, but cannot say how many" — it is not zero.** Zero is the strongest claim in this
protocol, so a backend that does not report its coverage must never be rendered as `0`.

⛔ **What changes for you: nothing, unless you want it to.** The prose beneath the line is
byte-identical to what it was, and existing text parsers are unaffected. ⚠ **One wart, stated
rather than hidden:** on the HTTP routes the pre-existing `status` field keeps its old meaning
for contract compatibility, so a did-not-look reply carries `"status": "ok"` next to
`"search_status": "not_mounted"`. **`search_status` is the field to trust.**

ⓘ Covered across five surfaces — `memory_search`, `multi_search`, `membox_search`, `/api/search`
and `/v1/search` — by `tests/test_coverage_line_on_every_search.py`. ⭐ Its first arm is a success
control, for the reason the 12-02 entry below explains: a suite that only asserts refusals passes
perfectly against a server where search is dead.

**2026-12-02 — `/api/save` reported every outcome as `{"status": "ok"}`, refusals included.**

⚠ **This is the other half of the fix below, and the entry below reads as though it were already
done.** It was not. The 12-01 fix made `save_cartridge` refuse a save with nothing mounted, which
was correct. ⛔ But the REST route ended with an unconditional success envelope, so the refusal
came back as `HTTP 200` with `{"status": "ok"}` and the explanation buried in the `result` string.
Every non-success return behaved the same way — an invalid cartridge name also answered `200 ok`.

⇒ **`/api/save` now answers `200` only on an actual save.** A refusal is `409`, a server-side
failure is `500`, and `status` is `"error"` in both cases. The `result` string is unchanged, so a
caller that reads `result` sees exactly what it saw before.

⛔ **If you check the envelope, this changes what you see — and that is the point.** A client that
treated `status: "ok"` as "saved" was being told the wrong thing on every refusal. ⚠ If you
pre-date this fix, do not trust `status` on `/api/save`: read the `result` string, which has
always been accurate.

ⓘ The rule is fail-closed: an explicit success is success, and anything else is an error.
Covered by `tests/test_save_reports_its_outcome.py`. ⭐ Its control arm — that a save which
*succeeds* still reports `ok` — is the one that earned its keep: a mistake during the fix made
the route fail on every call, and the three refusal arms all passed anyway, because "not ok" is
satisfied by "nothing works."

Also in this change: a cart saved with no embeddings is no longer written as a zero-dimensional
array, and carts already on disk in that shape now load instead of failing on
`len() of unsized object`. ⭐ Both ported from MetaLINXX's fleet work, with thanks.

---

**2026-12-01 — `/api/save` could overwrite a cart the caller had not mounted.**

`save_cartridge` accepted a destination name as sufficient reason to write. Because the REST
route always supplies a name, a caller with nothing mounted could name an existing cart and have
the empty session written over it. ⚠ The cart's `embeddings` array came back malformed, so every
later mount of it failed — and the route reported `{"status": "ok"}`, so nothing surfaced.

⇒ **A name now says where to write, never what to write:** with no cart mounted the save is
refused. Saving a mounted cart under a new name — a copy — is unchanged.

⛔ **If you run a writable HTTP Membot, pull this.** The stale-write guard that would otherwise
catch a clobbering save is conditioned on a mounted cart, so it was inactive in exactly this
case; both protections were bypassed by one condition.

Covered by `tests/test_save_refuses_without_a_mount.py`, which asserts the refusal, that the file
on disk is byte-for-byte unchanged, and that save-as-a-copy still works. ⭐ That last arm is the
one that matters: a fix which simply stopped all saves would pass the first two.

---

## Roadmap, stated as roadmap

| | state |
| --- | --- |
| Notes, correction-by-supersession, hash-chained journal | ✅ shipped |
| Per-seat hot stack and hidden set | ✅ shipped |
| Mempack — agent-owned writable carts | ✅ shipped |
| Membox — shared writable carts with a lock | ✅ phase 1 |
| Federation across machines | ✅ shipped |
| Hot Stack — per seat and firm-wide | ✅ shipped |
| Agent-facing cart creation, with hashed drafts and a local registry | ✅ shipped, off by default |
| Hybrid retrieval: BM25 reported beside dense search, and `rank_by` | ✅ shipped |
| Docker image: offline, model inside, everything written under `/data` | ✅ shipped |
| The API key on every HTTP route, not only MCP tool calls | ✅ shipped |
| **Promotion — session work into a durable personal store** | ⬜ designed |
| **Auto-mounted personal cart on sign-in** | ⬜ designed |
| **Verified identity binding (signatures)** | ⬜ designed |
| Sealed carts: signed, one-way, checked before loading | ✅ shipped, see "Sealing a cart" |
| **Loader hardening** | ⬜ in progress |
| **Change notification to subscribers** | ⬜ designed |

---

## Related

- **[Vector+ Studio](https://github.com/project-you-apps/vector-plus-studio)** — the browser
  front end. Drag and drop to build a cart, search it, read and write the same notes.
- **[AGENTS.md](AGENTS.md)** — the agent-facing guide to these tools.

## Licence

| Component | Licence |
| --- | --- |
| Server, tools and utilities | **Business Source License 1.1** — see [LICENSE](LICENSE) |
| Optional GPU engine (`bin/*`) | Proprietary — see [bin/LICENSE](bin/LICENSE) |

**Non-production use is free and needs no agreement with us.** Read it, copy it, modify it,
redistribute it, run it internally, evaluate it, test it, demo it. ⇒ That is what the licence
calls non-production use, and it covers everything short of charging for it.

⚠ **Production use requires a commercial licence.** If Membot is part of a product or service you
charge for, or any revenue-generating application, [contact us](mailto:andy@project-you.app).
⭐ We would rather hear from you than not — the point of the licence is to start a conversation,
not to stop you evaluating.

ⓘ **It does not stay closed.** On the Change Date in [LICENSE](LICENSE), each version becomes
available under the MIT Licence. The licence applies per version, so each release carries its
own date.

⛔ **The GPU engine in `bin/` is not covered by the above** and is not part of the Licensed Work.
It is proprietary, it is optional, and it is not in the retrieval path.
