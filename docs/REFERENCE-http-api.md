# HTTP API reference

**Reader:** anyone connecting their own app, script or agent to a Membot server over plain HTTP
(not through an MCP client), and the operator deciding what that server should expose.

Every route here was found by matching `@mcp.custom_route` in `membot_server.py` and reading
its handler. There are **36 routes**. Where this page says what a route returns, that is what the
code returns today, not what a spec promised. Anything we could not confirm is marked
*(not verified)*. Checked against Membot 0.9.0 on 2026-12-30, including a run of the status
codes on this page against the server itself.

---

## What the HTTP API is for

Membot is one server. An MCP client (Claude Code, Claude Desktop, an agent framework) talks to
it through tools; see [REFERENCE-tools.md](REFERENCE-tools.md). The HTTP routes are a second
door into the **same process and the same cartridges**. A passage stored through `/api/store` is
the same passage `memory_search` finds, and a cart mounted over HTTP is held in the same memory
the tools use.

The HTTP routes exist because not everything that needs memory speaks MCP: a browser extension,
a web page, a back-office application, a shell script. They need a request and a JSON reply.

**HTTP needs a network listener.** A server started with the default `--transport stdio`
has none. Start it with an HTTP transport, and remember the default bind is loopback
(`127.0.0.1`), so only programs on the same machine can reach it until you say otherwise.

### Two families of routes

| family | what it is | who it was built for |
| --- | --- | --- |
| `/api/*` | The original routes. Mount, store, search, save, status, plus the hosted-account (Mempack) routes | The built-in web app at `/app`, the browser extension, and scripts written against them |
| `/v1/*` | The versioned routes: search, health, version, notes, cart creation, drafts, sealing | Applications that need a stable contract to build against |

**Which to prefer.** The code describes `/v1` as "the versioned surface a consuming application
builds against", so **use a `/v1` route where one exists.** But `/v1` does not cover everything
yet. There is no `/v1` route to mount a cart, store a single passage, or save, so a typical
integration uses both: `/api/mount` to choose a cart, then `/v1/search` to search it. Nothing in
the code or docs announces that `/api` is deprecated.

The two search routes share one search engine. They differ only in how the reply is shaped
(`results[]` versus `matches[]`), so the scores are the same either way.

---

## Authentication: the API key

### How it works

Set `MEMBOT_API_KEY` in the server's environment. From then on, **every HTTP route requires it**
except the four listed below. Send it either way:

```
Authorization: Bearer <your-key>
X-API-Key: <your-key>
```

A missing or wrong key gets **401** with this body, on every route the same way, so your code can
tell "not allowed" from "broken":

```json
{"error": "unauthorized", "reason": "missing_api_key",
 "hint": "Send the server's key as 'Authorization: Bearer <key>' or 'X-API-Key: <key>'."}
```

`reason` is `missing_api_key` (you sent nothing) or `invalid_api_key` (you sent the wrong one).
The comparison takes the same time whether the guess was close or not, so timing reveals nothing.

**Open without a key, and why each is safe to leave open:**

| route | why it is open |
| --- | --- |
| `GET /v1/health` | a health check has to work without credentials |
| `GET /app`, `GET /app/` | the web app's HTML page. It holds no data; every call it makes goes to `/api`, which needs the key |
| `GET /downloads/mempack_local_agent.py` | a published script, the same bytes as in the repository |
| any `OPTIONS` request | a browser's preflight check carries no credentials by design, and does nothing |

Everything else needs the key, **including `/v1/version`, `/depot` and `/depot/status`**.
A route added later is guarded automatically, because the check sits in front of the whole HTTP
app rather than on each route.

⚠ **If both headers are present, `Authorization: Bearer` is the one compared.** That matters only
if your app also signs users in to a hosted account (see "Seats" below), because that sign-in can
also travel as `Authorization: Bearer`. On a server with a key, send the key as `Authorization`
and let the sign-in travel as a cookie.

⚠ **From a web page on another origin, use `Authorization`, not `X-API-Key`.** The server tells
browsers it accepts only the `Content-Type`, `Authorization` and `X-Client` headers on a
cross-origin request, so a page that adds `X-API-Key` (or `X-Membot-Session`) fails the browser's
preflight before the request is sent. Scripts and servers are not affected; this is a browser
rule.

### With no key set

**No authentication at all.** Anyone who can reach the port can call every route. That is the
intended setup for a private sidecar on loopback, or a public read-only demo.

To stop that being an accident, a server that is **writable** and **bound to a non-loopback
address** refuses to start without a key. ⛔ A server on loopback with no key is still open to
every program on that machine, including web pages in its browser. The browser-write rules below
exist for that case.

The key is **one shared secret**, not per-user access. Anyone holding it can do anything the
server allows. For anything beyond a private network, put a reverse proxy with TLS in front of
Membot. The 60-requests-per-minute rate limit applies to MCP tool calls only, not to these routes.

---

## Writes from a browser page

**Why this exists.** A server on loopback feels private, but the browser runs on the same
machine, so any web page you have open can send requests to it. Without these checks, a page
could quietly write into your memory. (Narrowing CORS alone does not stop it: a `text/plain` POST
is sent without any preflight, and the server used to accept its body as JSON anyway.)

So **every write route** below runs two checks, in this order:

1. The request carries an `Origin` header that is not allowed → **403**
   `{"status":"error","error":"This endpoint does not accept requests from browser pages.","origin":"..."}`
2. `Content-Type` is not `application/json` → **415**
   `{"status":"error","error":"Content-Type: application/json is required on this endpoint.","received":"..."}`

| request | result |
| --- | --- |
| no `Origin` (scripts, curl, servers) + `application/json` | allowed |
| no `Origin` + anything else | 415 |
| a web page's origin + anything | 403 |
| a browser **extension**'s origin + `application/json` | allowed |

**Which origins are allowed.** With `MEMBOT_ALLOWED_ORIGINS` unset: browser extensions only
(`chrome-extension://`, `moz-extension://`, `safari-web-extension://`). Set it to a
comma-separated list of exact origins and that list **replaces** the default entirely; for
example, to allow only one named extension.

**Routes with these checks:** `POST /api/store`, `/api/sync`, `/api/save`, `/api/mount`,
`POST /v1/notes`, `POST /v1/cartridges`, `POST /v1/cartridges/{name}/documents` and
`POST /v1/cartridges/{name}/seal`.

**Reads are deliberately not restricted.** Search and status routes answer any origin with
`Access-Control-Allow-Origin: *`, so a web page can read from them (subject to the key, if set).

⚠ The hosted-account routes (`/api/mempack/*`, `/api/copy`) do **not** run these checks. They
require a signed-in account instead; see the route table.

---

## Read-only mode, and what it blocks

A server's carts are **read-only unless it was started with `--writable`**. From 0.9.0,
`--read-only` makes it strict: nothing is written, notes included, and `POST /v1/notes` is
refused (403). On a public server without an API key, `POST /v1/notes` is refused as well.
Before 0.9.0 the `--read-only` flag did nothing, and that route accepted anonymous notes on a
public keyless server.

There is also a **per-mount** lock: a cart mounted with `read_only=True` through the MCP tool
refuses writes for that seat until it is remounted. And a **sealed** cart refuses changes to its
contents whoever asks.

| route | server read-only | per-mount read-only | sealed cart |
| --- | --- | --- | --- |
| `POST /api/store` | refused, **except Mempacks** (see below) | refused | refused |
| `POST /api/save` | refused (409) | refused (409) | refused (409) |
| `POST /api/mount` with `auto_create` | creation refused (403) | creation refused (403) | n/a |
| `POST /api/sync` | refused (403) | refused (403) | refused (403) if your seat's mounted cart is sealed |
| `POST /v1/cartridges`, `.../documents` | refused (403) | n/a | adding refused (409) |
| `POST /v1/cartridges/{name}/seal` | refused (403) | n/a | already sealed (409) |
| `POST /v1/notes` | ⚠ **allowed** by default; refused (403) with `--read-only` or on a public server without a key | allowed | refused when sealed with `after_seal: nothing` |
| Mempack routes | allowed | n/a | n/a |

⚠ **The default read-only means "this server will not grow or rewrite a knowledge cart", not
"nothing changes".** Notes are stored beside a cart, not inside it, so they are accepted on a
default read-only server. Start it with `--read-only` if nothing at all may be written.
Mempacks (per-user memory on a hosted deployment) are deliberately writable on a read-only
server, because they belong to the signed-in user rather than to the server.

---

## Seats: whose mount am I using?

A **seat** is the server's name for one caller's working space. Each seat has its own mounted
cart. Two callers in different seats can have different carts mounted and never see each other's
choice. A seat lives in memory: it is lost on restart and expires after **30 minutes** idle.

For every HTTP request, the seat is worked out the same way, first match wins:

1. **A signed-in hosted account** (a sign-in token, as a cookie or `Authorization: Bearer`).
   The seat is derived from the account, and nothing in the request can override it.
2. **The `X-Membot-Session` header.** Gives a per-tab seat. The value is cut down to letters,
   digits, `_` and `-`, at most 64 characters. The built-in web app sends one per browser tab,
   so visitors to a shared demo do not change what each other sees.
3. **A `session_id` field**, in the JSON body for POST or the query string for GET. Cleaned the
   same way. ⚠ A value starting with `user_` or `anon_` is **silently ignored**, because those
   prefixes belong to signed-in and per-tab seats and accepting them would let one caller step
   into another's space.
4. Otherwise, the shared seat **`default`**.

**What this means for your integration:** pick one stable `session_id` (or `X-Membot-Session`
value) and send it on **every** call. If you mount with one seat and search with another, the
search says `not_mounted` because, from that seat's point of view, nothing is.

`/api/status` and `/v1/health` report which seat answered, so you can check.

⚠ `/api/filter` does not read the `X-Membot-Session` header; it uses the `session_id` field (or a
signed-in account). Send `session_id` in the body when calling it.

---

## Reply conventions

- Most `/api` replies carry `"status": "ok"` or `"status": "error"`, and an `"error"` string
  when something went wrong.
- The `/v1/cartridges` routes use `"status"` of `ok`, `refused`, `incomplete` or `error`, plus a
  machine-readable `"reason"` (for example `read_only`, `name_taken`, `limit`) and a
  plain-language `"error"` that names what to do.
- ⚠ **Not every refusal is an HTTP error code.** Several routes pass on the text of the
  underlying tool and answer 200 even when it refused. Those cases are called out per route.
- The cart creation and sealing routes remove the cart's file location from their replies.
  (One exception: an `outside_import_root` refusal names the server's import folder, so the
  caller knows where files are allowed to come from.)

---

## Route table

**Writes?** says whether the route changes anything that outlasts the request. A write route is
subject to the API key (if set) like every route; the **Gate** column says which further checks
apply: **B** = browser-write checks (403/415), **RO** = server/per-mount read-only,
**Acct** = requires a signed-in hosted account.

Every route also answers `OPTIONS` (a browser preflight) with an empty 200, except the HTML pages.
Every route can return **401** when a key is set and missing, and **500** with
`{"status":"error","error":"..."}` on an unexpected failure.

### Health and status

| route | writes? | what it does |
| --- | --- | --- |
| `GET /v1/health` | no | Is the server able to serve? **Open without a key.** |
| `GET /v1/version` | no | Which program and which build is answering |
| `GET /api/status` | no | Detailed status of your seat and the server |
| `GET /depot/status` | no | Operator view: every seat, every cart, recent activity |
| `GET /depot` | no | The operator dashboard page (HTML) that reads `/depot/status` |

**`GET /v1/health`** — query: `session_id` (optional).
Returns `{"status": "ok"|"degraded", "engine_ready": bool, "cartridge_mounted": name|null,
"passages": int, "read_only": bool, "service": {...}}`. **200** when the embedding engine is
loaded, **503** when it is not. *Why both facts:* a server that is running but cannot embed
will accept a search and then fail it, so "the process is up" is not a useful answer.

**`GET /v1/version`** — returns the `service` block: program name, release `version` (from
0.9.0), role, build identifiers
(`code_digest`, `git_rev`, `git_dirty`), transport, bind address and port, and
`embedding_model`. ⭐ Key on `code_digest`, not `git_rev`: it is computed over the program files
actually on disk, so it changes when someone copies a file over a checkout and the revision does
not. It is self-reported, so it identifies a build; it does not prove a host is trustworthy.

**`GET /api/status`** — query: `session_id` (optional). Returns `status`, the `service` block,
the seat's `cartridge`, `memories` (passage count), `search_mode`, `session_id`, `read_only`,
`writes` (from 0.9.0: `writable`, `notes only (carts read-only)`, or `none (...)`),
ownership and Mempack fields (`owner_id`, `cart_type`, `has_pattern_i`, …), the server's
`hostname`, and pool and search-load counters (`sessions`, `shared_carts`, `search_inflight`,
`search_rejected`, …). ⚠ Operators: this reveals the machine's hostname and bind address to
anyone who can call it.

**`GET /depot/status`** — no parameters. Returns `uptime_sec`, `sessions[]` (every seat's id,
cart, idle time, query count), `cartridges[]` on disk, `mounted_carts[]`, the last 50
`activity` entries (including the start of each search query) and `gpu`. If listing carts on
disk failed partway, `cartridges_error` is present, so a partial list is never mistaken for a
complete one. ⛔ This shows **every caller's** seat id and recent queries. On a server with no
key, anyone who can reach the port can read it.

### Carts: list, mount, save

| route | writes? | gate | what it does |
| --- | --- | --- | --- |
| `GET /api/cartridges` | no | | List carts on disk |
| `POST /api/mount` | only with `auto_create` | B, RO | Mount a cart into your seat |
| `POST /api/save` | **yes** | B, RO | Write your seat's cart to disk |

**`GET /api/cartridges`** — returns `{"status":"ok","cartridges":[{"name","size_mb","format","has_brain"}]}`.

**`POST /api/mount`** — body: `name` (required), `session_id`, `auto_create` (default false),
`owner_id` (a Mempack owner, used only by anonymous callers).
Mounting loads a cart into your seat's memory; it changes nothing on disk. With
`auto_create: true` and no cart of that name, the server first creates an empty cart (name:
letters, digits, `.`, `_`, `-`, up to 128 characters), which **is** a write.
Returns `{"status","result","created"}`, where `result` is the tool's message.

| status | meaning |
| --- | --- |
| 200 | mounted (`result` starts with "Mounted") |
| 400 | `name` missing |
| 403 | `auto_create` asked for on a read-only server or seat |
| 409 | the mount was refused: integrity check failed, cart not found, ambiguous name, too large, memory budget. **`error`** repeats the reason |
| 500 | failed while mounting, or an invalid name with `auto_create` |

⚠ *Why mount counts as a write:* with `auto_create` it creates a file, and an anonymous caller
can ask for it.

**`POST /api/save`** — body: `name` (optional; empty means "save over the cart that is
mounted"), `session_id`. Saves **your seat's** cart. The body may name the cart; it can never
name someone else's seat. Returns `{"status","result"}`.

| status | meaning |
| --- | --- |
| 200 | saved (`result` starts with "Saved '") |
| 409 | refused and nothing written: read-only, nothing mounted, rejected name, sealed, or the file changed on disk since you mounted it. `error` repeats the reason |
| 500 | the save itself failed |

*Why this matters:* until 2026-12-02 this route answered "ok" for every outcome, refusals
included. On an older server, read `result`, not `status`.

### Passages: store, search, read

| route | writes? | gate | what it does |
| --- | --- | --- | --- |
| `POST /api/store` | **yes** | B, RO | Add one passage to your seat's cart |
| `POST /v1/search` | no | | Search your seat's cart (versioned reply) |
| `POST /api/search` | no | | Search your seat's cart (original reply) |
| `POST /api/filter` | no | | List passages matching tags or metadata, unranked |
| `GET /api/passage` | no | | Read one passage in full |
| `POST /api/embed` | no | | Turn text into embedding vectors |

**`POST /api/store`** — body: `content` (required), `tags` (a string), `session_id`.
Embeds the text and appends it to the cart mounted in your seat. Returns
`{"status":"ok","result":"<message>"}`.

- ⚠ **The passage is in memory until you call `/api/save`.** A restart before that loses it.
  (Mempacks are the exception: they are written through to storage on every store.)
- ⚠ **A refusal still comes back as 200 with `"status":"ok"`.** Nothing mounted, a read-only
  server, a read-only mount, a sealed cart, a full cart, or a failed credential scan all
  return their reason in `result`. A successful store's `result` begins with
  `Stored memory #`; treat anything else as not stored.
- The reply names the passage as both `#N` and `idx:N`. They differ by one; use the `idx:`
  number with `/api/passage` and notes.
- Storing byte-identical text twice is skipped, not duplicated.

**`POST /v1/search`** — body: `query` (required), `top_k` (default 5), `rank_by` (default
`blend`), `filters` (optional: `control_id`, `period`, `tags`), `customer_id` (optional),
`session_id`.

Returns:

```json
{"matches": [{"passage_id": "psg_12", "document_id": null, "text": "...",
              "locator": {"page": 3}, "source_file": "...", "source_path": null,
              "content_type": "document", "score": 0.71,
              "signals": {"cosine": 0.68, "hamming": 0.74, "lexical": 0.04,
                          "bm25": 2.1, "recency": 1.0, "base": 0.69},
              "source_target": null, "ingested_at": "2026-12-01T10:00:00Z", "tags": ""}],
 "elapsed_ms": 41, "ranked_by": "blend", "source_disclosure": "filename",
 "scoring": {"hamming_blend": 0.3, "recency_half_life_s": 0},
 "search_status": "ok", "looked": true, "cartridge": "my-notes",
 "searched": 1200, "returned": 1}
```

(Numbers illustrative.) `document_id` and `source_target` are always `null` today; they are
reserved for a document-ingest route that does not exist yet, and a made-up value would be worse
than an honest blank. `passage_id` is local to the cart. `locator` and `source_file` are filled
only for carts built with the cart builder. `filter_matched` appears when a filter was used;
`customer_id` is echoed with a note that it is recorded, not enforced.

⚠ The `filters` fields `control_id` and `period` are **exact, case-sensitive** matches on stored
metadata, and a passage without that field is excluded. Filtering a cart that never stored them
returns nothing, which is correct and looks broken.

⚠ A successful `/v1/search` reply has **no `status` field**; an empty one does (`"status":"ok"`).
Use `search_status` to decide what happened.

**`POST /api/search`** — the same search with the original reply shape. Body: `query`,
`top_k`, `rank_by`, `filter` (the raw filter spec described under `/api/filter`), `session_id`.
Returns `{"status":"ok","results":[{"text","full_text","score","tags","index","signals",
"prev_idx","next_idx","source_db"}], "elapsed_ms", "ranked_by", "scoring", "search_status",
"looked", "cartridge", "searched", "returned"}`. `text` is a shortened preview; `full_text` is
the passage as held in the cart. `prev_idx`, `next_idx` and `source_db` appear only when known.

**Both search routes:**

| status | meaning |
| --- | --- |
| 200 | searched, or did not search (see `search_status`) |
| 400 | `rank_by` not one of `blend`, `cosine`, `hamming`, `bm25`; the reply lists the supported values |
| 403 | the seat holds another user's Mempack |
| 500 | the search failed; `search_status` is `error` |

⭐ **`search_status` is the field to trust**, because "found nothing" and "never looked" are
different answers: `ok` (searched), `no_match` (searched, nothing passed the filter),
`not_mounted` (nothing mounted in this seat, so nothing was searched), `empty_cart` (mounted, but
the cart has nothing searchable). `looked` is the same fact as true/false, and `searched` is how
many passages were examined. ⚠ On a did-not-look reply the old `status` field still says
`"ok"`; that is kept for compatibility with existing callers, not because it is right.

Results scoring below 0.1 are dropped, so a reply can hold fewer than `top_k`.
`rank_by` changes the order, never the meaning of `score`. `rank_by: "bm25"` also widens the
candidates to the best keyword matches across the whole cart. `rank_by: "lexical"` is refused.
See README, "Choosing the ordering".

**`POST /api/filter`** — body: any of `tags_all` (every tag must match), `tags_any` (at least
one), `meta` (exact matches on stored metadata fields), `quality` (minimums; a passage without
the field passes), `limit` (default 500, maximum 10,000), `session_id`. Unknown top-level keys
are ignored, and logged on the server. Returns `{"status":"ok","count","total_scanned",
"results":[{"index","text","full_text","tags","meta"}],"elapsed_ms"}`. With nothing mounted it
answers 200 with `count: 0` and an `error` of "No cartridge mounted".

**`GET /api/passage`** — query: `idx` (required, 0-based), `session_id`. Returns
`{"status":"ok","passage":{"index","full_text","prev_idx","next_idx","paper_id","source_db"}}`.
For carts whose full text lives in a separate database, this is where that database is read.
⚠ "No cartridge mounted" and "Index out of range" come back as `"status":"error"` with HTTP
**200**. 403 if the seat holds another user's Mempack.

**`POST /api/embed`** — body: `texts` (a list, required), `task_type` (`search_query` or
anything else for documents). Returns `{"status":"ok","embeddings":[[...768 numbers...]],
"model":"nomic-ai/nomic-embed-text-v1.5"}`. 400 if `texts` is empty. Stores nothing. Built for
the browser extension, so it can embed locally instead of calling an outside service.
⚠ Operators: there is no cap on how many texts one call may send.

### Notes

| route | writes? | gate | what it does |
| --- | --- | --- | --- |
| `GET /v1/notes` | no | | Read the notes your seat can see |
| `POST /v1/notes` | **yes** | B; refused with `--read-only` or on a public server without a key | Attach a note to a passage |

*Why notes exist:* records show who changed what and when, but almost never **why**, and the why
cannot be reconstructed later. A note captures it at the moment, attached to the passage.

**`GET /v1/notes`** — query: `idx` (a passage, or omit for the whole cart), `session_id`.
Returns `{"status":"ok","idx","notes_raw":"<text>","seat"}`. `notes_raw` is the same readable
text the `notes` tool returns, not a structured list. You see your own private notes and every
shared note, never another seat's private ones.

**`POST /v1/notes`** — body: `idx`, `kind`, `body` (all required), `scope` (default
`private`), `session_id`. `kind` is one of `why`, `context`, `caution`, `decision`,
`prediction`, `recommendation`. Returns `{"status":"ok","result":"<message>","seat",
"identity_source","visibility":"private until explicitly shared"}`.

- 400 if any of the three required fields is missing; the reply lists the valid kinds.
- 403 `{"status":"refused","reason":"read_only",...}` on a server started with `--read-only`, or
  a public server without a key (from 0.9.0).
- ⚠ **Other refusals come back as 200 with `"status":"ok"`**, the reason in `result`: nothing
  mounted, index out of range, invalid kind or scope, a sealed cart that allows no notes, a
  failed credential scan.
- `identity_source` is normally `claimed`: over HTTP the author is whatever seat the caller
  presented, and the reply says so rather than implying it was checked.
- Notes are append-only; a correction is a new note.

There are no HTTP routes for proposals (suggested corrections); use the MCP tools.

### Creating carts (`/v1/cartridges`)

| route | writes? | gate | what it does |
| --- | --- | --- | --- |
| `POST /v1/cartridges` | **yes** | B, RO | Create a new cart, empty or from text and files |
| `POST /v1/cartridges/{name}/documents` | **yes** | B, RO | Add sources to a cart created this way |
| `GET /v1/cartridges/{name}/drafts` | no | | The cart's draft history |

**Off by default.** Creation needs all three of: `--writable`, `MEMBOT_ALLOW_CREATE=1`, and
`MEMBOT_PRINCIPAL` (the person or organization accountable for what is created). Each missing one
is refused by name. *Why:* ownership has to land on an accountable person, never on an agent,
and a server that upgrades must not start creating carts just because the code arrived.

**`POST /v1/cartridges`** — body: `name` (required), `texts` (list of strings), `files` (list of
paths **under the server's import folder**, `MEMBOT_IMPORT_DIR`; types `.txt .md .pdf .docx .csv
.xlsx`), `briefing`, `session_id`.

**`POST /v1/cartridges/{name}/documents`** — body: `texts`, `files`, `session_id`. Works only on
a cart this route created, owned by this server's principal, and unchanged on disk since its last
recorded draft.

Both return `{"status":"ok","cartridge","draft_no","draft_hash","file_sha256",
"prev_draft_hash","passages","owner","writer"}`. Each call makes a numbered **draft** whose hash
chains to the previous one, so the history can be checked.

| status | `reason` examples |
| --- | --- |
| 400 | body not JSON, bad name, bad source, `no_sources`, `file_type`, `source_too_large` (20 MB per source), `call_too_large` (50 MB per call), `redaction` |
| 403 | `read_only`, `creation_disabled`, `no_principal`, `not_owner`, `outside_import_root` |
| 409 | `name_taken` (never overwrites), `modified_outside`, `limit` (per-seat, per-principal, per-hour or size limits), `sealed` |
| 500 | `incomplete` (recorded but the file did not finish landing; a person should look), `registry_integrity`, `exception` |

A refusal at a limit names the limit, the current count and the maximum.

**`GET /v1/cartridges/{name}/drafts`** — returns `{"status":"ok","cartridge","owner",
"drafts":[{"draft_no","draft_hash","file_sha256","via","prev_draft_hash","writer",
"identity_source","at","passages","sources"}]}`. Works on a read-only server. 400 for a bad
name, and 400 `not_created_here` for a cart with no draft history (one not made by these
routes).

### Sealing and verifying

| route | writes? | gate | what it does |
| --- | --- | --- | --- |
| `POST /v1/cartridges/{name}/seal` | **yes, one-way** | B, RO, key required | Seal a cart |
| `GET /v1/cartridges/{name}/verify` | no | | Check whether a cart is sealed and whether the seal holds |

*Why seal:* a cart handed to someone who must rely on it needs proof its contents have not
changed since a moment, and proof of who vouched for them. A seal signs both. It is **one-way**:
there is no unseal.

**`POST /v1/cartridges/{name}/seal`** — body: `confirm` (required, must repeat the cart's
name), `after_seal` (`nothing`, the default, or `notes_only`), `session_id`.
Refused on a read-only server (403 `read_only`) and ⛔ **refused on any server without an API
key** (403 `seal_needs_api_key`), because without a key any program that can reach the port could
vouch in the principal's name. Without `confirm`, 400 `confirm_required` and a message stating
what sealing will do. Success returns `{"status":"ok","cartridge_id","state":"sealed",
"sealed_draft_no","sealed_hash","file_sha256","sealed_at","sealed_by","requested_by",
"prior_draft_hashes","after_seal","key_id","journal_seq_at_seal"}`.
Other statuses: 404 no such cart, 409 `already_sealed` / `manifest_mismatch` / `journal_broken`,
500 a signing-key or journal problem.

**`GET /v1/cartridges/{name}/verify`** — returns 200 with `{"status":"ok","cartridge_id",
"sealed","seal_intact","verdict","problems":[...], ...}` plus the evidence, signature and trust
details. ⚠ **Read `verdict`** (`INTACT`, `NOT_SEALED` or `BROKEN`), not the HTTP code: a broken
seal is still a successful *check*, so it answers 200. 404 if there is no such cart.

### Hosted accounts (Mempacks) and the built-in app

These routes serve the built-in web app on a hosted deployment, where users sign in and each has
their own memory (a **Mempack**). They need a signed-in account (**401** "Authentication
required" otherwise) and a configured storage backend (**503** otherwise). A self-hosted server
without that backend can ignore them. All Mempack routes check that you own the Mempack: **400**
if the id is not a UUID, **404** not found, **403** not yours.

| route | writes? | what it does |
| --- | --- | --- |
| `GET /api/whoami` | no | Is this browser signed in, and as whom. Always 200. Includes a `debug` block of cookie names |
| `POST /api/auth/signout` | clears cookies | Expires the sign-in cookies. Always 200 |
| `GET /api/mempacks` | ⚠ **can create** | List your Mempacks. With `auto_provision` (default true) and none yet, creates a starter one |
| `POST /api/mempack/create` | **yes** | Create a Mempack. Body: `name`, optional `briefing`, `pattern_i`. 409 if the name exists |
| `PATCH /api/mempack/{id}` | **yes** | Change `briefing` or `activity_logging_enabled` |
| `POST /api/mempack/{id}/pattern-i` | **yes** | Replace the Mempack's standing instructions. Body: `text` |
| `POST /api/mempack/{id}/dispatch` | **yes** | Leave a task for the agent, stored as a `DISPATCH`-tagged passage. Body: `text` |
| `POST /api/copy` | **yes** | Copy a passage from a cart into your Mempack, with a provenance footer. Body: `src_cart`, `src_idx`, `dst_mempack_id`, optional `note` |
| `GET /api/mempack/{id}/activity` | no | Activity events, newest first. Query: `since`, `limit` (max 500), `types` |
| `GET /api/mempack/{id}/patterns` | no | Browse passages. Query: `tag`, `q`, `offset`, `limit` (max 200), `skip_reserved` |
| `GET /api/mempack/{id}/patterns/export` | no | The same list as a download. Query: `format` = `md`, `txt`, `docx`, `pdf` |
| `GET /api/mempack/templates` | no | Starter instruction templates |
| `GET /downloads/mempack_local_agent.py` | no | A script for running a local agent against a Mempack. **Open without a key.** 404 if not installed |
| `GET /app` | no | The built-in web app page. **Open without a key** |
| `GET /app/` | no | Redirects (301) to `/app` |

`/api/copy` also accepts a legacy `dst_path` (a file-based Mempack under the server's Mempack
folder) instead of `dst_mempack_id`; that path is refused on a read-only server. Text and
instructions are limited to `MEMBOT_MAX_TEXT_LENGTH` (default 10,000 characters) on `pattern-i`
and `dispatch`.

### Heartbeat sync

| route | writes? | gate | what it does |
| --- | --- | --- | --- |
| `POST /api/sync` | **yes** | B, RO | Append browser-extension conversation records to a file |

Body: `exchanges` (list of objects), `machine` (a label; cleaned to letters, digits, `_`, `-`),
`session_id`. Appends one JSON line per exchange to `heartbeat_<machine>.jsonl` in the server's
cart folder. Returns `{"status":"ok","appended","file","file_size"}`. 403 on a read-only server.
Built for the companion browser extension; it writes a raw file, not a cart, and nothing is
searchable until that file is built into a cart. ⚠ These files grow without limit.

---

## Things that surprise people

**Writes are journaled; a plain mount is not.** Storing a passage, saving a cart, creating a cart
(through `/v1/cartridges` or `/api/mount` with `auto_create`), adding a draft, sealing, and
adding a note each append a record to the cart's journal: who, through which surface, when, and
what. Mounting is a read and leaves no record. *Why:* the journal is a record of changes, and a
log of every read would bury them.

**Credentials in stored text are replaced.** Text arriving through `/api/store`, cart creation,
notes, a new Mempack's briefing and instructions, and `pattern-i` is scanned for known credential
formats (API keys, tokens). A match is replaced with a fingerprint, so the sentence around it
survives as memory while the secret does not. If the scan itself fails, the write is refused
rather than stored unscanned. This matches known formats only; it is not a general privacy
filter, and it will not catch a password typed in plain words.

**Note filtering is on by default, and turning it off is announced.** `MEMBOT_NOTE_REDACT=off`
(that exact value; anything else leaves it on) stores note bodies as typed. When it is off, every
note reply says so, as does the status tool, so no one has to remember a setting to know.

**A sealed cart refuses changes, whoever asks.** Storing, saving and adding drafts are refused by
name, even on a `--writable` server. Notes are refused too unless the seal allowed
`notes_only`.

**A refused mount says so.** `/api/mount` answers 409 with the reason in both `result` and
`error`. The built-in app reads `error`, so a refusal shows up as a message rather than silence.
A cart that fails its integrity check, or has no manifest, is refused, not loaded with a warning.

**Not every refusal is an error code.** `/api/store` and `POST /v1/notes` answer 200 with
`"status":"ok"` and put a refusal in `result` (the read-only gate's refusal of a note is the
exception: 403). `/api/passage` and `/api/filter` answer 200 for
"nothing mounted". Read the message, or confirm with `/api/status`.

**Mount state lives in memory.** A restart, or 30 minutes idle, empties your seat. Mount again
before searching, and treat `search_status: "not_mounted"` as "mount and retry".

**Search results do not carry notes over HTTP.** Read them with `GET /v1/notes`.

**The server may hide source paths.** `source_path` in `/v1/search` is `null` unless the operator
set `MEMBOT_SOURCE_DISCLOSURE=path`; the reply's `source_disclosure` field says which setting is
in force, so you can tell "withheld" from "never stored".

---

## Check your server

**1. Is it up, and can it search?** (open without a key)

```bash
curl -s http://localhost:8000/v1/health
```

Expect `"status": "ok"` and `"engine_ready": true`. A 503 with `"degraded"` means the process is
running but cannot embed text, so searches will fail.

**2. Mount a cart and search it, with a key.** Use the same `session_id` on both calls, so the
search runs in the seat that did the mount.

```bash
curl -s -X POST http://localhost:8000/api/mount \
  -H "Authorization: Bearer <your-key>" -H "Content-Type: application/json" \
  -d '{"name": "<cart-name>", "session_id": "my-app"}'

curl -s -X POST http://localhost:8000/v1/search \
  -H "Authorization: Bearer <your-key>" -H "Content-Type: application/json" \
  -d '{"query": "what did we decide about backups", "top_k": 3, "session_id": "my-app"}'
```

Then check `search_status`. A 401 means the key is missing or wrong (the `reason` says which).
On Windows PowerShell, use `curl.exe` rather than `curl`, and put the JSON in a file passed with
`-d "@body.json"`, because PowerShell rewrites quotes inside arguments.

**3. Which build is answering?**

```bash
curl -s http://localhost:8000/v1/version -H "Authorization: Bearer <your-key>"
```

Compare `code_digest` with the build you think you deployed.

---

*See also:* [REFERENCE-tools.md](REFERENCE-tools.md) for the MCP tools,
[../SECURITY-DEFAULTS.md](../SECURITY-DEFAULTS.md) for what each security setting defaults to
and when it changed, and [../DOCKER.md](../DOCKER.md) for running the container.
