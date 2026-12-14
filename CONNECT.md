# Connecting an agent to Membot

**Reader: whoever is attaching an MCP client.** Four platforms, four different onboarding
stories, for one unchanged server. Every recipe below was run on 2026-12-06; where something is
**not** verified it says so rather than reading as advice.

> ⭐ **Why this file exists.** The server is the same in all four cases. The *attaching* is
> what differs, and it differs enough that each new platform costs an evening. Writing the
> recipes down is cheaper than rediscovering them, and it is the spec-by-example for the
> generalized launcher we keep circling.
>
> ⚠ **Generalize, not standardize.** Nothing here asks a platform to change. A standard needs
> other people to adopt it; a generalization only has to work.

---

## The two things that are the same everywhere

### 1 · Transport

```
--transport stdio          # the default; the client spawns the server and talks over pipes
--transport http --port N  # a listening server the client connects to
```

⓵ **stdio is better wherever it is available**, and the reasons are not stylistic:

| | stdio | http |
|---|---|---|
| listening socket | **none** | yes — ⚠ *loopback is not authentication*; any process on the machine can reach it |
| lifetime | dies with the client | runs until stopped — ⛔ a **writable** one left up is a standing write target |
| auth | not needed; there is nothing to reach | one shared key (`MEMBOT_API_KEY`) if set, on every route |

### 2 · Confinement — one env var, and it is not a filter

```
MEMBOT_CARTRIDGE_DIRS=<one folder holding only the carts this agent may touch>
```

⛔ It **REPLACES** the cartridge search path. It does not extend it. That buys two things:

1. `list_cartridges` shows one cart because there **is** one.
2. `is_trusted_directory` gates **loading** against the same list ⇒ the instance cannot be
   talked into opening a cart elsewhere — not by a crafted name, not by a relative path, not by
   an agent that read the tool docs and got creative.

⚠ **Set it before Python starts.** `cart_io` reads it **at import**; setting it later does
nothing and the instance comes up unconfined, looking identical from the client.

⛔ **Why confinement matters at all:** `--writable` is **server-wide**. A writable instance with
the default search path can write *every* cart on the machine.

✅ Verified 2026-12-06, both directions — the only test that means anything:

```
scoped   -> own cart True,  other agent's cart False, main carts False
default  -> main carts True  (nothing was broken for anyone else)
```

---

## Recipe 1 · Claude Code — stdio

Config lives in `.claude.json`, or use `claude mcp`. Pass the confinement through the env map if
the agent should be scoped; omit it for a full-access session.

✅ **Verified:** this is how the authoring session connects.

## Recipe 2 · Google Antigravity — http

⚠ **It found the server by itself.** No config was written: it connected to a Membot already
listening on loopback, and because `--writable` is server-wide it had write access to **every**
cart on that instance.

⇒ So the recipe is defensive rather than instructional: **run a separate confined instance on
its own port** and let it find that one.

```
MEMBOT_CARTRIDGE_DIRS=<testbed>/cartridges
python membot_server.py --transport http --port <PORT> --mount <cart> --writable
```

⛔ **One port per agent.** Two agents sharing a port share a cart, and attribution becomes
guesswork — which defeats the only reason to run them separately.
⚠ Start it for the experiment and stop it after. A writable HTTP instance left running is the
standing write target the first paragraph warns about.

✅ **Verified:** connects, reads, writes, persists across sessions.

## Recipe 3 · ChatGPT Codex — stdio

`~/.codex/config.toml`:

```toml
[mcp_servers.<name>]
command = '<absolute path to a launcher script>'
args = []
```

⭐ **Point `command` at a small launcher, not at Python directly.** The launcher sets
`MEMBOT_CARTRIDGE_DIRS` in its own process and then execs the server.

⚠ **Why a launcher instead of config env:** the bundled `[mcp_servers.node_repl]` block uses
**`env_vars = [...]`** — a list of variable *names*, which reads as pass-through from Codex's own
environment rather than a name→value map. ⛔ If that is right, setting the confinement there
would put it in Codex's environment, where it leaks into everything else Codex spawns.
⇒ A launcher **sidesteps the question**: we do not have to be right about `env_vars` semantics.

⛔⛔ **THE STDIO TRAP, and it is the one that wastes an evening: stdout IS the MCP channel.**
One stray line — a banner, a path, a "starting…" — lands mid-JSON-RPC and the client reports a
protocol error that looks nothing like its cause. ⇒ A launcher must print **nothing** to stdout.
Diagnostics go to stderr (`1>&2` in a `.cmd`). Membot's own logging already goes to stderr.

⇒ The launcher should also **refuse rather than start unconfined** if its cart or the server is
missing. An instance that silently fell back to the default search path looks identical from the
client and can write everything.

✅ **Verified:** starts on stdio, answers `initialize`, **0 non-JSON lines on stdout**, all
logging on stderr, and `find_cartridges()` under the launcher's env returns **exactly 1**.
⬜ **NOT verified: whether Codex sandboxes what it spawns.** Its config directory contains
sandbox machinery. If spawned servers are sandboxed, a launcher may not be able to reach another
drive at all. ⇒ That is an **access** question, not a confinement one, and the first run answers
it.

⚠ **There is nothing to fetch.** A "add an MCP server from a repository" marketplace flow wants
a *published* server; this is a local one, already on disk, and no public repository exists for
such a flow to find.

## Recipe 4 · Anything over REST — http

For clients that speak HTTP but not MCP, use the server's own `/v1` routes (search, notes,
cart creation) or `/api`, started with `--transport http`. Set `MEMBOT_API_KEY` and send it as
`Authorization: Bearer <key>` or `X-API-Key: <key>`; it covers every route.

⚠ The separate REST bridge (`membot_rest_bridge.py`) has **no authentication, and
`MEMBOT_API_KEY` does not give it any** (SECURITY-DEFAULTS.md). Keep it on loopback.

---

## First-run check, and the pass condition is not "it connected"

Ask the agent for `get_status`, then `list_cartridges`.

| what you see | what it means |
|---|---|
| **exactly the one cart** | ✅ working as designed |
| **more than one cart** | ⛔⛔ **stop.** The confinement did not apply — the env var was not set before `cart_io` was imported |
| cannot start / cannot see the drive | the platform's sandbox is the blocker ⇒ fall back to an http recipe on its own port |

⛔ **A check that only asks "did it connect?" passes in the one case that matters most**, which
is the unconfined one.

---

## What is deliberately not protected, in any recipe

- **Identity is CLAIMED, never verified.** The cart records who an agent *says* it is. For
  model-attribution experiments that is the point; it is not a security boundary.
- **Loopback is not authentication.** It is a reduction in exposure, not a gate.
- **Writable is writable.** The confinement is *where* an agent may write, not *whether*.
- ⚠ **A store is not a save.** `memory_store` lives in RAM until `save_cartridge`. As of
  2026-12-06 `mount_cartridge` and `unmount` copy a dirty view to a stamped rescue cart rather
  than discarding it, and say so in the reply — but read that line, because a capped or failed
  rescue reports `DISCARDED`.
- ⛔ **No blank create-cartridge tool is exposed, on purpose.** An agent that can mint carts can
  mint hundreds in an afternoon. Creating one stays a deliberate human act.
