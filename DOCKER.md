# Running Membot in Docker

The image runs Membot as an HTTP service beside your own application, on a private network,
with no internet access at run time. Andy Grossberg and Claude, Waving Cat Learning Systems.

## What the image guarantees, and why

| Guarantee | Why it holds |
| --- | --- |
| Works with no outbound network | The embedding model is loaded once **during the build**, so its weights and the code it pulls from a second repository are both inside the image. `HF_HUB_OFFLINE=1` stops anything from trying the internet. |
| A missing model stops it **at startup**, not at the first search | `MEMBOT_WARM_EMBEDDER=required`: the server loads the model before it listens, and exits (code 6) with the reason if it cannot. |
| The first search is as fast as the rest | Same setting: the model is already loaded when the first request arrives. |
| It will not run writable without a key | It is writable and listens on all interfaces inside the container, so it refuses to start without `MEMBOT_API_KEY`. |
| The key guards every route | `/mcp`, `/api` and `/v1` all require it. Open without it: `/v1/health`, the viewer page `/app`, a published script, and CORS preflights. See README, "Security posture". |
| Everything it writes is under `/data` | Three volumes, below. The code in the image is never written to. |

## Build

Build from a clean copy of the repository, not from a working folder that holds local
cartridges or logs. `.dockerignore` excludes those as a second line of defense.

```bash
git clone https://github.com/project-you-apps/membot.git && cd membot
docker build -t membot:latest .
```

The build downloads the CPU build of PyTorch and the embedding model, so it needs network
access once. The finished image needs none.

## Run

`docker-compose.example.yml` shows Membot beside your application on a network with no route to
the internet. Copy it, replace `your-app`, and start it with:

```bash
MEMBOT_API_KEY=<a long random secret> MEMBOT_PRINCIPAL="<the person accountable>" docker compose up -d
```

Your application reaches Membot at `http://membot:8000` and sends the key on every call, as
`Authorization: Bearer <key>` or `X-API-Key: <key>`. Do not publish the port to the host.

## Volumes

| Path | Holds | Setting |
| --- | --- | --- |
| `/data/cartridges` | the cartridges, their retained drafts, and the cart registry | `MEMBOT_CARTRIDGE_DIRS` |
| `/data/runtime` | logs and other runtime files | `MEMBOT_DATA_DIR` |
| `/data/import` | files your application collects for Membot to read. Mount it read-only on Membot's side | `MEMBOT_IMPORT_DIR` |

The import folder is how documents get in: your application writes a file there, and calls
`POST /v1/cartridges` or `POST /v1/cartridges/{name}/documents` naming it. **Name it relative to
the import folder** (`report.pdf`, `2026-Q3/report.pdf`): the two containers see the same folder
under different paths, and a relative name means the same file to both. Membot reads files only
from that folder, and records a hash of each one in the draft it makes. See README, "Creating
carts from an agent".

Accepted file types: `.txt`, `.md`, `.pdf`, `.docx`, `.csv`, `.xlsx`, up to 20 MB each. Images,
including screenshots, are not accepted as files yet; send a description of one as text.

## Settings

| Setting | Default in the image | Meaning |
| --- | --- | --- |
| `MEMBOT_API_KEY` | none: **you must set it** | the shared key for every route |
| `MEMBOT_ALLOW_CREATE` | off | `1` lets callers create carts |
| `MEMBOT_PRINCIPAL` | none | the person accountable for created carts. Creation needs it |
| `MEMBOT_WARM_EMBEDDER` | `required` | leave as is: it is what makes a missing model a startup failure |
| `HF_HUB_OFFLINE` | `1` | leave as is: the image never fetches anything |

## Checking it

```bash
docker compose ps                                  # membot should become "healthy"
docker compose logs membot | grep -E "warmed|HTTP auth"
```

The log should say the model was warmed at startup, and that every route requires the key.
From your application's container, a call without the key should get `401` and one with it
should not.
