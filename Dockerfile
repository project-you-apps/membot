# Membot in a container: HTTP service, model inside the image, no network needed at run time.
# Andy Grossberg and Claude, Waving Cat Learning Systems, 2026-12-14.
#
# Build:   docker build -t membot:latest .
# Run:     see docker-compose.example.yml and DOCKER.md
#
# WHAT THIS IMAGE PROMISES, and what makes each promise true:
#   - Runs with NO outbound network. The embedding model is loaded once during the build,
#     which caches its weights AND the code it pulls from a second repo (trust_remote_code),
#     and the image sets HF_HUB_OFFLINE so nothing tries to reach the internet.
#   - A missing model is a STARTUP failure, never a first-search failure:
#     MEMBOT_WARM_EMBEDDER=required makes the server refuse to start (exit 6) if it cannot
#     load the model.
#   - Writable and listening on 0.0.0.0 inside the container, so it REFUSES to start
#     without MEMBOT_API_KEY, and that key guards every HTTP route (http_auth.py), not
#     only MCP tool calls.
#   - Everything it writes goes under /data, in three volumes: cartridges, runtime files,
#     and the import folder another service fills.

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/membot/hf \
    HF_HUB_CACHE=/opt/membot/hf/hub \
    SENTENCE_TRANSFORMERS_HOME=/opt/membot/hf

WORKDIR /opt/membot/app

# The CPU build of PyTorch, first: the default wheel bundles CUDA and is several GB larger,
# none of which a CPU container can use. Then everything else, held to the TESTED versions
# by constraints-docker.txt (it says why).
COPY requirements.txt constraints-docker.txt ./
# --no-compile: two builds on 2026-12-14 failed with "bad marshal data" in DIFFERENT modules
# (torch, then packaging) with plenty of disk free, i.e. the compiled .pyc files pip writes
# were being corrupted. Without them Python reads the .py source, and PYTHONDONTWRITEBYTECODE
# (above) stops it writing new ones. Costs a little import time; the model load dwarfs it.
RUN pip install --no-compile --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 \
 && pip install --no-compile -r requirements.txt -c constraints-docker.txt \
 && python -c "import importlib.metadata as m; print('fastmcp', m.version('fastmcp'), '| torch', m.version('torch'))"

# Load the model once, during the build. A real load, not a download: nomic-embed-text
# fetches its model code from nomic-ai/nomic-bert-2048, and only loading it caches that.
RUN python -c "from sentence_transformers import SentenceTransformer as S; \
m = S('nomic-ai/nomic-embed-text-v1.5', trust_remote_code=True); \
v = m.encode('search_query: build check'); \
assert v.shape == (768,), v.shape; print('model baked:', v.shape)"

COPY . .

RUN useradd --system --uid 10001 --home-dir /opt/membot membot \
 && mkdir -p /data/cartridges /data/runtime /data/import \
 && chown -R membot:membot /data \
 && chmod -R a+rX /opt/membot

# ⛔ MEMBOT_SEAL_KEY_FILE is set so that NO signing key is ever generated inside the
#   container: one made there would vanish when the container is recreated, and every later
#   seal would be signed by a different key. With no secret mounted, sealing is refused by
#   name and verifying still works. See DOCKER.md, "Sealing".
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    MEMBOT_EMBED_BACKEND=st \
    MEMBOT_WARM_EMBEDDER=required \
    MEMBOT_CARTRIDGE_DIRS=/data/cartridges \
    MEMBOT_DATA_DIR=/data/runtime \
    MEMBOT_IMPORT_DIR=/data/import \
    MEMBOT_SEAL_KEY_FILE=/run/secrets/membot_seal_key

USER membot
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/health', timeout=4)" || exit 1

CMD ["python", "membot_server.py", "--transport", "http", "--host", "0.0.0.0", "--port", "8000", "--writable"]
