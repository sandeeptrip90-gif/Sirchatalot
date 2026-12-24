# SirChatalot

A Telegram bot that proves you don't need a body to have a personality.

The bot talks to any **OpenAI-compatible** chat API — OpenAI, OpenRouter, local models
(Ollama, vLLM), or Anthropic / YandexGPT via their OpenAI-compatible endpoints. You can
configure several models at once, switch between them from the chat with `/model`, and
define a fallback chain that is tried automatically when the primary model errors out.

## Features

* **Multiple models** — per-user runtime switching (`/model`) and an optional fallback chain.
* **Agentic tool use** — the model can generate images, search the web, open URLs,
  search and read your uploaded documents, across several tool-calling iterations per
  turn — with live status updates in the chat ("🔍 Searching the web…"), deduplication
  of repeated calls, and an optional per-turn token budget. Tool results from older
  turns are automatically shrunk in history to save tokens.
* **MCP servers** — declare [Model Context Protocol](https://modelcontextprotocol.io)
  servers (stdio or streamable-http) and their tools become available to the model.
* **Per-user tool control** — `/tools` lets every user enable/disable individual
  built-in tools and whole MCP servers.
* **User memory** — the model saves lasting facts about the user; they are injected
  into the system prompt. Users view and delete them with `/memory`.
* **Smart history compaction** — older history is folded into an incrementally updated
  rolling summary; recent turns stay verbatim.
* **Documents / agentic RAG** — send PDF, DOCX, PPTX, TXT and similar files; originals
  are kept in MongoDB GridFS, chunks + embeddings in MongoDB, retrieved with Atlas
  Vector Search (automatic cosine fallback) and searched by the model when answering.
* **Vision** — send photos to vision-capable models.
* **Voice/video messages** — Whisper (or compatible) transcription, with an optional
  transcript-only mode. Requires [ffmpeg](https://ffmpeg.org/).
* **Image generation** — `/imagine` or just ask the bot; OpenAI images API or
  OpenRouter chat-based image models.
* **Payment Screenshot** — the dashboard's Payment Screenshot card generates
  realistic UPI receipt snapshots (Google Pay dark/light and Slice) and sends
  them to Telegram: preview/download, single send, batch, continuous loop, stop,
  status and full configuration (receiver, UPI, payer, amount range/fixed,
  presets, UTR, date/time, delay, realism and target chat). Requires
  `playwright` + Chromium (`python -m playwright install chromium`).
* **Web search** — Google CSE, SearXNG, Tavily, Brave or keyless DuckDuckGo; page opening via the Jina
  Reader or fully local extraction (trafilatura), both LLM-friendly markdown.
* **Proper Telegram formatting** — model markdown is converted to valid MarkdownV2
  (code blocks, lists, quotes) with a plain-text fallback; the "typing…" indicator
  stays alive while generating.
* **`/retry` and `/undo`**, styles (`/style`), whitelisting via access codes, banlist,
  per-user rate limits, usage statistics with cost estimates.
* **Per-kind HTTP proxies** — separate proxies for Telegram, LLM calls, web search
  and page opening.

## Commands

The available-commands list is sent to admins only (the configured
`admin_id`/`admin_ids`, the master owner and group owners): regular users
receive no command list from `/help` or `/start`, and the Telegram `/` menu
itself is scoped to admins. Admins see exactly these three commands:

| Command | Description |
|---|---|
| `/start` | Start the conversation |
| `/help` | Show help |
| `/websearch <query>` | Search the web |

Normal users interact primarily through natural-language messages. The
following chat commands remain available to authorized users but are not
advertised in the Telegram menu; management and configuration live in the
dashboard:

| Command | Description |
|---|---|
| `/retry` | Regenerate the answer to your last message |
| `/undo` | Remove the last exchange from the history |
| `/delete` | Delete the whole chat history |
| `/model` | Choose the AI model (per user) |
| `/style` | Choose a bot personality |
| `/tools` | Enable/disable AI tools and MCP servers (per user) |
| `/memory` | View and delete what the bot remembers about you |
| `/imagine <prompt>` | Generate an image |
| `/listfiles`, `/deletefiles` | Manage your uploaded documents |
| `/statistics` | Usage statistics and approximate cost |
| `/limit` | Check your rate limit |

The three-command menu is registered in Telegram automatically at startup,
scoped to each configured admin's chat; everyone else's default menu is empty.

## Web Control Center

`python main.py` starts **one process**: the Telegram long-polling bot and an
aiohttp server on the same port (`PORT` on Render, otherwise
`SIRCHATALOT_HEALTH_PORT`, default 8090), bound to `0.0.0.0`. It serves:

- `/` — the unified, single-file control center (`web/dashboard.html`, inline CSS/JS): overview, AI Studio (chat + broadcast composer), audience, knowledge/RAG, behaviour, automation and settings all in one page;
- `/telegram.html` and `/behaviour.html` — legacy deep links that redirect into the matching dashboard section;
- `/api/*` — JSON endpoints backed by the existing services;
- `/health` — 200 only when MongoDB answers ping, otherwise 503.

The Telegram token, admins and default model are edited in the dashboard's
**Settings** section (or via `/telegram.html`, which opens it). The token is
persisted with MongoDB dashboard settings, never returned by the API, and a
token change restarts polling to apply it.
`MONGODB_URI` remains required to connect to MongoDB; a token already saved in
MongoDB can be used without `TELEGRAM_TOKEN` in the local environment file.

Open `http://<host>:<port>/` — the dashboard opens directly with **no token or
login form**. Every `/api/*` route is likewise open, so expose the port only on
a trusted network or behind your own authenticated reverse proxy.

The dashboard's 18 sections cover overview, AI chat, users, models, RAG, personality, groups,
memory, tools/MCP, web search, image/audio, Telegram settings, rate limits,
statistics/logs, files/commands, access control and system settings. The chat
panel is an **administrator-only test session** (user id `0`) that uses the same
ChatManager but never writes into a Telegram conversation. Model switching,
personality edits, RAG upload/search/reindex, memory, tool toggles, access
lists, rate limits and settings all call real backend operations; settings are
persisted in MongoDB so they survive restarts. Uploaded originals live in
GridFS — the bot does not require a persistent local disk.

> Note: feature toggles rebuild the service graph in-process (no Telegram
> reconnect). RAG settings such as chunk size are applied at runtime and to
> subsequent reindexing; already-embedded chunks keep their original vectors
> until you press **Rebuild index**.

## Getting started

1. Create a bot with [BotFather](https://t.me/botfather) and get the token.
2. Create a MongoDB Atlas cluster (the free M0 tier is enough) and a database user.
3. Clone the repository and install dependencies: `pip install -r requirements.txt`
   (plus `ffmpeg` for voice support).
4. Copy `.env.example` to `.env` and set `MONGODB_URI` / `MONGODB_DATABASE` (see below).
   Never commit the filled-in `.env`.
5. Copy `config.yaml.example` to `./data/config.yaml` and fill in your LLM keys.
6. Validate the config: `python3 -m sirchatalot.config ./data/config.yaml`
7. Run `python3 main.py`, or use Docker: `docker compose up -d --build`.

## Configuration

Everything is configured by a single YAML file: `./data/config.yaml`
(`config.yaml.example` is a fully commented template; the path can be overridden
with the `SIRCHATALOT_CONFIG` environment variable). Unknown keys are rejected at
startup with a clear error, so typos can't silently disable features.

**Optional sections** — `rate_limit`, `image_generation`, `audio`, `web`, `files`,
`memory` — enable a feature by their presence: remove the section to disable it.

### MongoDB Atlas (required)

All persistent state is in MongoDB; the Telegram bot and its config file are the
only things that need local disk. Configuration comes from environment variables
(`.env` for local runs, service environment variables on Render):

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `MONGODB_URI` | yes | — | Atlas connection string with the user's password |
| `MONGODB_DATABASE` | no | `sirchatalot` | Dedicated database for the bot's collections |
| `MONGODB_COLLECTION_PREFIX` | no | `sirchatalot_` | Prefix on every collection/GridFS bucket, so unrelated collections in the same cluster are untouched |
| `MONGODB_VECTOR_SEARCH` | no | `auto` | `auto` = use Atlas Vector Search if available, else cosine fallback; `on` = require it; `off` = always cosine |
| `MONGODB_VECTOR_INDEX` | no | `sirchatalot_vector_index` | Name of the Atlas Vector Search index on `sirchatalot_rag_chunks` |
| `MONGODB_SERVER_SELECTION_TIMEOUT_MS` | no | `10000` | Startup connection/ping timeout |
| `SIRCHATALOT_HEALTH_PORT` / `PORT` | no | `8090` | Port for the HTTP dashboard, `/api/*` and `/health` |
| `SIRCHATALOT_HEALTH_HOST` | no | `0.0.0.0` | Bind host for that port |
| Dashboard login | — | none | The control center opens directly; protect the port with your network/proxy |

Startup pings MongoDB and creates indexes; shutdown closes the single shared
`AsyncMongoClient`. Failures are logged without connection details and Telegram
users only see a generic error. Data is isolated by the Telegram user id on every
query; uploaded documents, chunks, memories and conversations of one user cannot
be read or deleted by another (the `common` owner is intentionally shared).

Optional Atlas Vector Search index on `sirchatalot_rag_chunks` (change the
database name to match `MONGODB_DATABASE`):

```json
{
  "fields": [{
    "type": "vector", "path": "embedding",
    "numDimensions": 1536, "similarity": "cosine"
  }, {
    "type": "filter", "path": "owner"
  }],
  "name": "sirchatalot_vector_index", "type": "vectorSearch"
}
```

`numDimensions` must match the embedding model: 1536 for `text-embedding-3-small`
(the default), 384 for the `local` ONNX MiniLM provider. Without this index the
bot automatically uses application-side cosine similarity instead.

### Media storage (optional, S3-compatible)

Dashboard → System Settings → Media storage accepts any S3-compatible API
(Filebase `https://s3.filebase.io`, AWS S3, MinIO, R2): endpoint, region
(`auto` for Filebase), bucket, Access Key ID and Secret Access Key. Requests
are AWS SigV4-signed; the secret is stored encrypted in MongoDB and never
returned by the API. **TEST CONNECTION** verifies credentials, creates the
bucket if missing, and runs a put/get/delete round-trip. Once saved, media
bytes are stored in the bucket as the primary copy: uploaded documents
(registry keeps an `s3:bucket/key` blob reference), chat photos (history
keeps an `s3://` reference, expanded inline only for the model call), and the
profile photo. MongoDB then holds only registries, chunks, history text and
the media index — objects uploaded before storage was configured stay in
MongoDB/GridFS and remain readable.

Every received medium is registered in the `media_index` collection with its
Telegram identifiers (`file_id`, `file_unique_id`, `file_type`, `file_size`,
`user_id`) and one `locations` entry per concrete copy (`mongodb` GridFS /
chat history, or `filebase` with bucket + key), so it is always visible which
copy lives where: `GET /api/storage/media?user_id=<id>`.

### telegram (required)

```yaml
telegram:
  token: "0000000000:xxxx"          # BotFather token
  access_codes: [somecode]          # remove/empty = the bot is open to everyone
  banlist_enabled: false            # ban users listed in the MongoDB banlist
  reply_to_message: false           # reply directly to the user's message
  # admin_id: 123456789             # gets error notifications (throttled)
```

If `access_codes` is set, the bot answers only whitelisted users; sending a code
whitelists the sender (stored in MongoDB). Legacy `./data/whitelist.txt` and
`./data/banlist.txt` files are imported once if present.

Connectivity is configured under `telegram.network`. The defaults are tuned for a
proxied, unstable link (python-telegram-bot's own defaults — 5 second timeouts and
a single `getUpdates` connection with a 1 second pool timeout — produce endless
`TimedOut` / `Pool timeout` errors behind a proxy), so override only if you need to:

```yaml
telegram:
  network:
    connect_timeout: 20       # seconds
    read_timeout: 30
    write_timeout: 30
    pool_timeout: 20
    connection_pool_size: 256
    get_updates_pool_size: 8  # separate pool for long polling
    poll_interval: 1.0        # pause between getUpdates calls
    poll_timeout: 30          # long polling timeout
    heartbeat_seconds: 60     # API ping + heartbeat file for the healthcheck
    watchdog_seconds: 900     # reconnect after this long without the API (0 = off)
```

How the bot survives a flaky link:

- the initial connection is retried forever, so starting with the proxy down is fine;
- polling errors are retried by python-telegram-bot itself;
- every `heartbeat_seconds` the bot pings the Bot API and writes `./data/heartbeat`;
- after `watchdog_seconds` without a reachable API it rebuilds the connection from
  scratch (new HTTP clients), and if polling dies outright the process restarts it
  with a 5 → 120 second backoff.

### models, default_model, fallback_chain (required)

Any OpenAI-compatible endpoint works. Each entry:

```yaml
models:
  - name: gpt-4o-mini        # display name for /model — must be unique
    model: gpt-4o-mini       # model id sent to the API
    api_key: "sk-..."
    base_url: null           # null = api.openai.com; e.g. https://openrouter.ai/api/v1,
                             # http://localhost:11434/v1 (Ollama), ...
    prompt_price: 0.15       # USD per 1M tokens, used for /statistics only
    completion_price: 0.6
    max_history_tokens: 16000  # history budget before compaction/trimming
    temperature: 0.7
    vision: true             # the model accepts images
    tools: true              # the model supports tool calling
    timeout_seconds: 120
    proxy: null              # overrides proxies.llm for this model

default_model: gpt-4o-mini
fallback_chain: [claude-sonnet]  # tried in order on timeouts/rate limits/5xx;
                                 # 4xx errors (bad key, bad request) do not fall back
```

Users switch models with `/model`; the choice is stored per user. When the selected
model lacks `vision` or `tools`, the history is adapted automatically on send
(images become placeholders, tool messages are flattened to text) — nothing is lost
in the stored history. If a model is removed from the config, users who had it
selected silently revert to `default_model`.

### chat

```yaml
chat:
  # Persona and response style are managed in the dashboard and stored in MongoDB.
  summarize_too_long: true    # true = rolling-summary compaction, false = plain trimming
  compact_threshold: 0.75     # compact when history exceeds this fraction of
                              # the model's max_history_tokens
  keep_recent_messages: 8     # how many recent messages stay verbatim
  moderation: false           # OpenAI moderation API on user messages
                              # (requires the default model to be api.openai.com)
  image_size: 512             # long side for downscaling incoming photos
  end_user_id: true           # pass a hashed user id to the API (abuse tracing)
  # max_session_length: 15    # warn the user when the session gets this long
```

How compaction works: when the history exceeds `compact_threshold` of the model's
`max_history_tokens`, everything except the last `keep_recent_messages` messages is
summarized into a single rolling-summary message kept right after the system prompt.
On the next compaction the previous summary is fed back to the model and *updated*,
so long-lived facts survive. Tool call/result pairs are never split.

### styles

Response styles for `/style` are created and edited in Bot Behaviour → Runtime
and stored in MongoDB. Legacy YAML prompt and style values are ignored at runtime;
configure active identity and response style in the dashboard.

### memory (optional)

```yaml
memory:
  max_items: 30    # per user; oldest entries are evicted beyond this
```

Gives the model a `save_memory` tool and injects saved facts into the system prompt.
Users manage their memory with `/memory` (delete one / clear all).

### rate_limit (optional)

```yaml
rate_limit:
  window_seconds: 3600
  general_limit: 100        # messages per window; remove = unlimited
  user_overrides:           # per-user overrides, 0 = unlimited
    123456789: 500
```

Sliding window, exactly `general_limit` messages allowed per window.
`/statistics`, `/delete` and `/limit` don't consume the limit.

### image_generation (optional)

```yaml
image_generation:
  api_key: "sk-..."
  base_url: null
  model: dall-e-3
  api: images               # images | chat (see below)
  base_price: 0.04          # USD per image, for /statistics
  size: 1024x1024
  style: vivid              # dall-e only
  quality: standard         # dall-e only
  rate_limit: {count: 16, window_seconds: 3600}   # per user, optional
```

Two API modes:

* `api: images` — the OpenAI images endpoint (`/v1/images/generations`): OpenAI
  DALL-E / gpt-image-1, xAI, Together and other providers that implement it.
* `api: chat` — image generation through chat completions with modalities. This is
  how **OpenRouter** serves image models. The bot requests image+text output (so it
  can show the model's caption) and automatically retries with image-only for models
  that don't support the combination (e.g. FLUX variants):

  ```yaml
  image_generation:
    api: chat
    model: google/gemini-2.5-flash-image
    base_url: https://openrouter.ai/api/v1
    api_key: "sk-or-..."
  ```

`/imagine` prompt flags:
* images mode (DALL-E): `--natural`/`--vivid`, `--sd`/`--hd`,
  `--horizontal`/`--vertical`, `--revision` (show the revised prompt).
* chat mode (OpenRouter): `--ratio 16:9` (aspect ratio: 1:1, 16:9, 9:16, 4:3,
  3:4, 3:2, 2:3, 4:5, 5:4, 21:9, 9:21), `--res 512|1K|2K|4K`, and the
  `--horizontal`/`--vertical`/`--square` shortcuts. These map to OpenRouter's
  `image_config`; if a model rejects it the bot retries without it. Support
  depends on the model.

The model can also generate images by itself via the `generate_image` tool.

### audio (optional)

```yaml
audio:
  api_key: "sk-..."
  base_url: null
  model: whisper-1
  api: transcriptions       # transcriptions | chat (see below)
  price_per_minute: 0.006
  format: mp3               # what to convert Telegram audio into (needs ffmpeg);
                            # chat mode requires wav or mp3
  transcribe_only: false    # true = reply with the transcript, don't answer
```

Two API modes, mirroring image generation:

* `api: transcriptions` — the OpenAI audio endpoint (`/v1/audio/transcriptions`):
  Whisper, gpt-4o-transcribe or any compatible provider.
* `api: chat` — transcription by a multimodal model via chat completions with
  `input_audio`. This is the way to do it on **OpenRouter**:

  ```yaml
  audio:
    api: chat
    model: google/gemini-2.5-flash
    base_url: https://openrouter.ai/api/v1
    api_key: "sk-or-..."
    format: mp3
  ```

### web (optional)

```yaml
web:
  search:                   # remove to disable the web_search tool
    provider: searxng       # google | searxng | tavily | brave
    url: http://localhost:8080   # searxng: instance base URL
    # api_key: "..."        # google / tavily / brave
    # cse_id: "..."         # google only
    results: 5
  url_open:                 # remove to disable the url_opener tool
    enabled: true
    summarize: false        # summarize page content before giving it to the model
    trim_length: 3000       # max characters of page content
    via_jina: true          # fetch pages through r.jina.ai (clean markdown)
    # jina_api_key: "jina_..."  # optional, higher rate limits
```

Provider requirements: `google` — `api_key` + `cse_id`; `searxng` — `url` (your
instance, JSON API must be enabled); `tavily`/`brave` — `api_key`.

Page opening: with `via_jina: true` pages are fetched through the
[Jina Reader](https://jina.ai/reader) and arrive as clean markdown; on any Jina
failure the bot falls back to a direct fetch. With `via_jina: false` everything is
local: the page is downloaded directly and the main content is extracted with
trafilatura (markdown, boilerplate stripped). Direct fetches are SSRF-guarded:
http/https only, private/loopback/link-local addresses are rejected at DNS
resolution time, response size is capped.

### files — documents / RAG (optional)

```yaml
files:
  embeddings:
    provider: openai          # openai | local
    api_key: "sk-..."
    base_url: null
    model: text-embedding-3-small
  max_file_size_mb: 20      # Telegram bots can't download files over 20 MB anyway
  chunk_size: 600           # characters per chunk
  overlap_percent: 0.1
  max_distance: 1.0         # drop search hits farther than this
  search_results: 4
```

Send a document (PDF, DOCX, DOC, PPTX, PPT, TXT, MD, CSV, LOG) and the original is
stored in GridFS, the text is chunked and stored with its vector in MongoDB; the
bot gets a `semantic_search` tool and a list of available files in its system
prompt. Common documents already in GridFS (owner `common`) are ingested at
startup; files placed in `./data/files/common/` are uploaded and ingested once as
a bootstrap. `/listfiles` shows your files, `/deletefiles` deletes them one by one
or all at once (originals, vectors and registry).

`provider: local` computes embeddings on the bot's machine with the ONNX
MiniLM model from ChromaDB's embedding functions — no API calls at all (the
model, ~80 MB, is downloaded on first use). ChromaDB is not used for storage.

The configured embeddings identity (provider/model/base_url) is tracked in the
database: when it changes, the bot drops the embeddings on the next start and
re-embeds every registered file from its GridFS original (legacy local files are
a fallback; a file whose source is gone is dropped from the registry). Depending
on the number of documents this can take a while on startup.

### mcp_servers (optional)

```yaml
mcp_servers:
  - name: filesystem                 # unique identifier, shown in /tools
    command: npx                     # stdio transport
    args: ["-y", "@modelcontextprotocol/server-filesystem", "/data/shared"]
    env: {}
    timeout_seconds: 30
  - name: remote-search
    url: https://example.com/mcp     # streamable-http transport
    headers: {Authorization: "Bearer xxx"}
```

Each server needs exactly one of `command` (stdio) or `url` (streamable-http).
Servers are connected at startup; their tools are exposed to the model as
`mcp__<server>__<tool>`. A server that fails to connect is skipped with a log
line — the bot still starts. Users can switch whole servers on/off with `/tools`.

### proxies (optional)

```yaml
proxies:                    # http://user:pass@host:port; all optional
  telegram: null            # Telegram Bot API traffic
  llm: null                 # all OpenAI-compatible calls (chat, images, audio,
                            # embeddings); models[].proxy overrides per model
  search: null              # web search providers
  jina: null                # page opening (Jina Reader and the direct fallback)
```

### agent and logging

```yaml
agent:
  max_iterations: 5           # max tool-calling rounds per turn
  # max_turn_tokens: 30000    # token budget per turn; exceeded -> forced final answer
  tool_result_keep_chars: 300 # truncate older turns' tool results in history (0 = off)

logging:
  level: WARNING            # DEBUG | INFO | WARNING | ERROR | CRITICAL
  log_chats: false          # save chat dumps to GridFS (owner "chatlogs") on /delete
```

## Data and state

MongoDB holds all permanent state: `users`, `chat_history`, `stats`,
`rate_events`, `files`, `memories`, `meta`, `settings`, `rag_documents` and
`rag_chunks` collections (all prefixed with `MONGODB_COLLECTION_PREFIX`), plus
uploaded originals in a dedicated GridFS bucket. Every query for user data is
scoped to the Telegram user id; no permanent data is kept in SQLite, ChromaDB or
local folders. Logs rotate daily in `./logs`.

### Migrating from SQLite / ChromaDB / local files

The migration is optional and idempotent — rerunning it never duplicates data,
and it never deletes the originals:

```
python3 -m sirchatalot.migrate_to_mongodb \
  --sqlite ./data/db.sqlite3 \
  --chromadb ./data/files/chromadb \
  --files-dir ./data/files
```

It copies users, history, memories, statistics, rate events, the file registry,
meta and whitelist/banlist files, imports ChromaDB chunks with their vectors, and
uploads legacy documents from `./data/files/<user>/` into GridFS. Existing Atlas
data in other collections is not touched. The script requires `MONGODB_URI` and
works best with the same `config.yaml` used by the bot (so missing vectors can be
recomputed with the configured embeddings model).

> Upgrading from the old (INI/pickle) version: those files are still ignored;
> create `data/config.yaml` from the example.

## Deploying on Render Free

1. Create a **Background Worker** from this repository (or a Docker image); the
   disk is ephemeral, which is fine because only `config.yaml`/`.env` are local.
2. Set `MONGODB_URI` (Atlas connection string), `MONGODB_DATABASE` and the rest of
   the MongoDB variables from the table above as environment variables. Never put
   the Atlas password in the repository.
3. Put the YAML config in `./data/config.yaml` (mount/copy it at deploy time) and
   set `SIRCHATALOT_CONFIG` if it lives elsewhere.
4. If the service type exposes an HTTP health check, set `SIRCHATALOT_HEALTH_PORT`
   (Render sets `PORT`) and point it at `/health`: the endpoint returns 200 only
   when MongoDB answers ping, otherwise 503 with no internal details.
5. Sleep/wake and redeploys keep conversations, documents, embeddings and memory,
   because none of them are stored on the local filesystem. On wake the bot
   reconnects, pings MongoDB and reindexes only if the embeddings model changed.

## Docker

Run the published image ([`sazonovanton/sirchatalot`](https://hub.docker.com/r/sazonovanton/sirchatalot)):

```
docker compose up -d
```

Or build from source:

```
docker compose -f docker-compose.build.yml up -d --build
```

Both compose files read MongoDB variables from `.env` (Compose interpolates it),
mount `./data` (config and optional bootstrap files) and `./logs`. Permanent data
is in MongoDB, not in the mounted folder. The
image includes ffmpeg (voice) and catdoc (legacy `.doc`/`.ppt` conversion); for
npx-based stdio MCP servers uncomment the nodejs block in the Dockerfile and
build your own image.

### Healthcheck

The image runs `healthcheck.py` every minute as a container check (and, when
`SIRCHATALOT_HEALTH_PORT`/`PORT` is set, a HTTP `/health` endpoint that also verifies
MongoDB): the container is healthy while the
heartbeat file is fresh **and** the Bot API was reachable within
`SIRCHATALOT_HEARTBEAT_MAX_AGE` (default 300 s; keep it a few times
`telegram.network.heartbeat_seconds`). Check it with `docker ps` or:

```
docker inspect --format '{{json .State.Health}}' SirChatalot
```

Docker only *reports* unhealthy containers. To have one restarted automatically,
uncomment the `autoheal=true` label and the `autoheal` service in
`docker-compose.yml`.

## Development

Run the test suite (no network, API keys or MongoDB needed — the real database
code runs against an in-memory async MongoDB double):

```
pip install -r requirements-dev.txt
python -m pytest
```

To additionally test against a real Atlas cluster:

```
set SIRCHATALOT_MONGODB_INTEGRATION=1
set MONGODB_URI=mongodb+srv://USER:PASSWORD@cluster0.example.mongodb.net/
python -m pytest tests/test_mongodb.py
```

The live test creates a temporary database with a random name and drops it at
the end; it never uses or modifies the bot's configured collections.

Live smoke checklist after changes: `/start`, a text message, `/model` switch +
another message, `/retry`, `/undo`, `/style`, a photo with a caption, a voice note,
`/imagine a cat`, send a PDF → `/listfiles` → ask a question about it →
`/deletefiles`, `/memory`, `/tools` toggle, `/statistics`, `/limit`, `/delete`.
For the fallback chain, point the first model at an invalid `base_url` and watch
the logs.

## Warnings

* The bot is not designed for group chats: state is kept per user, not per chat.
* Moderation (`chat.moderation`) uses the OpenAI moderation API and silently
  degrades to "pass" if the default model is not served by api.openai.com
  (a warning is logged at startup).
* MCP tools run with the bot's privileges — only add servers you trust, and
  remember users can invoke them through the model.

## License

Licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Acknowledgements

* [python-telegram-bot](https://github.com/python-telegram-bot/python-telegram-bot)
* [ChromaDB](https://www.trychroma.com/), [trafilatura](https://trafilatura.readthedocs.io/),
  [telegramify-markdown](https://github.com/sudoskys/telegramify-markdown)
