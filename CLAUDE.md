# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

ThaiSook is a Thai-language RAG chatbot ("น้องสุขใจ") answering questions about Thai government social-welfare rights (กระทรวง พม.). It has two halves:

1. **Offline ingestion scripts** (repo root and `new/`) that turn source documents into `vectors.jsonl`.
2. **`rag/` FastAPI service** that loads `vectors.jsonl` into memory and serves hybrid-search + LLM chat, consumed by a LINE bot.

Code comments, prompts, and most docs are in Thai. There is no unit test suite, linter, or build step.

## Commands

All Python runs from the project venv (`.venv`, Python 3.13). Root deps: `requirements.txt`; service deps: `rag/requirements.txt`.

```bash
# Run the API (uvicorn on :10232 + ngrok tunnel, PIDs in /tmp/thaisook, log /tmp/rag_server.log)
./start.sh
./stop.sh

# Run the API alone for development
.venv/bin/python3 -m uvicorn rag.main:app --host 0.0.0.0 --port 10232 --reload

# End-to-end query tests against a RUNNING server (hits POST /chat on localhost:10232)
./run_tests.sh            # results saved to /tmp/thaisook_tests/<ID>.json
```

`run_tests.sh` is a list of `chat "<ID>" "<session>" "<query>" <mode>` calls grouped A–G (modes: `greet`, `no_ctx`, `rag`, `any`). Because `/chat` always returns `sources: []`, `rag` mode judges the answer text: not the no-context reply, has a `📄 อ่านเพิ่มเติม` block, the LLM didn't say the documents lack the info, and it passes readability checks (no `อปท.`/`ศพส.`, no markdown, ≤2 refs; >700 chars only warns). `any` passes on any 200. To run a single case, curl it directly:

```bash
curl -s -X POST localhost:10232/chat -H 'Content-Type: application/json' \
  -d '{"session_id":"t1","query":"เบี้ยยังชีพผู้สูงอายุได้เท่าไหร่"}'
```

Other endpoints: `POST /search` (retrieval only, no LLM), `GET/DELETE /sessions/{id}`, `GET /health`, `GET /doc/{short_id}` (redirect to PDF), static `/files/*` → `data/`. `/chat`, `/search` and `/sessions` require an `X-API-Key` header matching one of `API_KEYS` in `rag/.env` (503 when unset). Swagger (`/docs`, `/openapi.json`) is off unless `ENABLE_API_DOCS=true`. Never hardcode keys or tokens in code: read them from the environment.

## Ingestion pipelines

The live `vectors.jsonl` is a **merge of two sources** built by separate pipelines, then combined with `merge_index.py`:

```bash
.venv/bin/python3 new/extract.py && .venv/bin/python3 new/embed.py --overwrite   # manual → new/vectors.jsonl (~7 min CPU)
.venv/bin/python3 merge_index.py      # vectors_pdf.jsonl + new/vectors.jsonl → vectors.jsonl
./stop.sh && ./start.sh               # index is only loaded at startup
```

**PDF pipeline (root, elderly-rights PDFs/images in `data/`)** — Gemini via OpenRouter:
`convert.py` (`data/` → `output/**/*.txt` with YAML front-matter, page separators) → `cleanup_fences.py` → `chunk.py` (merge/split/overlap, LLM titles → `chunks.jsonl`; `--no-llm` to skip titles) → `embed.py -o vectors_pdf.jsonl`. These chunks carry `source_file` (path under `data/`), which drives the clickable reference links.

**Manual pipeline (`new/`, the พม. welfare-services manual `.txt` at repo root)**: `new/extract.py` → `new/chunks.jsonl` → `new/embed.py` (identical to root `embed.py`) → `new/vectors.jsonl`. Chunk IDs are `manual-<service>-<part>`; metadata has `service_id`, `title`, `department`, `page_range` but no `source_file` (no PDF exists, so refs show the service name without a link). Service headings in the OCR text are inconsistent (`###`, `**`, `6.2.`) and numbered sub-items use the same `X.Y` pattern, so `extract.py` picks the longest valid heading sequence (same → next minor → next major's `.1`) via DP rather than matching every numbered line; content after `ภาคผนวก` is dropped. Sections 1–6 are พม. departments, 7–9 are พอช., การเคหะ, ธนานุเคราะห์.

Chunk size matters: oversized chunks previously made the CPU reranker hang for minutes and overflowed the LLM context. Keep chunks bounded (`MAX_CHUNK_CHARS=2000`).

`*.bak*` vector files are previous index snapshots (gitignored).

## RAG service architecture (`rag/`)

- `config.py` — all tunables from `rag/.env` (gitignored; template `rag/.env.example`; LLM endpoint/model, `TOP_K_*`, `RRF_K`, `RERANK_THRESHOLD`, model names, `VECTORS_FILE` relative to `rag/`, `DATA_DIR`, `PDF_PUBLIC_BASE_URL`). Defaults in code differ from `.env` (e.g. threshold 0.3 vs 0.15) — check `.env` for real values.
- `retriever.py` — singleton `InMemoryIndex` loaded at startup. `hybrid_search`: BGE-M3 dense cosine (top 20) + BM25 (top 20) → RRF fusion (top 10) → `bge-reranker-v2-m3` CrossEncoder → drop below threshold → top 5. BM25 is rebuilt from chunk text at load time using pythainlp `newmm` segmentation (Thai has no spaces between words — whitespace splitting makes BM25 match nothing); the `sparse_vector` field in `vectors.jsonl` is unused. Zero-score BM25 hits are dropped before RRF. At load time, chunks whose `source_file` is listed in `rag/excluded_sources.txt` (`EXCLUDED_SOURCES_FILE`) are dropped: use it for outdated documents whose figures conflict with current regulations, instead of re-embedding. `run_tests.sh` category I checks the old figures stay out of answers.
- `chain.py` `run_chat` — flow: greeting regex → canned `_GREETING_REPLY` (no retrieval); otherwise rewrite query with LLM if session has history → retrieve → if no results pass threshold, return `_NO_CONTEXT_REPLY` → else LLM call (OpenAI-compatible `ChatOpenAI`, model `ptm-oss-120b`) with system prompt + history. Post-processing strips any LLM-written reference section and markdown (`_strip_markdown`), replaces bureaucratic abbreviations (`_plain_words`), then appends a `📄 อ่านเพิ่มเติม` block (`_select_refs` + `_format_ref_block`): at most `_MAX_REFS`=2 entries, later ones only if their rerank score is ≥0.3 and ≥60% of the top; PDFs use friendly names from `_DOC_DISPLAY_NAMES` and link to `/doc/<id>#page=N`; manual chunks show the service name without a link. No block is added when the answer says there's no info (`_NO_INFO_RE`). Returns `sources: []` deliberately so the old LINE bot doesn't render its own sources list. `run_chat` also returns structured fields (exposed on `/chat`): `answer_type` (greeting/no_context/no_info/rag), `summary` (first paragraph), `body`, `references[{title,page,url}]`, `suggestions` (parsed from the LLM's trailing `ถามต่อ: a | b | c` line, which is stripped from the answer).
- `memory.py` — in-process `SessionStore` keyed by `session_id`, trimmed to `MEMORY_MAX_TOKEN` (approx token count). Lost on restart.
- `main.py` — FastAPI app; on startup preloads the index, the embed model and reranker (~20 s), and builds a short-link registry (`sha1(rel_path)[:8]` → PDF/image under `data/`). `_short_id` is duplicated in `chain.py` and must match.
- `line_bot.py` — LINE Messaging API webhook `POST /line/webhook` (router included in `main.py`). Verifies `X-Line-Signature`, returns 200 immediately and handles events in `BackgroundTasks`; shows the loading animation, calls `run_chat` with session `line:<userId|groupId>`, renders a Flex bubble (summary / body / ref buttons, `tel:1300` button on no-info) plus Quick Reply from `suggestions`. Falls back to plain text if the Flex is rejected and to push if the reply token expired. "เริ่มใหม่" clears the session. Needs `LINE_CHANNEL_SECRET`, `LINE_CHANNEL_ACCESS_TOKEN`, `PUBLIC_BASE_URL` (https, used for doc links) in `rag/.env`; returns 503 without them.
- `line_richmenu.py` — `python -m rag.line_richmenu image --font-bold … --font-regular …` renders `rag/line_assets/richmenu.png` (needs a Thai TTF, e.g. Sarabun); `install` creates/uploads/sets it as default via the LINE API, deleting older menus with the same name. Buttons are defined in `BUTTONS`.
- `logger.py` — per-request JSONL to `rag/logs/rag_requests.jsonl` (gitignored; contains real user queries).

The system prompt targets elderly users on LINE: first line answers directly, one numbered list ≤5 items, optional `ติดต่อ:` line, ~8 lines max, plain words, plain text only (no markdown/tables), with one few-shot example; `run_tests.sh` greeting checks look for "น้องสุขใจ" in the answer.

## Deployment

Production path: host nginx (systemd, `/etc/nginx/sites-available/sansarnnews-ssl`, a shared server block for `203.185.144.41` with a Let's Encrypt IP certificate) includes `/etc/nginx/snippets/thaisook.conf` (source: `deploy/nginx-thaisook.conf`), which proxies `https://203.185.144.41/thaisook/` → `127.0.0.1:10232` with the prefix stripped. The LINE webhook is `https://203.185.144.41/thaisook/line/webhook` and `PUBLIC_BASE_URL` must match `https://203.185.144.41/thaisook`. `/doc/{id}` redirects relatively (`../files/...`) so it works both directly and under the prefix. Changing nginx needs sudo; run `nginx -t` before `systemctl reload nginx`, since other services share that file.

`start.sh` still also starts the ngrok tunnel (fixed free domain), which is now only a fallback. `cloudflared-thaisook.yml` and `dns/` are an alternative Cloudflare tunnel setup for `api.sookjai.com`.
