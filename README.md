# Second Brain RAG

A local, zero-cost RAG agent over my exported Claude conversation history. Ask it
"what did I explore about n8n in May?" and get an answer cited with conversation
title and date.

Everything runs on my own machine. No paid APIs, no subscriptions.

## Stack

| Layer | Choice |
|---|---|
| LLM | `qwen2.5:7b-instruct` via Ollama |
| Embeddings | `nomic-embed-text` via Ollama (768-dim) |
| Vector DB | Qdrant (Docker, `localhost:6333`, collection `claude_memory`) |
| Orchestration | n8n (Docker, `localhost:5679` — 5678 is taken by another project) |
| Ingest | `ingest.py` — parse → chunk by Q&A exchange → embed → upsert |

The same embedding model is used for ingest and query. This is not optional — mixing
models produces vectors that cannot be compared.

## Networking

From inside the n8n container, Ollama and Qdrant are reachable at
`host.docker.internal`, not `localhost`. Only the host shell uses `localhost`.

## Setup

```bash
docker compose up -d
ollama pull qwen2.5:7b-instruct
ollama pull nomic-embed-text

py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
```

Export your Claude history from claude.ai (Settings → Privacy → Export data), then
drop `conversations.json` into `data/raw/`. That folder is gitignored — the export is
personal data and does not belong in this repo.

```bash
python ingest.py
```

## Status

- [x] Phase 0 — Setup: models pulled, Qdrant + n8n running, export requested
- [x] Phase 1 — Ingest: chunks in Qdrant with title/date metadata (958 points)
- [x] Phase 2 — Query flow: cited answers, honest "no record" on impossible questions
- [ ] Phase 3 — Agent: memory, date-filter tool, 5-question test set
- [ ] Phase 4 — Ship: demo + writeup

## Layout

```
ingest.py            Phase 1 ingest script
check_retrieval.py   query-side check: embed a question, print the top 5 hits
workflows/           exported n8n workflow JSON
data/raw/            conversations.json (gitignored)
docs/                notes, test set
docker-compose.yml   Qdrant + n8n
```
