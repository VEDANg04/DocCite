# DocCite

[![tests](https://github.com/VEDANg04/DocCite/actions/workflows/tests.yml/badge.svg)](https://github.com/VEDANg04/DocCite/actions/workflows/tests.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![FAISS](https://img.shields.io/badge/vectors-FAISS-orange)

**Ask questions about your PDFs and get answers that cite the exact file and page.**

DocCite is a retrieval-augmented generation (RAG) service. It reads your PDFs, indexes them in a FAISS vector store and answers questions with a local LLM (Ollama) or OpenAI. The model may only answer from the retrieved text, and every answer comes back with its sources. When the documents don't contain the answer, DocCite says so instead of guessing.

![DocCite demo: uploading a PDF and asking questions with cited pages](docs/demo.gif)

<sub>Recorded from the live app with `llama3.2` on Ollama; loading waits are shortened.</sub>

## Highlights

- **Grounded answers with citations.** Each answer lists the file name and page number it came from.
- **Says "I don't know".** If nothing relevant is retrieved, or the model can't answer from the context, it returns a fixed fallback with no sources.
- **Local first.** Runs fully offline with Ollama (`llama3.2` by default); OpenAI is one setting away.
- **Safe ingestion.** Re-uploading an identical PDF is skipped, a changed PDF replaces its old chunks, and a batch with one unreadable PDF saves nothing. Index writes are atomic and locked, so concurrent uploads can't corrupt it.
- **Hybrid search.** Vector similarity and BM25 keyword scores are fused, so questions worded far from the page text still find it.
- **Measured.** An evaluation script checks cited pages for 15 known questions and refusals for 18 unanswerable ones: currently 14/15 (93%) cited correctly and 18/18 refused.
- **Tested and containerized.** Pytest suite with a mocked LLM, GitHub Actions CI and a Docker Compose setup.

## How it works

```mermaid
flowchart LR
    subgraph Ingest["Ingest: POST /ingest"]
        A[PDF upload] --> B[pypdf<br/>page text]
        B --> C[Overlapping chunks<br/>500 chars, 100 overlap]
        C --> D[all-MiniLM-L6-v2<br/>embeddings]
    end

    D --> E[(FAISS index<br/>+ metadata.json<br/>file, page, hash)]

    subgraph Ask["Ask: POST /ask"]
        F[Question] --> G[Embed question<br/>+ BM25 keywords]
        G --> H[Top 4 chunks<br/>cosine ≥ 0.25 or keyword match,<br/>fused by rank]
        H --> I[LLM: Ollama or OpenAI<br/>answer only from context]
        I --> J[Answer + file/page<br/>citations]
    end

    E --> H
```

1. **Ingest.** `pypdf` extracts text page by page. Each page is split into overlapping character chunks, so every chunk keeps the file name and page it came from.
2. **Index.** `sentence-transformers/all-MiniLM-L6-v2` turns each chunk into a normalized vector. FAISS stores the vectors for inner-product (cosine) search; `metadata.json` stores the text, file, page and file hash.
3. **Retrieve.** The question is embedded with the same model and also scored against every chunk with BM25 keywords. A chunk qualifies if its cosine similarity is at least 0.25 or it shares a keyword with the question; the two rankings are merged with reciprocal rank fusion and the top 4 chunks become the context.
4. **Answer.** The LLM gets a system prompt that allows answers only from that context, at temperature 0. The API returns the answer with the unique file/page pairs of the chunks it used.

## Quickstart

You need Python 3.11+ and [Ollama](https://ollama.com/download) running locally.

```sh
git clone https://github.com/VEDANg04/DocCite.git
cd DocCite
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
ollama pull llama3.2
uvicorn src.api:app --reload
```

Open **http://localhost:8000** to upload PDFs and ask questions in the browser. The interactive API docs are at http://localhost:8000/docs.

The embedding model downloads on first use, so the first upload needs network access.

### With Docker

```sh
cp .env.example .env
# Ollama on the host machine: set OLLAMA_BASE_URL=http://host.docker.internal:11434 in .env
docker compose up --build
```

### With OpenAI instead of Ollama

Set these in `.env`. The key is read from the environment and never stored in code.

```sh
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
```

## API

| Method | Path | What it does |
| --- | --- | --- |
| `GET` | `/` | Web UI for uploading PDFs and asking questions |
| `POST` | `/ingest` | Upload one or more PDFs (multipart field `files`) |
| `POST` | `/ask` | Ask a question: `{"question": "..."}` |
| `GET` | `/health` | Service status |

Upload the sample PDF and ask a question from the command line:

```sh
curl -F 'files=@eval/notes.pdf' http://localhost:8000/ingest
# {"files": 1, "chunks": 3}

curl -X POST http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "When is the project meeting?"}'
# Example response (wording depends on the model):
# {"answer": "The project meeting is on Tuesday at 14:00 in Room 4.",
#  "sources": [{"file_name": "notes.pdf", "page_number": 1}]}
```

| Situation | Response |
| --- | --- |
| Nothing relevant in the PDFs | `"I don't know based on the provided documents."` with empty `sources` |
| Same file uploaded again | Skipped (0 new chunks) |
| Changed file with the same name | Old chunks replaced |
| Any PDF in a batch unreadable | HTTP 400, nothing saved or indexed |
| LLM unreachable | HTTP 503 |

## Evaluation

`eval/qa.json` holds 15 questions about `eval/notes.pdf`, each with the page that should be cited. `eval/unanswerable.json` holds 18 questions the PDF can't answer, where the right result is "I don't know" with no citations. With the API running and the sample PDF ingested:

```sh
python eval/run_eval.py          # EVAL_VERBOSE=1 prints every question
```

**Current result** with `llama3.2` (Ollama, temperature 0) and `all-MiniLM-L6-v2`, measured on 2026-12-21:

| Retrieval | Correct page among citations | Correct page cited first | Unanswerable refused |
| --- | --- | --- | --- |
| Vector only (`HYBRID_SEARCH=false`) | 12/15 (80%) | 11/15 (73%) | 18/18 |
| **Hybrid: vector + BM25 (default)** | **14/15 (93%)** | **13/15 (87%)** | **18/18** |

What the misses were and what fixed them:

- **"How much overlap is used between chunks?"** and **"Where are the vectors stored?"** The right page scored only 0.24 and 0.15 cosine similarity, under the 0.25 threshold, so nothing was retrieved and the model was never asked. The words "overlap" and "vectors" are on the page, so BM25 finds it. Lowering the threshold instead would have let weak matches through for every question.
- **"What fallback sentence does the document state?"** Hybrid search now retrieves the right page, but the correct answer is DocCite's own "I don't know" sentence, so the API treats it as a refusal. Two fixes were tried and not kept: a separate `NO_ANSWER` marker made the model cite pages for 2 of the 18 unanswerable questions, and JSON output (`{"found": ...}`) still refused this question. Refusing reliably matters more than this one question, so it stays a known miss.

The set is small (one 3-page PDF), so treat these numbers as a regression check, not a benchmark.

Set `DOCCITE_URL` to evaluate a different API URL. The evaluation scores citations (file and page), not the wording of answers.

## Configuration

All settings come from environment variables or `.env`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `100` | Characters per chunk and overlap between chunks |
| `TOP_K` | `4` | Chunks passed to the LLM |
| `SIMILARITY_THRESHOLD` | `0.25` | Minimum cosine similarity for a chunk to count by vector alone |
| `HYBRID_SEARCH` | `true` | Also match chunks by BM25 keywords and fuse the rankings; `false` for vector only |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Sentence Transformers model |
| `LLM_PROVIDER` | `ollama` | `ollama` or `openai` |
| `OLLAMA_MODEL` / `OLLAMA_BASE_URL` | `llama3.2` / `http://localhost:11434` | Ollama model and server |
| `OPENAI_MODEL` / `OPENAI_API_KEY` | `gpt-4o-mini` / empty | OpenAI model and key |
| `DATA_DIR` | `data` | Where the index, metadata and uploads are stored |

## Design choices

- **Small chunks with overlap.** 500-character chunks keep the context focused; the 100-character overlap keeps sentences near a boundary intact.
- **Top 4 chunks.** A short context is easier for a small local model to use and keeps citations precise.
- **Similarity threshold.** Vectors are normalized, so FAISS inner product is cosine similarity. Weak matches below 0.25 are dropped, which lets DocCite answer "I don't know" instead of citing an unrelated page.
- **Hybrid search.** Small embedding models miss short questions worded differently from the text. BM25 catches exact terms (with stopwords removed and light stemming), and reciprocal rank fusion (k = 60) merges both rankings without having to calibrate their scores against each other. A keyword-only match still has to get past the LLM, which refuses when the chunk doesn't answer the question.
- **Temperature 0.** Grounded answers should be repeatable, and it makes the evaluation reproducible.
- **Page-level metadata.** Chunks never cross pages, so every citation points at one page.
- **Ollama by default.** Runs without an API key or sending documents to a third party.

## Project structure

```text
src/
  api.py        FastAPI app: /, /ingest, /ask, /health
  ingest.py     PDF text extraction and chunking
  embed.py      Embeddings and the FAISS store (atomic, locked writes)
  keywords.py   BM25 keyword scoring for hybrid search
  retrieve.py   Hybrid search over the store
  answer.py     Grounded prompting for Ollama and OpenAI
  config.py     Settings from the environment
  static/       Web UI
eval/           Sample PDF, 15 question/page pairs, 18 unanswerable questions and the eval script
scripts/        Demo GIF recorder
tests/          Pytest suite (LLM and embeddings mocked)
```

## Tests

```sh
pytest
```

The API tests mock the LLM, and the store tests use a tiny fake embedder with generated PDFs, so the suite runs offline in seconds. CI runs it on every push.

## Recording the demo GIF

`scripts/record_demo.py` drives the web UI in a headless browser and saves `docs/demo.gif`. Start DocCite with a working LLM, then:

```sh
pip install playwright pillow
playwright install chromium
python scripts/record_demo.py
```

The answers in the GIF come from the running app. Only the loading waits are shortened, so a slow local model doesn't make the GIF long.

## Limitations

- Scanned PDFs need OCR; DocCite only reads embedded text.
- Character chunking is simple and can split sentences.
- Citations list every retrieved page, not only the one the answer came from.
- A question whose answer is the fallback sentence itself is reported as "I don't know".
- No authentication, per-user separation or upload size limits; it is meant to run locally.
- The evaluation checks cited pages, not answer correctness.
