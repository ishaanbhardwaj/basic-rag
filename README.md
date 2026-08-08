# RAG From Scratch

A Retrieval-Augmented Generation (RAG) system built from first principles —
no LangChain, no black-box frameworks. Every piece (chunking, embedding,
vector search, prompt construction) is written and understood line by line,
then exposed as a containerized HTTP microservice.

## What is RAG?

An LLM only knows what it saw during training — it's never seen your
private documents. RAG fixes this without retraining the model, using four
steps:

1. **Chunk** — split documents into small, focused pieces
2. **Embed** — convert each piece into a vector (a list of numbers)
   representing its meaning
3. **Retrieve** — embed an incoming question the same way, and find which
   stored chunks have the most similar vectors (via cosine similarity)
4. **Generate** — hand the retrieved chunks to an LLM along with the
   question, and ask it to answer using only that context

## Architecture

```
documents/*.txt
      │
      ▼
┌─────────────┐     ┌──────────────┐     ┌───────────────┐
│ chunking.py │ ──▶ │ embeddings.py│ ──▶ │ vector_store.py│
└─────────────┘     └──────────────┘     └───────────────┘
                                                  │
                                                  ▼
                                            ┌───────────┐
                     question ────────────▶ │  rag.py   │ ──▶ answer
                                            └───────────┘
                                                  ▲
                                    ┌─────────────┼─────────────┐
                                    │                            │
                               chat.py                       api.py
                            (terminal chat)          (HTTP microservice)
```

## Project structure

```
rag-from-scratch/
├── documents/              # your source .txt files
│   └── sample.txt
├── chunking.py              # step 1: split text into overlapping chunks
├── embeddings.py            # step 2: text -> vectors (sentence-transformers, local)
├── vector_store.py          # step 3: store vectors, cosine-similarity search
├── rag.py                   # step 4: RAGPipeline — retrieval + generation, tied together
├── chat.py                  # interactive terminal chat
├── api.py                   # FastAPI HTTP microservice wrapping RAGPipeline
├── Dockerfile                # containerized deployment
├── .dockerignore
├── requirements.txt
└── README.md
```

Each module has a single responsibility and can be run standalone
(`python chunking.py`, `python embeddings.py`, `python vector_store.py`) to
inspect just that piece in isolation.

## Setup

Requires Python 3.9+ (uses `list[str]`-style type hints).

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY="your-key-here"   # Windows: set ANTHROPIC_API_KEY=your-key-here
```

Get an API key at [console.anthropic.com](https://console.anthropic.com).
Note: this is billed separately from a Claude.ai Pro/Max subscription — the
Console is Anthropic's developer platform with its own pay-as-you-go
credits. A few dollars covers extensive testing (a typical RAG query costs
a fraction of a cent).

## Running it

### Option 1 — terminal chat

```bash
python chat.py
```

Loads the pipeline once, then loops accepting questions until you type
`exit`.

### Option 2 — HTTP microservice

```bash
uvicorn api:app --reload
```

Interactive docs (try requests right in the browser): http://127.0.0.1:8000/docs

**Endpoints:**

| Method | Path      | Body                                                          | Response                                   |
| ------ | --------- | ------------------------------------------------------------- | ------------------------------------------ |
| `POST` | `/ask`    | `{"question": str, "top_k": int}` (top_k optional, default 3) | `{"answer": str}`                          |
| `GET`  | `/health` | —                                                             | `{"status": "ok", "pipeline_ready": bool}` |

Example:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How many vacation days do employees get?"}'
```

### Option 3 — Docker (fully containerized)

```bash
docker build -t rag-service .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY rag-service
```

Same endpoints as above, now running identically regardless of host machine.

> **Note:** `documents/` is baked into the image at build time. Adding new
> `.txt` files requires an image rebuild (`docker build` again) to pick
> them up — they aren't read live off disk inside the container.

## Using it from another application

Once running (locally or in Docker), any application that can make an HTTP
request can use this as its RAG backend:

```python
import requests

response = requests.post(
    "http://localhost:8000/ask",
    json={"question": "What's the remote work policy?"}
)
print(response.json()["answer"])
```

```javascript
const res = await fetch("http://localhost:8000/ask", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ question: "What's the remote work policy?" }),
});
const { answer } = await res.json();
```

## Configuration / tuning

| Setting          | Where                                               | Effect                                                                                                                   |
| ---------------- | --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `chunk_size`     | `RAGPipeline(...)` in `rag.py`                      | Words per chunk. Smaller = more precise retrieval, less context per chunk. Larger = more context, less precise matching. |
| `overlap`        | same                                                | Words shared between consecutive chunks, so ideas at a chunk boundary aren't lost.                                       |
| `top_k`          | `retrieve()` / `/ask` request                       | How many chunks get retrieved per question. More isn't always better — irrelevant chunks can confuse the model.          |
| embedding model  | `EmbeddingModel(model_name=...)` in `embeddings.py` | Default `all-MiniLM-L6-v2` (fast, small). `all-mpnet-base-v2` trades speed for quality.                                  |
| generation model | `rag.py`, `self.client.messages.create(model=...)`  | Which Claude model answers questions.                                                                                    |

## How each piece works

**`chunking.py`** — splits raw text into overlapping word-count chunks.
Overlap exists because a sentence split exactly at a chunk boundary would
otherwise lose context in both halves.

**`embeddings.py`** — wraps a local `sentence-transformers` model.
Embeddings are L2-normalized at creation time, which means a simple dot
product later is mathematically equivalent to cosine similarity, but
cheaper to compute at query time.

**`vector_store.py`** — holds all chunk embeddings as one numpy array.
`search()` computes similarity against every stored vector in a single
vectorized `np.dot` call, then returns the top-k highest-scoring chunks.
This is the same underlying math that FAISS/Chroma/Pinecone use — those
just optimize it for scale beyond what brute-force numpy search handles
well (roughly >100k chunks).

**`rag.py`** — `RAGPipeline` ties it together: on construction, loads and
embeds all documents once; `retrieve()` embeds a query and searches the
store; `build_prompt()` assembles retrieved chunks into a prompt that
instructs the model to answer only from the given context; `ask()` runs
the full flow and calls Claude.

**`chat.py`** — a terminal loop over `RAGPipeline`, built once at startup
and reused across every question (no re-embedding per question).

**`api.py`** — the same pipeline, exposed over HTTP with FastAPI. The
pipeline is built once in a startup hook, not per-request, for the same
reason as `chat.py`.

## Known limitations / natural next steps

- **Only `.txt` files supported** — PDF/docx would need a text-extraction
  step before chunking, same logic after that
- **No conversation memory** — every question is independent; follow-ups
  like "what about the second point?" won't have context from prior turns
- **Documents baked into the Docker image** — a mounted volume would allow
  live document updates without a rebuild
- **No auth/rate limiting on the API** — fine for local use, but should be
  added before exposing this publicly
- **Brute-force vector search** — fine up to roughly 100k chunks; beyond
  that, a real vector database (FAISS, Chroma) is the natural upgrade
- **No CORS configuration** — a browser-based frontend calling this
  directly would need CORS headers added in `api.py`
