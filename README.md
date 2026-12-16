# CacheRAG — Hybrid Search RAG with In-Memory Semantic Cache

A learning-focused RAG application using the:
- Qdrant for dense vector retrieval
- Elasticsearch BM25 for lexical retrieval
- Reciprocal Rank Fusion (RRF)
- Cross-encoder reranking
- NumPy cosine similarity for process-local semantic caching
- FastAPI for API orchestration
- Sentence Transformers for local embeddings

## 1. Prerequisites

- Python 3.10 or 3.11 recommended
- Docker Desktop
- 8 GB RAM minimum; 16 GB recommended for comfortable local model loading
- An LLM API key for generated answers (retrieval can be tested without one)

## 2. Setup on Windows PowerShell

```powershell
mkdir cacherag
cd cacherag
# Extract the project ZIP into this directory
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and configure `LLM_API_KEY`. For an OpenAI-compatible endpoint, also set `LLM_BASE_URL` and the model name. Do not commit `.env`.

## 3. Start Qdrant and Elasticsearch

```powershell
docker compose up -d
docker compose ps
```

Check:
- Qdrant: http://localhost:6333/dashboard
- Elasticsearch: http://localhost:9200

Elasticsearch is configured without security for local development only. Never expose this configuration to a network.

## 4. Start the API

```powershell
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs

The first run downloads the embedding and reranker models from Hugging Face. Allow time for this.

## 5. Ingest a PDF

Using Swagger:
1. Open `POST /ingest`.
2. Select a text-based PDF.
3. Set `tenant_id=default` and `user_group=general`.
4. Execute.

Or use PowerShell:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/ingest?tenant_id=default&user_group=general" `
  -F "file=@.\sample.pdf"
```

Scanned PDFs need OCR before ingestion; this MVP does not include OCR.

## 6. Ask a question

```powershell
$body = @{
  question = "What documents are required for company verification?"
  tenant_id = "default"
  user_group = "general"
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/ask" `
  -Method Post -ContentType "application/json" -Body $body
```

Ask a paraphrased version next:

```powershell
$body = @{
  question = "Which documents do I need to verify a company?"
  tenant_id = "default"
  user_group = "general"
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/ask" `
  -Method Post -ContentType "application/json" -Body $body
```

Inspect `cache_hit` and `cache_similarity`. A hit should skip both search engines and the LLM. The threshold is configurable in `.env`.

## 7. How the pipeline works

1. Embed the query locally.
2. Scan the in-memory cache using cosine similarity.
3. Validate tenant, user group, document version and TTL.
4. On hit, return the cached response.
5. On miss, query Qdrant and Elasticsearch in parallel-capable independent retrieval calls.
6. Fuse ranked lists using RRF.
7. Rerank candidates using a cross-encoder.
8. Generate an answer from retrieved context.
9. Store the response in process memory.

## 8. Important MVP limitations

- In-memory cache is per Python process, not shared across workers, and disappears on restart.
- The example uses one fixed document version (`v1`) and clears cache after ingestion. Production should use per-document version fingerprints and invalidate only affected entries.
- User-group filtering is a simplified access-control demonstration. Production authorization must derive identity and entitlements from trusted authentication, never from caller-controlled request fields.
- Cache similarity alone is not enough to reuse answers. Add intent checks, entity/number/date checks, freshness checks, permission checks and evaluation before production.
- The sample LLM prompt treats retrieved content as untrusted, but prompt injection needs additional controls and testing.
- Elasticsearch and Qdrant are separate services with their own storage costs. This design trades operational complexity for independent retrieval engines.
- This MVP indexes PDFs only and does not implement deletion, OCR, retries, distributed tracing or robust partial-ingestion recovery.

## 9. Experiments to run

Create a test set with:
- Exact repeated questions
- Paraphrased questions
- Similar wording but opposite intent
- Questions containing account/product identifiers
- Questions whose answers change after document updates

Compare:
- Baseline vector-only RAG
- Hybrid RAG without cache
- Hybrid RAG with semantic cache

Track cache hit rate, p50/p95 latency, embedding time, search time, reranker time, LLM calls, tokens, Recall@K, MRR, faithfulness and answer correctness.

## 10. Suggested next improvements

1. Parallelise Qdrant and Elasticsearch retrieval with `asyncio` or a thread pool.
2. Add a query-intent and entity guard before accepting semantic cache hits.
3. Add a cache evaluation set and tune the threshold for precision, not hit rate alone.
4. Add document-level version hashes and targeted invalidation.
5. Add metrics and structured logs.
6. Add authentication and server-side access-control filters.
