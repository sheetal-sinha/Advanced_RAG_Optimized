import tempfile
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from app.config import settings
from app.models import AskRequest, AskResponse, IngestResponse
from app.embeddings import EmbeddingService
from app.search import SearchStores
from app.cache import SemanticCache
from app.rerank import Reranker
from app.llm import LLMService
from app.ingest import ingest_pdf
from app.pipeline import RAGPipeline

app = FastAPI(title="CacheRAG", version="0.1.0")

embeddings = EmbeddingService()
stores = SearchStores()
cache = SemanticCache()
reranker = Reranker()
llm = LLMService()
pipeline = RAGPipeline(embeddings, stores, cache, reranker, llm)

@app.on_event("startup")
def startup():
    stores.initialise(vector_size=len(embeddings.encode_one("dimension check")))

@app.get("/health")
def health():
    return {"status": "ok", "cache": cache.stats()}

@app.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...), tenant_id: str = "default",
                 user_group: str = "general"):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported in this MVP.")
    content = await file.read()
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(content)
        temp_path = tmp.name
    try:
        document_id, count = ingest_pdf(
            temp_path, tenant_id, user_group, embeddings, stores
        )
        # Conservative invalidation: clear local semantic cache after ingestion.
        cache.clear()
        return IngestResponse(
            document_id=document_id, chunks_indexed=count, filename=file.filename
        )
    except Exception as exc:
        raise HTTPException(500, str(exc))
    finally:
        Path(temp_path).unlink(missing_ok=True)

@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    try:
        return pipeline.ask(
            request.question, request.tenant_id, request.user_group
        )
    except Exception as exc:
        raise HTTPException(500, str(exc))

@app.delete("/cache")
def clear_cache():
    cache.clear()
    return {"message": "In-memory cache cleared"}

@app.get("/cache/stats")
def cache_stats():
    return cache.stats()
