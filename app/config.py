import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_collection = os.getenv("QDRANT_COLLECTION", "cacherag_chunks")
    elasticsearch_url = os.getenv("ELASTICSEARCH_URL", "http://localhost:9200")
    elasticsearch_index = os.getenv("ELASTICSEARCH_INDEX", "cacherag_chunks")
    embedding_model = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    reranker_model = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    llm_api_key = os.getenv("LLM_API_KEY", "")
    llm_base_url = os.getenv("LLM_BASE_URL") or None
    llm_model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    cache_threshold = float(os.getenv("CACHE_SIMILARITY_THRESHOLD", "0.92"))
    cache_ttl = int(os.getenv("CACHE_TTL_SECONDS", "1800"))
    cache_max_entries = int(os.getenv("CACHE_MAX_ENTRIES", "1000"))
    retrieval_top_k = int(os.getenv("RETRIEVAL_TOP_K", "8"))
    rerank_top_k = int(os.getenv("RERANK_TOP_K", "4"))
    rrf_k = int(os.getenv("RRF_K", "60"))

settings = Settings()
