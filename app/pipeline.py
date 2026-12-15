from app.config import settings
from app.ingest import ingest_pdf

class RAGPipeline:
    def __init__(self, embeddings, stores, cache, reranker, llm):
        self.embeddings, self.stores = embeddings, stores
        self.cache, self.reranker, self.llm = cache, reranker, llm

    @staticmethod
    def fuse(vector_results, bm25_results, k=60):
        scores, docs = {}, {}
        for result_list in (vector_results, bm25_results):
            for rank, doc in enumerate(result_list, start=1):
                doc_id = doc["id"]
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
                docs[doc_id] = doc
        ordered = sorted(scores, key=scores.get, reverse=True)
        return [{**docs[doc_id], "rrf_score": scores[doc_id]} for doc_id in ordered]

    def ask(self, question, tenant_id="default", user_group="general"):
        query_vector = self.embeddings.encode_one(question)

        cached, similarity = self.cache.lookup(
            query_vector, tenant_id, user_group, document_version="v1"
        )
        if cached:
            return {
                "answer": cached["answer"], "cache_hit": True,
                "cache_similarity": round(similarity, 4),
                "sources": cached["sources"],
                "retrieval_debug": {"retrieval_skipped": True}
            }

        vector_results = self.stores.vector_search(
            query_vector, tenant_id, user_group, settings.retrieval_top_k
        )
        bm25_results = self.stores.bm25_search(
            question, tenant_id, user_group, settings.retrieval_top_k
        )
        fused = self.fuse(vector_results, bm25_results, settings.rrf_k)
        ranked = self.reranker.rerank(question, fused, settings.rerank_top_k)

        if not ranked:
            answer = "I could not find relevant information in the indexed documents."
            sources = []
        else:
            answer = self.llm.generate(question, ranked)
            sources = [
                {"source": d.get("source"), "page": d.get("page"),
                 "chunk_id": d["id"]}
                for d in ranked
            ]

        self.cache.store(
            question, query_vector, answer, sources, tenant_id, user_group,
            document_version="v1"
        )
        return {
            "answer": answer, "cache_hit": False, "cache_similarity": None,
            "sources": sources,
            "retrieval_debug": {
                "vector_results": len(vector_results),
                "bm25_results": len(bm25_results),
                "fused_results": len(fused),
                "reranked_results": len(ranked),
                "retrieval_skipped": False
            }
        }
