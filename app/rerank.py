from sentence_transformers import CrossEncoder
from app.config import settings

class Reranker:
    def __init__(self):
        self.model = CrossEncoder(settings.reranker_model)

    def rerank(self, query, documents, top_k):
        if not documents:
            return []
        pairs = [(query, d["text"]) for d in documents]
        scores = self.model.predict(pairs)
        ranked = []
        for doc, score in zip(documents, scores):
            ranked.append({**doc, "rerank_score": float(score)})
        ranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        return ranked[:top_k]
