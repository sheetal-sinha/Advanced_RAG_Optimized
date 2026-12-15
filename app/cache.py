import time
import numpy as np
from collections import OrderedDict
from app.config import settings

class SemanticCache:
    """Process-local cache. It is lost on restart and is not shared across workers."""
    def __init__(self):
        self.entries = OrderedDict()

    @staticmethod
    def cosine(a, b):
        a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom == 0:
            return 0.0
        return float(np.dot(a, b) / denom)

    def lookup(self, vector, tenant_id, user_group, document_version="v1"):
        now = time.time()
        best, best_score = None, -1.0
        expired = []
        for key, item in self.entries.items():
            if now - item["created_at"] > settings.cache_ttl:
                expired.append(key)
                continue
            # Security and freshness boundaries: never cross tenant/group/version.
            if (item["tenant_id"] != tenant_id or
                item["user_group"] != user_group or
                item["document_version"] != document_version):
                continue
            score = self.cosine(vector, item["embedding"])
            if score > best_score:
                best, best_score = item, score
        for key in expired:
            self.entries.pop(key, None)
        if best is not None and best_score >= settings.cache_threshold:
            best["last_used"] = now
            return best, best_score
        return None, max(best_score, 0.0)

    def store(self, question, vector, answer, sources, tenant_id, user_group,
              document_version="v1"):
        key = f"{tenant_id}:{user_group}:{time.time_ns()}"
        self.entries[key] = {
            "question": question, "embedding": vector, "answer": answer,
            "sources": sources, "tenant_id": tenant_id, "user_group": user_group,
            "document_version": document_version, "created_at": time.time(),
            "last_used": time.time()
        }
        while len(self.entries) > settings.cache_max_entries:
            self.entries.popitem(last=False)

    def clear(self):
        self.entries.clear()

    def stats(self):
        return {"entries": len(self.entries), "type": "process-local"}
