from qdrant_client import QdrantClient, models
from elasticsearch import Elasticsearch
from app.config import settings

class SearchStores:
    def __init__(self):
        self.qdrant = QdrantClient(url=settings.qdrant_url)
        self.es = Elasticsearch(settings.elasticsearch_url)

    def initialise(self, vector_size: int):
        if not self.qdrant.collection_exists(settings.qdrant_collection):
            self.qdrant.create_collection(
                collection_name=settings.qdrant_collection,
                vectors_config=models.VectorParams(
                    size=vector_size, distance=models.Distance.COSINE
                )
            )
        if not self.es.indices.exists(index=settings.elasticsearch_index):
            self.es.indices.create(
                index=settings.elasticsearch_index,
                mappings={
                    "properties": {
                        "chunk_id": {"type": "keyword"},
                        "document_id": {"type": "keyword"},
                        "tenant_id": {"type": "keyword"},
                        "user_group": {"type": "keyword"},
                        "text": {"type": "text"},
                        "source": {"type": "keyword"},
                        "page": {"type": "integer"},
                        "document_version": {"type": "keyword"}
                    }
                }
            )

    def index_chunk(self, chunk_id, vector, payload):
        self.qdrant.upsert(
            collection_name=settings.qdrant_collection,
            points=[models.PointStruct(id=chunk_id, vector=vector, payload=payload)]
        )
        self.es.index(
            index=settings.elasticsearch_index,
            id=chunk_id,
            document={**payload, "chunk_id": chunk_id},
            refresh="wait_for"
        )

    def vector_search(self, vector, tenant_id, user_group, limit):
        result = self.qdrant.query_points(
            collection_name=settings.qdrant_collection,
            query=vector,
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id)),
                    models.FieldCondition(key="user_group", match=models.MatchValue(value=user_group))
                ]
            ),
            limit=limit,
            with_payload=True
        )
        return [
            {"id": str(p.id), "text": p.payload.get("text", ""),
             "source": p.payload.get("source"), "page": p.payload.get("page"),
             "document_version": p.payload.get("document_version"),
             "score": float(p.score)}
            for p in result.points
        ]

    def bm25_search(self, query, tenant_id, user_group, limit):
        result = self.es.search(
            index=settings.elasticsearch_index,
            size=limit,
            query={
                "bool": {
                    "must": [{"match": {"text": query}}],
                    "filter": [
                        {"term": {"tenant_id": tenant_id}},
                        {"term": {"user_group": user_group}}
                    ]
                }
            }
        )
        return [
            {"id": hit["_id"], "text": hit["_source"]["text"],
             "source": hit["_source"].get("source"),
             "page": hit["_source"].get("page"),
             "document_version": hit["_source"].get("document_version"),
             "score": float(hit["_score"])}
            for hit in result["hits"]["hits"]
        ]
