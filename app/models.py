from pydantic import BaseModel, Field

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    tenant_id: str = "default"
    user_group: str = "general"

class AskResponse(BaseModel):
    answer: str
    cache_hit: bool
    cache_similarity: float | None = None
    sources: list[dict] = []
    retrieval_debug: dict = {}

class IngestResponse(BaseModel):
    document_id: str
    chunks_indexed: int
    filename: str
