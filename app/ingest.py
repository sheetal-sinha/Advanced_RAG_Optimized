import hashlib
import uuid
import fitz
from pathlib import Path
from app.config import settings

def load_pdf(path: str):
    doc = fitz.open(path)
    pages = []
    for page_no, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if text:
            pages.append((page_no, text))
    return pages

def chunk_text(text: str, chunk_size=900, overlap=150):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        piece = " ".join(words[start:end]).strip()
        if piece:
            chunks.append(piece)
        if end == len(words):
            break
        start = end - overlap
    return chunks

def ingest_pdf(path, tenant_id, user_group, embeddings, stores):
    filename = Path(path).name
    document_id = hashlib.sha256(f"{tenant_id}:{filename}".encode()).hexdigest()[:24]
    pages = load_pdf(path)
    records = []
    for page_no, page_text in pages:
        for chunk in chunk_text(page_text):
            records.append((str(uuid.uuid4()), chunk, page_no))
    if not records:
        raise ValueError("No extractable text found. This PDF may be scanned; OCR is needed.")
    vectors = embeddings.encode([r[1] for r in records])
    for (chunk_id, chunk, page_no), vector in zip(records, vectors):
        payload = {
            "text": chunk, "source": filename, "page": page_no,
            "document_id": document_id, "tenant_id": tenant_id,
            "user_group": user_group, "document_version": "v1"
        }
        stores.index_chunk(chunk_id, vector, payload)
    return document_id, len(records)
