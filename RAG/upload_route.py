from pathlib import Path
from fastapi import APIRouter, File, HTTPException, UploadFile
from RAG.chunk import DOCS_DIR, chunk_file
from RAG.embedding import embed_texts
from RAG.generate import collection

router = APIRouter(prefix="/api", tags=["Documents"])

ALLOWED_EXTENSIONS = {".txt", ".pdf"}


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)) -> dict:
    filename = Path(file.filename or "").name
    if Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Only .txt and .pdf files are supported")

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    dest_path = DOCS_DIR / filename
    dest_path.write_bytes(await file.read())

    chunks, ids, metadatas = chunk_file(dest_path)
    if not chunks:
        raise HTTPException(status_code=400, detail="No readable text found in document")

    embeddings = embed_texts(chunks)
    collection.upsert(documents=chunks, embeddings=embeddings, ids=ids, metadatas=metadatas)

    return {
        "filename": filename,
        "chunks_added": len(chunks),
        "total_chunks": collection.count(),
    }
