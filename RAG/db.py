
import chromadb
from pathlib import Path
from RAG.chunk import load_and_chunk
from RAG.embedding import embed_texts

DB_DIR = Path(__file__).resolve().parent.parent / "chroma_db"

client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_or_create_collection(
    name="documents_gemini",
     metadata={"hnsw:space": "cosine"},
    
)

chunks, ids, metadatas = load_and_chunk()

embeddings = embed_texts(chunks)
print("printing embeddings")
print(embeddings)
collection.upsert(documents=chunks,embeddings=embeddings, ids=ids, metadatas=metadatas)


query_embedding = embed_texts(["What skills does Debjyoti have?"])[0]

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3,                                     
    where={"source": "Debjyoti_Roy_Software Engineer.pdf"},
    include=["documents", "metadatas", "distances", "embeddings"],   
)
print(results["documents"]) 
print(results["distances"])




