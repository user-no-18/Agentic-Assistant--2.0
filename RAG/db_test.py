from pathlib import Path
import chromadb
from RAG.chunk import load_and_chunk
from RAG.embedding import embed_texts

DB_DIR = Path(__file__).resolve().parent.parent / "chroma_db"

client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_or_create_collection(
    name="documents_gemini",
    metadata={"hnsw:space": "cosine"},
)

if collection.count() == 0:
    chunks, ids, metadatas = load_and_chunk()
    embeddings = embed_texts(chunks)
    collection.upsert(documents=chunks, embeddings=embeddings, ids=ids, metadatas=metadatas)

query = "Debjyotis skills"
query_embedding = embed_texts([query])[0]

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3,
    where={"source": "Debjyoti_Roy_Software Engineer.pdf"},
    include=["documents", "metadatas", "distances", "embeddings"],
)

q_preview = [round(float(x), 4) for x in query_embedding[:5]]
print("Query:", query)
print("Query vec[:5]:", q_preview)

for i, (doc, meta, dist, emb) in enumerate(zip(
    results["documents"][0],
    results["metadatas"][0],
    results["distances"][0],
    results["embeddings"][0],
), start=1):
    sim = 1 - dist
    if sim < 0.65:
        continue
    bar = "█" * int(max(0, sim) * 20)
    c_preview = [round(float(x), 4) for x in emb[:5]]
    print(f"\n[{i}] {meta['source']} | sim={sim:.4f} | dist={dist:.4f} | {bar}")
    print("Query vec[:5]:", q_preview)
    print("Chunk vec[:5]:", c_preview)
    print("Text:", doc)