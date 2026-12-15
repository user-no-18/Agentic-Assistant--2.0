from pathlib import Path
import chromadb
from RAG.embedding import client as genai_client, embed_texts

DB_DIR = Path(__file__).resolve().parent.parent / "chroma_db"
chroma_client = chromadb.PersistentClient(path=str(DB_DIR))
collection = chroma_client.get_or_create_collection(
    name="documents_gemini",
    metadata={"hnsw:space": "cosine"},
)


def retrieve(query, n_results=3, min_sim=0.65):
    query_embedding = embed_texts([query])[0]
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "distances"],
    )
    return [
        doc
        for doc, dist in zip(results["documents"][0], results["distances"][0])
        if (1 - dist) >= min_sim
    ]


def ask(query):
    chunks = retrieve(query)
    if not chunks:
        return "No relevant context found."

    context = "\n\n".join(chunks)
    prompt = f"Answer the question using only the context below.\n\nContext:\n{context}\n\nQuestion: {query}"
    response = genai_client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt,
    )
    return response.text


if __name__ == "__main__":
    print(ask("What are Debjyoti's skills?"))
