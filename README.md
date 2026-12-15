I am documenting every stage of my work here. I worked in segmented form across 6 stages:
1. Chroma DB Setup
2. Chunking Documents
3. Embedding Chunks
4. Embedding Hardcoded Query & Similarity Check
5. Augment with User Input & Prompt
6. Generate

---

## Stage 1 — Local ChromaDB Setup (`db.py`)

- Installed `chromadb` (`1.5.9`) and `langchain-chroma` (`1.2.0`) inside `Jarvice/.venv`.
- Configured persistent local storage at `Python/chroma_db` using `chromadb.PersistentClient(path=str(DB_DIR))`.
- Created collection `documents_gemini` with cosine distance (`metadata={"hnsw:space": "cosine"}`).
- Avoided re-embedding on every run by checking `if collection.count() == 0:` before upserting.

---

## Stage 2 — Chunking Documents (`chunk.py`)

- Installed `pypdf` into `.venv` to extract text from PDFs in `Jarvice/Documents/` (`Debjyoti_Roy_Software Engineer.pdf`, `ErithX.txt`, `Gmail - Shortlisting fix.pdf`).
- Used `RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)` to split documents into overlapping chunks and return `(chunks, ids, metadatas)`.

---

## Stage 3 — Embedding Chunks (`embedding.py` + `db.py`)

- Installed `google-genai` (`3.6.1`) into `.venv`.
- Stored `GEMINI_API_KEY` and `GEMINI_EMBEDDING_MODEL=gemini-embedding-001` in `Python/.env` (note: `text-embedding-004` was shut down in Jan 2026).
- `embedding.py` exposes `embed_texts(texts)` which calls `client.models.embed_content(...)` and returns 3072-dimension vectors.
- `db.py` embeds all chunks and stores them via `collection.upsert(documents=chunks, embeddings=embeddings, ids=ids, metadatas=metadatas)`.

---

## Stage 4 — Embedding Query & Similarity Check (`db_test.py`)

- Embedded the hardcoded query `"Debjyotis skills"` with `embed_texts([query])[0]`.
- Queried ChromaDB with `include=["documents", "metadatas", "distances", "embeddings"]`.
- Sliced vectors to `[:5]` so the terminal is not flooded by 3072-dimension arrays, and computed cosine similarity as `sim = 1 - dist`.

### Problem Faced & Fix (Too Much Unrelated Data)

- **Problem:** Asking only about `"Debjyotis skills"` initially returned `n_results=3` chunks regardless of relevance—pulling in extra resume sections (projects/problems) and other files in `Documents/`.
- **Fix:**
  1. Added a **cosine similarity threshold** (`if sim < 0.65: continue`) to filter out weak matches.
  2. Added a **metadata filter** (`where={"source": "Debjyoti_Roy_Software Engineer.pdf"}`) in `db_test.py` to scope retrieval to the target file.

### Terminal Response (`db_test.py`)

```text
Query: Debjyotis skills
Query vec[:5]: [-0.0003, -0.0052, 0.0025, -0.057, 0.0013]

[1] Debjyoti_Roy_Software Engineer.pdf | sim=0.7082 | dist=0.2918 | ██████████████
Query vec[:5]: [-0.0003, -0.0052, 0.0025, -0.057, 0.0013]
Chunk vec[:5]: [0.0082, 0.0078, 0.0101, -0.0548, -0.0258]
Text: Debjyoti Roy
debjyoti2409@gmail.com | +91 79804 75335 | LinkedIn | GitHub
SUMMARY
Backend Engineer Intern with hands-on experience building and shipping live products, from a workforce SaaS tool used by 60+
team members to user-facing AI applications. Proficient in Node.js, TypeScript, C++, PostgreSQL, and LLM APIs, using modern AI
assistance to ship clean code faster.
EDUCATION
RCC Institute of Information Technology, Kolkata Expected 2027
B.Tech in Electronics and Communication Engineering
```

---

## Stage 5 — Augment (`generate.py`)

- `retrieve(query, n_results=3, min_sim=0.65)` fetches only chunks passing the similarity threshold.
- Joins surviving chunks into `context = "\n\n".join(chunks)` and builds the grounded prompt:
  `"Answer the question using only the context below.\n\nContext:\n{context}\n\nQuestion: {query}"`

---

## Stage 6 — Generate (`generate.py`)

- Sends the augmented prompt to `gemini-3.8-flash` via `genai_client.models.generate_content(...)` (note: `gemini-2.5-flash` returned `404 NOT_FOUND` for new users).

### Terminal Response (`generate.py`)

Run from `e:\projects\Jarvice\Python`:

```powershell
..\.venv\Scripts\python.exe generate.py
```

```text
Based on the provided context, Debjyoti is proficient in:

* Node.js
* TypeScript
* C++
* PostgreSQL
* LLM APIs

He also has skills/experience in backend engineering, building and shipping live products (such as workforce SaaS tools and user-facing AI applications), and using modern AI assistance to ship clean code faster.
```
