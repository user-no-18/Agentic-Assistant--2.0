from pathlib import Path
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

DOCS_DIR = Path(__file__).resolve().parent.parent.parent / "Documents"
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)


def extract_text(file_path: Path) -> str:
    suffix = file_path.suffix.lower()
    if suffix == ".txt":
        return file_path.read_text(encoding="utf-8", errors="ignore")
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return ""


def chunk_file(file_path: Path):
    text = extract_text(file_path).strip()
    if not text:
        return [], [], []

    chunks = splitter.split_text(text)
    ids = [f"{file_path.name}_{i}" for i in range(len(chunks))]
    metadatas = [{"source": file_path.name} for _ in chunks]
    return chunks, ids, metadatas


def load_and_chunk():
    chunks, ids, metadatas = [], [], []
    for file in sorted(DOCS_DIR.iterdir()):
        c, i, m = chunk_file(file)
        chunks.extend(c)
        ids.extend(i)
        metadatas.extend(m)
    return chunks, ids, metadatas
