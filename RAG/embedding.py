import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")


def embed_texts(texts):
    response = client.models.embed_content(
        model=MODEL,
        contents=texts,
    )
    return [item.values for item in response.embeddings]