import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from RAG.agent import build_agent
from RAG.ask_route import router as ask_router
from contestAI.chat_logger import chat_logger
from contestAI.log_route import router as log_router
from contestAI.session_chat_route import router as session_chat_router
from RAG.upload_route import router as upload_router
from api_config import ALLOWED_ORIGIN_REGEX, get_allowed_origins
from contestAI.contest_client import close_shared_http_client
from metrics import snapshot
from contestAI.session_agent import close_groq_clients

load_dotenv()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    await close_groq_clients()
    await close_shared_http_client()
    await chat_logger.flush_and_close()


app = FastAPI(title="Jarvice Python Backend", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_origin_regex=ALLOWED_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Admin-Key"],
)

app.include_router(upload_router)
app.include_router(ask_router)
app.include_router(session_chat_router)
app.include_router(log_router)

agent = build_agent() if os.getenv("GROQ_API_KEY") else None


class ChatRequest(BaseModel):
    message: str | None = Field(default=None)
    threadId: str = "default-session"
    documentContent: str | None = None


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "message": "Jaervice backend is running!"}


@app.post("/api/chat")
async def chat(request: ChatRequest) -> dict:
    if not request.message and not request.documentContent:
        raise HTTPException(status_code=400, detail="Message or document is required")

    final_message = request.message or ""
    if request.documentContent:
        excerpt = request.documentContent[:3000]
        final_message = (
            "I've uploaded a document. Here's my query: "
            f'{request.message or "Please summarize this document"}\n\n'
            f"Document content (first 3000 chars):\n{excerpt}"
        )

    if agent is None:
        raise HTTPException(status_code=503, detail="GROQ_API_KEY is not configured")

    try:
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": final_message}]},
            {"configurable": {"thread_id": request.threadId}},
        )
        response_text = result["messages"][-1].content
        return {
            "response": response_text,
            "threadId": request.threadId,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "success": True,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to process message: {exc}") from exc


@app.get("/metrics")
async def metrics() -> dict:
    return snapshot()
