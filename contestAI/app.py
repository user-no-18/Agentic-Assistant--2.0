from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Response, status
from fastapi.middleware.cors import CORSMiddleware

from contestAI.chat_logger import chat_logger
from contestAI.log_route import router as log_router
from contestAI.session_chat_route import router as session_chat_router
from api_config import (
    ALLOWED_ORIGIN_REGEX,
    CONTEST_SERVICE_BASE_URL,
    DISABLE_DOCS,
    GROQ_API_KEY,
    GROQ_FALLBACK_KEY,
    get_allowed_origins,
)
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


app = FastAPI(
    title="ErithX Contest Advisor Backend",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None if DISABLE_DOCS else "/docs",
    redoc_url=None if DISABLE_DOCS else "/redoc",
    openapi_url=None if DISABLE_DOCS else "/openapi.json",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_origin_regex=ALLOWED_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Admin-Key"],
)

app.include_router(session_chat_router)
app.include_router(log_router)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "message": "ErithX Contest Advisor backend is running!"}


@app.get("/health/ready")
async def readiness(response: Response) -> dict:
    missing: list[str] = []
    if not (GROQ_API_KEY or GROQ_FALLBACK_KEY):
        missing.append("GROQ_API_KEY")
    if not CONTEST_SERVICE_BASE_URL:
        missing.append("CONTEST_SERVICE_BASE_URL")
    if missing:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "not_ready", "missing": missing}
    return {"status": "ready"}


@app.get("/metrics")
async def metrics() -> dict:
    return snapshot()
