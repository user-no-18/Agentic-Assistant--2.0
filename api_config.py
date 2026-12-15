import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_FALLBACK_KEY = os.getenv("GROQ_FALLBACK_KEY")
GROQ_CHAT_MODEL = os.getenv("GROQ_CHAT_MODEL", "qwen/qwen3.8-27b")
GROQ_API_URL = os.getenv(
    "GROQ_API_URL",
    "https://api.groq.com/openai/v1/chat/completions",
)
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.8-flash")

CONTEST_SERVICE_BASE_URL = os.getenv("CONTEST_SERVICE_BASE_URL", "http://localhost:4000").rstrip("/")
CONTEST_SERVICE_TIMEOUT_SECONDS = float(os.getenv("CONTEST_SERVICE_TIMEOUT_SECONDS", "30.0"))
SESSION_TTL_SECONDS = int(os.getenv("SESSION_TTL_SECONDS", "3600"))
DAILY_CHAT_LIMIT = int(os.getenv("DAILY_CHAT_LIMIT", "4"))
ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
DISABLE_DOCS = os.getenv("DISABLE_DOCS", "false").lower() in {"1", "true", "yes"}

MONGODB_URI = os.getenv("MONGODB_URI", "").strip()
MONGODB_DB_NAME = os.getenv("MONGODB_DB_NAME", "erithx").strip() or "erithx"
MONGODB_LOG_COLLECTION = os.getenv("MONGODB_LOG_COLLECTION", "contest_chat_logs").strip() or "contest_chat_logs"
LOG_ADMIN_KEY = os.getenv("LOG_ADMIN_KEY", "").strip()

ALLOWED_ORIGIN_REGEX = r"^https://([a-zA-Z0-9-]+\.)*erithx\.dev$"


def get_allowed_origins() -> list[str]:
    """Return normalized CORS origins (no trailing slashes) including https://erithx.dev."""
    raw = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,https://erithx.dev")
    origins = [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
    if "https://erithx.dev" not in origins:
        origins.append("https://erithx.dev")
    return origins