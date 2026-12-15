from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from api_config import LOG_ADMIN_KEY
from contestAI.chat_logger import ContestChatLogger, chat_logger as default_chat_logger

router = APIRouter(tags=["Contest AI Logs"])


class ContestLogEntryRequest(BaseModel):
    sessionId: str | None = Field(default=None)
    viewerType: str = Field(default="guest")
    userId: str | None = Field(default=None)
    userName: str | None = Field(default=None)
    message: str = Field(..., min_length=1)
    reply: str = Field(default="")
    status: str = Field(default="success")
    errorDetail: str | None = Field(default=None)
    totalMs: float | None = Field(default=None)


def _get_chat_logger(request: Request) -> ContestChatLogger:
    return getattr(request.app.state, "chat_logger", default_chat_logger)


def _verify_admin_key(request: Request) -> None:
    if not LOG_ADMIN_KEY:
        return
    provided = request.headers.get("x-admin-key", "").strip()
    if provided != LOG_ADMIN_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-Admin-Key.")


@router.get("/log-contest-ai")
async def get_contest_ai_logs(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    status: str | None = Query(default=None),
    viewerType: str | None = Query(default=None),
    userId: str | None = Query(default=None),
) -> dict[str, Any]:
    """Return contest AI usage counts, statuses, and recent user messages + replies."""
    _verify_admin_key(request)
    logger_instance = _get_chat_logger(request)
    try:
        data = await logger_instance.query_logs(
            limit=limit,
            status=status,
            viewer_type=viewerType,
            user_id=userId,
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Failed to read logs: {exc}") from exc
    return {"success": True, **data}


@router.post("/log-contest-ai")
async def create_contest_ai_log(
    body: ContestLogEntryRequest,
    request: Request,
) -> dict[str, Any]:
    """Manually insert a contest AI log entry into MongoDB."""
    _verify_admin_key(request)
    logger_instance = _get_chat_logger(request)
    viewer = (
        {
            "type": "registered",
            "userId": body.userId,
            "userName": body.userName,
        }
        if body.viewerType == "registered" or body.userId
        else {"type": "guest"}
    )
    entry = await logger_instance.log_turn(
        session_id=body.sessionId,
        viewer=viewer,
        message=body.message,
        reply=body.reply,
        status=body.status,
        error_detail=body.errorDetail,
        endpoint="/log-contest-ai",
        total_ms=body.totalMs,
    )
    return {"success": True, "log": entry}
