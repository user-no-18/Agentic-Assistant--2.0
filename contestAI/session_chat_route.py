import json
import logging
import time
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from contestAI.chat_logger import ContestChatLogger, chat_logger as default_chat_logger
from contestAI.contest_client import ContestParamsError, ContestServiceError
from metrics import _record as record_metric
from contestAI.rate_limiter import (
    DailyLimitExceeded,
    DailyRateLimiter,
    daily_rate_limiter as default_rate_limiter,
    resolve_rate_limit_key,
)
from contestAI.session_agent import LLMServiceError, generate_session_reply, stream_session_reply
from contestAI.session_store import (
    SessionNotFoundError,
    SessionOwnershipError,
    SessionStore,
    session_store as default_session_store,
)

logger = logging.getLogger("uvicorn.error")
router = APIRouter(prefix="/api/sessions", tags=["Session Chat"])


class SessionInitRequest(BaseModel):
    sessionId: str | None = Field(default=None)
    type: str | None = Field(default=None)
    userId: str | None = Field(default=None)
    userName: str | None = Field(default=None)


class SessionChatRequest(BaseModel):
    sessionId: str | None = Field(default=None)
    message: str = Field(..., min_length=1)
    type: str | None = Field(default=None)
    userId: str | None = Field(default=None)
    userName: str | None = Field(default=None)


def _get_store(request: Request) -> SessionStore:
    return getattr(request.app.state, "session_store", default_session_store)


def _get_http_client(request: Request) -> Any:
    return getattr(request.app.state, "contest_http_client", None)


def _get_responder(request: Request) -> Any:
    return getattr(request.app.state, "session_responder", None)


def _get_stream_responder(request: Request) -> Any:
    return getattr(request.app.state, "session_stream_responder", None)


def _get_rate_limiter(request: Request) -> DailyRateLimiter:
    return getattr(request.app.state, "rate_limiter", default_rate_limiter)


def _get_chat_logger(request: Request) -> ContestChatLogger:
    return getattr(request.app.state, "chat_logger", default_chat_logger)


def _sse_frame(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _raise_http_for_session_error(exc: Exception) -> None:
    if isinstance(exc, ContestParamsError):
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if isinstance(exc, SessionOwnershipError):
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if isinstance(exc, SessionNotFoundError):
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if isinstance(exc, ContestServiceError):
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    if isinstance(exc, LLMServiceError):
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    raise HTTPException(status_code=500, detail=str(exc)) from exc


async def _prepare_session_and_quota(
    body: SessionChatRequest,
    request: Request,
    *,
    endpoint: str,
) -> tuple[str, SessionStore, Any, bool, DailyRateLimiter, str, dict[str, Any], ContestChatLogger]:
    clean_message = body.message.strip()
    if not clean_message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    store = _get_store(request)
    try:
        session, cache_hit = await store.get_or_create_session(
            session_id=body.sessionId,
            viewer_type=body.type,
            user_id=body.userId,
            user_name=body.userName,
            http_client=_get_http_client(request),
        )
    except Exception as exc:
        _raise_http_for_session_error(exc)

    limiter = _get_rate_limiter(request)
    chat_log = _get_chat_logger(request)
    rate_key = resolve_rate_limit_key(session, request)
    try:
        quota = await limiter.reserve(rate_key)
    except DailyLimitExceeded as exc:
        chat_log.schedule_log(
            session_id=session.session_id,
            viewer=session.viewer,
            rate_key=rate_key,
            message=clean_message,
            reply="",
            status="rate_limited",
            error_detail=str(exc),
            endpoint=endpoint,
            cache_hit=cache_hit,
        )
        raise HTTPException(
            status_code=429,
            detail=str(exc),
            headers={"Retry-After": str(exc.retry_after)},
        ) from exc

    return clean_message, store, session, cache_hit, limiter, rate_key, quota, chat_log


@router.post("/init")
async def init_session(body: SessionInitRequest, request: Request) -> dict[str, Any]:
    store = _get_store(request)
    try:
        session, cache_hit = await store.get_or_create_session(
            session_id=body.sessionId,
            viewer_type=body.type,
            user_id=body.userId,
            user_name=body.userName,
            http_client=_get_http_client(request),
        )
    except Exception as exc:
        _raise_http_for_session_error(exc)

    return {
        "success": True,
        "sessionId": session.session_id,
        "cacheHit": cache_hit,
        "apiFetchCount": session.api_fetch_count,
        "viewer": session.viewer,
        "summary": session.context_json.get("summary"),
    }


@router.post("/chat")
async def session_chat(body: SessionChatRequest, request: Request) -> dict[str, Any]:
    started = time.perf_counter()
    clean_message, store, session, cache_hit, limiter, rate_key, quota, chat_log = (
        await _prepare_session_and_quota(body, request, endpoint="/api/sessions/chat")
    )

    try:
        reply = await generate_session_reply(
            session,
            clean_message,
            responder=_get_responder(request),
        )
        store.append_turn(session.session_id, clean_message, reply)
    except Exception as exc:
        await limiter.refund(rate_key)
        total_ms = round((time.perf_counter() - started) * 1000, 2)
        chat_log.schedule_log(
            session_id=session.session_id,
            viewer=session.viewer,
            rate_key=rate_key,
            message=clean_message,
            reply="",
            status="error",
            error_detail=str(exc),
            endpoint="/api/sessions/chat",
            cache_hit=cache_hit,
            quota=quota,
            total_ms=total_ms,
        )
        _raise_http_for_session_error(exc)

    total_ms = round((time.perf_counter() - started) * 1000, 2)
    chat_log.schedule_log(
        session_id=session.session_id,
        viewer=session.viewer,
        rate_key=rate_key,
        message=clean_message,
        reply=reply,
        status="success",
        endpoint="/api/sessions/chat",
        cache_hit=cache_hit,
        quota=quota,
        total_ms=total_ms,
    )

    return {
        "success": True,
        "sessionId": session.session_id,
        "cacheHit": cache_hit,
        "apiFetchCount": session.api_fetch_count,
        "viewer": session.viewer,
        "quota": quota,
        "reply": reply,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.post("/chat/stream")
async def session_chat_stream(body: SessionChatRequest, request: Request) -> StreamingResponse:
    started = time.perf_counter()
    clean_message, store, session, cache_hit, limiter, rate_key, quota, chat_log = (
        await _prepare_session_and_quota(body, request, endpoint="/api/sessions/chat/stream")
    )

    session_ms = round((time.perf_counter() - started) * 1000, 2)
    stream_responder = _get_stream_responder(request)

    async def event_stream():
        completed = False
        yield _sse_frame(
            {
                "type": "meta",
                "sessionId": session.session_id,
                "cacheHit": cache_hit,
                "apiFetchCount": session.api_fetch_count,
                "viewer": session.viewer,
                "quota": quota,
            }
        )

        chunks: list[str] = []
        ttfb_ms: float | None = None
        llm_started = time.perf_counter()
        try:
            async for delta in stream_session_reply(
                session,
                clean_message,
                stream_responder=stream_responder,
            ):
                if await request.is_disconnected():
                    total_ms = round((time.perf_counter() - started) * 1000, 2)
                    chat_log.schedule_log(
                        session_id=session.session_id,
                        viewer=session.viewer,
                        rate_key=rate_key,
                        message=clean_message,
                        reply="".join(chunks),
                        status="disconnected",
                        endpoint="/api/sessions/chat/stream",
                        cache_hit=cache_hit,
                        quota=quota,
                        ttfb_ms=ttfb_ms,
                        total_ms=total_ms,
                    )
                    return
                if ttfb_ms is None:
                    ttfb_ms = round((time.perf_counter() - llm_started) * 1000, 2)
                chunks.append(delta)
                yield _sse_frame({"type": "delta", "text": delta})

            full_reply = "".join(chunks).strip()
            store.append_turn(session.session_id, clean_message, full_reply)
            completed = True
            total_ms = round((time.perf_counter() - started) * 1000, 2)
            record_metric("session_chat_stream", total_ms, success=True)
            chat_log.schedule_log(
                session_id=session.session_id,
                viewer=session.viewer,
                rate_key=rate_key,
                message=clean_message,
                reply=full_reply,
                status="success",
                endpoint="/api/sessions/chat/stream",
                cache_hit=cache_hit,
                quota=quota,
                ttfb_ms=ttfb_ms,
                total_ms=total_ms,
            )
            logger.info(
                "session_chat_stream session=%s cacheHit=%s sessionMs=%.2f ttfbMs=%s totalMs=%.2f",
                session.session_id,
                cache_hit,
                session_ms,
                ttfb_ms,
                total_ms,
            )
            yield _sse_frame(
                {
                    "type": "done",
                    "sessionId": session.session_id,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "timingMs": {
                        "sessionMs": session_ms,
                        "ttfbMs": ttfb_ms,
                        "totalMs": total_ms,
                    },
                }
            )
        except Exception as exc:
            total_ms = round((time.perf_counter() - started) * 1000, 2)
            record_metric("session_chat_stream", total_ms, success=False)
            chat_log.schedule_log(
                session_id=session.session_id,
                viewer=session.viewer,
                rate_key=rate_key,
                message=clean_message,
                reply="".join(chunks),
                status="error",
                error_detail=str(exc),
                endpoint="/api/sessions/chat/stream",
                cache_hit=cache_hit,
                quota=quota,
                ttfb_ms=ttfb_ms,
                total_ms=total_ms,
            )
            yield _sse_frame({"type": "error", "detail": str(exc)})
        finally:
            if not completed:
                await limiter.refund(rate_key)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("")
async def list_sessions(request: Request) -> dict[str, Any]:
    store = _get_store(request)
    sessions = store.list_sessions()
    return {"count": len(sessions), "sessions": sessions}


@router.get("/{session_id}")
async def get_session_info(session_id: str, request: Request) -> dict[str, Any]:
    store = _get_store(request)
    try:
        session = store.get_session(session_id)
    except SessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return {
        **session.to_summary(),
        "messages": [
            {"role": m.role, "content": m.content, "timestamp": m.timestamp}
            for m in session.messages
        ],
    }


@router.delete("/{session_id}")
async def delete_session(session_id: str, request: Request) -> dict[str, Any]:
    store = _get_store(request)
    deleted = store.delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f'Session "{session_id}" not found.')
    return {"success": True, "deletedSessionId": session_id}
