import asyncio
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx

from api_config import CONTEST_SERVICE_BASE_URL, SESSION_TTL_SECONDS
from contestAI.contest_client import (
    ViewerIdentity,
    fetch_contest_details,
    validate_viewer_params,
)


class SessionNotFoundError(KeyError):
    """Raised when a requested session does not exist or has expired."""


class SessionOwnershipError(PermissionError):
    """Raised when a different viewer attempts to access an existing session."""


@dataclass
class ChatMessage:
    role: str  # "user" | "assistant"
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass
class SessionData:
    session_id: str
    owner_key: str
    viewer: dict[str, Any]
    context_json: dict[str, Any]
    messages: list[ChatMessage] = field(default_factory=list)
    api_fetch_count: int = 1
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    last_active_mono: float = field(default_factory=time.monotonic)
    ttl_seconds: int = SESSION_TTL_SECONDS

    def touch(self) -> None:
        self.last_active_mono = time.monotonic()

    def is_expired(self, now_mono: float | None = None) -> bool:
        now = time.monotonic() if now_mono is None else now_mono
        return (now - self.last_active_mono) > self.ttl_seconds

    def to_summary(self) -> dict[str, Any]:
        return {
            "sessionId": self.session_id,
            "viewer": self.viewer,
            "apiFetchCount": self.api_fetch_count,
            "messageCount": len(self.messages),
            "createdAt": self.created_at,
            "hasContext": bool(self.context_json),
            "lastUpdated": self.context_json.get("lastUpdated"),
        }


class SessionStore:
    """In-memory multi-user session store with fetch-once context caching."""

    def __init__(self, ttl_seconds: int = SESSION_TTL_SECONDS) -> None:
        self._ttl_seconds = ttl_seconds
        self._sessions: dict[str, SessionData] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._guard = asyncio.Lock()

    async def _get_session_lock(self, session_id: str) -> asyncio.Lock:
        async with self._guard:
            lock = self._locks.get(session_id)
            if lock is None:
                lock = asyncio.Lock()
                self._locks[session_id] = lock
            return lock

    def _purge_expired(self) -> None:
        now = time.monotonic()
        expired_ids = [
            sid for sid, session in self._sessions.items() if session.is_expired(now)
        ]
        for sid in expired_ids:
            self._sessions.pop(sid, None)
            self._locks.pop(sid, None)

    def _check_ownership(
        self,
        session: SessionData,
        viewer_type: str | None,
        user_id: str | None,
        user_name: str | None,
    ) -> None:
        has_any_param = any(
            val is not None and str(val).strip() != ""
            for val in (viewer_type, user_id, user_name)
        )
        if not has_any_param:
            return

        identity = validate_viewer_params(
            viewer_type=viewer_type,
            user_id=user_id,
            user_name=user_name,
        )
        if identity.owner_key != session.owner_key:
            raise SessionOwnershipError(
                "Session belongs to a different user and cannot be accessed."
            )

    async def get_or_create_session(
        self,
        *,
        session_id: str | None = None,
        viewer_type: str | None = None,
        user_id: str | None = None,
        user_name: str | None = None,
        base_url: str = CONTEST_SERVICE_BASE_URL,
        http_client: httpx.AsyncClient | None = None,
    ) -> tuple[SessionData, bool]:
        """Return (session, cache_hit). Fetches /contest-details once per session."""
        self._purge_expired()
        sid = (session_id or "").strip() or str(uuid.uuid4())

        # Fast path: session already has cached context
        existing = self._sessions.get(sid)
        if existing is not None:
            self._check_ownership(existing, viewer_type, user_id, user_name)
            existing.touch()
            return existing, True

        # Single-flight lock prevents duplicate microservice calls for concurrent requests
        lock = await self._get_session_lock(sid)
        try:
            async with lock:
                self._purge_expired()
                existing = self._sessions.get(sid)
                if existing is not None:
                    self._check_ownership(existing, viewer_type, user_id, user_name)
                    existing.touch()
                    return existing, True

                identity: ViewerIdentity = validate_viewer_params(
                    viewer_type=viewer_type,
                    user_id=user_id,
                    user_name=user_name,
                )

                context_json = await fetch_contest_details(
                    identity,
                    base_url=base_url,
                    http_client=http_client,
                )

                viewer_payload = context_json.get("viewer") or (
                    {"type": "guest"}
                    if identity.viewer_type == "guest"
                    else {
                        "type": "registered",
                        "userId": identity.user_id,
                        "userName": identity.user_name,
                    }
                )

                session = SessionData(
                    session_id=sid,
                    owner_key=identity.owner_key,
                    viewer=viewer_payload,
                    context_json=context_json,
                    ttl_seconds=self._ttl_seconds,
                )
                self._sessions[sid] = session
                return session, False
        finally:
            if sid not in self._sessions and not lock.locked():
                async with self._guard:
                    if sid not in self._sessions and self._locks.get(sid) is lock and not lock.locked():
                        self._locks.pop(sid, None)

    def get_session(self, session_id: str) -> SessionData:
        self._purge_expired()
        session = self._sessions.get(session_id)
        if session is None:
            raise SessionNotFoundError(f'Session "{session_id}" not found or expired.')
        session.touch()
        return session

    def append_turn(self, session_id: str, user_message: str, assistant_reply: str) -> None:
        session = self.get_session(session_id)
        session.messages.append(ChatMessage(role="user", content=user_message))
        session.messages.append(ChatMessage(role="assistant", content=assistant_reply))
        session.touch()

    def delete_session(self, session_id: str) -> bool:
        self._purge_expired()
        removed = self._sessions.pop(session_id, None)
        self._locks.pop(session_id, None)
        return removed is not None

    def list_sessions(self) -> list[dict[str, Any]]:
        self._purge_expired()
        return [session.to_summary() for session in self._sessions.values()]


session_store = SessionStore()
