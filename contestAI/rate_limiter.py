import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import Request

from api_config import DAILY_CHAT_LIMIT
from contestAI.session_store import SessionData

IST = timezone(timedelta(hours=5, minutes=30))


class DailyLimitExceeded(Exception):
    """Raised when a user or guest IP exhausts their daily chat allowance."""

    def __init__(self, *, limit: int, retry_after: int, resets_at: str) -> None:
        self.limit = limit
        self.retry_after = retry_after
        self.resets_at = resets_at
        super().__init__(
            f"Daily chat limit ({limit}/day) reached. Please try again after midnight IST."
        )


@dataclass
class DailyUsage:
    date_key: str
    used: int = 0


def resolve_rate_limit_key(session: SessionData, request: Request) -> str:
    """Identify the rate-limit bucket: user:<userId> for registered, guest:<ip> for guests."""
    if session.viewer.get("type") == "registered" and session.viewer.get("userId"):
        return f"user:{session.viewer['userId']}"

    client_ip = request.headers.get("cf-connecting-ip", "").strip()
    if not client_ip:
        forwarded_for = request.headers.get("x-forwarded-for", "")
        if forwarded_for:
            client_ip = forwarded_for.split(",")[0].strip()
    if not client_ip:
        client_ip = request.headers.get("x-real-ip", "").strip()
    if not client_ip and request.client:
        client_ip = request.client.host
    return f"guest:{client_ip or 'unknown'}"


class DailyRateLimiter:
    """In-memory per-calendar-day quota limiter with reserve/refund support."""

    def __init__(
        self,
        max_per_day: int = DAILY_CHAT_LIMIT,
        tz: timezone = IST,
    ) -> None:
        self.max_per_day = max_per_day
        self.tz = tz
        self._usage: dict[str, DailyUsage] = {}
        self._lock = asyncio.Lock()

    def _window_info(self, now: datetime | None = None) -> tuple[str, int, str]:
        current = datetime.now(self.tz) if now is None else now.astimezone(self.tz)
        next_midnight = (current + timedelta(days=1)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        retry_after = max(1, int((next_midnight - current).total_seconds()))
        return current.date().isoformat(), retry_after, next_midnight.isoformat()

    def _purge_stale(self, today: str) -> None:
        stale_keys = [k for k, entry in self._usage.items() if entry.date_key != today]
        for k in stale_keys:
            self._usage.pop(k, None)

    async def reserve(self, key: str, *, now: datetime | None = None) -> dict[str, Any]:
        """Reserve 1 daily chat slot under lock; raises DailyLimitExceeded if exhausted."""
        today, retry_after, resets_at = self._window_info(now)
        async with self._lock:
            self._purge_stale(today)
            entry = self._usage.get(key)
            if entry is None:
                entry = DailyUsage(date_key=today, used=0)
                self._usage[key] = entry

            if entry.used >= self.max_per_day:
                raise DailyLimitExceeded(
                    limit=self.max_per_day,
                    retry_after=retry_after,
                    resets_at=resets_at,
                )

            entry.used += 1
            return {
                "limit": self.max_per_day,
                "used": entry.used,
                "remaining": self.max_per_day - entry.used,
                "resetsAt": resets_at,
            }

    async def refund(self, key: str, *, now: datetime | None = None) -> None:
        """Release 1 reserved slot if generation failed before delivering a reply."""
        today, _, _ = self._window_info(now)
        async with self._lock:
            entry = self._usage.get(key)
            if entry and entry.date_key == today and entry.used > 0:
                entry.used -= 1


daily_rate_limiter = DailyRateLimiter()
