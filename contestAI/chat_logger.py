import asyncio
import hashlib
import logging
from datetime import datetime, timezone
from typing import Any

import certifi
from pymongo import AsyncMongoClient

from api_config import MONGODB_DB_NAME, MONGODB_LOG_COLLECTION, MONGODB_URI

logger = logging.getLogger("uvicorn.error")


def hash_guest_key(rate_key: str) -> str | None:
    """Return an anonymized hash key for guests so raw IPs are not stored."""
    if not rate_key.startswith("guest:"):
        return None
    raw_ip = rate_key.split(":", 1)[1]
    digest = hashlib.sha256(raw_ip.encode("utf-8")).hexdigest()[:16]
    return f"guest:{digest}"


class ContestChatLogger:
    """Async background logger storing contest AI chat turns & statuses in MongoDB."""

    def __init__(
        self,
        *,
        mongo_uri: str = MONGODB_URI,
        db_name: str = MONGODB_DB_NAME,
        collection_name: str = MONGODB_LOG_COLLECTION,
        in_memory_only: bool = False,
    ) -> None:
        self._mongo_uri = mongo_uri
        self._db_name = db_name
        self._collection_name = collection_name
        self._in_memory_only = in_memory_only
        self._client: AsyncMongoClient | None = None
        self._pending_tasks: set[asyncio.Task[Any]] = set()
        self._memory_logs: list[dict[str, Any]] = []

    def _get_collection(self):
        if self._in_memory_only or not self._mongo_uri:
            return None
        if self._client is None:
            kwargs: dict[str, Any] = {
                "serverSelectionTimeoutMS": 5000,
                "connectTimeoutMS": 5000,
            }
            uri_lower = self._mongo_uri.lower()
            if self._mongo_uri.startswith("mongodb+srv://") or "tls=true" in uri_lower or "ssl=true" in uri_lower:
                kwargs["tlsCAFile"] = certifi.where()
            self._client = AsyncMongoClient(self._mongo_uri, **kwargs)
        return self._client[self._db_name][self._collection_name]

    @staticmethod
    def build_entry(
        *,
        session_id: str | None = None,
        viewer: dict[str, Any] | None = None,
        rate_key: str = "",
        message: str,
        reply: str = "",
        status: str = "success",
        error_detail: str | None = None,
        endpoint: str = "/api/sessions/chat",
        cache_hit: bool | None = None,
        quota: dict[str, Any] | None = None,
        ttfb_ms: float | None = None,
        total_ms: float | None = None,
    ) -> dict[str, Any]:
        viewer_info = viewer or {}
        viewer_type = viewer_info.get("type") or ("registered" if viewer_info.get("userId") else "guest")
        now_dt = datetime.now(timezone.utc)
        return {
            "sessionId": session_id,
            "viewerType": viewer_type,
            "userId": viewer_info.get("userId"),
            "userName": viewer_info.get("userName"),
            "guestKey": hash_guest_key(rate_key) if viewer_type == "guest" else None,
            "message": message,
            "reply": reply,
            "status": status,
            "errorDetail": error_detail,
            "endpoint": endpoint,
            "cacheHit": cache_hit,
            "quotaUsed": quota.get("used") if quota else None,
            "quotaRemaining": quota.get("remaining") if quota else None,
            "ttfbMs": ttfb_ms,
            "totalMs": total_ms,
            "createdAt": now_dt.isoformat(),
        }

    async def log_turn(self, **kwargs: Any) -> dict[str, Any]:
        entry = self.build_entry(**kwargs)
        collection = self._get_collection()
        if collection is None:
            self._memory_logs.append(entry)
            return entry

        try:
            doc = dict(entry)
            result = await collection.insert_one(doc)
            entry["_id"] = str(result.inserted_id)
        except Exception as exc:
            logger.warning("Failed to write contest chat log to MongoDB: %s", exc)
        return entry

    def schedule_log(self, **kwargs: Any) -> None:
        """Fire-and-forget log task so chat latency is unaffected."""
        task = asyncio.create_task(self.log_turn(**kwargs))
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)

    async def query_logs(
        self,
        *,
        limit: int = 50,
        status: str | None = None,
        viewer_type: str | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        safe_limit = max(1, min(limit, 200))
        filters: dict[str, Any] = {}
        if status:
            filters["status"] = status
        if viewer_type:
            filters["viewerType"] = viewer_type
        if user_id:
            filters["userId"] = user_id

        collection = self._get_collection()
        if collection is None:
            matched = [
                item
                for item in self._memory_logs
                if (not status or item.get("status") == status)
                and (not viewer_type or item.get("viewerType") == viewer_type)
                and (not user_id or item.get("userId") == user_id)
            ]
            recent = list(reversed(matched))[:safe_limit]
            return self._build_summary(matched, recent)

        total_logs = await collection.count_documents(filters)
        cursor = collection.find(filters).sort("createdAt", -1).limit(safe_limit)
        recent_docs = []
        async for doc in cursor:
            doc["_id"] = str(doc["_id"])
            recent_docs.append(doc)

        reg_ids = [
            uid for uid in await collection.distinct("userId", filters) if uid
        ]
        guest_keys = [
            gk for gk in await collection.distinct("guestKey", filters) if gk
        ]
        pipeline = [
            {"$match": filters},
            {"$group": {"_id": "$status", "count": {"$sum": 1}}},
        ]
        status_counts: dict[str, int] = {}
        async for row in await collection.aggregate(pipeline):
            if row.get("_id"):
                status_counts[str(row["_id"])] = int(row["count"])

        return {
            "storage": "mongodb",
            "totalLogs": total_logs,
            "uniqueRegisteredUsers": len(reg_ids),
            "uniqueGuests": len(guest_keys),
            "statusCounts": status_counts,
            "logs": recent_docs,
        }

    @staticmethod
    def _build_summary(
        all_matched: list[dict[str, Any]],
        recent: list[dict[str, Any]],
    ) -> dict[str, Any]:
        reg_ids = {item.get("userId") for item in all_matched if item.get("userId")}
        guest_keys = {item.get("guestKey") for item in all_matched if item.get("guestKey")}
        status_counts: dict[str, int] = {}
        for item in all_matched:
            st = str(item.get("status") or "unknown")
            status_counts[st] = status_counts.get(st, 0) + 1
        return {
            "storage": "memory",
            "totalLogs": len(all_matched),
            "uniqueRegisteredUsers": len(reg_ids),
            "uniqueGuests": len(guest_keys),
            "statusCounts": status_counts,
            "logs": recent,
        }

    async def flush_and_close(self) -> None:
        if self._pending_tasks:
            await asyncio.gather(*list(self._pending_tasks), return_exceptions=True)
        if self._client is not None:
            await self._client.close()
            self._client = None


chat_logger = ContestChatLogger()
