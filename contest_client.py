from dataclasses import dataclass
from typing import Any

import httpx

from api_config import (
    CONTEST_SERVICE_BASE_URL,
    CONTEST_SERVICE_TIMEOUT_SECONDS,
)

_shared_http_client: httpx.AsyncClient | None = None


def _get_shared_http_client(timeout: float = CONTEST_SERVICE_TIMEOUT_SECONDS) -> httpx.AsyncClient:
    global _shared_http_client
    if _shared_http_client is None or _shared_http_client.is_closed:
        _shared_http_client = httpx.AsyncClient(timeout=timeout)
    return _shared_http_client


async def close_shared_http_client() -> None:
    """Close shared httpx.AsyncClient during app shutdown."""
    global _shared_http_client
    if _shared_http_client is not None and not _shared_http_client.is_closed:
        await _shared_http_client.aclose()
    _shared_http_client = None


class ContestParamsError(ValueError):
    """Raised when viewer query parameters violate /contest-details rules."""


class ContestServiceError(RuntimeError):
    """Raised when calling the contest microservice fails."""


@dataclass(frozen=True)
class ViewerIdentity:
    """Validated viewer identity and query parameters for /contest-details."""

    viewer_type: str
    query_params: dict[str, str]
    owner_key: str
    user_id: str | None = None
    user_name: str | None = None


def validate_viewer_params(
    viewer_type: str | None = None,
    user_id: str | None = None,
    user_name: str | None = None,
) -> ViewerIdentity:
    """Validate guest vs. registered viewer parameters for /contest-details.

    Rules:
    - type == "guest" (with no userId/userName) -> guest viewer
    - non-empty userName and userId (and type != "guest") -> registered viewer
    - missing, partial, or conflicting params -> ContestParamsError (HTTP 400)
    """
    clean_type = viewer_type.strip() if isinstance(viewer_type, str) else ""
    clean_user_id = user_id.strip() if isinstance(user_id, str) else ""
    clean_user_name = user_name.strip() if isinstance(user_name, str) else ""

    if clean_type == "guest":
        if clean_user_id or clean_user_name:
            raise ContestParamsError(
                "Conflicting parameters: type=guest cannot be combined with userId or userName."
            )
        return ViewerIdentity(
            viewer_type="guest",
            query_params={"type": "guest"},
            owner_key="guest",
        )

    if clean_type and clean_type != "registered":
        raise ContestParamsError(
            f'Invalid type "{clean_type}". Expected "guest" or omit type for a registered user.'
        )

    if clean_user_id and clean_user_name:
        return ViewerIdentity(
            viewer_type="registered",
            query_params={"userName": clean_user_name, "userId": clean_user_id},
            owner_key=f"registered:{clean_user_id}",
            user_id=clean_user_id,
            user_name=clean_user_name,
        )

    if clean_user_id or clean_user_name:
        raise ContestParamsError(
            "Partial user parameters: both userName and userId are required for a registered user."
        )

    raise ContestParamsError(
        "Missing viewer parameters: provide either type=guest or both userName and userId."
    )


async def fetch_contest_details(
    identity: ViewerIdentity,
    *,
    base_url: str = CONTEST_SERVICE_BASE_URL,
    timeout: float = CONTEST_SERVICE_TIMEOUT_SECONDS,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Fetch contest details JSON once from the second microservice."""
    url = f"{base_url.rstrip('/')}/contest-details"

    try:
        client = http_client if http_client is not None else _get_shared_http_client(timeout)
        response = await client.get(url, params=identity.query_params)
    except httpx.HTTPError as exc:
        detail = str(exc).strip() or repr(exc)
        raise ContestServiceError(
            f"Failed to reach contest microservice ({type(exc).__name__}): {detail}"
        ) from exc

    if response.status_code == 400:
        raise ContestParamsError(f"Contest service rejected parameters: {response.text}")

    if response.status_code >= 400:
        raise ContestServiceError(
            f"Contest service returned HTTP {response.status_code}: {response.text}"
        )

    try:
        payload = response.json()
    except ValueError as exc:
        raise ContestServiceError("Contest service returned invalid JSON.") from exc

    if not isinstance(payload, dict):
        raise ContestServiceError("Contest service response must be a JSON object.")

    return payload
