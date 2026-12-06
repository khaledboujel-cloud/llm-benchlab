"""HTTP plumbing shared by the API adapters."""

from __future__ import annotations

from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from benchlab.errors import ModelError

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


def parse_retry_after(value: str | None) -> float | None:
    """Parse a ``Retry-After`` header, in seconds or as an HTTP date."""
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            moment = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=UTC)
        seconds = (moment - datetime.now(UTC)).total_seconds()
    return max(0.0, seconds)


def _error_message(response: httpx.Response) -> str:
    """Extract a short, useful message without dumping an entire HTML page."""
    try:
        payload = response.json()
    except ValueError:
        return response.text.strip()[:300] or response.reason_phrase
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            message = error.get("message")
            if isinstance(message, str):
                return message[:300]
        if isinstance(error, str):
            return error[:300]
        message = payload.get("message")
        if isinstance(message, str):
            return message[:300]
    return str(payload)[:300]


async def post_json(
    client: httpx.AsyncClient,
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float,
) -> dict[str, Any]:
    """POST JSON and translate every failure mode into a ``ModelError``.

    The helper deliberately does not retry: retrying is a policy decision that
    belongs to the runner, which sees the whole run and can back off around
    every adapter in the same way.
    """
    try:
        response = await client.post(url, json=payload, headers=headers, timeout=timeout_s)
    except httpx.TimeoutException as exc:
        raise ModelError(f"request to {url} timed out", retryable=True) from exc
    except httpx.TransportError as exc:
        raise ModelError(f"transport error calling {url}: {exc}", retryable=True) from exc

    if response.status_code >= 400:
        raise ModelError(
            f"HTTP {response.status_code} from {url}: {_error_message(response)}",
            retryable=response.status_code in RETRYABLE_STATUS,
            retry_after_s=parse_retry_after(response.headers.get("retry-after")),
            status=response.status_code,
        )
    try:
        data = response.json()
    except ValueError as exc:
        raise ModelError(f"response from {url} is not JSON", status=response.status_code) from exc
    if not isinstance(data, dict):
        raise ModelError(f"response from {url} is not a JSON object")
    return data
