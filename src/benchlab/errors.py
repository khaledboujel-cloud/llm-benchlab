"""Exception types used across the harness."""

from __future__ import annotations


class BenchlabError(Exception):
    """Base class for every error the harness raises deliberately."""


class ConfigError(BenchlabError):
    """A configuration file or environment variable is invalid."""


class BenchmarkError(BenchlabError):
    """A benchmark dataset is missing, malformed or failed validation."""


class ModelError(BenchlabError):
    """A model call failed.

    ``retryable`` is the adapter's judgement about whether repeating the exact
    same request can succeed: timeouts, transport failures and 429/5xx
    responses are retryable, a 400 is not. The runner honours this flag and
    never retries a request the server has explicitly rejected.
    """

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        retry_after_s: float | None = None,
        status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.retry_after_s = retry_after_s
        self.status = status
