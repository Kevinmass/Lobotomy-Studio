"""
Retry policy for job execution in AI Studio Local.

Provides configurable retry logic with exponential backoff
for handling transient failures during generation.
"""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass
from typing import Callable, Optional

logger = logging.getLogger(__name__)


@dataclass
class RetryPolicy:
    """Configuration for retry behaviour.

    Implements exponential backoff with jitter:
        delay = base_delay * (2 ** attempt) + random_jitter

    The maximum delay is capped at ``max_delay_seconds``.
    """

    max_retries: int = 3
    base_delay_seconds: float = 5.0
    max_delay_seconds: float = 120.0
    jitter_seconds: float = 1.0

    def __post_init__(self) -> None:
        """Validate retry policy fields."""
        if self.max_retries < 0 or self.max_retries > 10:
            raise ValueError(
                f"max_retries must be between 0 and 10, got {self.max_retries}"
            )
        if self.base_delay_seconds < 0:
            raise ValueError(
                f"base_delay_seconds must be >= 0, got {self.base_delay_seconds}"
            )
        if self.max_delay_seconds < self.base_delay_seconds:
            raise ValueError(
                f"max_delay_seconds ({self.max_delay_seconds}) must be >= "
                f"base_delay_seconds ({self.base_delay_seconds})"
            )

    def get_delay(self, attempt: int) -> float:
        """Calculate the delay before the next retry.

        Args:
            attempt: The zero-based retry attempt number.

        Returns:
            Delay in seconds.
        """
        if attempt <= 0:
            return 0.0
        delay = self.base_delay_seconds * (2 ** (attempt - 1))
        delay = min(delay, self.max_delay_seconds)
        # Add jitter: +/- jitter_seconds
        jitter = random.uniform(-self.jitter_seconds, self.jitter_seconds)
        return max(0.0, delay + jitter)

    def should_retry(self, attempt: int, error: Exception) -> bool:
        """Determine whether another retry should be attempted.

        Args:
            attempt: The number of retries already performed.
            error: The exception that caused the failure.

        Returns:
            True if another retry should be attempted.
        """
        return attempt < self.max_retries

    def sleep_before_retry(self, attempt: int) -> None:
        """Sleep for the appropriate delay before retrying.

        Args:
            attempt: The zero-based retry attempt number.
        """
        delay = self.get_delay(attempt)
        if delay > 0:
            logger.info(f"Retrying in {delay:.1f}s (attempt {attempt + 1}/{self.max_retries})")
            time.sleep(delay)


def with_retry(
    fn: Callable[[], bool],
    policy: RetryPolicy,
    on_failure: Optional[Callable[[int, Exception], None]] = None,
) -> bool:
    """Execute a function with retry logic.

    Args:
        fn: The function to execute. Should return True on success, raise on failure.
        policy: The retry policy to use.
        on_failure: Optional callback called on each failure with (attempt, error).

    Returns:
        True if the function succeeded within the retry budget, False otherwise.
    """
    last_error: Optional[Exception] = None
    for attempt in range(policy.max_retries + 1):
        try:
            result = fn()
            if result:
                return True
            # Function returned False without raising — treat as failure
            last_error = RuntimeError("Function returned False")
        except Exception as e:
            last_error = e

        if on_failure is not None:
            on_failure(attempt, last_error)

        if not policy.should_retry(attempt, last_error):
            break

        if attempt < policy.max_retries:
            policy.sleep_before_retry(attempt)

    logger.error(f"All {policy.max_retries} retries exhausted. Last error: {last_error}")
    return False