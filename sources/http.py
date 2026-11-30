
"""Bounded retries for read-only API requests."""
import logging
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import requests

LOG = logging.getLogger(__name__)


def retry_delay(header: str, fallback: float) -> float:
    """Interpret Retry-After in seconds or as an HTTP date."""
    try:
        return max(0.0, float(header))
    except (ValueError, TypeError):
        try:
            when = parsedate_to_datetime(header)
            return max(
                0.0,
                (when - datetime.now(timezone.utc)).total_seconds()
            )
        except (ValueError, TypeError, OverflowError):
            return fallback


def get(url: str, params: dict, headers: dict | None = None,
        minimum_delay: float = 0) -> requests.Response:
    """Retry transient failures up to twice."""
    for attempt in range(3):
        delay = max(minimum_delay, 1.0)

        try:
            response = requests.get(
                url,
                params=params,
                headers=headers,
                timeout=(3, 12)
            )

            if response.status_code not in {408, 429, 500, 502, 503, 504}:
                response.raise_for_status()
                return response

            if attempt == 2:
                response.raise_for_status()

            delay = max(
                delay,
                retry_delay(response.headers.get("Retry-After", ""), delay)
            )

            if delay > 10:
                response.raise_for_status()

        except (requests.ConnectionError, requests.Timeout):
            if attempt == 2:
                raise

        LOG.warning("Retrying %s in %.1f seconds", url, delay)
        time.sleep(delay)

    raise RuntimeError("Retry loop exhausted.")
