"""
Base API Client

Abstract base class for CTI API clients.
"""

from __future__ import annotations

import logging
import random
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import requests

from cti_pipeline.config import PipelineConfig, get_config


logger = logging.getLogger(__name__)


class BaseClient(ABC):
    """
    Abstract base class for CTI API clients.

    Provides common functionality:
    - Session management with retry logic
    - Rate limiting handling
    - Backoff on errors

    Subclasses must implement:
    - source_name: Property returning the source identifier
    - base_url: Property returning the API base URL
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        """
        Initialize the client.

        Args:
            config: Pipeline configuration. Uses global config if not provided.
        """
        self.config = config or get_config()
        self._session: Optional[requests.Session] = None

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Return the source identifier."""
        pass

    @property
    @abstractmethod
    def base_url(self) -> str:
        """Return the API base URL."""
        pass

    @property
    def session(self) -> requests.Session:
        """Get or create the HTTP session."""
        if self._session is None:
            self._session = requests.Session()
            self._configure_session(self._session)
        return self._session

    def _configure_session(self, session: requests.Session) -> None:
        """
        Configure the session (headers, auth, etc.)

        Override in subclasses to add API keys, custom headers, etc.
        """
        session.headers.update({
            "User-Agent": "CTI-Pipeline/0.1.0",
            "Accept": "application/json",
        })

    def get(
        self,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Optional[Dict[str, Any]]:
        """
        Make a GET request with retry logic.

        Args:
            endpoint: API endpoint (appended to base_url)
            params: Query parameters
            **kwargs: Additional arguments passed to requests.get()

        Returns:
            JSON response as dict, or None on failure
        """
        url = f"{self.base_url}/{endpoint}"

        max_retries = self.config.api.max_retries
        backoff = self.config.api.backoff_factor
        timeout = self.config.api.request_timeout
        # Use (connect_timeout, read_timeout) to prevent indefinite hangs
        timeout_tuple = (min(timeout, 10), timeout)

        for attempt in range(max_retries):
            try:
                resp = self.session.get(url, params=params, timeout=timeout_tuple, **kwargs)

                # Rate limited
                if resp.status_code == 429:
                    retry_after = resp.headers.get("Retry-After")
                    if retry_after and retry_after.isdigit():
                        sleep_s = int(retry_after)
                    else:
                        sleep_s = backoff

                    sleep_s += random.uniform(0, 0.25)
                    if attempt < max_retries - 1:
                        logger.warning(f"Rate limited, sleeping {sleep_s:.1f}s")
                        time.sleep(sleep_s)
                        backoff *= 2
                        continue

                # Transient server errors
                if resp.status_code in (500, 502, 503, 504):
                    if attempt < max_retries - 1:
                        sleep_time = backoff + random.uniform(0, 0.25)
                        logger.warning(f"Server error {resp.status_code}, retrying in {sleep_time:.1f}s")
                        time.sleep(sleep_time)
                        backoff *= 2
                        continue

                if resp.status_code == 200:
                    return resp.json()

                # Non-retriable error
                logger.error(f"API error: {resp.status_code} - {endpoint}")
                return None

            except requests.exceptions.Timeout:
                if attempt < max_retries - 1:
                    logger.warning(f"Request timeout, retrying ({attempt + 1}/{max_retries})")
                    time.sleep(backoff)
                    backoff *= 2
                    continue
                logger.error(f"Request timeout after {max_retries} attempts")

            except requests.exceptions.RequestException as e:
                if attempt < max_retries - 1:
                    logger.warning(f"Request error: {e}, retrying ({attempt + 1}/{max_retries})")
                    time.sleep(backoff)
                    backoff *= 2
                    continue
                logger.error(f"Request failed: {e}")

        return None

    def close(self) -> None:
        """Close the HTTP session."""
        if self._session is not None:
            self._session.close()
            self._session = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

