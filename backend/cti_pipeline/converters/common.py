"""
Common utilities for CTI converters.

This module provides shared functionality for all converters:
- Dataclasses for standalone mode (when pipeline imports aren't available)
- Path utilities
- Helper functions
- API client base class

Import this instead of duplicating code in each converter.
"""

from __future__ import annotations

import hashlib
import logging
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import requests

logger = logging.getLogger(__name__)


# =============================================================================
# Path Utilities
# =============================================================================

def _get_backend_dir() -> Path:
    """Find the backend directory from any converter location."""
    current = Path(__file__).resolve().parent
    # converters -> cti_pipeline -> backend
    for p in [current] + list(current.parents):
        if p.name == "backend" and (p / "cti_pipeline").is_dir():
            return p
    return current.parent.parent


def _get_data_dir() -> Path:
    """Get the data directory."""
    return _get_backend_dir() / "data"


def get_source_paths(source_name: str) -> Dict[str, Path]:
    """
    Get standard paths for a source.

    Args:
        source_name: Source identifier (e.g., 'malwarebazaar', 'threatfox')

    Returns:
        Dict with 'output_dir' and 'raw_dir' paths
    """
    data_dir = _get_data_dir()

    # Map source names to directory names (handle casing)
    dir_names = {
        "malwarebazaar": "malwareBazaar",
        "threatfox": "threatFox",
        "urlhaus": "urlHaus",
        "alienvault": "alienVault",
    }
    dir_name = dir_names.get(source_name.lower(), source_name)

    return {
        "output_dir": data_dir / "processed" / dir_name,
        "raw_dir": data_dir / "raw" / dir_name,
    }


def fix_import_path() -> bool:
    """
    Add backend directory to sys.path for direct execution.

    Call this at module level in converters that can be run standalone.

    Returns:
        True if path was added, False if already present
    """
    backend_dir = _get_backend_dir()
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))
        return True
    return False


# =============================================================================
# Standalone Dataclasses (for when pipeline imports aren't available)
# =============================================================================

@dataclass
class ConverterOptions:
    """Options for converter execution."""
    max_rows: int = 0
    max_tags: int = 10
    emit_mode: str = "both"  # "sqlite", "csv", or "both"


@dataclass
class OutputPaths:
    """Paths to output files."""
    base_dir: Path = None
    nodes: Path = None
    edges: Path = None
    kv: Path = None
    # Aliases for compatibility
    nodes_file: Path = None
    edges_file: Path = None
    kv_file: Path = None
    db_file: Path = None


@dataclass
class ConversionResult:
    """Result of a conversion operation."""
    success: bool = False
    rows_processed: int = 0
    nodes_emitted: int = 0
    edges_emitted: int = 0
    kv_emitted: int = 0
    duration_seconds: float = 0.0
    output_paths: OutputPaths = None
    error: str = None


# =============================================================================
# Relation Constants (imported from canonical vocabulary)
# =============================================================================

try:
    from cti_pipeline.graph.relations import (
        REPORTS, HAS_FILE_TYPE, CLASSIFIED_AS, HAS_TAG,
        HAS_THREAT, HAS_IOC_TYPE, HOSTED_ON, DELIVERS,
        LOCATED_IN, IN_ASN, ASSOCIATED_WITH_FILE,
        ASSOCIATED_WITH_URL, RESOLVES_TO, ATTRIBUTED_TO, MENTIONS,
    )
except ImportError:
    # Fallback for standalone usage without full pipeline
    REPORTS = "REPORTS"
    HAS_FILE_TYPE = "HAS_FILE_TYPE"
    CLASSIFIED_AS = "CLASSIFIED_AS"
    HAS_TAG = "HAS_TAG"
    HAS_THREAT = "HAS_THREAT"
    HAS_IOC_TYPE = "HAS_IOC_TYPE"
    HOSTED_ON = "HOSTED_ON"
    DELIVERS = "DELIVERS"
    LOCATED_IN = "LOCATED_IN"
    IN_ASN = "IN_ASN"
    ASSOCIATED_WITH_FILE = "ASSOCIATED_WITH_FILE"
    ASSOCIATED_WITH_URL = "ASSOCIATED_WITH_URL"
    RESOLVES_TO = "RESOLVES_TO"
    ATTRIBUTED_TO = "ATTRIBUTED_TO"
    MENTIONS = "MENTIONS"


# =============================================================================
# Helper Functions
# =============================================================================

def is_scalar(v: Any) -> bool:
    """Check if value is a scalar type (str, int, float, bool)."""
    return isinstance(v, (str, int, float, bool))


def safe_str(x: Any) -> str:
    """Convert value to string, handling None."""
    if x is None:
        return ""
    return str(x)


def stable_id(prefix: str, value: Any) -> str:
    """
    Generate deterministic node ID: prefix:sha1(value).

    This is a standalone version compatible with graph/node_utils.make_node_id().

    Args:
        prefix: Node type prefix
        value: Value to hash

    Returns:
        ID in format "prefix:sha1hash"
    """
    v = "" if value is None else str(value)
    h = hashlib.sha1(v.encode("utf-8", errors="ignore")).hexdigest()
    return f"{prefix}:{h}"


def make_node_id(node_type: str, value: str) -> str:
    """
    Create deterministic node ID using SHA256.

    Alternative to stable_id() that uses SHA256 and truncates.

    Args:
        node_type: Type of node
        value: Node value

    Returns:
        16-character hex ID
    """
    raw = f"{node_type}:{value}".lower()
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def make_edge_key(src_id: str, relation: str, dst_id: str) -> str:
    """Create deterministic edge key for deduplication."""
    return f"{src_id}|{relation}|{dst_id}"


# =============================================================================
# API Client Base Class
# =============================================================================

class APIClient:
    """
    Base API client with session management and retry logic.

    Subclass and set BASE_URL and AUTH_HEADER_NAME for specific APIs.

    Example:
        class MalwareBazaarClient(APIClient):
            BASE_URL = "https://mb-api.abuse.ch/api/v1/"
            AUTH_HEADER_NAME = "Auth-Key"
    """

    BASE_URL: str = ""
    AUTH_HEADER_NAME: str = "Auth-Key"

    _session: Optional[requests.Session] = None

    def __init__(self, api_key: str = "", timeout: int = 30, max_retries: int = 4):
        """
        Initialize API client.

        Args:
            api_key: API key for authentication
            timeout: Request timeout in seconds
            max_retries: Maximum retry attempts
        """
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries

    def get_session(self) -> requests.Session:
        """Get or create reusable HTTP session."""
        if self._session is None:
            self._session = requests.Session()
            if self.api_key and self.AUTH_HEADER_NAME:
                self._session.headers.update({self.AUTH_HEADER_NAME: self.api_key})
        return self._session

    def _request(
        self,
        method: str,
        endpoint: str,
        params: Dict = None,
        data: Dict = None,
        json_data: Dict = None,
    ) -> Optional[Dict]:
        """
        Make API request with retry and exponential backoff.

        Args:
            method: HTTP method ('GET' or 'POST')
            endpoint: API endpoint (appended to BASE_URL)
            params: Query parameters
            data: Form data (for POST)
            json_data: JSON data (for POST)

        Returns:
            Response JSON or None on failure
        """
        session = self.get_session()
        url = f"{self.BASE_URL.rstrip('/')}/{endpoint.lstrip('/')}" if endpoint else self.BASE_URL
        backoff = 1.0

        for attempt in range(self.max_retries):
            try:
                if method.upper() == "GET":
                    resp = session.get(url, params=params, timeout=self.timeout)
                else:
                    resp = session.post(url, params=params, data=data, json=json_data, timeout=self.timeout)

                # Rate limiting
                if resp.status_code == 429:
                    retry_after = resp.headers.get("Retry-After")
                    sleep_s = int(retry_after) if retry_after and retry_after.isdigit() else backoff
                    sleep_s += random.uniform(0, 0.25)
                    if attempt < self.max_retries - 1:
                        logger.warning(f"Rate limited, sleeping {sleep_s:.1f}s...")
                        time.sleep(sleep_s)
                        backoff *= 2
                        continue

                # Server errors
                if resp.status_code in (500, 502, 503, 504):
                    if attempt < self.max_retries - 1:
                        time.sleep(backoff + random.uniform(0, 0.25))
                        backoff *= 2
                        continue

                # Success
                if resp.status_code == 200:
                    return resp.json()

                logger.warning(f"API Error: {resp.status_code} - {url}")
                return None

            except requests.exceptions.Timeout:
                if attempt < self.max_retries - 1:
                    logger.warning(f"Timeout, retrying ({attempt + 1}/{self.max_retries})...")
                    time.sleep(backoff + random.uniform(0, 0.25))
                    backoff *= 2
                    continue
                logger.error(f"Timeout after {self.max_retries} attempts: {url}")
                return None

            except Exception as e:
                if attempt < self.max_retries - 1:
                    time.sleep(backoff + random.uniform(0, 0.25))
                    backoff *= 2
                    continue
                logger.error(f"Request failed: {e}")
                return None

        return None

    def get(self, endpoint: str = "", params: Dict = None) -> Optional[Dict]:
        """Make GET request."""
        return self._request("GET", endpoint, params=params)

    def post(self, endpoint: str = "", data: Dict = None, json_data: Dict = None) -> Optional[Dict]:
        """Make POST request."""
        return self._request("POST", endpoint, data=data, json_data=json_data)


# =============================================================================
# Import helpers - try pipeline imports, fall back to local definitions
# =============================================================================

def get_pipeline_imports():
    """
    Try to import from pipeline, return tuple of (success, imports_dict).

    Usage:
        success, imports = get_pipeline_imports()
        if success:
            GraphEmitter = imports['GraphEmitter']
            OutputPaths = imports['OutputPaths']
        else:
            # Use local fallbacks
    """
    try:
        from cti_pipeline.converters.base import BaseConverter
        from cti_pipeline.converters.base import ConverterOptions as PipelineConverterOptions
        from cti_pipeline.converters.base import ConversionResult as PipelineConversionResult
        from cti_pipeline.graph.emitter import GraphEmitter, OutputPaths as PipelineOutputPaths
        from cti_pipeline.config import PipelineConfig

        return True, {
            'BaseConverter': BaseConverter,
            'ConverterOptions': PipelineConverterOptions,
            'ConversionResult': PipelineConversionResult,
            'GraphEmitter': GraphEmitter,
            'OutputPaths': PipelineOutputPaths,
            'PipelineConfig': PipelineConfig,
        }
    except ImportError:
        return False, {}


def get_relation_imports():
    """
    Return dict with relation constants.

    Constants are imported from graph.relations at module level (with fallback).
    This function exists for backward compatibility.
    """
    return {
        'REPORTS': REPORTS,
        'HAS_FILE_TYPE': HAS_FILE_TYPE,
        'CLASSIFIED_AS': CLASSIFIED_AS,
        'HAS_TAG': HAS_TAG,
        'HAS_THREAT': HAS_THREAT,
        'HAS_IOC_TYPE': HAS_IOC_TYPE,
        'HOSTED_ON': HOSTED_ON,
        'DELIVERS': DELIVERS,
    }
