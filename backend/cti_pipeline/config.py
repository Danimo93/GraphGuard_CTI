"""
CTI Pipeline Configuration

Centralized configuration for all pipeline components.
Edit the config dictionaries below to change pipeline behavior.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


# =============================================================================
# USER-EDITABLE CONFIGURATION (Edit these!)
# =============================================================================

# Converter Configuration (Dump Files → Graph)
CONVERTER_CONFIG = {
    # Maximum rows to process per source (0 = unlimited)
    # Note: This is PER SOURCE, so total will be this × number of sources
    "max_rows": 1_000_000,  # 1M rows per source

    # Maximum tags to include per item
    "max_tags": 5,

    # Output format: "both" (CSV + SQLite), "sqlite", or "csv"
    "emit_mode": "both",

    # Force re-conversion of dumps even if data already exists
    # Set to True if you want to re-process dumps (e.g., after changing max_rows)
    "force_reconvert": True,

    # Which sources to convert (set to False to skip)
    # NOTE: AlienVault has NO dump file - it's API-only!
    "sources": {
        "malwarebazaar": True,
        "threatfox": True,
        "urlhaus": True,
        "alienvault": True,  # API-only source (no dump)
    },

    # Performance tuning (SQLite) - usually don't need to change these
    "sqlite_batch_size": 100_000,
    "sqlite_commit_every": 2_000_000,
    "sqlite_cache_size_kb": 1_024_000,
}

# Unification Configuration (Multiple Sources → One Graph)
UNIFICATION_CONFIG = {
    # Which sources to include in unification (set to False to skip)
    "sources": {
        "malwarebazaar": True,
        "threatfox": True,
        "urlhaus": True,
        "alienvault": True,
    },

    # Create timestamped output files
    "use_timestamps": False,

    # Output format
    "emit_mode": "both",
}

# GNN Dataset Configuration (Unified graph → training graph + splits)
# These are the settings the thesis graph was built with (57,433 nodes,
# 358,529 edges), read back from data/ml/gnn_splits.pt. Used by both
# run_pipeline.py and create_gnn_dataset.py; other values give a different
# graph, so results won't match final_results.md.
GNN_DATASET_CONFIG = {
    "subsample_strategy": "node-first",
    "max_nodes": 100_000,   # target before the k-core filter; 57,433 remain after it
    "max_edges": 0,         # only used by the legacy edge-first strategy
    "kcore_k": 3,
    "seed": 42,
    "val_ratio": 0.15,
    "test_ratio": 0.15,
    "neg_ratio": 1,
    "use_debiased": True,
}

# API Enrichment Configuration (Periodic Updates)
API_ENRICHMENT_CONFIG = {
    # Enable API enrichment (set to True when ready)
    "enabled": True,

    # Max items to process per API source (per pipeline run):
    #   MalwareBazaar: 100 = fetch + detail 100 samples → 100 rows
    #   ThreatFox:     100 = keep 100 IOCs from recent feed → 100 rows
    #   URLhaus:       100 = fetch + detail 100 URLs → 100 rows
    #   AlienVault:    100 = extra metadata for 100 indicators (does NOT
    #                  limit how many indicators become nodes — that's
    #                  controlled by alienvault_max_pulses/indicators_per_pulse)
    "max_samples": 100,

    # API-specific settings
    "malwarebazaar_selector": "100",  # "100" = latest 100 samples, "time" = last 24h
    "threatfox_days": 7,              # Days to look back (max allowed by API is 7)
    "urlhaus_days": 1,

    # AlienVault OTX settings
    # 0 = fetch ALL available (can be 6000+ pulses → takes 2+ hours!)
    # 200 pulses ≈ 12K indicators, 1000 pulses ≈ 50K indicators.
    # Recommended: 500-1000 for good coverage without excessive runtime.
    "alienvault_max_pulses": 1000,              # 0 = all (slow!), 1000 = ~30 min
    "alienvault_indicators_per_pulse": 0,   # 0 = all indicators per pulse

    # Delay between API calls (seconds).
    # OTX rate limit is ~60 requests/min for free accounts.
    # 0.3s = ~200 req/min (safe for most accounts).
    # 0.1s = ~600 req/min (may hit rate limits on free accounts).
    "api_delay": 0.3,
}

# Neo4j Configuration (Optional Visualization)
NEO4J_CONFIG = {
    "uri": "neo4j://127.0.0.1:7687",
    "database": "neo4j",
    "user": "neo4j",
    "password": "",  # set NEO4J_PASSWORD in backend/.env
    "batch_size": 1000,
}


# =============================================================================
# SYSTEM CONFIGURATION (Auto-detected, usually don't edit)
# =============================================================================


def _get_project_root() -> Path:
    """Find project root by looking for known markers."""
    current = Path(__file__).resolve().parent
    for p in [current] + list(current.parents):
        if (p / "backend").is_dir() and (p / "README.md").exists():
            return p
    # Fallback: assume we're in backend/cti_pipeline
    return current.parents[1]


def _get_backend_dir() -> Path:
    """Find backend directory."""
    current = Path(__file__).resolve().parent
    for p in [current] + list(current.parents):
        if p.name == "backend" and (p / "cti_pipeline").is_dir():
            return p
    # Fallback
    return _get_project_root() / "backend"


@dataclass
class PathConfig:
    """Paths configuration for data storage."""

    project_root: Path = field(default_factory=_get_project_root)
    backend_dir: Path = field(default_factory=_get_backend_dir)

    @property
    def data_dir(self) -> Path:
        return self.backend_dir / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def unified_dir(self) -> Path:
        return self.data_dir / "unified"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    def source_raw_dir(self, source: str) -> Path:
        """Get raw data directory for a specific source."""
        return self.raw_dir / source.lower()

    def source_processed_dir(self, source: str) -> Path:
        """Get processed data directory for a specific source."""
        return self.processed_dir / source.lower()

    def ensure_dirs(self) -> None:
        """Create all necessary directories."""
        for d in [self.raw_dir, self.processed_dir, self.unified_dir, self.models_dir]:
            d.mkdir(parents=True, exist_ok=True)


@dataclass
class ConverterConfig:
    """Configuration for data converters (reads from CONVERTER_CONFIG dict above)."""

    # Processing limits - defaults from CONVERTER_CONFIG
    max_rows: int = field(default_factory=lambda: CONVERTER_CONFIG["max_rows"])
    max_tags: int = field(default_factory=lambda: CONVERTER_CONFIG["max_tags"])
    chunk_size: int = 10_000  # For internal batching

    # Output format
    emit_mode: str = field(default_factory=lambda: CONVERTER_CONFIG["emit_mode"])

    # SQLite performance tuning
    sqlite_commit_every: int = field(default_factory=lambda: CONVERTER_CONFIG["sqlite_commit_every"])
    sqlite_batch_size: int = field(default_factory=lambda: CONVERTER_CONFIG["sqlite_batch_size"])
    sqlite_cache_size_kb: int = field(default_factory=lambda: CONVERTER_CONFIG["sqlite_cache_size_kb"])


@dataclass
class Neo4jConfig:
    """Neo4j database configuration (reads from NEO4J_CONFIG dict or env vars)."""

    uri: str = field(default_factory=lambda: os.getenv("NEO4J_URI", NEO4J_CONFIG["uri"]))
    user: str = field(default_factory=lambda: os.getenv("NEO4J_USER", NEO4J_CONFIG["user"]))
    password: str = field(default_factory=lambda: os.getenv("NEO4J_PASSWORD", NEO4J_CONFIG["password"]))
    database: str = field(default_factory=lambda: os.getenv("NEO4J_DATABASE", NEO4J_CONFIG["database"]))


@dataclass
class ApiConfig:
    """API client configuration."""

    # AlienVault OTX
    otx_api_key: str = field(
        default_factory=lambda: os.getenv("OTX_API_KEY", "")
    )
    otx_base_url: str = "https://otx.alienvault.com/api/v1"

    # Request settings
    request_timeout: int = 60
    max_retries: int = 4
    backoff_factor: float = 1.0


@dataclass
class PipelineConfig:
    """Master configuration combining all sub-configs."""

    paths: PathConfig = field(default_factory=PathConfig)
    converter: ConverterConfig = field(default_factory=ConverterConfig)
    neo4j: Neo4jConfig = field(default_factory=Neo4jConfig)
    api: ApiConfig = field(default_factory=ApiConfig)

    # Logging
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    def ensure_dirs(self) -> None:
        """Create all necessary directories."""
        self.paths.ensure_dirs()


# Global default config instance
_config: Optional[PipelineConfig] = None


def get_config() -> PipelineConfig:
    """Get the global pipeline configuration."""
    global _config
    if _config is None:
        _config = PipelineConfig()
    return _config


def set_config(config: PipelineConfig) -> None:
    """Override the global configuration."""
    global _config
    _config = config

