"""
AlienVault OTX Converter

Converts AlienVault OTX API data to graph format.

Since OTX has no bulk download, this converter:
1. Collects data from API -> saves to JSON cache
2. Converts JSON cache -> graph (SQLite or CSV)

Output: backend/data/processed/alienVault/
"""

from __future__ import annotations

import logging
import re
import os
import hashlib
import time
import json
import csv
import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import quote
from typing import Optional, Dict, List, Any, NamedTuple

# -----------------------------------------------------------------------------
# Common imports (handles pipeline vs standalone mode)
# -----------------------------------------------------------------------------
from cti_pipeline.converters.common import (
    get_source_paths,
    ConverterOptions,
    OutputPaths,
    ConversionResult,
    is_scalar,
    stable_id,
    APIClient,
    REPORTS,
    HAS_THREAT,
    HAS_TAG,
    HAS_IOC_TYPE,
    CLASSIFIED_AS,
    LOCATED_IN,
    IN_ASN,
    ASSOCIATED_WITH_FILE,
    ASSOCIATED_WITH_URL,
    RESOLVES_TO,
    ATTRIBUTED_TO,
    MENTIONS,
)

# Try pipeline imports for enhanced functionality
try:
    from cti_pipeline.converters.base import BaseConverter
    from cti_pipeline.graph.emitter import GraphEmitter
    from cti_pipeline.graph.node_utils import infer_ioc_node
    HAS_PIPELINE = True
except ImportError:
    HAS_PIPELINE = False
    infer_ioc_node = None

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# Paths (using common module)
# -----------------------------------------------------------------------------
_paths = get_source_paths("alienvault")
CTI_GNN_OUTPUT_DIR = _paths["output_dir"]
CTI_GNN_RAW_DIR = _paths["raw_dir"]

# Relations are now imported from common.py (canonical vocabulary)

_TAG_SPLIT = re.compile(r"[,|]")

# -----------------------------------------------------------------------------
# API Client
# -----------------------------------------------------------------------------
OTX_API_KEY = os.getenv("OTX_API_KEY", "")  # set in backend/.env


class AlienVaultAPI(APIClient):
    """AlienVault OTX API client."""
    BASE_URL = "https://otx.alienvault.com/api/v1/"
    AUTH_HEADER_NAME = "X-OTX-API-KEY"


_client: Optional[AlienVaultAPI] = None


def _get_client() -> AlienVaultAPI:
    """Get or create API client."""
    global _client
    if _client is None:
        _client = AlienVaultAPI(api_key=OTX_API_KEY)
        # OTX also needs Content-Type header
        _client.get_session().headers.update({"Content-Type": "application/json"})
    return _client


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def path_escape(value: str) -> str:
    """Escape indicator values for URL path segments."""
    if value is None:
        return ""
    return quote(str(value), safe="")


# -----------------------------------------------------------------------------
# API Functions
# -----------------------------------------------------------------------------

def api_get(endpoint: str, params: dict = None) -> Optional[dict]:
    """Make API GET request."""
    client = _get_client()
    return client.get(endpoint, params=params)


def get_me() -> Optional[dict]:
    """GET /api/v1/user/me - Validate API key."""
    return api_get("user/me")


def get_subscribed_pulses(limit: int = 50, page: int = 1) -> Optional[Dict[str, Any]]:
    """GET /api/v1/pulses/subscribed - Get subscribed pulses."""
    return api_get("pulses/subscribed", params={"limit": limit, "page": page})


def get_activity_pulses(limit: int = 50, page: int = 1) -> Optional[Dict[str, Any]]:
    """GET /api/v1/pulses/activity - Get recent pulse activity (fallback)."""
    return api_get("pulses/activity", params={"limit": limit, "page": page})


def search_pulses(query: str = "malware", limit: int = 50, page: int = 1) -> Optional[Dict[str, Any]]:
    """GET /api/v1/search/pulses - Search for pulses by keyword (fallback)."""
    return api_get("search/pulses", params={"q": query, "limit": limit, "page": page})


def get_pulse_indicators(pulse_id: str, limit: int = 50, page: int = 1) -> Optional[dict]:
    """GET /api/v1/pulses/{pulse_id}/indicators - Get indicators from pulse."""
    return api_get(f"pulses/{pulse_id}/indicators", params={"limit": limit, "page": page})


def get_indicator_section(ind_type: str, indicator: str, section: str) -> Optional[dict]:
    """GET /api/v1/indicators/{type}/{indicator}/{section}"""
    esc = path_escape(indicator)
    return api_get(f"indicators/{ind_type}/{esc}/{section}")


# -----------------------------------------------------------------------------
# Node Type Mapping
# -----------------------------------------------------------------------------

class InferredNode(NamedTuple):
    """Result of inferring node type from OTX indicator."""
    node_type: str
    value: str
    extras: Optional[Dict[str, str]] = None


def infer_otx_node(otx_type: str, indicator: str) -> Optional[InferredNode]:
    """Map OTX indicator type to graph node type."""
    t = (otx_type or "").strip()
    t_lower = t.lower()
    indicator = (indicator or "").strip()
    
    if not indicator:
        return None
    
    if t == "IPv4":
        return InferredNode("ipv4", indicator)
    if t == "IPv6":
        return InferredNode("ipv6", indicator)
    
    if t_lower == "ip:port" or (t_lower == "ipv4" and ":" in indicator):
        if ":" in indicator:
            parts = indicator.rsplit(":", 1)
            ip = parts[0]
            port = parts[1] if len(parts) > 1 else None
            ip_type = "ipv6" if ":" in ip.replace(parts[-1], "") else "ipv4"
            extras = {"port": port} if port else None
            return InferredNode(ip_type, ip, extras)
        return InferredNode("ipv4", indicator)
    
    if t_lower == "domain":
        return InferredNode("domain", indicator)
    if t_lower == "hostname":
        return InferredNode("hostname", indicator)
    if t_lower == "url":
        return InferredNode("url", indicator)
    if t_lower == "uri":
        return InferredNode("url", indicator)
    if t_lower in ("filehash-md5", "filehash-sha1", "filehash-sha256", "file"):
        return InferredNode("filehash", indicator)
    if "hash" in t_lower:
        return InferredNode("filehash", indicator)
    if t_lower == "cve":
        return InferredNode("cve", indicator)
    if t_lower == "nids":
        return InferredNode("nids", indicator)
    if t_lower == "email":
        return InferredNode("email", indicator)
    if t_lower == "cidr":
        return InferredNode("cidr", indicator)
    
    logger.debug(f"Unknown OTX type: {t}")
    return InferredNode("indicator", indicator)


# -----------------------------------------------------------------------------
# Graph Emitter (Standalone - supports both SQLite and CSV)
# -----------------------------------------------------------------------------

def stable_id(prefix: str, value: str) -> str:
    """Generate deterministic node ID: prefix:sha1(value)"""
    v = "" if value is None else str(value)
    h = hashlib.sha1(v.encode("utf-8", errors="ignore")).hexdigest()
    return f"{prefix}:{h}"


class StandaloneGraphEmitter:
    """
    Graph emitter that supports both SQLite and CSV output.
    Used when cti_pipeline is not available or for standalone mode.
    """
    
    def __init__(self, source: str = "alienvault", emit_mode: str = "both"):
        self.source = source
        self.emit_mode = emit_mode
        self.nodes: Dict[str, tuple] = {}
        self.edges: Dict[tuple, dict] = {}
        self.node_kv: List[tuple] = []
        self._kv_seen: set = set()
        self._node_count = 0
        self._edge_count = 0
    
    def emit_node(self, node_type: str, value: str) -> str:
        """Emit a node and return its ID."""
        if node_type in ("pulse", "reporter", "asn", "country", "otx_user", 
                         "ioc_type", "threat_type", "tag", "malware", "threat_actor"):
            node_id = f"{node_type}:{hashlib.sha1(str(value).encode()).hexdigest()}"
        else:
            node_id = stable_id(node_type, value)
        
        if node_id not in self.nodes:
            self.nodes[node_id] = (node_type, str(value) if value else "", self.source)
            self._node_count += 1
        return node_id
    
    def emit_kv(self, node_id: str, key: str, value: Any) -> None:
        """Emit a key-value attribute for a node."""
        if value is None or value == "":
            return
        
        if is_scalar(value):
            row = (node_id, str(key), str(value))
            if row not in self._kv_seen:
                self._kv_seen.add(row)
                self.node_kv.append(row)
        elif isinstance(value, list):
            self.emit_kv(node_id, f"{key}.count", len(value))
        elif isinstance(value, dict):
            self.emit_kv(node_id, f"{key}.keys_count", len(value))
    
    def emit_edge(self, src_id: str, relation: str, dst_id: str,
                  first_seen: str = "", last_seen: str = "", context: str = "") -> None:
        """Emit an edge between two nodes."""
        key = (src_id, relation, dst_id)
        if key not in self.edges:
            self.edges[key] = {
                "src_id": src_id,
                "relation": relation,
                "dst_id": dst_id,
                "source": self.source,
                "first_seen": first_seen or "",
                "last_seen": last_seen or "",
                "context": (context or "")[:250],
            }
            self._edge_count += 1
        else:
            e = self.edges[key]
            if first_seen and (not e["first_seen"] or first_seen < e["first_seen"]):
                e["first_seen"] = first_seen
            if last_seen and (not e["last_seen"] or last_seen > e["last_seen"]):
                e["last_seen"] = last_seen
    
    def finalize(self, output_dir: Path, timestamp: str = None) -> OutputPaths:
        """Finalize and write output files (appending to existing files)."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        paths = OutputPaths(base_dir=output_dir)
        
        # Always write SQLite (appends to existing)
        paths.db_file = self._write_sqlite(output_dir)
        
        # Write CSVs if requested (appends to existing)
        if self.emit_mode in ("csv", "both"):
            csv_paths = self._write_csvs(output_dir)
            paths.nodes_file = csv_paths.nodes_file
            paths.edges_file = csv_paths.edges_file
            paths.kv_file = csv_paths.kv_file
        
        return paths
    
    def _load_existing_csv(self, filepath: Path) -> List[List[str]]:
        """Load existing CSV data, returning list of rows (excluding header)."""
        if not filepath.exists():
            return []
        rows = []
        with open(filepath, "r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None)  # Skip header
            for row in reader:
                rows.append(row)
        return rows
    
    def _write_csvs(self, output_dir: Path) -> OutputPaths:
        """Write to CSV files (append mode - preserves existing data)."""
        nodes_file = output_dir / "alienVault_nodes.csv"
        edges_file = output_dir / "alienVault_edges.csv"
        kv_file = output_dir / "alienVault_node_kv.csv"
        
        # Load existing data
        existing_nodes = {}
        for row in self._load_existing_csv(nodes_file):
            if len(row) >= 4:
                existing_nodes[row[0]] = (row[1], row[2], row[3])
        
        existing_edges = {}
        for row in self._load_existing_csv(edges_file):
            if len(row) >= 7:
                key = (row[0], row[1], row[2])
                existing_edges[key] = {
                    "src_id": row[0], "relation": row[1], "dst_id": row[2],
                    "source": row[3], "first_seen": row[4], "last_seen": row[5], "context": row[6]
                }
        
        existing_kv = set()
        for row in self._load_existing_csv(kv_file):
            if len(row) >= 3:
                existing_kv.add((row[0], row[1], row[2]))
        
        # Merge with new data (new data takes precedence for nodes, merge timestamps for edges)
        for node_id, (node_type, value, source) in self.nodes.items():
            existing_nodes[node_id] = (node_type, value, source)
        
        for key, edge in self.edges.items():
            if key in existing_edges:
                e = existing_edges[key]
                # Update first_seen (keep earliest)
                if edge["first_seen"] and (not e["first_seen"] or edge["first_seen"] < e["first_seen"]):
                    e["first_seen"] = edge["first_seen"]
                # Update last_seen (keep latest)
                if edge["last_seen"] and (not e["last_seen"] or edge["last_seen"] > e["last_seen"]):
                    e["last_seen"] = edge["last_seen"]
            else:
                existing_edges[key] = edge
        
        for row in self.node_kv:
            existing_kv.add(row)
        
        # Sort and write
        sorted_nodes = sorted(existing_nodes.items(), key=lambda x: x[0])
        sorted_edges = sorted(existing_edges.values(), 
                             key=lambda e: (e["src_id"], e["relation"], e["dst_id"]))
        sorted_kv = sorted(existing_kv, key=lambda r: (r[0], r[1], r[2]))
        
        with open(nodes_file, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["node_id", "node_type", "value", "source"])
            for node_id, (node_type, value, source) in sorted_nodes:
                w.writerow([node_id, node_type, value, source])
        
        with open(edges_file, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["src_id", "relation", "dst_id", "source", "first_seen", "last_seen", "context"])
            for e in sorted_edges:
                w.writerow([e["src_id"], e["relation"], e["dst_id"],
                           e["source"], e["first_seen"], e["last_seen"], e["context"]])
        
        with open(kv_file, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["node_id", "key", "value"])
            for row in sorted_kv:
                w.writerow(row)
        
        logger.info(f"CSV files updated: {len(sorted_nodes)} nodes, {len(sorted_edges)} edges, {len(sorted_kv)} kv pairs")
        
        return OutputPaths(
            base_dir=output_dir,
            nodes_file=nodes_file,
            edges_file=edges_file,
            kv_file=kv_file
        )
    
    def _write_sqlite(self, output_dir: Path) -> Path:
        """Write to SQLite database (append mode - preserves existing data)."""
        db_file = output_dir / "alienVault.sqlite"
        
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        # Create tables (if not exist)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS nodes (
                node_id TEXT PRIMARY KEY,
                node_type TEXT NOT NULL,
                value TEXT NOT NULL,
                source TEXT NOT NULL
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS edges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                src_id TEXT NOT NULL,
                relation TEXT NOT NULL,
                dst_id TEXT NOT NULL,
                source TEXT NOT NULL,
                first_seen TEXT,
                last_seen TEXT,
                context TEXT,
                UNIQUE(src_id, relation, dst_id)
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS node_kv (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                node_id TEXT NOT NULL,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                UNIQUE(node_id, key, value)
            )
        """)
        
        # Create indexes (if not exist)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_nodes_type ON nodes(node_type)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_edges_rel ON edges(relation)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_kv_node ON node_kv(node_id)")
        
        # Get counts before insert
        cursor.execute("SELECT COUNT(*) FROM nodes")
        nodes_before = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM edges")
        edges_before = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM node_kv")
        kv_before = cursor.fetchone()[0]
        
        # Insert data (INSERT OR IGNORE skips duplicates)
        cursor.executemany(
            "INSERT OR IGNORE INTO nodes (node_id, node_type, value, source) VALUES (?, ?, ?, ?)",
            [(nid, ntype, val, src) for nid, (ntype, val, src) in self.nodes.items()]
        )
        
        # For edges, use INSERT OR REPLACE to update timestamps if needed
        for e in self.edges.values():
            cursor.execute("""
                INSERT INTO edges (src_id, relation, dst_id, source, first_seen, last_seen, context)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(src_id, relation, dst_id) DO UPDATE SET
                    first_seen = CASE 
                        WHEN excluded.first_seen != '' AND (first_seen = '' OR excluded.first_seen < first_seen) 
                        THEN excluded.first_seen ELSE first_seen END,
                    last_seen = CASE 
                        WHEN excluded.last_seen != '' AND (last_seen = '' OR excluded.last_seen > last_seen) 
                        THEN excluded.last_seen ELSE last_seen END
            """, (e["src_id"], e["relation"], e["dst_id"], e["source"], 
                  e["first_seen"], e["last_seen"], e["context"]))
        
        cursor.executemany(
            "INSERT OR IGNORE INTO node_kv (node_id, key, value) VALUES (?, ?, ?)",
            self.node_kv
        )
        
        conn.commit()
        
        # Get counts after insert
        cursor.execute("SELECT COUNT(*) FROM nodes")
        nodes_after = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM edges")
        edges_after = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM node_kv")
        kv_after = cursor.fetchone()[0]
        
        conn.close()
        
        logger.info(f"SQLite updated: nodes {nodes_before}->{nodes_after}, edges {edges_before}->{edges_after}, kv {kv_before}->{kv_after}")
        
        return db_file
    
    @property
    def nodes_emitted(self) -> int:
        return len(self.nodes)
    
    @property
    def edges_emitted(self) -> int:
        return len(self.edges)


# -----------------------------------------------------------------------------
# Data Collection (Stage 1: API -> JSON cache)
# -----------------------------------------------------------------------------

def collect_indicator_sections(ind_type: str, indicator: str, delay: float = 0.3) -> dict:
    """Collect all available sections for an indicator."""
    api_type_map = {
        "IPv4": "IPv4", "IPv6": "IPv6", "domain": "domain", "hostname": "hostname",
        "URL": "url", "FileHash-MD5": "file", "FileHash-SHA1": "file", 
        "FileHash-SHA256": "file", "CVE": "cve", "NIDS": "nids",
    }
    
    type_sections = {
        "IPv4": ["general", "reputation", "geo", "malware", "url_list", "passive_dns"],
        "IPv6": ["general", "reputation", "geo", "malware", "url_list", "passive_dns"],
        "domain": ["general", "geo", "malware", "url_list", "passive_dns", "whois"],
        "hostname": ["general", "geo", "malware", "url_list", "passive_dns"],
        "file": ["general", "analysis"],
        "url": ["general", "url_list"],
        "cve": ["general"],
        "nids": ["general"],
    }
    
    api_type = api_type_map.get(ind_type, ind_type.lower())
    candidate_sections = type_sections.get(api_type, ["general"])
    
    result = {"indicator": indicator, "type": ind_type, "api_type": api_type, "sections": {}}
    
    gen = get_indicator_section(api_type, indicator, "general")
    result["sections"]["general"] = gen
    time.sleep(delay)
    
    available_sections = []
    if isinstance(gen, dict):
        secs = gen.get("sections")
        if isinstance(secs, list):
            available_sections = [s for s in candidate_sections if s in secs and s != "general"]
        else:
            available_sections = [s for s in candidate_sections if s != "general"]
    
    for section in available_sections:
        result["sections"][section] = get_indicator_section(api_type, indicator, section)
        time.sleep(delay)
    
    return result


def _fetch_pulses_paginated(fetch_fn, max_pulses: int, api_delay: float,
                            results_key: str = "results", label: str = "") -> List[dict]:
    """Generic paginated pulse fetcher. Returns list of pulse dicts."""
    pulses = []
    page = 1
    consecutive_failures = 0
    max_consecutive_failures = 3

    while len(pulses) < max_pulses:
        logger.info(f"  Fetching {label} page {page} (have {len(pulses)} pulses so far)...")
        resp = fetch_fn(limit=50, page=page)
        results = None
        if isinstance(resp, dict):
            results = resp.get(results_key)
        if not results:
            consecutive_failures += 1
            if consecutive_failures >= max_consecutive_failures:
                logger.warning(f"  {consecutive_failures} consecutive failures, stopping {label} fetch")
                break
            logger.warning(f"  Empty/failed response on page {page}, retrying...")
            time.sleep(api_delay * 2)
            continue
        consecutive_failures = 0
        pulses.extend(results)
        logger.info(f"  Page {page}: got {len(results)} pulses (total: {len(pulses)})")
        if len(results) < 50:
            break
        page += 1
        time.sleep(api_delay)

    return pulses


def _fetch_pulses_with_fallback(max_pulses: int, api_delay: float) -> List[dict]:
    """
    Try multiple OTX endpoints to fetch pulses.

    Strategy:
      1. /pulses/subscribed — primary (user's subscribed feed)
      2. /pulses/activity  — fallback (recent community activity)
      3. /search/pulses    — last resort (keyword search for common CTI terms)

    The /pulses/subscribed endpoint is known to return 500 intermittently.
    """
    # Strategy 1: Subscribed pulses (primary)
    pulses = _fetch_pulses_paginated(
        get_subscribed_pulses, max_pulses, api_delay,
        results_key="results", label="subscribed pulses",
    )
    if pulses:
        logger.info(f"  Got {len(pulses)} pulses from /pulses/subscribed")
        return pulses

    # Strategy 2: Activity feed (fallback)
    logger.warning("  /pulses/subscribed failed, trying /pulses/activity...")
    pulses = _fetch_pulses_paginated(
        get_activity_pulses, max_pulses, api_delay,
        results_key="results", label="activity pulses",
    )
    if pulses:
        logger.info(f"  Got {len(pulses)} pulses from /pulses/activity")
        return pulses

    # Strategy 3: Search for common CTI topics (last resort)
    logger.warning("  /pulses/activity also failed, trying /search/pulses...")
    search_terms = ["malware", "ransomware", "botnet", "phishing", "apt"]
    for term in search_terms:
        logger.info(f"  Searching pulses for '{term}'...")
        resp = search_pulses(query=term, limit=50, page=1)
        results = None
        if isinstance(resp, dict):
            results = resp.get("results")
        if results:
            pulses.extend(results)
            logger.info(f"  Found {len(results)} pulses for '{term}' (total: {len(pulses)})")
            if len(pulses) >= max_pulses:
                break
        time.sleep(api_delay)

    if pulses:
        logger.info(f"  Got {len(pulses)} pulses from search fallback")
    else:
        logger.error("  All pulse-fetching strategies failed — OTX API may be down")

    return pulses


def collect_from_api(
    max_pulses: int = 10,
    indicators_per_pulse: int = 50,
    max_indicators_to_enrich: int = 25,
    api_delay: float = 0.3
) -> dict:
    """
    Collect data from OTX API.

    Args:
        max_pulses: Max pulses to fetch. 0 = fetch ALL subscribed pulses.
        indicators_per_pulse: Max indicators per pulse. 0 = fetch all (up to 10,000).
        max_indicators_to_enrich: How many unique indicators get detailed enrichment.
        api_delay: Seconds between API calls (OTX rate limit is ~60 req/min).
    """
    logger.info("Validating API key...")
    me = get_me()
    if not me:
        raise RuntimeError("Invalid API key or connection error")
    
    username = me.get("username", "unknown")
    logger.info(f"Authenticated as: {username}")
    
    # 0 = unlimited → use a large cap
    effective_max_pulses = max_pulses if max_pulses > 0 else 100_000
    effective_ind_per_pulse = indicators_per_pulse if indicators_per_pulse > 0 else 10_000

    logger.info(f"Fetching subscribed pulses (max={max_pulses if max_pulses > 0 else 'all'})...")
    pulses = _fetch_pulses_with_fallback(effective_max_pulses, api_delay)
    pulses = pulses[:effective_max_pulses]
    logger.info(f"Loaded {len(pulses)} pulses")
    
    logger.info(f"Fetching indicators from {len(pulses)} pulses...")
    all_indicators = []
    
    for p_idx, pulse in enumerate(pulses, 1):
        pulse_id = pulse.get("id")
        pulse_name = pulse.get("name", "Unknown")
        if not pulse_id:
            continue
        
        ind_resp = get_pulse_indicators(pulse_id, limit=effective_ind_per_pulse, page=1)
        time.sleep(api_delay)
        
        n_ind = 0
        if ind_resp and ind_resp.get("results"):
            for ind in ind_resp["results"]:
                ind["_pulse"] = {
                    "id": pulse_id,
                    "name": pulse_name,
                    "created": pulse.get("created", ""),
                    "modified": pulse.get("modified", ""),
                    "author": pulse.get("author_name") or (pulse.get("author") or {}).get("username", ""),
                    "tags": pulse.get("tags") or [],
                    "threat_types": pulse.get("threat_types") or [],
                    "malware_families": pulse.get("malware_families") or [],
                }
                all_indicators.append(ind)
                n_ind += 1

        if p_idx % 20 == 0 or p_idx == len(pulses):
            logger.info(f"  Pulse {p_idx}/{len(pulses)}: {len(all_indicators)} total indicators")

    logger.info(f"Total indicators found: {len(all_indicators)}")
    
    supported_types = {
        "IPv4", "IPv6", "hostname", "domain",
        "FileHash-MD5", "FileHash-SHA1", "FileHash-SHA256",
        "URL", "CVE", "NIDS", "email", "CIDR"
    }
    
    filtered = [i for i in all_indicators if i.get("type") in supported_types and i.get("indicator")]
    logger.info(f"Supported indicators: {len(filtered)}")
    
    dedup: Dict[tuple, dict] = {}
    for ind in filtered:
        key = (ind.get("type"), str(ind.get("indicator")).strip())
        if key not in dedup:
            dedup[key] = {"type": key[0], "indicator": key[1], "pulses": [], "enriched": None}
        dedup[key]["pulses"].append(ind.get("_pulse"))
    
    dedup_list = sorted(dedup.values(), key=lambda x: (x["type"], x["indicator"]))
    logger.info(f"Unique indicators: {len(dedup_list)}")
    
    to_enrich = dedup_list[:max_indicators_to_enrich]
    logger.info(f"Enriching {len(to_enrich)} indicators...")
    
    for idx, entry in enumerate(to_enrich, 1):
        logger.info(f"[{idx}/{len(to_enrich)}] {entry['type']}: {entry['indicator'][:60]}")
        entry["enriched"] = collect_indicator_sections(entry["type"], entry["indicator"], delay=api_delay)
    
    return {
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "authenticated_user": username,
        "pulses_count": len(pulses),
        "pulses": pulses,
        "indicators_total": len(all_indicators),
        "indicators_unique": len(dedup_list),
        "indicators_enriched": len(to_enrich),
        "indicators": dedup_list
    }


# -----------------------------------------------------------------------------
# Conversion (Stage 2: JSON cache -> Graph)
# -----------------------------------------------------------------------------

def convert_to_graph(data: dict, emitter, options_max_tags: int = 10) -> int:
    """Convert collected OTX data to graph format."""
    indicators = data.get("indicators", [])
    pulses = data.get("pulses", [])
    rows_processed = 0
    seen_pulses = set()
    
    # First pass: emit pulse nodes
    for pulse in pulses:
        pulse_id = pulse.get("id")
        if not pulse_id or pulse_id in seen_pulses:
            continue
        seen_pulses.add(pulse_id)
        
        pulse_node = emitter.emit_node("reporter", f"pulse:{pulse_id}")
        emitter.emit_kv(pulse_node, "pulse_name", pulse.get("name", ""))
        emitter.emit_kv(pulse_node, "pulse_created", pulse.get("created", ""))
        
        author = pulse.get("author_name") or pulse.get("author") or ""
        if isinstance(author, dict):
            author = author.get("username", "")
        if author:
            emitter.emit_kv(pulse_node, "author", author)
            author_node = emitter.emit_node("reporter", f"user:{author}")
            emitter.emit_edge(author_node, REPORTS, pulse_node, context="alienvault.authored")
        
        adversary = pulse.get("adversary", "")
        if adversary:
            emitter.emit_kv(pulse_node, "adversary", adversary)
            threat_actor_node = emitter.emit_node("threat_actor", adversary)
            emitter.emit_edge(pulse_node, ATTRIBUTED_TO, threat_actor_node, context="alienvault.pulse")
        
        for tag in (pulse.get("tags") or [])[:options_max_tags]:
            if tag:
                tag_node = emitter.emit_node("tag", str(tag))
                emitter.emit_edge(pulse_node, HAS_TAG, tag_node, context="alienvault.pulse")
        
        for malware in (pulse.get("malware_families") or []):
            if malware and malware.lower() not in {"n/a", "none", "unknown"}:
                malware_node = emitter.emit_node("malware", malware)
                emitter.emit_edge(pulse_node, MENTIONS, malware_node, context="alienvault.pulse")
    
    # Second pass: emit indicators
    for entry in indicators:
        rows_processed += 1
        
        ind_type = entry.get("type", "")
        ind_value = entry.get("indicator", "")
        
        if not ind_value:
            continue
        
        inferred = infer_otx_node(ind_type, ind_value)
        if not inferred:
            continue
        
        ioc_node = emitter.emit_node(inferred.node_type, inferred.value)
        
        if inferred.extras:
            for k, v in inferred.extras.items():
                emitter.emit_kv(ioc_node, k, v)
        
        if ind_type:
            type_node = emitter.emit_node("ioc_type", ind_type)
            emitter.emit_edge(ioc_node, HAS_IOC_TYPE, type_node, context="alienvault.otx")
        
        for pulse_info in entry.get("pulses", []):
            pulse_id = pulse_info.get("id")
            if not pulse_id:
                continue
            
            first_seen = pulse_info.get("created", "")
            last_seen = pulse_info.get("modified", "")
            pulse_name = pulse_info.get("name", "")
            
            pulse_node = emitter.emit_node("reporter", f"pulse:{pulse_id}")
            emitter.emit_edge(
                pulse_node, REPORTS, ioc_node,
                first_seen=first_seen, last_seen=last_seen,
                context=pulse_name[:100] if pulse_name else "alienvault.otx"
            )
            
            for threat_type in (pulse_info.get("threat_types") or []):
                if threat_type:
                    threat_node = emitter.emit_node("threat_type", threat_type)
                    emitter.emit_edge(ioc_node, HAS_THREAT, threat_node,
                                     first_seen=first_seen, last_seen=last_seen,
                                     context="alienvault.otx")
            
            for tag in (pulse_info.get("tags") or [])[:options_max_tags]:
                if tag:
                    tag_node = emitter.emit_node("tag", str(tag))
                    emitter.emit_edge(ioc_node, HAS_TAG, tag_node,
                                     first_seen=first_seen, last_seen=last_seen,
                                     context="alienvault.otx")
            
            if inferred.node_type == "filehash":
                for malware in (pulse_info.get("malware_families") or []):
                    if malware and malware.lower() not in {"n/a", "none", "unknown"}:
                        malware_node = emitter.emit_node("malware", malware)
                        emitter.emit_edge(ioc_node, CLASSIFIED_AS, malware_node,
                                         first_seen=first_seen, last_seen=last_seen,
                                         context="alienvault.otx")
        
        enriched = entry.get("enriched")
        if enriched:
            _process_enrichment(ioc_node, inferred.node_type, enriched, emitter, options_max_tags)
    
    return rows_processed


def _process_enrichment(ioc_node: str, node_type: str, enriched: dict, emitter, max_tags: int):
    """Process enrichment sections and emit additional relations."""
    sections = enriched.get("sections") or {}
    
    gen = sections.get("general")
    if isinstance(gen, dict):
        for k in ["type_title", "base_indicator", "city", "region"]:
            if k in gen:
                emitter.emit_kv(ioc_node, f"general.{k}", gen.get(k))
        
        cc = gen.get("country_code") or gen.get("country_name")
        if cc:
            country_node = emitter.emit_node("country", cc)
            emitter.emit_edge(ioc_node, LOCATED_IN, country_node, context="alienvault.geo")
        
        asn = gen.get("asn")
        if asn:
            asn_node = emitter.emit_node("asn", str(asn))
            emitter.emit_edge(ioc_node, IN_ASN, asn_node, context="alienvault.geo")
    
    rep = sections.get("reputation")
    if isinstance(rep, dict):
        for k in ["reputation", "threat_score"]:
            if k in rep:
                emitter.emit_kv(ioc_node, f"reputation.{k}", rep.get(k))
    
    geo = sections.get("geo")
    if isinstance(geo, dict):
        for k in ["latitude", "longitude"]:
            if k in geo:
                emitter.emit_kv(ioc_node, f"geo.{k}", geo.get(k))
    
    mw = sections.get("malware")
    if isinstance(mw, dict):
        mlist = mw.get("data") or mw.get("malware") or []
        if isinstance(mlist, list):
            for m in mlist[:50]:
                if not isinstance(m, dict):
                    continue
                h = m.get("hash") or m.get("sha256") or m.get("sha1") or m.get("md5")
                if h:
                    file_node = emitter.emit_node("filehash", h)
                    emitter.emit_edge(ioc_node, ASSOCIATED_WITH_FILE, file_node,
                                     first_seen=m.get("datetime") or m.get("date") or "",
                                     context="alienvault.malware")
    
    pdns = sections.get("passive_dns")
    if isinstance(pdns, dict):
        recs = pdns.get("passive_dns") or pdns.get("data") or []
        if isinstance(recs, list):
            for r in recs[:100]:
                if not isinstance(r, dict):
                    continue
                hostname = r.get("hostname")
                address = r.get("address")
                if hostname and address:
                    host_node = emitter.emit_node("hostname", hostname)
                    addr_type = "ipv6" if ":" in str(address) else "ipv4"
                    addr_node = emitter.emit_node(addr_type, str(address))
                    emitter.emit_edge(host_node, RESOLVES_TO, addr_node,
                                     first_seen=r.get("first") or "",
                                     last_seen=r.get("last") or "",
                                     context=f"pdns:{r.get('record_type', '')}")
    
    ul = sections.get("url_list")
    if isinstance(ul, dict):
        urls = ul.get("url_list") or ul.get("data") or []
        if isinstance(urls, list):
            for u in urls[:100]:
                if not isinstance(u, dict):
                    continue
                url_val = u.get("url")
                if url_val:
                    url_node = emitter.emit_node("url", url_val)
                    emitter.emit_edge(ioc_node, ASSOCIATED_WITH_URL, url_node,
                                     first_seen=u.get("date") or "",
                                     context="alienvault.url_list")
    
    if node_type == "cve" and isinstance(gen, dict):
        for k in ["cvss", "cvss3", "cwe"]:
            if k in gen:
                emitter.emit_kv(ioc_node, f"cve.{k}", gen.get(k))


# -----------------------------------------------------------------------------
# Pipeline Converter Class
# -----------------------------------------------------------------------------

class AlienVaultConverter:
    """
    AlienVault OTX Converter.
    
    Works both standalone and with the cti_pipeline framework.
    Supports both SQLite and CSV output modes.
    """
    
    def __init__(self, config=None):
        self.config = config
        self._source_name = "alienvault"
    
    @property
    def source_name(self) -> str:
        return self._source_name
    
    def default_input_path(self) -> Path:
        """Default path for cached JSON data."""
        if self.config:
            try:
                raw_dir = self.config.paths.source_raw_dir("alienVault")
            except:
                raw_dir = CTI_GNN_RAW_DIR
        else:
            raw_dir = CTI_GNN_RAW_DIR
        
        candidates = [
            raw_dir / "otx_cache.json",
            raw_dir / "rawalienVault.json",
            raw_dir / "alienvault.json",
        ]
        for p in candidates:
            if p.exists():
                return p
        return candidates[0]
    
    def default_output_dir(self) -> Path:
        """Default output directory for processed data."""
        if self.config:
            try:
                return self.config.paths.source_processed_dir("alienVault")
            except:
                pass
        return CTI_GNN_OUTPUT_DIR
    
    def collect_to_file(
        self,
        output_path: Path = None,
        max_pulses: int = 10,
        indicators_per_pulse: int = 50,
        max_indicators_to_enrich: int = 25,
        api_delay: float = 0.3
    ) -> int:
        """Collect data from OTX API and save to JSON cache."""
        if output_path is None:
            output_path = self.default_input_path()
        
        data = collect_from_api(
            max_pulses=max_pulses,
            indicators_per_pulse=indicators_per_pulse,
            max_indicators_to_enrich=max_indicators_to_enrich,
            api_delay=api_delay
        )
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Saved {data['indicators_unique']} indicators to {output_path}")
        return data["indicators_unique"]
    
    def run(self, input_path: Path = None, options: ConverterOptions = None) -> ConversionResult:
        """
        Run the conversion (pipeline interface).
        
        Args:
            input_path: Path to JSON cache file
            options: Conversion options (max_rows, emit_mode, etc.)
        
        Returns:
            ConversionResult with success status and statistics
        """
        start_time = time.time()
        
        if options is None:
            options = ConverterOptions()
        
        if input_path is None:
            input_path = self.default_input_path()
        
        output_dir = self.default_output_dir()
        output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # Load data
            if not input_path.exists():
                return ConversionResult(
                    success=False,
                    error=f"Input file not found: {input_path}"
                )
            
            with open(input_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            # Create emitter
            emitter = StandaloneGraphEmitter(
                source=self.source_name,
                emit_mode=options.emit_mode
            )
            
            # Convert
            max_tags = getattr(options, 'max_tags', 10)
            rows_processed = convert_to_graph(data, emitter, max_tags)
            
            # Write output
            output_paths = emitter.finalize(output_dir)
            
            duration = time.time() - start_time
            
            return ConversionResult(
                success=True,
                rows_processed=rows_processed,
                nodes_emitted=emitter.nodes_emitted,
                edges_emitted=emitter.edges_emitted,
                duration_seconds=duration,
                output_paths=output_paths
            )
            
        except Exception as e:
            logger.error(f"Conversion failed: {e}")
            return ConversionResult(
                success=False,
                error=str(e),
                duration_seconds=time.time() - start_time
            )
    
    def convert(self, input_path: Path, emitter, options) -> int:
        """
        Convert method for pipeline GraphEmitter compatibility.
        """
        if not input_path.exists():
            logger.error(f"Input file not found: {input_path}")
            return 0
        
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        max_tags = getattr(options, 'max_tags', 10)
        return convert_to_graph(data, emitter, max_tags)


# -----------------------------------------------------------------------------
# Standalone Main
# -----------------------------------------------------------------------------

def main():
    """Standalone CLI entry point."""
    import argparse
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )
    
    parser = argparse.ArgumentParser(
        description="AlienVault OTX Converter",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full pipeline (default when no args given)
  python alienvault_API.py

  # Just collect (no conversion)
  python alienvault_API.py --collect

  # Just convert existing cache
  python alienvault_API.py --convert

  # Convert to CSV format only
  python alienvault_API.py --convert --format csv

Output files (incremental, reused on each run):
  SQLite: backend/data/processed/alienVault/alienVault.sqlite
  CSV:    backend/data/processed/alienVault/alienVault_nodes.csv
          backend/data/processed/alienVault/alienVault_edges.csv
          backend/data/processed/alienVault/alienVault_node_kv.csv
        """
    )
    parser.add_argument("--collect", action="store_true", help="Collect data from OTX API")
    parser.add_argument("--convert", action="store_true", help="Convert cached data to graph")
    parser.add_argument("-f", "--format", choices=["sqlite", "csv", "both"],
                        default="both",
                        help="Output format (default: both)")
    parser.add_argument("--output-dir", default=None, help="Output directory")
    parser.add_argument("--raw-dir", default=None, help="Raw data directory for cache")
    parser.add_argument("--cache-file", default=None, help="Path to JSON cache file")
    parser.add_argument("--max-pulses", type=int, default=200,
                        help="Max pulses to fetch (default: 200)")
    parser.add_argument("--indicators-per-pulse", type=int, default=500,
                        help="Max indicators per pulse (default: 500)")
    parser.add_argument("--max-enrich", type=int, default=100,
                        help="Max indicators to enrich (default: 100)")
    parser.add_argument("--api-delay", type=float, default=0.3,
                        help="Delay between API calls")
    parser.add_argument("--max-tags", type=int, default=10,
                        help="Max tags per entity")
    
    args = parser.parse_args()
    
    # No flags given? Default to full pipeline: collect + convert
    if not args.collect and not args.convert:
        args.collect = True
        args.convert = True
    
    if not OTX_API_KEY and args.collect:
        print("Error: Set OTX_API_KEY environment variable")
        print("  export OTX_API_KEY='your_key_here'")
        return
    
    output_dir = Path(args.output_dir) if args.output_dir else CTI_GNN_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    
    raw_dir = Path(args.raw_dir) if args.raw_dir else CTI_GNN_RAW_DIR
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    cache_file = Path(args.cache_file) if args.cache_file else raw_dir / "otx_cache.json"
    
    # Stage 1: Collect from API
    if args.collect:
        print("=" * 70)
        print("[*] AlienVault OTX Collector")
        print("=" * 70)
        
        data = collect_from_api(
            max_pulses=args.max_pulses,
            indicators_per_pulse=args.indicators_per_pulse,
            max_indicators_to_enrich=args.max_enrich,
            api_delay=args.api_delay
        )
        
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        
        print(f"\n[+] Saved cache: {cache_file}")
        print(f"    Pulses: {data['pulses_count']}")
        print(f"    Indicators (unique): {data['indicators_unique']}")
        print(f"    Indicators (enriched): {data['indicators_enriched']}")
    
    # Stage 2: Convert to graph
    if args.convert:
        print("\n" + "=" * 70)
        print("[*] AlienVault OTX Converter")
        print("=" * 70)
        
        if not cache_file.exists():
            print(f"[ERROR] Cache file not found: {cache_file}")
            print("   Run with --collect first")
            return
        
        with open(cache_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        # Determine emit mode
        emit_mode = args.format  # "sqlite", "csv", or "both"
        
        emitter = StandaloneGraphEmitter(source="alienvault", emit_mode=emit_mode)
        rows = convert_to_graph(data, emitter, args.max_tags)
        
        # Finalize output
        paths = emitter.finalize(output_dir)
        
        print(f"\n[SUCCESS] Conversion complete (incremental update)")
        print(f"   Rows processed: {rows:,}")
        print(f"   New nodes: {emitter.nodes_emitted:,}")
        print(f"   New edges: {emitter.edges_emitted:,}")
        print(f"   Output: {output_dir}")
        
        if paths.db_file:
            print(f"   SQLite: {paths.db_file}")
        if paths.nodes_file:
            print(f"   CSV nodes: {paths.nodes_file}")
            print(f"   CSV edges: {paths.edges_file}")
            print(f"   CSV kv: {paths.kv_file}")
    
    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
