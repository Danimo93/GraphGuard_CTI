"""
URLHaus Converter

Converts URLHaus API data to graph format (SQLite + CSV).

Two-stage workflow:
1. Collect from API -> JSON cache
2. Convert JSON cache -> graph (SQLite + CSV)

Output: backend/data/processed/urlHaus/
"""

from __future__ import annotations

import logging
import os
import hashlib
import time
import json
import csv
import sqlite3
import re
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional, Dict, List, Any, Set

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
    HOSTED_ON,
    HAS_THREAT,
    HAS_TAG,
    DELIVERS,
    HAS_FILE_TYPE,
    CLASSIFIED_AS,
)

# Try pipeline imports for enhanced functionality
try:
    from cti_pipeline.converters.base import BaseConverter
    from cti_pipeline.graph.emitter import GraphEmitter
    HAS_PIPELINE = True
except ImportError:
    HAS_PIPELINE = False

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# Paths (using common module)
# -----------------------------------------------------------------------------
_paths = get_source_paths("urlhaus")
CTI_GNN_OUTPUT_DIR = _paths["output_dir"]
CTI_GNN_RAW_DIR = _paths["raw_dir"]

# -----------------------------------------------------------------------------
# API Client
# -----------------------------------------------------------------------------
AUTH_KEY = os.getenv("URLHAUS_AUTH_KEY", "")  # set in backend/.env


class URLHausAPI(APIClient):
    """URLHaus API client."""
    BASE_URL = "https://urlhaus-api.abuse.ch/v1/"
    AUTH_HEADER_NAME = "Auth-Key"


_client: Optional[URLHausAPI] = None


def _get_client() -> URLHausAPI:
    """Get or create API client."""
    global _client
    if _client is None:
        _client = URLHausAPI(api_key=AUTH_KEY)
    return _client


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def safe_str(x: Any) -> str:
    if x is None:
        return ""
    return str(x)


def parse_host_from_url(url: str) -> tuple:
    """
    Parse host from URL, returning (host_type, host, port).
    Matches pipeline's node_utils.parse_host_from_url behavior.
    """
    from urllib.parse import urlparse
    
    try:
        parsed = urlparse(url)
        host = parsed.hostname or ""
        port = str(parsed.port) if parsed.port else ""
        
        if not host:
            return (None, None, None)
        
        # Determine if IP or domain
        parts = host.split(".")
        if len(parts) == 4:
            try:
                if all(0 <= int(p) <= 255 for p in parts):
                    return ("ipv4", host, port)
            except ValueError:
                pass
        
        # Check for IPv6
        if ":" in host or host.startswith("["):
            clean_host = host.strip("[]")
            return ("ipv6", clean_host, port)
        
        # Default to domain
        return ("domain", host.lower(), port)
    
    except Exception:
        return (None, None, None)


# -----------------------------------------------------------------------------
# API Functions
# -----------------------------------------------------------------------------

def api_get(endpoint: str) -> Optional[Dict[str, Any]]:
    """GET from URLHaus API."""
    client = _get_client()
    return client.get(endpoint)


def api_post(endpoint: str, data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """POST to URLHaus API."""
    client = _get_client()
    return client.post(endpoint, data=data)


def get_recent_urls(limit: int = 1000) -> List[Dict[str, Any]]:
    """Get recent URLs from URLHaus."""
    logger.info(f"Fetching {limit} recent URLs...")
    data = api_get(f"urls/recent/limit/{limit}/")
    if data and data.get("query_status") == "ok":
        urls = data.get("urls", []) or []
        logger.info(f"Retrieved {len(urls)} URLs")
        return urls
    return []


def get_url_details(url: str) -> Optional[Dict[str, Any]]:
    """Get detailed info for a URL."""
    return api_post("url/", data={"url": url})


# -----------------------------------------------------------------------------
# Graph Emitter (supports SQLite + CSV)
# -----------------------------------------------------------------------------

class StandaloneGraphEmitter:
    """Graph emitter supporting both SQLite and CSV output."""
    
    def __init__(self, source: str = "urlhaus", emit_mode: str = "both"):
        self.source = source
        self.emit_mode = emit_mode
        self.nodes: Dict[str, tuple] = {}
        self.edges: Dict[tuple, dict] = {}
        self.node_kv: List[tuple] = []
        self._kv_seen: set = set()
    
    def emit_node(self, node_type: str, value: str) -> str:
        """Emit a node and return its ID."""
        if node_type == "reporter":
            node_id = f"reporter:{hashlib.sha1(str(value).encode()).hexdigest()}"
        elif node_type == "malware":
            node_id = f"malware:{hashlib.sha1(str(value).encode()).hexdigest()}"
        elif node_type == "file_type":
            node_id = f"file_type:{hashlib.sha1(str(value).encode()).hexdigest()}"
        elif node_type == "threat_type":
            node_id = f"threat_type:{hashlib.sha1(str(value).encode()).hexdigest()}"
        elif node_type == "tag":
            node_id = f"tag:{hashlib.sha1(str(value).encode()).hexdigest()}"
        elif node_type == "filehash":
            node_id = f"filehash:{value}"
        elif node_type in ("url", "domain", "ipv4", "ipv6"):
            node_id = stable_id(node_type, value)
        else:
            node_id = stable_id(node_type, value)
        
        if node_id not in self.nodes:
            self.nodes[node_id] = (node_type, str(value) if value else "", self.source)
        return node_id
    
    def emit_kv(self, node_id: str, key: str, value: Any) -> None:
        """Emit a key-value attribute."""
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
        """Emit an edge."""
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
        nodes_file = output_dir / "urlHaus_nodes.csv"
        edges_file = output_dir / "urlHaus_edges.csv"
        kv_file = output_dir / "urlHaus_node_kv.csv"
        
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
        db_file = output_dir / "urlHaus.sqlite"
        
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

def collect_from_api(
    limit: int = 1000,
    max_urls_to_enrich: int = 100,
    api_delay: float = 0.3
) -> dict:
    """
    Collect data from URLHaus API.
    Returns dict for JSON cache.
    """
    # Get recent URLs
    recent = get_recent_urls(limit=limit)
    if not recent:
        raise RuntimeError("No URLs retrieved from API")
    
    # Aggregate by URL (collect all reporters)
    agg: Dict[str, Dict[str, Any]] = {}
    for entry in recent:
        url = safe_str(entry.get("url")).strip()
        reporter = entry.get("reporter")
        if not url:
            continue
        if url not in agg:
            agg[url] = {"url": url, "reporters": set(), "entry": entry}
        if reporter:
            agg[url]["reporters"].add(reporter)
    
    # Sort for determinism
    unique_urls = sorted(agg.values(), key=lambda x: x["url"])
    to_enrich = unique_urls[:max_urls_to_enrich]
    
    logger.info(f"Unique URLs: {len(unique_urls)}, enriching: {len(to_enrich)}")
    
    enriched_items = []
    for idx, item in enumerate(to_enrich, 1):
        url = item["url"]
        reporters = list(item.get("reporters") or [])
        
        logger.info(f"[{idx}/{len(to_enrich)}] Enriching: {url[:60]}...")
        
        details = get_url_details(url)
        time.sleep(api_delay)
        
        if details and details.get("query_status") == "ok":
            enriched = {
                "id": details.get("id"),
                "url": details.get("url"),
                "url_status": details.get("url_status"),
                "host": details.get("host"),
                "date_added": details.get("date_added"),
                "last_online": details.get("last_online"),
                "threat": details.get("threat"),
                "blacklists": details.get("blacklists"),
                "reporter": details.get("reporter"),
                "reporters": reporters,
                "larted": details.get("larted"),
                "takedown_time_seconds": details.get("takedown_time_seconds"),
                "tags": details.get("tags", []) or [],
                "urlhaus_reference": details.get("urlhaus_reference"),
                "payloads": details.get("payloads", []) or [],
            }
        else:
            enriched = {
                "url": url,
                "reporters": reporters,
                "tags": [],
                "payloads": []
            }
        
        enriched_items.append(enriched)
    
    return {
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "recent_urls": len(recent),
        "unique_urls": len(unique_urls),
        "urls_enriched": len(to_enrich),
        "urls": enriched_items
    }


# -----------------------------------------------------------------------------
# Conversion (Stage 2: JSON cache -> Graph)
# -----------------------------------------------------------------------------

def parse_url_to_graph(enriched: Dict[str, Any], emitter, max_tags: int = 10) -> bool:
    """Convert one URL entry to graph entities (matching pipeline structure)."""
    url = enriched.get("url")
    if not url:
        return False
    
    # Emit URL node
    url_node = emitter.emit_node("url", url)
    
    # KV attributes for URL (matching pipeline: url_status, urlhaus_link, urlhaus_id, port)
    url_status = enriched.get("url_status")
    if url_status:
        emitter.emit_kv(url_node, "url_status", url_status)
    
    urlhaus_link = enriched.get("urlhaus_reference") or enriched.get("urlhaus_link")
    if urlhaus_link:
        emitter.emit_kv(url_node, "urlhaus_link", urlhaus_link)
    
    url_id = enriched.get("id")
    if url_id:
        emitter.emit_kv(url_node, "urlhaus_id", str(url_id))
    
    first_seen = safe_str(enriched.get("date_added") or enriched.get("dateadded"))
    last_seen = safe_str(enriched.get("last_online"))
    
    # HOSTED_ON: url -> domain/ip (parse host from URL)
    host_type, host, port = parse_host_from_url(url)
    if host_type and host:
        host_node = emitter.emit_node(host_type, host)
        emitter.emit_edge(
            url_node, HOSTED_ON, host_node,
            first_seen=first_seen,
            last_seen=last_seen,
            context="urlhaus.api"
        )
        if port:
            emitter.emit_kv(url_node, "port", port)
    
    # HAS_THREAT: url -> threat_type
    threat = enriched.get("threat")
    if threat:
        threat_node = emitter.emit_node("threat_type", threat)
        emitter.emit_edge(
            url_node, HAS_THREAT, threat_node,
            first_seen=first_seen,
            last_seen=last_seen,
            context="urlhaus.api"
        )
    
    # HAS_TAG: url -> tag
    tags = enriched.get("tags") or []
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(",") if t.strip()]
    for tag in tags[:max_tags]:
        if tag:
            t_node = emitter.emit_node("tag", tag)
            emitter.emit_edge(
                url_node, HAS_TAG, t_node,
                first_seen=first_seen,
                last_seen=last_seen,
                context="urlhaus.api"
            )
    
    # REPORTS: reporter -> url
    reporters = enriched.get("reporters") or []
    if enriched.get("reporter"):
        reporters.append(enriched.get("reporter"))
    
    for reporter in sorted(set(reporters)):
        if reporter:
            r_node = emitter.emit_node("reporter", reporter)
            emitter.emit_edge(
                r_node, REPORTS, url_node,
                first_seen=first_seen,
                last_seen=last_seen,
                context="urlhaus.api"
            )
    
    # Blacklists as KV (API only, not in CSV dump)
    blacklists = enriched.get("blacklists")
    if isinstance(blacklists, dict):
        emitter.emit_kv(url_node, "blacklists.keys_count", len(blacklists))
        for bl_name, bl_status in list(blacklists.items())[:100]:
            emitter.emit_kv(url_node, f"blacklist.{bl_name}", bl_status)
    
    # DELIVERS: url -> filehash (matching pipeline)
    for payload in (enriched.get("payloads") or []):
        sha256 = payload.get("sha256_hash") or payload.get("response_sha256") or payload.get("sha256")
        md5 = payload.get("md5_hash") or payload.get("response_md5") or payload.get("md5")
        
        # Prefer sha256, else md5
        filehash = sha256 or md5
        if not filehash:
            continue
        
        file_node = emitter.emit_node("filehash", filehash.lower())
        
        payload_first_seen = safe_str(payload.get("firstseen") or payload.get("first_seen"))
        payload_last_seen = safe_str(payload.get("lastseen") or payload.get("last_seen"))
        
        emitter.emit_edge(
            url_node, DELIVERS, file_node,
            first_seen=payload_first_seen,
            last_seen=payload_last_seen,
            context="urlhaus.payload"
        )
        
        # Add md5 as KV if we have both hashes (matching pipeline)
        if sha256 and md5:
            emitter.emit_kv(file_node, "md5", md5.lower())
        
        # HAS_FILE_TYPE: filehash -> file_type
        filetype = payload.get("file_type") or payload.get("filetype")
        if filetype and filetype.lower() not in {"none", "n/a"}:
            ft_node = emitter.emit_node("file_type", filetype)
            emitter.emit_edge(
                file_node, HAS_FILE_TYPE, ft_node,
                first_seen=payload_first_seen,
                context="urlhaus.payload"
            )
        
        # CLASSIFIED_AS: filehash -> malware (via signature)
        signature = payload.get("signature")
        if signature and signature.lower() not in {"none", "n/a"}:
            mw_node = emitter.emit_node("malware", signature)
            emitter.emit_edge(
                file_node, CLASSIFIED_AS, mw_node,
                first_seen=payload_first_seen,
                context="urlhaus.payload"
            )
    
    return True


def convert_to_graph(data: dict, emitter, max_tags: int = 10) -> int:
    """Convert cached data to graph format."""
    urls = data.get("urls", [])
    rows_processed = 0
    
    for url_entry in urls:
        if parse_url_to_graph(url_entry, emitter, max_tags):
            rows_processed += 1
    
    return rows_processed


# -----------------------------------------------------------------------------
# Pipeline Converter Class
# -----------------------------------------------------------------------------

class URLHausConverter:
    """URLHaus Converter for CTI pipeline."""
    
    def __init__(self, config=None):
        self.config = config
        self._source_name = "urlhaus"
    
    @property
    def source_name(self) -> str:
        return self._source_name
    
    def default_input_path(self) -> Path:
        """Default path for cached JSON data."""
        if self.config:
            try:
                raw_dir = self.config.paths.source_raw_dir("urlHaus")
            except:
                raw_dir = CTI_GNN_RAW_DIR
        else:
            raw_dir = CTI_GNN_RAW_DIR
        
        candidates = [
            raw_dir / "uh_cache.json",
            raw_dir / "urlhaus_cache.json",
            raw_dir / "rawurlhaus.json",
        ]
        for p in candidates:
            if p.exists():
                return p
        return candidates[0]
    
    def default_output_dir(self) -> Path:
        """Default output directory."""
        if self.config:
            try:
                return self.config.paths.source_processed_dir("urlHaus")
            except:
                pass
        return CTI_GNN_OUTPUT_DIR
    
    def collect_to_file(
        self,
        output_path: Path = None,
        limit: int = 1000,
        max_urls: int = 100,
        api_delay: float = 0.3
    ) -> int:
        """Collect data from API and save to JSON cache."""
        if output_path is None:
            output_path = self.default_input_path()
        
        data = collect_from_api(
            limit=limit,
            max_urls_to_enrich=max_urls,
            api_delay=api_delay
        )
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Saved {data['urls_enriched']} URLs to {output_path}")
        return data["urls_enriched"]
    
    def run(self, input_path: Path = None, options: ConverterOptions = None) -> ConversionResult:
        """Run conversion (pipeline interface)."""
        start_time = time.time()
        
        if options is None:
            options = ConverterOptions()
        
        if input_path is None:
            input_path = self.default_input_path()
        
        output_dir = self.default_output_dir()
        output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            if not input_path.exists():
                return ConversionResult(
                    success=False,
                    error=f"Input file not found: {input_path}"
                )
            
            with open(input_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            emitter = StandaloneGraphEmitter(
                source=self.source_name,
                emit_mode=options.emit_mode
            )
            
            max_tags = getattr(options, 'max_tags', 10)
            rows_processed = convert_to_graph(data, emitter, max_tags)
            
            output_paths = emitter.finalize(output_dir)
            
            return ConversionResult(
                success=True,
                rows_processed=rows_processed,
                nodes_emitted=emitter.nodes_emitted,
                edges_emitted=emitter.edges_emitted,
                duration_seconds=time.time() - start_time,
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
        """Convert method for pipeline GraphEmitter compatibility."""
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
        description="URLHaus Converter",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Collect from API and convert (both SQLite and CSV)
  python urlhaus.py --collect --convert
  
  # Convert to SQLite only
  python urlhaus.py --convert --format sqlite
  
  # Convert to CSV only
  python urlhaus.py --convert --format csv
  
  # Collect more URLs
  python urlhaus.py --collect --limit 2000 --max-urls 200

Output files (incremental, reused on each run):
  SQLite: backend/data/processed/urlHaus/urlHaus.sqlite
  CSV:    backend/data/processed/urlHaus/urlHaus_*.csv
        """
    )
    parser.add_argument("--collect", action="store_true", help="Collect data from API")
    parser.add_argument("--convert", action="store_true", help="Convert cached data to graph")
    parser.add_argument("-f", "--format", choices=["sqlite", "csv", "both"], default="both",
                        help="Output format (default: both)")
    parser.add_argument("--output-dir", default=None, help="Output directory")
    parser.add_argument("--raw-dir", default=None, help="Raw data directory")
    parser.add_argument("--cache-file", default=None, help="Path to JSON cache file")
    parser.add_argument("--limit", type=int, default=1000, help="Number of recent URLs to fetch (default: 1000)")
    parser.add_argument("--max-urls", type=int, default=100, help="Max URLs to enrich (default: 100)")
    parser.add_argument("--max-tags", type=int, default=10, help="Max tags per URL (default: 10)")
    parser.add_argument("--api-delay", type=float, default=0.3, help="Delay between API calls")
    
    args = parser.parse_args()
    
    if not args.collect and not args.convert:
        parser.print_help()
        return
    
    output_dir = Path(args.output_dir) if args.output_dir else CTI_GNN_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    
    raw_dir = Path(args.raw_dir) if args.raw_dir else CTI_GNN_RAW_DIR
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    cache_file = Path(args.cache_file) if args.cache_file else raw_dir / "uh_cache.json"
    
    # Stage 1: Collect from API
    if args.collect:
        print("=" * 70)
        print("[*] URLHaus Collector")
        print("=" * 70)
        
        data = collect_from_api(
            limit=args.limit,
            max_urls_to_enrich=args.max_urls,
            api_delay=args.api_delay
        )
        
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        
        print(f"\n[+] Saved cache: {cache_file}")
        print(f"    Recent URLs: {data['recent_urls']}")
        print(f"    Unique URLs: {data['unique_urls']}")
        print(f"    URLs enriched: {data['urls_enriched']}")
    
    # Stage 2: Convert to graph
    if args.convert:
        print("\n" + "=" * 70)
        print("[*] URLHaus Converter")
        print("=" * 70)
        
        if not cache_file.exists():
            print(f"[ERROR] Cache file not found: {cache_file}")
            print("   Run with --collect first")
            return
        
        with open(cache_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        emitter = StandaloneGraphEmitter(source="urlhaus", emit_mode=args.format)
        rows = convert_to_graph(data, emitter, max_tags=args.max_tags)
        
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
