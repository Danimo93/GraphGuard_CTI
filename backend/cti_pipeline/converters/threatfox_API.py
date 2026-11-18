"""
ThreatFox Converter

Converts ThreatFox API data to graph format (SQLite + CSV).

Two-stage workflow:
1. Collect from API -> JSON cache
2. Convert JSON cache -> graph (SQLite + CSV)

Output: backend/data/processed/threatFox/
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
_paths = get_source_paths("threatfox")
CTI_GNN_OUTPUT_DIR = _paths["output_dir"]
CTI_GNN_RAW_DIR = _paths["raw_dir"]

# -----------------------------------------------------------------------------
# API Client
# -----------------------------------------------------------------------------
AUTH_KEY = os.getenv("THREATFOX_AUTH_KEY", "")  # set in backend/.env
_TAG_SPLIT = re.compile(r"[,\|]")


class ThreatFoxAPI(APIClient):
    """ThreatFox API client."""
    BASE_URL = "https://threatfox-api.abuse.ch/api/v1/"
    AUTH_HEADER_NAME = "Auth-Key"


_client: Optional[ThreatFoxAPI] = None


def _get_client() -> ThreatFoxAPI:
    """Get or create API client."""
    global _client
    if _client is None:
        _client = ThreatFoxAPI(api_key=AUTH_KEY)
    return _client


# -----------------------------------------------------------------------------
# IOC Type Inference (matching pipeline's infer_ioc_node)
# -----------------------------------------------------------------------------

class InferredNode(NamedTuple):
    node_type: str
    value: str
    extras: Optional[Dict[str, str]] = None


def infer_ioc_node_standalone(ioc_type: str, ioc_value: str) -> Optional[InferredNode]:
    """
    Infer node type from ThreatFox IOC type.
    Matches pipeline's node_utils.infer_ioc_node behavior.
    """
    if not ioc_value:
        return None
    
    ioc_type_lower = (ioc_type or "").lower().strip()
    value = ioc_value.strip()
    
    # IP addresses
    if ioc_type_lower in ("ip:port", "ip"):
        if ":" in value:
            ip, port = value.rsplit(":", 1)
            return InferredNode("ipv4", ip, {"port": port})
        return InferredNode("ipv4", value)
    
    # Domains
    if ioc_type_lower == "domain":
        return InferredNode("domain", value.lower())
    
    # URLs
    if ioc_type_lower == "url":
        return InferredNode("url", value)
    
    # File hashes
    if ioc_type_lower in ("md5_hash", "sha1_hash", "sha256_hash", "sha256", "md5", "sha1"):
        return InferredNode("filehash", value.lower())
    
    # Payload delivery (usually URLs or IPs)
    if "payload_delivery" in ioc_type_lower:
        if value.startswith(("http://", "https://")):
            return InferredNode("url", value)
        if ":" in value:
            ip, port = value.rsplit(":", 1)
            return InferredNode("ipv4", ip, {"port": port})
        return InferredNode("domain", value.lower())
    
    # Botnet C2
    if "botnet_cc" in ioc_type_lower or "c2" in ioc_type_lower:
        if value.startswith(("http://", "https://")):
            return InferredNode("url", value)
        if ":" in value:
            ip, port = value.rsplit(":", 1)
            return InferredNode("ipv4", ip, {"port": port})
        return InferredNode("domain", value.lower())
    
    # Email
    if ioc_type_lower == "email":
        return InferredNode("email", value.lower())
    
    # Default: try to infer from value format
    if value.startswith(("http://", "https://")):
        return InferredNode("url", value)
    
    # Check if it looks like an IP
    parts = value.split(".")
    if len(parts) == 4:
        try:
            if all(0 <= int(p) <= 255 for p in parts):
                return InferredNode("ipv4", value)
        except ValueError:
            pass
    
    # Check if it looks like a hash
    if len(value) == 32 and all(c in "0123456789abcdefABCDEF" for c in value):
        return InferredNode("filehash", value.lower())
    if len(value) == 40 and all(c in "0123456789abcdefABCDEF" for c in value):
        return InferredNode("filehash", value.lower())
    if len(value) == 64 and all(c in "0123456789abcdefABCDEF" for c in value):
        return InferredNode("filehash", value.lower())
    
    # Fallback to indicator type
    return InferredNode("indicator", value)


# -----------------------------------------------------------------------------
# API Functions
# -----------------------------------------------------------------------------

def api_post(payload: Dict[str, Any], max_retries: int = 4) -> Optional[Dict[str, Any]]:
    """POST to ThreatFox API with retry and backoff."""
    client = _get_client()
    # ThreatFox API expects JSON body, not form-encoded data
    return client.post(json_data=payload)


def get_recent_iocs(days: int = 7) -> List[Dict[str, Any]]:
    """Get IOCs from the last N days."""
    logger.info(f"Fetching IOCs from last {days} days...")
    data = api_post({"query": "get_iocs", "days": days})
    if data and data.get("query_status") == "ok":
        iocs = data.get("data", []) or []
        logger.info(f"Retrieved {len(iocs)} IOCs")
        return iocs
    return []


def get_ioc_by_id(ioc_id: str) -> Optional[Dict[str, Any]]:
    """Get single IOC by ID."""
    data = api_post({"query": "ioc", "id": ioc_id})
    if data and data.get("query_status") == "ok":
        return data.get("data")
    return None


def search_iocs(search_term: str) -> List[Dict[str, Any]]:
    """Search for IOCs."""
    data = api_post({"query": "search_ioc", "search_term": search_term})
    if data and data.get("query_status") == "ok":
        return data.get("data", []) or []
    return []


# -----------------------------------------------------------------------------
# Graph Emitter (supports SQLite + CSV)
# -----------------------------------------------------------------------------

class StandaloneGraphEmitter:
    """Graph emitter supporting both SQLite and CSV output."""
    
    def __init__(self, source: str = "threatfox", emit_mode: str = "both"):
        self.source = source
        self.emit_mode = emit_mode
        self.nodes: Dict[str, tuple] = {}
        self.edges: Dict[tuple, dict] = {}
        self.node_kv: List[tuple] = []
        self._kv_seen: set = set()
    
    def emit_node(self, node_type: str, value: str) -> str:
        """Emit a node and return its ID."""
        if node_type in ("reporter", "malware", "threat_type", "ioc_type", "tag"):
            node_id = f"{node_type}:{hashlib.sha1(str(value).encode()).hexdigest()}"
        elif node_type == "filehash":
            node_id = f"filehash:{value}"
        elif node_type in ("ipv4", "ipv6", "domain", "url", "email", "indicator"):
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
        nodes_file = output_dir / "threatFox_nodes.csv"
        edges_file = output_dir / "threatFox_edges.csv"
        kv_file = output_dir / "threatFox_node_kv.csv"
        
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
        db_file = output_dir / "threatFox.sqlite"
        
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
    days: int = 7,
    max_iocs: int = 500,
    api_delay: float = 0.1
) -> dict:
    """
    Collect data from ThreatFox API.
    Returns dict for JSON cache.
    """
    # Get recent IOCs
    iocs = get_recent_iocs(days=days)
    if not iocs:
        raise RuntimeError("No IOCs retrieved from API")
    
    # Dedup by ioc_id
    seen = set()
    unique_iocs = []
    for ioc in iocs:
        ioc_id = ioc.get("id") or ioc.get("ioc_id")
        if ioc_id and ioc_id not in seen:
            seen.add(ioc_id)
            unique_iocs.append(ioc)
    
    # Sort for determinism
    unique_iocs.sort(key=lambda x: str(x.get("id") or x.get("ioc_id") or ""))
    
    # Limit
    limited_iocs = unique_iocs[:max_iocs]
    logger.info(f"Unique IOCs: {len(unique_iocs)}, using: {len(limited_iocs)}")
    
    return {
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "days": days,
        "total_iocs": len(iocs),
        "unique_iocs": len(unique_iocs),
        "iocs_included": len(limited_iocs),
        "iocs": limited_iocs
    }


# -----------------------------------------------------------------------------
# Conversion (Stage 2: JSON cache -> Graph)
# -----------------------------------------------------------------------------

def parse_ioc_to_graph(ioc: Dict[str, Any], emitter, max_tags: int = 10) -> bool:
    """Convert one IOC to graph entities (matching pipeline structure)."""
    
    # Extract fields
    ioc_value = ioc.get("ioc") or ioc.get("ioc_value") or ""
    ioc_type = ioc.get("ioc_type") or ""
    
    if not ioc_value:
        return False
    
    # Infer node type
    inferred = infer_ioc_node_standalone(ioc_type, ioc_value)
    if not inferred:
        return False
    
    # Emit IOC node
    ioc_node = emitter.emit_node(inferred.node_type, inferred.value)
    
    # Emit extras as KV (e.g., port for ip:port)
    if inferred.extras:
        for k, v in inferred.extras.items():
            emitter.emit_kv(ioc_node, k, v)
    
    # Emit useful scalar KV (matching pipeline: ioc_id, confidence_level, is_compromised, reference)
    ioc_id = ioc.get("id") or ioc.get("ioc_id")
    if ioc_id:
        emitter.emit_kv(ioc_node, "ioc_id", str(ioc_id))
    
    confidence = ioc.get("confidence_level")
    if confidence:
        emitter.emit_kv(ioc_node, "confidence_level", str(confidence))
    
    is_compromised = ioc.get("is_compromised")
    if is_compromised:
        emitter.emit_kv(ioc_node, "is_compromised", str(is_compromised))
    
    reference = ioc.get("reference")
    if reference:
        emitter.emit_kv(ioc_node, "reference", str(reference))
    
    # Temporal fields
    first_seen = str(ioc.get("first_seen") or ioc.get("first_seen_utc") or "")
    last_seen = str(ioc.get("last_seen") or ioc.get("last_seen_utc") or "")
    
    # HAS_IOC_TYPE: ioc -> ioc_type
    if ioc_type:
        type_node = emitter.emit_node("ioc_type", ioc_type)
        emitter.emit_edge(
            ioc_node, HAS_IOC_TYPE, type_node,
            first_seen=first_seen,
            last_seen=last_seen,
            context="threatfox.api"
        )
    
    # HAS_THREAT: ioc -> threat_type
    threat_type = ioc.get("threat_type") or ioc.get("threat_type_desc") or ""
    if threat_type:
        threat_node = emitter.emit_node("threat_type", threat_type)
        emitter.emit_edge(
            ioc_node, HAS_THREAT, threat_node,
            first_seen=first_seen,
            last_seen=last_seen,
            context="threatfox.api"
        )
    
    # HAS_TAG: ioc -> tag
    tags = ioc.get("tags") or ""
    if isinstance(tags, str):
        tag_parts = [t.strip() for t in _TAG_SPLIT.split(tags) if t.strip()]
    elif isinstance(tags, list):
        tag_parts = [str(t).strip() for t in tags if t]
    else:
        tag_parts = []
    
    for tag in tag_parts[:max_tags]:
        if tag:
            tag_node = emitter.emit_node("tag", tag)
            emitter.emit_edge(
                ioc_node, HAS_TAG, tag_node,
                first_seen=first_seen,
                last_seen=last_seen,
                context="threatfox.api"
            )
    
    # REPORTS: reporter -> ioc
    reporter = ioc.get("reporter") or ""
    if reporter:
        reporter_node = emitter.emit_node("reporter", reporter)
        emitter.emit_edge(
            reporter_node, REPORTS, ioc_node,
            first_seen=first_seen,
            last_seen=last_seen,
            context="threatfox.api"
        )
    
    # CLASSIFIED_AS: only for filehash IOCs (matching pipeline)
    if inferred.node_type == "filehash":
        malware = ioc.get("malware_printable") or ""
        if not malware or malware.lower() in {"n/a", "none"}:
            malware = ioc.get("malware_alias") or ioc.get("malware") or ""
        
        if malware and malware.lower() not in {"n/a", "none"}:
            malware_node = emitter.emit_node("malware", malware)
            emitter.emit_edge(
                ioc_node, CLASSIFIED_AS, malware_node,
                first_seen=first_seen,
                last_seen=last_seen,
                context="threatfox.api"
            )
    
    return True


def convert_to_graph(data: dict, emitter, max_tags: int = 10) -> int:
    """Convert cached data to graph format."""
    iocs = data.get("iocs", [])
    rows_processed = 0
    
    for ioc in iocs:
        if parse_ioc_to_graph(ioc, emitter, max_tags):
            rows_processed += 1
    
    return rows_processed


# -----------------------------------------------------------------------------
# Pipeline Converter Class
# -----------------------------------------------------------------------------

class ThreatFoxConverter:
    """ThreatFox Converter for CTI pipeline."""
    
    def __init__(self, config=None):
        self.config = config
        self._source_name = "threatfox"
    
    @property
    def source_name(self) -> str:
        return self._source_name
    
    def default_input_path(self) -> Path:
        """Default path for cached JSON data."""
        if self.config:
            try:
                raw_dir = self.config.paths.source_raw_dir("threatFox")
            except:
                raw_dir = CTI_GNN_RAW_DIR
        else:
            raw_dir = CTI_GNN_RAW_DIR
        
        candidates = [
            raw_dir / "tf_cache.json",
            raw_dir / "threatfox_cache.json",
            raw_dir / "rawthreatfox.json",
        ]
        for p in candidates:
            if p.exists():
                return p
        return candidates[0]
    
    def default_output_dir(self) -> Path:
        """Default output directory."""
        if self.config:
            try:
                return self.config.paths.source_processed_dir("threatFox")
            except:
                pass
        return CTI_GNN_OUTPUT_DIR
    
    def collect_to_file(
        self,
        output_path: Path = None,
        days: int = 7,
        max_iocs: int = 500,
        api_delay: float = 0.1
    ) -> int:
        """Collect data from API and save to JSON cache."""
        if output_path is None:
            output_path = self.default_input_path()
        
        data = collect_from_api(
            days=days,
            max_iocs=max_iocs,
            api_delay=api_delay
        )
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Saved {data['iocs_included']} IOCs to {output_path}")
        return data["iocs_included"]
    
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
        description="ThreatFox Converter",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Collect from API and convert (both SQLite and CSV)
  python threatfox.py --collect --convert
  
  # Convert to SQLite only
  python threatfox.py --convert --format sqlite
  
  # Convert to CSV only
  python threatfox.py --convert --format csv
  
  # Just collect (no conversion)
  python threatfox.py --collect --days 14

Output files (incremental, reused on each run):
  SQLite: backend/data/processed/threatFox/threatFox.sqlite
  CSV:    backend/data/processed/threatFox/threatFox_*.csv
        """
    )
    parser.add_argument("--collect", action="store_true", help="Collect data from API")
    parser.add_argument("--convert", action="store_true", help="Convert cached data to graph")
    parser.add_argument("-f", "--format", choices=["sqlite", "csv", "both"], default="both",
                        help="Output format (default: both)")
    parser.add_argument("--output-dir", default=None, help="Output directory")
    parser.add_argument("--raw-dir", default=None, help="Raw data directory")
    parser.add_argument("--cache-file", default=None, help="Path to JSON cache file")
    parser.add_argument("--days", type=int, default=7, help="Days of IOCs to fetch (default: 7)")
    parser.add_argument("--max-iocs", type=int, default=500, help="Max IOCs to include (default: 500)")
    parser.add_argument("--max-tags", type=int, default=10, help="Max tags per IOC (default: 10)")
    parser.add_argument("--api-delay", type=float, default=0.1, help="Delay between API calls")
    
    args = parser.parse_args()
    
    if not args.collect and not args.convert:
        parser.print_help()
        return
    
    output_dir = Path(args.output_dir) if args.output_dir else CTI_GNN_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    
    raw_dir = Path(args.raw_dir) if args.raw_dir else CTI_GNN_RAW_DIR
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    cache_file = Path(args.cache_file) if args.cache_file else raw_dir / "tf_cache.json"
    
    # Stage 1: Collect from API
    if args.collect:
        print("=" * 70)
        print("[*] ThreatFox Collector")
        print("=" * 70)
        
        data = collect_from_api(
            days=args.days,
            max_iocs=args.max_iocs,
            api_delay=args.api_delay
        )
        
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        
        print(f"\n[+] Saved cache: {cache_file}")
        print(f"    Total IOCs: {data['total_iocs']}")
        print(f"    Unique IOCs: {data['unique_iocs']}")
        print(f"    IOCs included: {data['iocs_included']}")
    
    # Stage 2: Convert to graph
    if args.convert:
        print("\n" + "=" * 70)
        print("[*] ThreatFox Converter")
        print("=" * 70)
        
        if not cache_file.exists():
            print(f"[ERROR] Cache file not found: {cache_file}")
            print("   Run with --collect first")
            return
        
        with open(cache_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        emitter = StandaloneGraphEmitter(source="threatfox", emit_mode=args.format)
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
