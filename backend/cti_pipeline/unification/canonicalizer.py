"""
Graph Canonicalizer

Unifies and canonicalizes CTI graph data from multiple sources.

This module:
- Reads processed data from SQLite databases (or CSV files)
- Handles unified files (merged dump + API) and legacy _DUMP/_API files
- Normalizes node types + values
- Deduplicates nodes across sources into canonical node IDs
- Maps edges + kvs to canonical node IDs
- Preserves provenance via node_sources + edge_sources
- Tracks processed files to avoid duplication

Location: backend/cti_pipeline/graph/canonicalizer.py
Output:   backend/data/unified/

Output files (static names, no timestamps):
  - unified.sqlite
  - nodes.csv
  - edges.csv
  - node_kv.csv
  - node_sources.csv
  - edge_sources.csv
  - summary.json
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Set, Tuple

# -----------------------------------------------------------------------------
# Pipeline imports (graceful fallback for standalone mode)
# -----------------------------------------------------------------------------
try:
    from cti_pipeline.graph.node_utils import make_node_id, normalize_entity
    from cti_pipeline.graph.relations import normalize_relation
    HAS_PIPELINE = True
except ImportError:
    HAS_PIPELINE = False


logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# Paths (relative to script location)
# -----------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _SCRIPT_DIR.parent.parent
_DATA_DIR = _BACKEND_DIR / "data"

CTI_GNN_PROCESSED_DIR = _DATA_DIR / "processed"
CTI_GNN_UNIFIED_DIR = _DATA_DIR / "unified"

TS_RE = re.compile(r"_(\d{8}_\d{6})")

# State file to track processed databases
STATE_FILE_NAME = ".canonicalizer_state.json"

# Static output filenames (no timestamps)
UNIFIED_DB_NAME = "unified.sqlite"
UNIFIED_NODES_CSV = "nodes.csv"
UNIFIED_EDGES_CSV = "edges.csv"
UNIFIED_KV_CSV = "node_kv.csv"
UNIFIED_NODE_SOURCES_CSV = "node_sources.csv"
UNIFIED_EDGE_SOURCES_CSV = "edge_sources.csv"
UNIFIED_SUMMARY_JSON = "summary.json"


# -----------------------------------------------------------------------------
# Standalone fallback functions
# -----------------------------------------------------------------------------

def normalize_entity_standalone(node_type: str, value: str) -> str:
    """
    Normalize entity value based on type.
    Matches pipeline's node_utils.normalize_entity behavior.
    """
    if not value:
        return ""
    
    value = str(value).strip()
    node_type = node_type.lower()
    
    # Hash types - lowercase
    if node_type in ("filehash", "md5", "sha1", "sha256", "imphash"):
        return value.lower()
    
    # Domain/URL - lowercase
    if node_type in ("domain", "url", "email"):
        return value.lower()
    
    # IP addresses - strip whitespace
    if node_type in ("ipv4", "ipv6", "ip"):
        return value.strip()
    
    # Malware names - preserve case but strip
    if node_type == "malware":
        return value.strip()
    
    # Everything else - strip whitespace
    return value.strip()


def make_node_id_standalone(node_type: str, value: str) -> str:
    """
    Generate deterministic node ID.
    Matches pipeline's node_utils.make_node_id behavior.
    """
    norm_value = normalize_entity_standalone(node_type, value)
    
    # For filehash, use value directly if it looks like a hash
    if node_type == "filehash" and len(norm_value) in (32, 40, 64):
        return f"filehash:{norm_value}"
    
    # For other types, use sha1 hash of value
    h = hashlib.sha1(norm_value.encode("utf-8", errors="ignore")).hexdigest()
    return f"{node_type}:{h}"


def normalize_relation_standalone(relation: str) -> str:
    """
    Normalize relation name.
    Matches pipeline's relations.normalize_relation behavior.
    """
    if not relation:
        return ""
    
    # Uppercase and replace spaces/hyphens with underscores
    return relation.upper().strip().replace("-", "_").replace(" ", "_")


# Use pipeline functions if available, otherwise use standalone
if HAS_PIPELINE:
    _normalize_entity = normalize_entity
    _make_node_id = make_node_id
    _normalize_relation = normalize_relation
else:
    _normalize_entity = normalize_entity_standalone
    _make_node_id = make_node_id_standalone
    _normalize_relation = normalize_relation_standalone


# -----------------------------------------------------------------------------
# Data classes
# -----------------------------------------------------------------------------

@dataclass
class DatabaseInfo:
    """Information about a discovered database."""
    path: Path
    source: str  # e.g., "threatfox", "malwarebazaar", "urlhaus"
    data_type: str  # "DUMP" or "API"
    timestamp: str  # extracted from filename
    file_hash: str  # hash of file for change detection


@dataclass
class ProcessingState:
    """State tracking for incremental processing."""
    processed_dumps: Dict[str, str] = field(default_factory=dict)  # source -> file_hash
    processed_api_timestamps: Dict[str, str] = field(default_factory=dict)  # source -> last timestamp
    last_run: Optional[str] = None
    
    def to_dict(self) -> dict:
        return {
            "processed_dumps": self.processed_dumps,
            "processed_api_timestamps": self.processed_api_timestamps,
            "last_run": self.last_run,
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "ProcessingState":
        return cls(
            processed_dumps=data.get("processed_dumps", {}),
            processed_api_timestamps=data.get("processed_api_timestamps", {}),
            last_run=data.get("last_run"),
        )


@dataclass
class UnificationResult:
    """Result of unification operation."""

    output_dir: Path
    sources_processed: List[str]
    databases_processed: List[str]
    total_input_nodes: int
    canonical_nodes: int
    total_input_edges: int
    canonical_edges: int
    total_kv: int
    timestamp: str
    dumps_processed: int = 0
    api_processed: int = 0
    skipped_dumps: int = 0
    new_api_records: int = 0
    success: bool = True
    error: Optional[str] = None


# -----------------------------------------------------------------------------
# State management
# -----------------------------------------------------------------------------

def load_state(output_dir: Path) -> ProcessingState:
    """Load processing state from disk."""
    state_path = output_dir / STATE_FILE_NAME
    if state_path.exists():
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return ProcessingState.from_dict(data)
        except Exception as e:
            logger.warning(f"Failed to load state file: {e}")
    return ProcessingState()


def save_state(output_dir: Path, state: ProcessingState) -> None:
    """Save processing state to disk."""
    state_path = output_dir / STATE_FILE_NAME
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(state.to_dict(), f, indent=2)


def get_file_hash(filepath: Path) -> str:
    """Get SHA256 hash of file for change detection."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()[:16]  # First 16 chars is enough


# -----------------------------------------------------------------------------
# Database discovery - Enhanced for DUMP and API
# -----------------------------------------------------------------------------

def _resolve_source_dir(input_dir: Path, source: str) -> Optional[Path]:
    """
    Find the actual source directory, handling case differences.
    
    Tries exact match first, then known camelCase variants, then
    case-insensitive scan of the parent directory.
    """
    # Try exact (lowercase) match first
    candidate = input_dir / source
    if candidate.exists():
        return candidate
    
    # Try known camelCase variants (from common.py get_source_paths mapping)
    camel_map = {
        "malwarebazaar": "malwareBazaar",
        "threatfox": "threatFox",
        "urlhaus": "urlHaus",
        "alienvault": "alienVault",
    }
    camel = camel_map.get(source.lower())
    if camel:
        candidate = input_dir / camel
        if candidate.exists():
            return candidate
    
    # Case-insensitive scan as last resort
    if input_dir.exists():
        for subdir in input_dir.iterdir():
            if subdir.is_dir() and subdir.name.lower() == source.lower():
                return subdir
    
    return None


def find_all_databases(
    input_dir: Path,
    sources: Optional[List[str]] = None,
) -> List[DatabaseInfo]:
    """
    Find all SQLite databases for each source.

    Accepts unified filenames (e.g., malwareBazaar.sqlite) as well as
    legacy _DUMP / _API suffixed filenames.
    Handles directory name case differences (e.g., malwarebazaar vs malwareBazaar).

    Args:
        input_dir: Directory containing per-source subdirectories
        sources: List of source names to look for (None = auto-detect)

    Returns:
        List of DatabaseInfo objects
    """
    databases = []

    if sources is None:
        # Auto-detect by looking for directories with .sqlite files
        sources = []
        if input_dir.exists():
            for subdir in input_dir.iterdir():
                if subdir.is_dir():
                    if list(subdir.glob("*.sqlite")):
                        sources.append(subdir.name.lower())

    for source in sources:
        source_dir = _resolve_source_dir(input_dir, source)
        if source_dir is None:
            logger.warning(f"Source directory not found: {input_dir / source}")
            continue

        # Find all .sqlite files
        for db_file in source_dir.glob("*.sqlite"):
            filename = db_file.name
            
            # Determine data type from filename
            if "_DUMP" in filename:
                data_type = "DUMP"
                timestamp = "DUMP"
            elif "_API" in filename:
                data_type = "API"
                match = TS_RE.search(filename)
                timestamp = match.group(1) if match else datetime.now().strftime("%Y%m%d_%H%M%S")
            else:
                # Unified file (merged dump + API data)
                data_type = "DUMP"
                timestamp = "DUMP"

            file_hash = get_file_hash(db_file)

            databases.append(DatabaseInfo(
                path=db_file,
                source=source,
                data_type=data_type,
                timestamp=timestamp,
                file_hash=file_hash,
            ))

    # Sort: DUMP files first, then API by timestamp (oldest first)
    databases.sort(key=lambda x: (0 if x.data_type == "DUMP" else 1, x.timestamp))

    logger.info(f"Found {len(databases)} databases across {len(set(d.source for d in databases))} sources")
    return databases


def filter_databases_for_processing(
    databases: List[DatabaseInfo],
    state: ProcessingState,
    force_reprocess: bool = False,
) -> Tuple[List[DatabaseInfo], List[DatabaseInfo]]:
    """
    Filter databases to determine which need processing.

    Rules:
    - DUMP files: Process only if not already processed (by file hash) or if changed
    - API files: Process only if timestamp is newer than last processed

    Args:
        databases: List of all discovered databases
        state: Current processing state
        force_reprocess: If True, process all regardless of state

    Returns:
        Tuple of (to_process, to_skip) lists
    """
    to_process = []
    to_skip = []

    for db in databases:
        if force_reprocess:
            to_process.append(db)
            continue

        if db.data_type == "DUMP":
            # Check if this DUMP has been processed before
            prev_hash = state.processed_dumps.get(db.source)
            if prev_hash is None:
                # Never processed
                logger.info(f"  {db.path.name}: New DUMP, will process")
                to_process.append(db)
            elif prev_hash != db.file_hash:
                # File has changed
                logger.info(f"  {db.path.name}: DUMP changed (hash mismatch), will reprocess")
                to_process.append(db)
            else:
                # Already processed, skip
                logger.info(f"  {db.path.name}: DUMP already processed, skipping")
                to_skip.append(db)

        elif db.data_type == "API":
            # Check if this API file is newer than last processed
            last_ts = state.processed_api_timestamps.get(db.source, "")
            if db.timestamp > last_ts:
                logger.info(f"  {db.path.name}: New API data ({db.timestamp} > {last_ts or 'none'}), will process")
                to_process.append(db)
            else:
                logger.info(f"  {db.path.name}: API already processed, skipping")
                to_skip.append(db)

    return to_process, to_skip


# -----------------------------------------------------------------------------
# Database reading utilities
# -----------------------------------------------------------------------------

def iter_sqlite_table(
    db_path: Path,
    table: str,
    batch_size: int = 10000
) -> Iterator[Dict]:
    """
    Iterate over rows in a SQLite table.

    Args:
        db_path: Path to SQLite file
        table: Table name to read
        batch_size: Number of rows to fetch at a time

    Yields:
        Dictionary of row data
    """
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    try:
        # Check table exists
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (table,)
        )
        if not cursor.fetchone():
            logger.warning(f"Table '{table}' not found in {db_path.name}")
            return
        
        cursor.execute(f"SELECT * FROM {table}")
        while True:
            rows = cursor.fetchmany(batch_size)
            if not rows:
                break
            for row in rows:
                yield dict(row)
    finally:
        cursor.close()
        conn.close()


def get_table_names(db_path: Path) -> List[str]:
    """Get all table names from a SQLite database."""
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [row[0] for row in cursor.fetchall()]
    cursor.close()
    conn.close()
    return tables


# -----------------------------------------------------------------------------
# CSV Export (Static filenames)
# -----------------------------------------------------------------------------

def export_sqlite_to_csv(sqlite_path: Path, output_dir: Path) -> None:
    """
    Export SQLite tables to CSV files with static names.

    Args:
        sqlite_path: Path to SQLite database
        output_dir: Directory to write CSV files
    """
    conn = sqlite3.connect(str(sqlite_path))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    # Map table names to output filenames (all provenance-relevant tables)
    table_to_filename = {
        "nodes": UNIFIED_NODES_CSV,
        "edges": UNIFIED_EDGES_CSV,
        "kv": UNIFIED_KV_CSV,
        "node_sources": UNIFIED_NODE_SOURCES_CSV,
        "edge_sources": UNIFIED_EDGE_SOURCES_CSV,
    }

    # Get all table names
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [row[0] for row in cursor.fetchall()]

    for table in tables:
        if table not in table_to_filename:
            continue
            
        output_path = output_dir / table_to_filename[table]
        logger.info(f"  Exporting {table} to {output_path.name}...")

        # Special handling for edges table: join with edge_sources to get source info
        if table == "edges":
            # Get column names from table info
            cursor.execute(f"PRAGMA table_info({table})")
            columns = [col[1] for col in cursor.fetchall()] + ["source"]

            # Query edges joined with edge_sources
            cursor.execute("""
                SELECT e.*, es.source
                FROM edges e
                LEFT JOIN edge_sources es ON (
                    e.src_id = es.src_id AND 
                    e.relation = es.relation AND 
                    e.dst_id = es.dst_id
                )
            """)

            with open(output_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(columns)

                # Write in batches for memory efficiency
                while True:
                    rows = cursor.fetchmany(50000)
                    if not rows:
                        break
                    writer.writerows([tuple(row) for row in rows])
        else:
            # Standard export for other tables
            # Get column names from table info
            cursor.execute(f"PRAGMA table_info({table})")
            columns = [col[1] for col in cursor.fetchall()]

            cursor.execute(f"SELECT * FROM {table}")

            with open(output_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(columns)

                # Write in batches for memory efficiency
                while True:
                    rows = cursor.fetchmany(50000)
                    if not rows:
                        break
                    writer.writerows([tuple(row) for row in rows])

    cursor.close()
    conn.close()
    logger.info(f"  CSV files written to {output_dir}")


# -----------------------------------------------------------------------------
# Existing unified database loading (static filename)
# -----------------------------------------------------------------------------

def load_existing_unified_db(output_dir: Path) -> Optional[Path]:
    """Find the unified database if it exists (static filename)."""
    unified_db = output_dir / UNIFIED_DB_NAME
    if unified_db.exists():
        return unified_db
    return None


def load_existing_data(
    db_path: Path
) -> Tuple[Dict[str, Tuple[str, str]], Dict[str, Set[str]], Set[Tuple[str, str, str]], Set[Tuple[str, str, str]]]:
    """
    Load existing nodes and edges from a unified database.
    
    Returns:
        Tuple of (canonical_nodes, node_sources, edge_keys, kv_keys)
    """
    canonical_nodes: Dict[str, Tuple[str, str]] = {}
    node_sources: Dict[str, Set[str]] = {}
    edge_keys: Set[Tuple[str, str, str]] = set()
    kv_keys: Set[Tuple[str, str, str]] = set()
    
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    try:
        # Load nodes
        cursor.execute("SELECT node_id, node_type, value FROM nodes")
        for row in cursor.fetchall():
            canonical_nodes[row["node_id"]] = (row["node_type"], row["value"])
        
        # Load node sources
        cursor.execute("SELECT node_id, source FROM node_sources")
        for row in cursor.fetchall():
            nid = row["node_id"]
            if nid not in node_sources:
                node_sources[nid] = set()
            node_sources[nid].add(row["source"].lower())
        
        # Load edge keys
        cursor.execute("SELECT src_id, relation, dst_id FROM edges")
        for row in cursor.fetchall():
            edge_keys.add((row["src_id"], row["relation"], row["dst_id"]))
        
        # Load KV keys
        cursor.execute("SELECT node_id, key, value FROM kv")
        for row in cursor.fetchall():
            kv_keys.add((row["node_id"], row["key"], row["value"]))
    
    except sqlite3.OperationalError as e:
        logger.warning(f"Error loading existing data: {e}")
    finally:
        cursor.close()
        conn.close()
    
    logger.info(f"Loaded existing data: {len(canonical_nodes):,} nodes, {len(edge_keys):,} edges, {len(kv_keys):,} KV")
    return canonical_nodes, node_sources, edge_keys, kv_keys


# -----------------------------------------------------------------------------
# Main unification logic
# -----------------------------------------------------------------------------

def archive_unified_output(output_dir: Path) -> Optional[Path]:
    """
    Move an existing unified output folder aside so a rebuild starts empty.

    The folder is renamed to <name>_backup_<timestamp> next to it (nothing is
    deleted). Returns the backup path, or None if there was nothing to move.
    """
    if not output_dir.exists():
        return None
    if not any(p.name != ".DS_Store" for p in output_dir.iterdir()):
        return None
    backup = output_dir.with_name(f"{output_dir.name}_backup_{datetime.now():%Y%m%d_%H%M%S}")
    output_dir.rename(backup)
    logger.info(f"Moved previous unified output to {backup} (delete it once the new one is checked)")
    return backup


def unify_sources(
    input_dir: Path,
    output_dir: Path,
    sources: Optional[List[str]] = None,
    force_reprocess: bool = False,
    incremental: bool = True,
    fresh: bool = False,
) -> Optional[UnificationResult]:
    """
    Unify CTI data from multiple sources.

    Reads from SQLite databases in each source's processed directory,
    merges nodes by (type, value), deduplicates edges, and outputs
    a unified canonical graph.

    Args:
        input_dir: Directory containing per-source exports (e.g., data/processed)
        output_dir: Directory for unified output (e.g., data/unified)
        sources: List of sources to unify (None = auto-detect)
        force_reprocess: If True, reprocess all databases regardless of state
        incremental: If True, load the existing unified data first. Note that
            rows already in unified.sqlite are kept either way; use fresh=True
            for a clean rebuild.
        fresh: If True, move the existing output folder aside first
            (archive_unified_output) and rebuild from all processed databases.

    Returns:
        UnificationResult or None on failure
    """
    if fresh:
        archive_unified_output(output_dir)
        force_reprocess, incremental = True, False

    output_dir.mkdir(parents=True, exist_ok=True)

    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Load processing state
    state = load_state(output_dir)
    logger.info(f"Loaded processing state (last run: {state.last_run or 'never'})")

    # Find all databases
    all_databases = find_all_databases(input_dir, sources)

    if not all_databases:
        logger.error(f"No databases found in {input_dir}")
        return UnificationResult(
            output_dir=output_dir,
            sources_processed=[],
            databases_processed=[],
            total_input_nodes=0,
            canonical_nodes=0,
            total_input_edges=0,
            canonical_edges=0,
            total_kv=0,
            timestamp=run_ts,
            success=False,
            error="No databases found",
        )

    # Filter databases based on state
    logger.info("Checking databases for processing...")
    to_process, to_skip = filter_databases_for_processing(all_databases, state, force_reprocess)

    if not to_process:
        logger.info("No new databases to process")
        return UnificationResult(
            output_dir=output_dir,
            sources_processed=[],
            databases_processed=[],
            total_input_nodes=0,
            canonical_nodes=0,
            total_input_edges=0,
            canonical_edges=0,
            total_kv=0,
            timestamp=run_ts,
            skipped_dumps=len([d for d in to_skip if d.data_type == "DUMP"]),
            success=True,
        )

    logger.info(f"Will process {len(to_process)} databases, skip {len(to_skip)}")

    # Load existing data if incremental mode
    canonical_nodes: Dict[str, Tuple[str, str]] = {}
    node_sources: Dict[str, Set[str]] = {}
    existing_edge_keys: Set[Tuple[str, str, str]] = set()
    existing_kv_keys: Set[Tuple[str, str, str]] = set()

    if incremental:
        existing_db = load_existing_unified_db(output_dir)
        if existing_db:
            logger.info(f"Loading existing unified database: {existing_db}")
            canonical_nodes, node_sources, existing_edge_keys, existing_kv_keys = load_existing_data(existing_db)

    # Process each database
    all_edges: List[Dict] = []
    all_kv: List[Tuple[str, str, str, str]] = []  # (node_id, key, value, source)
    total_input_nodes = 0
    total_input_edges = 0
    new_nodes = 0
    new_edges = 0
    dumps_processed = 0
    api_processed = 0

    for db_info in to_process:
        db_path = db_info.path
        source = db_info.source.lower()  # Normalize case (alienVault → alienvault)
        data_type = db_info.data_type

        logger.info(f"Processing {db_path.name} ({data_type})...")

        # Read nodes - create mapping from original ID to canonical ID
        node_id_map: Dict[str, str] = {}
        node_count = 0
        new_node_count = 0

        for row in iter_sqlite_table(db_path, "nodes"):
            orig_id = str(row.get("node_id", ""))
            node_type = str(row.get("node_type", "")).lower()
            value = str(row.get("value", "")).strip()

            if not orig_id or not node_type or not value:
                continue

            node_count += 1

            # Normalize and create canonical ID
            norm_value = _normalize_entity(node_type, value)
            canonical_id = _make_node_id(node_type, norm_value)

            # Store mapping
            node_id_map[orig_id] = canonical_id

            # Store canonical node (if new)
            if canonical_id not in canonical_nodes:
                canonical_nodes[canonical_id] = (node_type, norm_value)
                new_node_count += 1

            # Track source
            if canonical_id not in node_sources:
                node_sources[canonical_id] = set()
            node_sources[canonical_id].add(source)

        total_input_nodes += node_count
        new_nodes += new_node_count
        logger.info(f"  Nodes: {node_count:,} ({new_node_count:,} new)")

        # Read edges
        edge_count = 0
        new_edge_count = 0
        for row in iter_sqlite_table(db_path, "edges"):
            src_id = str(row.get("src_id", ""))
            dst_id = str(row.get("dst_id", ""))
            relation = str(row.get("relation", ""))

            if not src_id or not dst_id or not relation:
                continue

            edge_count += 1

            # Map to canonical IDs
            canonical_src = node_id_map.get(src_id, src_id)
            canonical_dst = node_id_map.get(dst_id, dst_id)
            norm_relation = _normalize_relation(relation)
            
            # Check if this edge already exists
            edge_key = (canonical_src, norm_relation, canonical_dst)
            if edge_key not in existing_edge_keys:
                all_edges.append({
                    "src_id": canonical_src,
                    "relation": norm_relation,
                    "dst_id": canonical_dst,
                    "source": source,
                    "first_seen": str(row.get("first_seen", "") or ""),
                    "last_seen": str(row.get("last_seen", "") or ""),
                    "context": str(row.get("context", "") or ""),
                })
                existing_edge_keys.add(edge_key)
                new_edge_count += 1

        total_input_edges += edge_count
        new_edges += new_edge_count
        logger.info(f"  Edges: {edge_count:,} ({new_edge_count:,} new)")

        # Read KV - try both "kv" and "node_kv" table names
        kv_count = 0
        new_kv_count = 0
        kv_table = "node_kv" if "node_kv" in get_table_names(db_path) else "kv"
        
        for row in iter_sqlite_table(db_path, kv_table):
            orig_id = str(row.get("node_id", ""))
            key = str(row.get("key", ""))
            value = str(row.get("value", ""))

            if not orig_id or not key:
                continue

            kv_count += 1
            canonical_id = node_id_map.get(orig_id, orig_id)
            
            # Check if this KV already exists
            kv_key = (canonical_id, key, value)
            if kv_key not in existing_kv_keys:
                all_kv.append((canonical_id, key, value, source))
                existing_kv_keys.add(kv_key)
                new_kv_count += 1

        logger.info(f"  KV pairs: {kv_count:,} ({new_kv_count:,} new)")

        # Update state
        if data_type == "DUMP":
            state.processed_dumps[source] = db_info.file_hash
            dumps_processed += 1
        else:
            # Update API timestamp if this is newer
            if db_info.timestamp > state.processed_api_timestamps.get(source, ""):
                state.processed_api_timestamps[source] = db_info.timestamp
            api_processed += 1

    # Create output SQLite database (static filename)
    unified_db_path = output_dir / UNIFIED_DB_NAME
    logger.info(f"Writing unified database: {unified_db_path}")

    conn = sqlite3.connect(str(unified_db_path))
    cursor = conn.cursor()

    # Create tables
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS nodes (
            node_id TEXT PRIMARY KEY,
            node_type TEXT,
            value TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS node_sources (
            node_id TEXT,
            source TEXT,
            PRIMARY KEY (node_id, source)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS edges (
            src_id TEXT,
            relation TEXT,
            dst_id TEXT,
            first_seen TEXT,
            last_seen TEXT,
            context TEXT,
            PRIMARY KEY (src_id, relation, dst_id)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS edge_sources (
            src_id TEXT,
            relation TEXT,
            dst_id TEXT,
            source TEXT,
            PRIMARY KEY (src_id, relation, dst_id, source)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS kv (
            node_id TEXT,
            key TEXT,
            value TEXT,
            source TEXT,
            PRIMARY KEY (node_id, key, value)
        )
    """)

    conn.commit()

    # Insert canonical nodes
    cursor.executemany(
        "INSERT OR IGNORE INTO nodes (node_id, node_type, value) VALUES (?, ?, ?)",
        [(nid, ntype, val) for nid, (ntype, val) in canonical_nodes.items()]
    )
    logger.info(f"  Wrote {len(canonical_nodes):,} canonical nodes")

    # Insert node sources
    node_source_rows = [
        (nid, src)
        for nid, srcs in node_sources.items()
        for src in srcs
    ]
    cursor.executemany(
        "INSERT OR IGNORE INTO node_sources (node_id, source) VALUES (?, ?)",
        node_source_rows
    )

    # Deduplicate edges
    edge_set: Set[Tuple[str, str, str]] = set()
    unique_edges: List[Dict] = []
    edge_sources_map: Dict[Tuple[str, str, str], Set[str]] = {}

    for edge in all_edges:
        key = (edge["src_id"], edge["relation"], edge["dst_id"])
        if key not in edge_set:
            edge_set.add(key)
            unique_edges.append(edge)
            edge_sources_map[key] = set()
        edge_sources_map[key].add(edge["source"].lower())

    # Insert edges
    cursor.executemany(
        "INSERT OR IGNORE INTO edges (src_id, relation, dst_id, first_seen, last_seen, context) VALUES (?, ?, ?, ?, ?, ?)",
        [(e["src_id"], e["relation"], e["dst_id"], e["first_seen"], e["last_seen"], e["context"]) for e in unique_edges]
    )
    logger.info(f"  Wrote {len(unique_edges):,} new edges")

    # Insert edge sources
    edge_source_rows = [
        (key[0], key[1], key[2], src)
        for key, srcs in edge_sources_map.items()
        for src in srcs
    ]
    cursor.executemany(
        "INSERT OR IGNORE INTO edge_sources (src_id, relation, dst_id, source) VALUES (?, ?, ?, ?)",
        edge_source_rows
    )

    # Deduplicate and insert KV
    kv_dict: Dict[Tuple[str, str, str], Set[str]] = {}  # (node_id, key, value) -> {sources}
    for node_id, key, value, source in all_kv:
        kv_key = (node_id, key, value)
        if kv_key not in kv_dict:
            kv_dict[kv_key] = set()
        kv_dict[kv_key].add(source)

    # Flatten back to list with individual rows per source
    kv_entries = [
        (node_id, key, value, source)
        for (node_id, key, value), sources in kv_dict.items()
        for source in sources
    ]

    cursor.executemany(
        "INSERT OR IGNORE INTO kv (node_id, key, value, source) VALUES (?, ?, ?, ?)",
        kv_entries
    )
    logger.info(f"  Wrote {len(kv_entries):,} new KV entries")

    # Create indexes for faster queries
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_nodes_type ON nodes(node_type)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_edges_rel ON edges(relation)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_kv_node ON kv(node_id)")

    conn.commit()
    conn.close()

    # Export to CSV files (static names)
    logger.info("Exporting to CSV files...")
    export_sqlite_to_csv(unified_db_path, output_dir)

    # Update and save state
    state.last_run = run_ts
    save_state(output_dir, state)

    # Write summary JSON (static filename)
    sources_processed = list(set(db.source for db in to_process))
    summary = {
        "last_updated": run_ts,
        "sources": sources_processed,
        "databases_processed": [str(db.path.name) for db in to_process],
        "databases_skipped": [str(db.path.name) for db in to_skip],
        "total_input_nodes": total_input_nodes,
        "canonical_nodes": len(canonical_nodes),
        "new_nodes": new_nodes,
        "total_input_edges": total_input_edges,
        "canonical_edges": len(edge_set),
        "new_edges": new_edges,
        "kv_entries": len(kv_entries),
        "unique_kv_pairs": len(kv_dict),
        "dumps_processed": dumps_processed,
        "api_processed": api_processed,
        "database": str(unified_db_path),
    }

    summary_out = output_dir / UNIFIED_SUMMARY_JSON
    with summary_out.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Write README
    readme_content = f"""# Unified CTI Graph

Last Updated: {run_ts}

## Output Files
- `{UNIFIED_DB_NAME}` - Unified SQLite database (complete data + provenance)
- `{UNIFIED_NODES_CSV}` - Canonical nodes
- `{UNIFIED_EDGES_CSV}` - Canonical edges
- `{UNIFIED_KV_CSV}` - Key-value attributes
- `{UNIFIED_SUMMARY_JSON}` - Summary statistics

## Sources
{chr(10).join(f"- {s}" for s in sources_processed)}

## Statistics
- Input nodes: {total_input_nodes:,}
- Canonical nodes: {len(canonical_nodes):,}
- New nodes this run: {new_nodes:,}
- Input edges: {total_input_edges:,}
- Canonical edges: {len(edge_set):,}
- New edges this run: {new_edges:,}
- KV entries: {len(kv_entries):,}
- DUMP files processed: {dumps_processed}
- API files processed: {api_processed}

## Data Collection Logic

### DUMP Sources (One-time)
- Checked against state file before processing
- If already collected (by file hash) → skip
- If file changed → reprocess
- State tracked in `.canonicalizer_state.json`

### API Sources (Continuous)
- Checked by timestamp against last processed
- Only new records (timestamp > last) are ingested
- Duplicates avoided via canonical ID matching

## Schema

### nodes (nodes.csv)
| Column | Type | Description |
|--------|------|-------------|
| node_id | TEXT | Canonical node ID |
| node_type | TEXT | Node type (filehash, url, domain, etc.) |
| value | TEXT | Normalized value |

### edges (edges.csv)
| Column | Type | Description |
|--------|------|-------------|
| src_id | TEXT | Source node ID |
| relation | TEXT | Relation type |
| dst_id | TEXT | Destination node ID |
| first_seen | TEXT | First seen timestamp |
| last_seen | TEXT | Last seen timestamp |
| context | TEXT | Additional context |
| source | TEXT | Data source |

### kv (node_kv.csv)
| Column | Type | Description |
|--------|------|-------------|
| node_id | TEXT | Node ID |
| key | TEXT | Attribute key |
| value | TEXT | Attribute value |
| source | TEXT | Data source |

Note: Full provenance data (node_sources, edge_sources) is available in the SQLite database.
"""
    
    readme_path = output_dir / "README.md"
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme_content)

    logger.info(f"Unification complete. Summary written to {summary_out}")

    return UnificationResult(
        output_dir=output_dir,
        sources_processed=sources_processed,
        databases_processed=[str(db.path.name) for db in to_process],
        total_input_nodes=total_input_nodes,
        canonical_nodes=len(canonical_nodes),
        total_input_edges=total_input_edges,
        canonical_edges=len(edge_set),
        total_kv=len(kv_entries),
        timestamp=run_ts,
        dumps_processed=dumps_processed,
        api_processed=api_processed,
        skipped_dumps=len([d for d in to_skip if d.data_type == "DUMP"]),
        new_api_records=new_edges,
        success=True,
    )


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
        description="CTI Graph Canonicalizer - Unify data from multiple sources",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Examples:
  # Unify all sources in data/processed to data/unified
  python canonicalizer.py
  
  # Specify input/output directories
  python canonicalizer.py --input-dir ./processed --output-dir ./unified
  
  # Unify specific sources only
  python canonicalizer.py --sources alienVault malwareBazaar threatFox urlHaus
  
  # Force reprocess all databases (ignore state)
  python canonicalizer.py --force
  
  # Clean rebuild: move the old output to unified_backup_<timestamp>/ first
  python canonicalizer.py --fresh

Output files (static names, reused on every run):
  {UNIFIED_DB_NAME}           - Unified SQLite database
  {UNIFIED_NODES_CSV}         - Canonical nodes
  {UNIFIED_EDGES_CSV}         - Canonical edges
  {UNIFIED_KV_CSV}            - Key-value attributes
  {UNIFIED_SUMMARY_JSON}      - Statistics

Data Type Handling:
  - DUMP files: Processed once per source, tracked by file hash
  - API files: Processed incrementally, tracked by timestamp
  - Duplicates are prevented at node/edge level via canonical IDs
        """
    )
    parser.add_argument("--input-dir", default=None, 
                        help="Input directory with per-source subdirectories")
    parser.add_argument("--output-dir", default=None, 
                        help="Output directory for unified data")
    parser.add_argument("--sources", nargs="+", default=None,
                        help="Specific sources to unify (default: auto-detect)")
    parser.add_argument("--force", action="store_true",
                        help="Force reprocess all databases (ignore state)")
    parser.add_argument("--no-incremental", action="store_true",
                        help="Don't load existing unified data into memory first. "
                             "Rows already in unified.sqlite are still kept; "
                             "use --fresh for a clean rebuild.")
    parser.add_argument("--fresh", action="store_true",
                        help="Clean rebuild: move the existing output folder to "
                             "<name>_backup_<timestamp>/ (nothing is deleted), "
                             "then unify all processed databases.")

    args = parser.parse_args()
    
    input_dir = Path(args.input_dir) if args.input_dir else CTI_GNN_PROCESSED_DIR
    output_dir = Path(args.output_dir) if args.output_dir else CTI_GNN_UNIFIED_DIR
    
    print("=" * 70)
    print("[*] CTI Graph Canonicalizer")
    print("=" * 70)
    print(f"Input directory:  {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Force reprocess:  {args.force or args.fresh}")
    print(f"Incremental mode: {not (args.no_incremental or args.fresh)}")
    print(f"Fresh rebuild:    {args.fresh}")
    
    if args.sources:
        args.sources = [s.lower() for s in args.sources]
        print(f"Sources: {args.sources}")
    else:
        print("Sources: auto-detect")
    
    print()
    
    result = unify_sources(
        input_dir=input_dir,
        output_dir=output_dir,
        sources=args.sources,
        force_reprocess=args.force,
        incremental=not args.no_incremental,
        fresh=args.fresh,
    )
    
    if result and result.success:
        print("\n" + "=" * 70)
        print("[SUCCESS] Unification complete")
        print("=" * 70)
        print(f"Sources processed:   {', '.join(result.sources_processed) if result.sources_processed else 'None'}")
        print(f"Databases processed: {len(result.databases_processed)}")
        print(f"  - DUMP files:      {result.dumps_processed}")
        print(f"  - API files:       {result.api_processed}")
        print(f"  - Skipped:         {result.skipped_dumps}")
        print(f"Input nodes:         {result.total_input_nodes:,}")
        print(f"Canonical nodes:     {result.canonical_nodes:,}")
        print(f"Input edges:         {result.total_input_edges:,}")
        print(f"Canonical edges:     {result.canonical_edges:,}")
        print(f"KV entries:          {result.total_kv:,}")
        print(f"\nOutput files:")
        print(f"  - {output_dir / UNIFIED_DB_NAME}")
        print(f"  - {output_dir / UNIFIED_NODES_CSV}")
        print(f"  - {output_dir / UNIFIED_EDGES_CSV}")
        print(f"  - {output_dir / UNIFIED_KV_CSV}")
        print(f"  - {output_dir / UNIFIED_NODE_SOURCES_CSV}")
        print(f"  - {output_dir / UNIFIED_EDGE_SOURCES_CSV}")
    else:
        print("\n" + "=" * 70)
        print("[ERROR] Unification failed")
        print("=" * 70)
        if result:
            print(f"Error: {result.error}")
    
    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
