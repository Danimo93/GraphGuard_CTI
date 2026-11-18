#!/usr/bin/env python3
"""
URLHaus Converter (DUMP version) - Optimized for Large Datasets

Converts URLHaus dump files (URLs and payloads) to graph format.
Uses streaming batch processing for efficient handling of 10M+ records.

Key optimizations:
- SQLite as primary storage with batch INSERT OR IGNORE
- Loads existing IDs into memory sets for fast deduplication
- Generates CSVs from SQLite at the end (export once)
- Progress reporting every 100K rows

Output files (static names, reused on every run):
    - urlHaus_nodes.csv
    - urlHaus_edges.csv
    - urlHaus_node_kv.csv
    - urlHaus.sqlite
"""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# ============================================================================
# Path fix for direct execution
# ============================================================================

def _fix_import_path():
    """Add backend directory to sys.path for direct execution."""
    this_file = Path(__file__).resolve()
    backend_dir = this_file.parent.parent.parent
    if backend_dir.name == "backend" and (backend_dir / "cti_pipeline").is_dir():
        if str(backend_dir) not in sys.path:
            sys.path.insert(0, str(backend_dir))
        return True
    return False

if __name__ == "__main__":
    try:
        import cti_pipeline
    except ImportError:
        _fix_import_path()

# ============================================================================
# Imports (after path fix)
# ============================================================================

from cti_pipeline.graph.node_utils import parse_host_from_url
from cti_pipeline.graph.relations import (
    REPORTS, HOSTED_ON, HAS_THREAT, HAS_TAG,
    DELIVERS, HAS_FILE_TYPE, CLASSIFIED_AS
)

logger = logging.getLogger(__name__)

# ============================================================================
# Constants
# ============================================================================

SOURCE_NAME = "urlhaus"
FILE_PREFIX = "urlHaus"
BATCH_SIZE = 50_000  # Commit every N records


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class OutputPaths:
    """Paths to output files."""
    base_dir: Path
    nodes_file: Optional[Path] = None
    edges_file: Optional[Path] = None
    kv_file: Optional[Path] = None
    db_file: Optional[Path] = None


@dataclass
class ConverterOptions:
    """Options for converter execution."""
    max_rows: int = 0
    max_tags: int = 5
    emit_mode: str = "both"  # "sqlite", "csv", or "both"


@dataclass
class ConversionResult:
    """Result of conversion."""
    success: bool
    rows_processed: int = 0
    nodes_emitted: int = 0
    edges_emitted: int = 0
    kv_emitted: int = 0
    duration_seconds: float = 0.0
    output_paths: Optional[OutputPaths] = None
    error: Optional[str] = None


# ============================================================================
# Streaming Graph Emitter with SQLite Backend
# ============================================================================

class StreamingGraphEmitter:
    """
    High-performance graph emitter using SQLite as primary storage.
    
    Key features:
    - Loads existing IDs from SQLite for fast in-memory deduplication
    - Batches inserts for efficient disk I/O
    - Exports CSVs from SQLite at the end
    """
    
    def __init__(self, source: str, db_path: Path, emit_mode: str = "both"):
        self.source = source
        self.db_path = db_path
        self.emit_mode = emit_mode
        
        # In-memory tracking (IDs only, not full records)
        self._existing_node_ids: Set[str] = set()
        self._existing_edge_keys: Set[str] = set()
        self._existing_kv_keys: Set[Tuple[str, str, str]] = set()
        
        # Batch buffers
        self._node_batch: List[Tuple[str, str, str, str]] = []
        self._edge_batch: List[Tuple[str, str, str, str, str, str, str]] = []
        self._kv_batch: List[Tuple[str, str, str]] = []
        
        # Counters
        self._new_nodes = 0
        self._new_edges = 0
        self._new_kv = 0
        
        # Initialize database and load existing IDs
        self._init_db()
        self._load_existing_ids()
    
    def _init_db(self):
        """Initialize SQLite database with tables and indexes."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create tables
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
                src_id TEXT NOT NULL,
                relation TEXT NOT NULL,
                dst_id TEXT NOT NULL,
                source TEXT NOT NULL,
                first_seen TEXT,
                last_seen TEXT,
                context TEXT,
                PRIMARY KEY (src_id, relation, dst_id)
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS node_kv (
                node_id TEXT NOT NULL,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                PRIMARY KEY (node_id, key, value)
            )
        """)
        
        # Create indexes
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_nodes_type ON nodes(node_type)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_edges_relation ON edges(relation)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_kv_node ON node_kv(node_id)")
        
        conn.commit()
        conn.close()
    
    def _load_existing_ids(self):
        """Load existing IDs from SQLite into memory sets for fast lookup."""
        logger.info("  Loading existing data from SQLite...")
        start = time.time()
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Load node IDs
        cursor.execute("SELECT node_id FROM nodes")
        self._existing_node_ids = {row[0] for row in cursor.fetchall()}
        
        # Load edge keys
        cursor.execute("SELECT src_id, relation, dst_id FROM edges")
        self._existing_edge_keys = {f"{r[0]}|{r[1]}|{r[2]}" for r in cursor.fetchall()}
        
        # Load KV keys
        cursor.execute("SELECT node_id, key, value FROM node_kv")
        self._existing_kv_keys = {(r[0], r[1], r[2]) for r in cursor.fetchall()}
        
        conn.close()
        
        elapsed = time.time() - start
        logger.info(f"    Loaded {len(self._existing_node_ids):,} nodes, "
                   f"{len(self._existing_edge_keys):,} edges, "
                   f"{len(self._existing_kv_keys):,} KV pairs in {elapsed:.1f}s")
    
    def _make_node_id(self, node_type: str, value: str) -> str:
        """Create deterministic node ID."""
        raw = f"{node_type}:{value}".lower()
        return hashlib.sha256(raw.encode()).hexdigest()[:16]
    
    def _make_edge_key(self, src_id: str, relation: str, dst_id: str) -> str:
        """Create deterministic edge key."""
        return f"{src_id}|{relation}|{dst_id}"
    
    def emit_node(self, node_type: str, value: str) -> str:
        """Emit a node, returns node_id. Batches for efficiency."""
        node_id = self._make_node_id(node_type, value)
        
        if node_id not in self._existing_node_ids:
            self._existing_node_ids.add(node_id)
            self._node_batch.append((node_id, node_type, value, self.source))
            self._new_nodes += 1
        
        return node_id
    
    def emit_edge(
        self,
        src_id: str,
        relation: str,
        dst_id: str,
        first_seen: str = "",
        last_seen: str = "",
        context: str = ""
    ) -> None:
        """Emit an edge. Batches for efficiency."""
        edge_key = self._make_edge_key(src_id, relation, dst_id)
        
        if edge_key not in self._existing_edge_keys:
            self._existing_edge_keys.add(edge_key)
            self._edge_batch.append((
                src_id, relation, dst_id, self.source,
                first_seen, last_seen, context
            ))
            self._new_edges += 1
    
    def emit_kv(self, node_id: str, key: str, value: str) -> None:
        """Emit a key-value pair for a node. Batches for efficiency."""
        if not node_id or not key or value is None or value == "":
            return
        
        kv_tuple = (str(node_id), str(key), str(value))
        
        if kv_tuple not in self._existing_kv_keys:
            self._existing_kv_keys.add(kv_tuple)
            self._kv_batch.append(kv_tuple)
            self._new_kv += 1
    
    def flush_batch(self, force: bool = False):
        """Flush batched data to SQLite if batch is full or force=True."""
        total_pending = len(self._node_batch) + len(self._edge_batch) + len(self._kv_batch)
        
        if not force and total_pending < BATCH_SIZE:
            return
        
        if total_pending == 0:
            return
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Batch insert nodes
        if self._node_batch:
            cursor.executemany(
                "INSERT OR IGNORE INTO nodes (node_id, node_type, value, source) VALUES (?, ?, ?, ?)",
                self._node_batch
            )
            self._node_batch.clear()
        
        # Batch insert edges
        if self._edge_batch:
            cursor.executemany(
                "INSERT OR IGNORE INTO edges (src_id, relation, dst_id, source, first_seen, last_seen, context) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                self._edge_batch
            )
            self._edge_batch.clear()
        
        # Batch insert KV
        if self._kv_batch:
            cursor.executemany(
                "INSERT OR IGNORE INTO node_kv (node_id, key, value) VALUES (?, ?, ?)",
                self._kv_batch
            )
            self._kv_batch.clear()
        
        conn.commit()
        conn.close()
    
    @property
    def node_count(self) -> int:
        return self._new_nodes
    
    @property
    def edge_count(self) -> int:
        return self._new_edges
    
    @property
    def kv_count(self) -> int:
        return self._new_kv
    
    def finalize(self, output_dir: Path) -> OutputPaths:
        """Finalize processing and optionally export CSVs."""
        # Flush any remaining batched data
        self.flush_batch(force=True)
        
        paths = OutputPaths(base_dir=output_dir, db_file=self.db_path)
        
        # Export CSVs from SQLite if requested
        if self.emit_mode in ("csv", "both"):
            logger.info("  Exporting CSVs from SQLite...")
            csv_paths = self._export_csvs(output_dir)
            paths.nodes_file = csv_paths.nodes_file
            paths.edges_file = csv_paths.edges_file
            paths.kv_file = csv_paths.kv_file
        
        return paths
    
    def _export_csvs(self, output_dir: Path) -> OutputPaths:
        """Export all data from SQLite to CSV files."""
        nodes_file = output_dir / f"{FILE_PREFIX}_nodes.csv"
        edges_file = output_dir / f"{FILE_PREFIX}_edges.csv"
        kv_file = output_dir / f"{FILE_PREFIX}_node_kv.csv"
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Export nodes
        with open(nodes_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["node_id", "node_type", "value", "source"])
            cursor.execute("SELECT node_id, node_type, value, source FROM nodes ORDER BY node_id")
            for row in cursor:
                writer.writerow(row)
        
        # Export edges
        with open(edges_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["src_id", "relation", "dst_id", "source", "first_seen", "last_seen", "context"])
            cursor.execute("SELECT src_id, relation, dst_id, source, first_seen, last_seen, context "
                          "FROM edges ORDER BY src_id, relation, dst_id")
            for row in cursor:
                writer.writerow(row)
        
        # Export KV
        with open(kv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["node_id", "key", "value"])
            cursor.execute("SELECT node_id, key, value FROM node_kv ORDER BY node_id, key, value")
            for row in cursor:
                writer.writerow(row)
        
        conn.close()
        
        return OutputPaths(
            base_dir=output_dir,
            nodes_file=nodes_file,
            edges_file=edges_file,
            kv_file=kv_file
        )


# ============================================================================
# URLHaus Converter
# ============================================================================

class URLHausConverter:
    """
    Converter for URLHaus dump files.

    URLHaus provides two types of dumps:
    1. URL dump: URLs with threat information
    2. Payload dump: URL -> file hash mappings

    Emitted relations (URL dump):
    - REPORTS: reporter -> url
    - HOSTED_ON: url -> domain/ip
    - HAS_THREAT: url -> threat_type
    - HAS_TAG: url -> tag

    Emitted relations (Payload dump):
    - HOSTED_ON: url -> domain/ip
    - DELIVERS: url -> filehash
    - HAS_FILE_TYPE: filehash -> file_type
    - CLASSIFIED_AS: filehash -> malware
    """

    def __init__(self, payload_path: Optional[Path] = None):
        self._payload_path = payload_path

    def default_input_path(self) -> Path:
        script_dir = Path(__file__).resolve().parent
        backend_dir = script_dir.parent.parent
        raw_dir = backend_dir / "data" / "raw" / "urlhaus"
        
        candidates = [
            raw_dir / "rawurlhaus.txt",
            raw_dir / "rawurlhaus.csv",
            raw_dir / "full_dump.csv",
            raw_dir / "URLhaus.csv",
            raw_dir / "urls.csv",
            Path("rawurlhaus.txt"),
        ]
        
        for p in candidates:
            if p.exists():
                return p
        return candidates[0]

    def default_payload_path(self) -> Path:
        script_dir = Path(__file__).resolve().parent
        backend_dir = script_dir.parent.parent
        raw_dir = backend_dir / "data" / "raw" / "urlhaus"
        
        candidates = [
            raw_dir / "urlhauspayload.txt",
            raw_dir / "payloads.txt",
            raw_dir / "payload.txt",
            Path("urlhauspayload.txt"),
        ]
        
        for p in candidates:
            if p.exists():
                return p
        return candidates[0]

    def default_output_dir(self) -> Path:
        script_dir = Path(__file__).resolve().parent
        backend_dir = script_dir.parent.parent
        return backend_dir / "data" / "processed" / "urlhaus"

    def convert(
        self,
        input_path: Path,
        emitter: StreamingGraphEmitter,
        options: ConverterOptions
    ) -> int:
        """Convert URLHaus dumps to graph format."""
        total_rows = 0

        # Convert URL dump
        if input_path.exists():
            url_rows = self._convert_url_dump(input_path, emitter, options)
            total_rows += url_rows
            logger.info(f"  URL dump: {url_rows:,} rows")

        # Convert payload dump if available
        payload_path = self._payload_path or self.default_payload_path()
        if payload_path.exists():
            payload_rows = self._convert_payload_dump(payload_path, emitter, options)
            total_rows += payload_rows
            logger.info(f"  Payload dump: {payload_rows:,} rows")

        return total_rows

    def _convert_url_dump(
        self,
        input_path: Path,
        emitter: StreamingGraphEmitter,
        options: ConverterOptions
    ) -> int:
        """Convert URL dump file."""
        rows_processed = 0

        def clean_value(val: str) -> str:
            if val is None:
                return ""
            val = str(val).strip()
            while val.startswith('"') or val.startswith("'") or val.startswith(' '):
                val = val.lstrip('"\'').strip()
            while val.endswith('"') or val.endswith("'"):
                val = val.rstrip('"\'').strip()
            return val

        with open(input_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                
                if not line or line.startswith("#"):
                    continue
                
                rows_processed += 1
                
                if options.max_rows and rows_processed > options.max_rows:
                    return rows_processed - 1
                
                if rows_processed % 100_000 == 0:
                    logger.info(f"    URL rows: {rows_processed:,}...")
                    emitter.flush_batch(force=True)
                
                try:
                    reader = csv.reader(io.StringIO(line))
                    fields = next(reader)
                except:
                    rows_processed -= 1
                    continue
                
                fields = [clean_value(f) for f in fields]
                while len(fields) < 9:
                    fields.append("")
                
                url_id = fields[0]
                dateadded = fields[1]
                url = fields[2]
                url_status = fields[3]
                last_online = fields[4]
                threat = fields[5]
                tags = fields[6]
                urlhaus_link = fields[7]
                reporter = fields[8]

                if not url or not url.startswith('http'):
                    rows_processed -= 1
                    continue

                url_node = emitter.emit_node("url", url)

                if url_status:
                    emitter.emit_kv(url_node, "url_status", url_status)
                if urlhaus_link:
                    emitter.emit_kv(url_node, "urlhaus_link", urlhaus_link)
                if url_id:
                    emitter.emit_kv(url_node, "urlhaus_id", url_id)

                host_type, host, port = parse_host_from_url(url)
                if host_type and host:
                    host_node = emitter.emit_node(host_type, host)
                    emitter.emit_edge(
                        url_node, HOSTED_ON, host_node,
                        first_seen=dateadded,
                        last_seen=last_online,
                        context="urlhaus.url_dump"
                    )
                    if port:
                        emitter.emit_kv(url_node, "port", port)

                if threat:
                    threat_node = emitter.emit_node("threat_type", threat)
                    emitter.emit_edge(
                        url_node, HAS_THREAT, threat_node,
                        first_seen=dateadded,
                        last_seen=last_online,
                        context="urlhaus.url_dump"
                    )

                if tags:
                    tag_parts = [t.strip() for t in tags.split(",") if t.strip()]
                    for tag in tag_parts[:options.max_tags]:
                        tag_node = emitter.emit_node("tag", tag)
                        emitter.emit_edge(
                            url_node, HAS_TAG, tag_node,
                            first_seen=dateadded,
                            last_seen=last_online,
                            context="urlhaus.url_dump"
                        )

                if reporter:
                    reporter_node = emitter.emit_node("reporter", reporter)
                    emitter.emit_edge(
                        reporter_node, REPORTS, url_node,
                        first_seen=dateadded,
                        last_seen=last_online,
                        context="urlhaus.url_dump"
                    )

        emitter.flush_batch(force=True)
        return rows_processed

    def _convert_payload_dump(
        self,
        payload_path: Path,
        emitter: StreamingGraphEmitter,
        options: ConverterOptions
    ) -> int:
        """Convert payload dump file."""
        rows_processed = 0

        def clean_value(val: str) -> str:
            if val is None:
                return ""
            val = str(val).strip()
            while val.startswith('"') or val.startswith("'") or val.startswith(' '):
                val = val.lstrip('"\'').strip()
            while val.endswith('"') or val.endswith("'"):
                val = val.rstrip('"\'').strip()
            return val

        with open(payload_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                
                if not line or line.startswith("#"):
                    continue
                
                rows_processed += 1
                
                if options.max_rows and rows_processed > options.max_rows:
                    return rows_processed - 1
                
                if rows_processed % 500_000 == 0:
                    logger.info(f"    Payload rows: {rows_processed:,}...")
                    emitter.flush_batch(force=True)
                
                try:
                    reader = csv.reader(io.StringIO(line))
                    fields = next(reader)
                except:
                    rows_processed -= 1
                    continue
                
                fields = [clean_value(f) for f in fields]
                while len(fields) < 6:
                    fields.append("")
                
                first_seen = fields[0]
                url = fields[1]
                filetype = fields[2]
                md5 = fields[3].lower() if fields[3] else ""
                sha256 = fields[4].lower() if fields[4] else ""
                signature = fields[5]

                if not url or not url.startswith('http'):
                    rows_processed -= 1
                    continue

                url_node = emitter.emit_node("url", url)

                host_type, host, port = parse_host_from_url(url)
                if host_type and host:
                    host_node = emitter.emit_node(host_type, host)
                    emitter.emit_edge(
                        url_node, HOSTED_ON, host_node,
                        first_seen=first_seen,
                        context="urlhaus.payload_dump"
                    )
                    if port:
                        emitter.emit_kv(url_node, "port", port)

                filehash = sha256 or md5
                if filehash:
                    file_node = emitter.emit_node("filehash", filehash)
                    emitter.emit_edge(
                        url_node, DELIVERS, file_node,
                        first_seen=first_seen,
                        context="urlhaus.payload_dump"
                    )

                    if sha256 and md5:
                        emitter.emit_kv(file_node, "md5", md5)

                    if filetype and filetype.lower() not in {"none", "n/a"}:
                        filetype_node = emitter.emit_node("file_type", filetype)
                        emitter.emit_edge(
                            file_node, HAS_FILE_TYPE, filetype_node,
                            first_seen=first_seen,
                            context="urlhaus.payload_dump"
                        )

                    if signature and signature.lower() not in {"none", "n/a"}:
                        malware_node = emitter.emit_node("malware", signature)
                        emitter.emit_edge(
                            file_node, CLASSIFIED_AS, malware_node,
                            first_seen=first_seen,
                            context="urlhaus.payload_dump"
                        )

        emitter.flush_batch(force=True)
        return rows_processed

    def run(
        self,
        input_path: Path,
        output_dir: Path,
        options: ConverterOptions
    ) -> ConversionResult:
        """Run the full conversion pipeline."""
        start = time.time()
        
        try:
            # Create output directory
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # SQLite file path (static name)
            db_path = output_dir / f"{FILE_PREFIX}.sqlite"
            
            # Create streaming emitter
            emitter = StreamingGraphEmitter(
                source=SOURCE_NAME,
                db_path=db_path,
                emit_mode=options.emit_mode
            )
            
            # Process files
            rows_processed = self.convert(input_path, emitter, options)
            
            # Finalize and export
            output_paths = emitter.finalize(output_dir)
            
            return ConversionResult(
                success=True,
                rows_processed=rows_processed,
                nodes_emitted=emitter.node_count,
                edges_emitted=emitter.edge_count,
                kv_emitted=emitter.kv_count,
                duration_seconds=time.time() - start,
                output_paths=output_paths
            )
        except Exception as e:
            logger.exception("Conversion failed")
            return ConversionResult(
                success=False,
                error=str(e),
                duration_seconds=time.time() - start
            )


# ============================================================================
# Direct execution support
# ============================================================================

def main():
    """Run converter directly from command line."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Convert URLhaus dumps to graph format (optimized for large datasets)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python urlhaus_DUMP.py
  python urlhaus_DUMP.py /path/to/rawurlhaus.txt
  python urlhaus_DUMP.py --payload /path/to/urlhauspayload.txt
  python urlhaus_DUMP.py --max-rows 10000
  python urlhaus_DUMP.py -o /custom/output/dir

Output files (static names, reused on every run):
  - urlHaus_nodes.csv
  - urlHaus_edges.csv
  - urlHaus_node_kv.csv
  - urlHaus.sqlite

Data is appended to existing SQLite. Duplicates are automatically skipped.
CSVs are regenerated from SQLite on each run (complete export).
        """
    )

    parser.add_argument(
        "input_file",
        type=Path,
        nargs="?",
        default=None,
        help="Path to URLhaus URL dump (uses default if not specified)"
    )

    parser.add_argument(
        "--payload",
        type=Path,
        default=None,
        help="Path to URLhaus payload dump (auto-detected if not specified)"
    )

    parser.add_argument(
        "-o", "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: backend/data/processed/urlhaus/)"
    )

    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Maximum rows to process per file (0 = no limit)"
    )

    parser.add_argument(
        "--max-tags",
        type=int,
        default=5,
        help="Maximum tags per entry (default: 5)"
    )

    parser.add_argument(
        "-f", "--format",
        choices=["sqlite", "csv", "both"],
        default="both",
        help="Output format (default: both)"
    )

    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )

    # Create converter
    converter = URLHausConverter(payload_path=args.payload)

    # Determine input path
    input_path = args.input_file or converter.default_input_path()

    if not input_path.exists():
        logger.error(f"Input file not found: {input_path}")
        sys.exit(1)

    # Create options
    options = ConverterOptions(
        max_rows=args.max_rows,
        max_tags=args.max_tags,
        emit_mode=args.format,
    )

    # Get output dir
    output_dir = args.output_dir or converter.default_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Run conversion
    print(f"\n{'='*70}")
    print(f"[*] Converting URLhaus (streaming mode - optimized for large files)")
    print(f"{'='*70}")
    print(f"    URL input: {input_path}")
    payload_path = args.payload or converter.default_payload_path()
    if payload_path.exists():
        print(f"    Payload input: {payload_path}")
    print(f"    Output: {output_dir}")
    print(f"    Format: {args.format}")

    result = converter.run(
        input_path=input_path,
        output_dir=output_dir,
        options=options,
    )

    if result.success:
        print(f"\n[SUCCESS] Conversion complete!")
        print(f"    Rows processed: {result.rows_processed:,}")
        print(f"    NEW nodes added: {result.nodes_emitted:,}")
        print(f"    NEW edges added: {result.edges_emitted:,}")
        print(f"    NEW KV pairs added: {result.kv_emitted:,}")
        print(f"    Duration: {result.duration_seconds:.2f}s")
        print(f"\n    Output files:")
        if result.output_paths.db_file:
            print(f"      - {result.output_paths.db_file}")
        if result.output_paths.nodes_file:
            print(f"      - {result.output_paths.nodes_file}")
        if result.output_paths.edges_file:
            print(f"      - {result.output_paths.edges_file}")
        if result.output_paths.kv_file:
            print(f"      - {result.output_paths.kv_file}")
    else:
        print(f"\n[FAILED] Conversion failed: {result.error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
