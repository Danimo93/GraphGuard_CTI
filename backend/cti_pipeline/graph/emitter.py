"""
Graph Emitter

Efficiently emit graph data (nodes, edges, key-value pairs) to SQLite or CSV.

Features:
- Buffered writes with batch flushing
- SQLite mode for performance (100x+ faster than CSV)
- Automatic CSV export from SQLite
- Memory-safe operation even with millions of rows
"""

from __future__ import annotations

import csv
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from cti_pipeline.graph.node_utils import make_node_id, normalize_entity
from cti_pipeline.graph.relations import normalize_relation


logger = logging.getLogger(__name__)


@dataclass
class OutputPaths:
    """
    Paths to output files.

    Supports both dump converters (nodes, edges, kv) and API converters
    (nodes_file, edges_file, kv_file, db_file).
    """
    base_dir: Path
    # CSV files (used by dump converters)
    nodes: Path = None
    edges: Path = None
    kv: Path = None
    # Alternative naming (used by API converters)
    nodes_file: Path = None
    edges_file: Path = None
    kv_file: Path = None
    db_file: Path = None  # SQLite database file


class GraphEmitter:
    """
    Fast graph data emitter with SQLite backend.

    Buffers nodes/edges/kv and flushes via executemany() for high throughput.
    Commits infrequently to maximize write performance.
    Uses WAL mode and pragmas optimized for bulk ingestion.

    Example:
        >> emitter = GraphEmitter(outdir=Path("output"), prefix="mb", source="malwarebazaar")
        >> node_id = emitter.emit_node("filehash", "abc123...")
        >> emitter.emit_edge(reporter_id, "REPORTS", node_id)
        >> paths = emitter.close()
    """

    EDGE_UPSERT_SQL = """
        INSERT INTO edges(src_id,relation,dst_id,source,first_seen,last_seen,context)
        VALUES(?,?,?,?,?,?,?)
        ON CONFLICT(src_id,relation,dst_id) DO UPDATE SET
          first_seen = CASE
            WHEN edges.first_seen = '' THEN excluded.first_seen
            WHEN excluded.first_seen = '' THEN edges.first_seen
            WHEN excluded.first_seen < edges.first_seen THEN excluded.first_seen
            ELSE edges.first_seen
          END,
          last_seen = CASE
            WHEN edges.last_seen = '' THEN excluded.last_seen
            WHEN excluded.last_seen = '' THEN edges.last_seen
            WHEN excluded.last_seen > edges.last_seen THEN excluded.last_seen
            ELSE edges.last_seen
          END,
          context = CASE
            WHEN edges.context = '' THEN excluded.context
            ELSE edges.context
          END
    """

    def __init__(
        self,
        *,
        outdir: Path,
        prefix: str,
        source: str,
        ts: str = "",
        mode: str = "sqlite",
        sqlite_path: Optional[Path] = None,
        commit_every: int = 2_000_000,
        batch_size: int = 100_000,
        cache_size_kb: int = 1_024_000,
    ):
        """
        Initialize the emitter.

        Args:
            outdir: Output directory
            prefix: Filename prefix (e.g., "malwarebazaar")
            source: Data source name
            ts: Timestamp string (auto-generated if empty)
            mode: "sqlite" or "csv" (sqlite is much faster)
            sqlite_path: Custom SQLite path (default: auto-generated)
            commit_every: Commit after this many emit calls
            batch_size: Flush buffers when this many rows queued
            cache_size_kb: SQLite cache size in KB (~1GB default)
        """
        self.outdir = Path(outdir)
        self.outdir.mkdir(parents=True, exist_ok=True)

        self.prefix = prefix
        self.source = source
        self.ts = ts.strip() or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.mode = mode.lower().strip()

        self.commit_every = int(commit_every)
        self.batch_size = int(batch_size)

        # Output paths
        self.paths = OutputPaths(
            base_dir=self.outdir,
            nodes=self.outdir / f"{self.prefix}_nodes_{self.ts}.csv",
            edges=self.outdir / f"{self.prefix}_edges_{self.ts}.csv",
            kv=self.outdir / f"{self.prefix}_node_kv_{self.ts}.csv",
        )

        self._emit_calls_since_commit = 0
        self._nodes_count = 0
        self._edges_count = 0
        self._kv_count = 0

        if self.mode == "sqlite":
            self.db_path = sqlite_path or (self.outdir / f".{self.prefix}_{self.ts}.sqlite")
            self._conn = sqlite3.connect(str(self.db_path))
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA temp_store=MEMORY;")
            self._conn.execute(f"PRAGMA cache_size=-{int(cache_size_kb)};")
            self._conn.execute("PRAGMA wal_autocheckpoint=20000;")
            self._init_db()

            self._node_buf: List[Tuple[str, str, str, str]] = []
            self._kv_buf: List[Tuple[str, str, str]] = []
            self._edge_buf: List[Tuple[str, str, str, str, str, str, str]] = []

        elif self.mode == "csv":
            self._conn = None
            self._init_csv()
        else:
            raise ValueError("mode must be 'sqlite' or 'csv'")

    # -------------------------
    # Public emit methods
    # -------------------------

    def emit_node(self, node_type: str, value: str) -> str:
        """
        Emit a node and return its ID.

        Args:
            node_type: Type of node (e.g., "filehash", "domain", "ipv4")
            value: Node value (will be normalized)

        Returns:
            Node ID string (type:sha1(value)) or empty string if invalid
        """
        ntype = (node_type or "").strip().lower() or "unknown"
        norm_value = normalize_entity(ntype, value)
        if not norm_value:
            return ""
        nid = make_node_id(ntype, norm_value)

        if self.mode == "sqlite":
            self._node_buf.append((nid, ntype, norm_value, self.source))
        else:
            if nid not in self._seen_nodes:
                self._seen_nodes.add(nid)
                self._nodes_w.writerow([nid, ntype, norm_value, self.source])

        self._nodes_count += 1
        self._tick()
        return nid

    def emit_kv(self, node_id: str, key: str, value: str) -> None:
        """
        Emit a key-value attribute for a node.

        Args:
            node_id: Node ID
            key: Attribute key
            value: Attribute value
        """
        if not node_id:
            return
        k = (key or "").strip()
        v = (value or "").strip()
        if not k or not v:
            return

        if self.mode == "sqlite":
            self._kv_buf.append((node_id, k, v))
        else:
            rowkey = (node_id, k, v)
            if rowkey not in self._seen_kv:
                self._seen_kv.add(rowkey)
                self._kv_w.writerow([node_id, k, v])

        self._kv_count += 1
        self._tick()

    def emit_edge(
        self,
        src_id: str,
        relation: str,
        dst_id: str,
        *,
        first_seen: str = "",
        last_seen: str = "",
        context: str = "",
    ) -> None:
        """
        Emit an edge (relationship) between two nodes.

        Args:
            src_id: Source node ID
            relation: Relationship type (will be normalized)
            dst_id: Destination node ID
            first_seen: Timestamp of first observation
            last_seen: Timestamp of last observation
            context: Additional context (max 250 chars)
        """
        if not src_id or not dst_id:
            return

        rel = normalize_relation(relation)
        if not rel:
            return

        fs = (first_seen or "").strip()
        ls = (last_seen or "").strip()
        ctx = (context or "").strip()[:250]

        if self.mode == "sqlite":
            self._edge_buf.append((src_id, rel, dst_id, self.source, fs, ls, ctx))
        else:
            rowkey = (src_id, rel, dst_id, fs, ls, ctx)
            if rowkey not in self._seen_edges:
                self._seen_edges.add(rowkey)
                self._edges_w.writerow([src_id, rel, dst_id, self.source, fs, ls, ctx])

        self._edges_count += 1
        self._tick()

    def get_stats(self) -> Dict[str, int]:
        """
        Get emission statistics.

        Returns:
            Dictionary with counts of nodes, edges, and kv pairs
        """
        return {
            "total_nodes": self._nodes_count,
            "total_edges": self._edges_count,
            "total_kv": self._kv_count,
        }

    def close(self) -> OutputPaths:
        """
        Flush buffers, commit, and close the emitter.

        Returns:
            OutputPaths with paths to generated CSV files
        """
        if self.mode == "sqlite":
            self._flush_all()
            self._conn.commit()
            logger.info(f"Dumping SQLite to CSV: {self.paths.base_dir}")
            self._dump_sqlite_to_csv()
            self._conn.close()
        else:
            self._nodes_f.close()
            self._edges_f.close()
            self._kv_f.close()

        logger.info(f"Emitted {self._nodes_count:,} nodes, {self._edges_count:,} edges, {self._kv_count:,} kv pairs")
        return self.paths

    # -------------------------
    # Internal: CSV mode
    # -------------------------

    def _init_csv(self) -> None:
        """Initialize CSV writers."""
        self._nodes_f = self.paths.nodes.open("w", newline="", encoding="utf-8")
        self._edges_f = self.paths.edges.open("w", newline="", encoding="utf-8")
        self._kv_f = self.paths.kv.open("w", newline="", encoding="utf-8")

        self._nodes_w = csv.writer(self._nodes_f)
        self._edges_w = csv.writer(self._edges_f)
        self._kv_w = csv.writer(self._kv_f)

        self._nodes_w.writerow(["node_id", "node_type", "value", "source"])
        self._edges_w.writerow(["src_id", "relation", "dst_id", "source", "first_seen", "last_seen", "context"])
        self._kv_w.writerow(["node_id", "key", "value"])

        self._seen_nodes: Set[str] = set()
        self._seen_edges: Set[Tuple] = set()
        self._seen_kv: Set[Tuple] = set()

    # -------------------------
    # Internal: SQLite mode
    # -------------------------

    def _init_db(self) -> None:
        """Initialize SQLite database schema."""
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS nodes(node_id TEXT PRIMARY KEY, node_type TEXT, value TEXT, source TEXT)"
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS edges(
              src_id TEXT,
              relation TEXT,
              dst_id TEXT,
              source TEXT,
              first_seen TEXT,
              last_seen TEXT,
              context TEXT,
              PRIMARY KEY (src_id, relation, dst_id)
            )
            """
        )
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS kv(node_id TEXT, key TEXT, value TEXT, PRIMARY KEY (node_id, key, value))"
        )
        self._conn.commit()

    def _flush_all(self) -> None:
        """Flush all buffers to database."""
        cur = self._conn.cursor()

        if self._node_buf:
            cur.executemany(
                "INSERT OR IGNORE INTO nodes(node_id,node_type,value,source) VALUES(?,?,?,?)",
                self._node_buf
            )
            self._node_buf.clear()

        if self._kv_buf:
            cur.executemany(
                "INSERT OR IGNORE INTO kv(node_id,key,value) VALUES(?,?,?)",
                self._kv_buf
            )
            self._kv_buf.clear()

        if self._edge_buf:
            cur.executemany(self.EDGE_UPSERT_SQL, self._edge_buf)
            self._edge_buf.clear()

    def _dump_sqlite_to_csv(self) -> None:
        """Export SQLite tables to CSV files."""
        # Nodes
        with self.paths.nodes.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["node_id", "node_type", "value", "source"])
            for row in self._conn.execute("SELECT node_id,node_type,value,source FROM nodes ORDER BY node_id"):
                w.writerow(row)

        # Edges
        with self.paths.edges.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["src_id", "relation", "dst_id", "source", "first_seen", "last_seen", "context"])
            for row in self._conn.execute(
                "SELECT src_id,relation,dst_id,source,first_seen,last_seen,context FROM edges "
                "ORDER BY src_id,relation,dst_id"
            ):
                w.writerow(row)

        # KV
        with self.paths.kv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["node_id", "key", "value"])
            for row in self._conn.execute("SELECT node_id,key,value FROM kv ORDER BY node_id,key,value"):
                w.writerow(row)

    def _tick(self) -> None:
        """Check if buffers need flushing or committing."""
        if self.mode != "sqlite":
            return

        self._emit_calls_since_commit += 1

        # Flush buffers frequently (cheap operation)
        if (len(self._node_buf) + len(self._kv_buf) + len(self._edge_buf)) >= self.batch_size:
            self._flush_all()

        # Commit less often (expensive operation)
        if self._emit_calls_since_commit >= self.commit_every:
            self._flush_all()
            self._conn.commit()
            self._emit_calls_since_commit = 0

