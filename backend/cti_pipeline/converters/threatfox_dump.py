#!/usr/bin/env python3
"""
ThreatFox Converter (DUMP version)

Converts ThreatFox dump files to graph format.
Uses static filenames and append-only behavior - existing data is preserved,
duplicates are avoided.

Can be run directly:
    python threatfox_DUMP.py [input_file] [--max-rows N]

Or via CLI:
    python -m cti_pipeline.cli convert threatfox

Output files (static names, reused on every run):
    - threatFox_nodes.csv
    - threatFox_edges.csv
    - threatFox_node_kv.csv
    - threatFox.sqlite
"""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import re
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# ============================================================================
# Path fix for direct execution
# ============================================================================

def _fix_import_path():
    """Add backend directory to sys.path for direct execution."""
    this_file = Path(__file__).resolve()
    # Navigate up: converters -> cti_pipeline -> backend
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

from cti_pipeline.graph.node_utils import infer_ioc_node
from cti_pipeline.graph.relations import REPORTS, HAS_THREAT, HAS_TAG, HAS_IOC_TYPE, CLASSIFIED_AS


logger = logging.getLogger(__name__)

# ============================================================================
# Constants
# ============================================================================

SOURCE_NAME = "threatfox"
FILE_PREFIX = "threatFox"  # Used in output filenames
_TAG_SPLIT = re.compile(r"[,\|]")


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
# Standalone Graph Emitter with Append-Only Support
# ============================================================================

class StandaloneGraphEmitter:
    """
    Graph emitter that collects nodes, edges, and KV pairs.
    Supports append-only mode with duplicate detection.
    """
    
    def __init__(self, source: str, emit_mode: str = "both"):
        self.source = source
        self.emit_mode = emit_mode
        
        # node_id -> (node_type, value, source)
        self.nodes: Dict[str, Tuple[str, str, str]] = {}
        
        # edge_key -> edge dict
        self.edges: Dict[str, Dict] = {}
        
        # List of (node_id, key, value) tuples
        self.node_kv: List[Tuple[str, str, str]] = []
        self._kv_seen: Set[Tuple[str, str, str]] = set()
    
    def _make_node_id(self, node_type: str, value: str) -> str:
        """Create deterministic node ID."""
        raw = f"{node_type}:{value}".lower()
        return hashlib.sha256(raw.encode()).hexdigest()[:16]
    
    def _make_edge_key(self, src_id: str, relation: str, dst_id: str) -> str:
        """Create deterministic edge key."""
        return f"{src_id}|{relation}|{dst_id}"
    
    def emit_node(self, node_type: str, value: str) -> str:
        """Emit a node, returns node_id."""
        node_id = self._make_node_id(node_type, value)
        if node_id not in self.nodes:
            self.nodes[node_id] = (node_type, value, self.source)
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
        """Emit an edge."""
        edge_key = self._make_edge_key(src_id, relation, dst_id)
        if edge_key not in self.edges:
            self.edges[edge_key] = {
                "src_id": src_id,
                "relation": relation,
                "dst_id": dst_id,
                "source": self.source,
                "first_seen": first_seen,
                "last_seen": last_seen,
                "context": context
            }
        else:
            # Update timestamps if newer data
            existing = self.edges[edge_key]
            if first_seen and (not existing["first_seen"] or first_seen < existing["first_seen"]):
                existing["first_seen"] = first_seen
            if last_seen and (not existing["last_seen"] or last_seen > existing["last_seen"]):
                existing["last_seen"] = last_seen
    
    def emit_kv(self, node_id: str, key: str, value: str) -> None:
        """Emit a key-value pair for a node."""
        # Validate inputs - skip if any value is None or empty
        if not node_id or not key or value is None or value == "":
            return
        kv_tuple = (str(node_id), str(key), str(value))
        if kv_tuple not in self._kv_seen:
            self._kv_seen.add(kv_tuple)
            self.node_kv.append(kv_tuple)
    
    @property
    def node_count(self) -> int:
        return len(self.nodes)
    
    @property
    def edge_count(self) -> int:
        return len(self.edges)
    
    @property
    def kv_count(self) -> int:
        return len(self.node_kv)
    
    def finalize(self, output_dir: Path) -> OutputPaths:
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
            next(reader, None)  # Skip header
            for row in reader:
                rows.append(row)
        return rows
    
    def _write_csvs(self, output_dir: Path) -> OutputPaths:
        """Write to CSV files (append mode - preserves existing data)."""
        # Static filenames with _DUMP suffix
        nodes_file = output_dir / f"{FILE_PREFIX}_nodes.csv"
        edges_file = output_dir / f"{FILE_PREFIX}_edges.csv"
        kv_file = output_dir / f"{FILE_PREFIX}_node_kv.csv"
        
        # Load existing data
        existing_nodes = {}
        for row in self._load_existing_csv(nodes_file):
            if len(row) >= 4:
                existing_nodes[row[0]] = (row[1], row[2], row[3])
        
        existing_edges = {}
        for row in self._load_existing_csv(edges_file):
            if len(row) >= 7:
                edge_key = f"{row[0]}|{row[1]}|{row[2]}"
                existing_edges[edge_key] = {
                    "src_id": row[0], "relation": row[1], "dst_id": row[2],
                    "source": row[3], "first_seen": row[4], "last_seen": row[5], "context": row[6]
                }
        
        existing_kv = set()
        existing_kv_list = []
        for row in self._load_existing_csv(kv_file):
            if len(row) >= 3 and row[0] and row[1] and row[2]:
                kv_tuple = (row[0], row[1], row[2])
                if kv_tuple not in existing_kv:
                    existing_kv.add(kv_tuple)
                    existing_kv_list.append(row)
        
        # Merge with new data
        for node_id, (node_type, value, source) in self.nodes.items():
            if node_id not in existing_nodes:
                existing_nodes[node_id] = (node_type, value, source)
        
        for edge_key, edge in self.edges.items():
            if edge_key not in existing_edges:
                existing_edges[edge_key] = edge
            else:
                # Update timestamps if newer
                ex = existing_edges[edge_key]
                if edge["first_seen"] and (not ex["first_seen"] or edge["first_seen"] < ex["first_seen"]):
                    ex["first_seen"] = edge["first_seen"]
                if edge["last_seen"] and (not ex["last_seen"] or edge["last_seen"] > ex["last_seen"]):
                    ex["last_seen"] = edge["last_seen"]
        
        for kv_tuple in self.node_kv:
            if kv_tuple not in existing_kv:
                existing_kv.add(kv_tuple)
                existing_kv_list.append(list(kv_tuple))
        
        # Sort and write
        sorted_nodes = sorted(existing_nodes.items(), key=lambda x: x[0])
        sorted_edges = sorted(existing_edges.values(), 
                             key=lambda e: (e["src_id"], e["relation"], e["dst_id"]))
        sorted_kv = sorted(existing_kv_list, key=lambda r: (r[0], r[1], r[2]))
        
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
        
        return OutputPaths(
            base_dir=output_dir,
            nodes_file=nodes_file,
            edges_file=edges_file,
            kv_file=kv_file
        )
    
    def _write_sqlite(self, output_dir: Path) -> Path:
        """Write to SQLite database (append mode with UPSERT)."""
        # Static filename with _DUMP suffix
        db_file = output_dir / f"{FILE_PREFIX}.sqlite"
        
        conn = sqlite3.connect(db_file)
        cursor = conn.cursor()
        
        # Create tables if not exist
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
        
        # Create indexes for performance
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_nodes_type ON nodes(node_type)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_edges_relation ON edges(relation)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_kv_node ON node_kv(node_id)")
        
        # Insert nodes (ignore duplicates)
        for node_id, (node_type, value, source) in self.nodes.items():
            cursor.execute("""
                INSERT OR IGNORE INTO nodes (node_id, node_type, value, source)
                VALUES (?, ?, ?, ?)
            """, (node_id, node_type, value, source))
        
        # Insert/update edges (update timestamps if newer)
        for edge in self.edges.values():
            # First try to get existing edge
            cursor.execute("""
                SELECT first_seen, last_seen FROM edges 
                WHERE src_id = ? AND relation = ? AND dst_id = ?
            """, (edge["src_id"], edge["relation"], edge["dst_id"]))
            existing = cursor.fetchone()
            
            if existing:
                # Update timestamps if we have newer data
                old_first, old_last = existing
                new_first = edge["first_seen"]
                new_last = edge["last_seen"]
                
                update_first = new_first if (new_first and (not old_first or new_first < old_first)) else old_first
                update_last = new_last if (new_last and (not old_last or new_last > old_last)) else old_last
                
                cursor.execute("""
                    UPDATE edges SET first_seen = ?, last_seen = ?
                    WHERE src_id = ? AND relation = ? AND dst_id = ?
                """, (update_first, update_last, edge["src_id"], edge["relation"], edge["dst_id"]))
            else:
                cursor.execute("""
                    INSERT INTO edges (src_id, relation, dst_id, source, first_seen, last_seen, context)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (edge["src_id"], edge["relation"], edge["dst_id"], 
                      edge["source"], edge["first_seen"], edge["last_seen"], edge["context"]))
        
        # Insert KV pairs (ignore duplicates)
        for node_id, key, value in self.node_kv:
            cursor.execute("""
                INSERT OR IGNORE INTO node_kv (node_id, key, value)
                VALUES (?, ?, ?)
            """, (node_id, key, value))
        
        conn.commit()
        conn.close()
        
        return db_file


# ============================================================================
# ThreatFox Converter
# ============================================================================

class ThreatFoxConverter:
    """
    Converter for ThreatFox dump files.

    ThreatFox dumps contain IOCs (Indicators of Compromise) with associated
    threat intelligence data.

    Emitted relations:
    - REPORTS: reporter -> ioc
    - HAS_IOC_TYPE: ioc -> ioc_type
    - HAS_THREAT: ioc -> threat_type
    - HAS_TAG: ioc -> tag
    - CLASSIFIED_AS: filehash -> malware (only for hash IOCs)

    Expected input format:
    - ioc_value (required)
    - ioc_type (required)
    - first_seen_utc
    - last_seen_utc
    - threat_type
    - tags
    - reporter
    - malware_printable / malware_alias
    - confidence_level
    """

    def default_input_path(self) -> Path:
        # Get the raw data directory relative to script location
        # Script is at: backend/cti_pipeline/converters/threatfox_DUMP.py
        # Data is at:   backend/data/raw/threatfox/
        script_dir = Path(__file__).resolve().parent
        backend_dir = script_dir.parent.parent  # Up to backend/
        raw_dir = backend_dir / "data" / "raw" / "threatfox"
        
        candidates = [
            raw_dir / "rawthreatfox.csv",
            raw_dir / "full_dump.csv",
            raw_dir / "threatFox.csv",
            raw_dir / "full.csv",
            # Fallback to current directory
            Path("rawthreatfox.csv"),
        ]
        
        for p in candidates:
            if p.exists():
                return p
        
        return candidates[0]

    def default_output_dir(self) -> Path:
        # Output to: backend/data/processed/threatfox/
        script_dir = Path(__file__).resolve().parent
        backend_dir = script_dir.parent.parent  # Up to backend/
        return backend_dir / "data" / "processed" / "threatfox"

    def convert(
        self,
        input_path: Path,
        emitter: StandaloneGraphEmitter,
        options: ConverterOptions
    ) -> int:
        """Convert ThreatFox dump to graph format.
        
        Handles both standard abuse.ch format AND Excel-corrupted format
        where values have extra quotes.
        """
        rows_processed = 0

        def clean_value(val: str) -> str:
            """Clean Excel-corrupted values - removes extra quotes and whitespace."""
            if val is None:
                return ""
            val = str(val).strip()
            # Handle Excel's double-quote corruption
            while val.startswith('"') or val.startswith("'") or val.startswith(' '):
                val = val.lstrip('"\'').strip()
            while val.endswith('"') or val.endswith("'"):
                val = val.rstrip('"\'').strip()
            return val

        # Read file and process manually to handle corrupted format
        with open(input_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                
                # Skip empty lines
                if not line or line == "," * line.count(","):
                    continue
                
                # Skip comment lines
                if line.startswith("#"):
                    continue
                
                # Skip header-like lines
                if "first_seen" in line.lower() and "ioc_value" in line.lower():
                    continue
                
                rows_processed += 1
                
                if options.max_rows and rows_processed > options.max_rows:
                    return rows_processed - 1
                
                if rows_processed % 100_000 == 0:
                    logger.info(f"  Processed {rows_processed:,} rows...")
                
                # Parse CSV line (handle quoted fields)
                try:
                    # Use csv reader for proper parsing
                    reader = csv.reader(io.StringIO(line))
                    fields = next(reader)
                except:
                    continue
                
                # Skip rows that are all empty
                if all(not f.strip() for f in fields):
                    rows_processed -= 1
                    continue
                
                # Clean all fields
                fields = [clean_value(f) for f in fields]
                
                # Remove trailing empty fields (from Excel corruption)
                while fields and not fields[-1]:
                    fields.pop()
                
                # ThreatFox format (15 fields):
                # 0: first_seen, 1: ioc_id, 2: ioc_value, 3: ioc_type, 4: threat_type,
                # 5: fk_malware, 6: malware_alias, 7: malware_printable, 8: last_seen,
                # 9: confidence, 10: is_compromised, 11: reference, 12: tags,
                # 13: anonymous, 14: reporter
                
                # Handle fields containing commas (malware_alias at 6, tags at 12)
                if len(fields) > 15:
                    # Work backwards from the END to find anchor points
                    # Pattern: [..., anonymous (0|1), reporter (username)]
                    # So we need to find the LAST occurrence of exact "0" or "1"
                    # followed by a valid username (alphanumeric + underscores)
                    
                    anon_idx = None
                    for i in range(len(fields) - 2, 10, -1):  # Leave room for reporter
                        if fields[i] in ("0", "1"):
                            # Check if next field looks like a reporter username
                            next_field = fields[i + 1] if i + 1 < len(fields) else ""
                            # Reporter should be alphanumeric/underscores, not empty, not URL, not number
                            if (next_field and 
                                not next_field.startswith("http") and
                                not next_field.isdigit() and
                                re.match(r'^[A-Za-z][A-Za-z0-9_-]*$', next_field)):
                                anon_idx = i
                                break
                    
                    if anon_idx:
                        reporter_idx = anon_idx + 1
                        reporter = fields[reporter_idx] if reporter_idx < len(fields) else ""
                        anonymous = fields[anon_idx]
                        
                        # Now find is_compromised (True/False) working backwards from anon_idx
                        is_comp_idx = None
                        for i in range(anon_idx - 1, 8, -1):
                            if fields[i] in ("True", "False"):
                                is_comp_idx = i
                                break
                        
                        if is_comp_idx:
                            # Confidence is right before is_compromised and should be numeric
                            conf_idx = is_comp_idx - 1
                            
                            # Validate confidence is numeric
                            if conf_idx >= 8 and fields[conf_idx].isdigit():
                                last_seen_idx = conf_idx - 1
                                malware_print_idx = last_seen_idx - 1
                                
                                # malware_alias is from 6 to malware_print_idx-1
                                if malware_print_idx > 6:
                                    merged_alias = ",".join(fields[6:malware_print_idx])
                                    malware_printable = fields[malware_print_idx]
                                else:
                                    merged_alias = fields[6] if len(fields) > 6 else ""
                                    malware_printable = fields[7] if len(fields) > 7 else ""
                                
                                last_seen_val = fields[last_seen_idx] if last_seen_idx < len(fields) else ""
                                conf_val = fields[conf_idx]
                                is_comp_val = fields[is_comp_idx]
                                
                                ref_idx = is_comp_idx + 1
                                reference_val = fields[ref_idx] if ref_idx < len(fields) else ""
                                
                                # tags is between reference and anonymous
                                tags_start = ref_idx + 1
                                tags_end = anon_idx
                                if tags_end > tags_start:
                                    merged_tags = ",".join(fields[tags_start:tags_end])
                                elif tags_start < len(fields):
                                    merged_tags = fields[tags_start]
                                else:
                                    merged_tags = ""
                                
                                # Rebuild fields
                                fields = [
                                    fields[0], fields[1], fields[2], fields[3], fields[4], fields[5],
                                    merged_alias, malware_printable, last_seen_val, conf_val,
                                    is_comp_val, reference_val, merged_tags, anonymous, reporter
                                ]
                
                # Ensure we have enough fields
                while len(fields) < 15:
                    fields.append("")
                
                first_seen = fields[0]
                ioc_id = fields[1]
                ioc_value = fields[2]
                ioc_type = fields[3]
                threat_type = fields[4]
                # fk_malware = fields[5]
                malware_alias = fields[6]
                malware_printable = fields[7]
                last_seen = fields[8]
                confidence_level = fields[9]
                is_compromised = fields[10]
                reference = fields[11]
                tags = fields[12]
                # anonymous = fields[13]
                reporter = fields[14] if len(fields) > 14 else ""
                
                # Skip if no IOC value
                if not ioc_value:
                    rows_processed -= 1
                    continue
                
                # Infer node type from IOC type
                inferred = infer_ioc_node(ioc_type, ioc_value)
                if not inferred:
                    continue

                # Emit IOC node
                ioc_node = emitter.emit_node(inferred.node_type, inferred.value)

                # Emit extras as KV (e.g., port for ip:port IOCs)
                if inferred.extras:
                    for k, v in inferred.extras.items():
                        emitter.emit_kv(ioc_node, k, v)

                # Emit useful scalar KV for feature engineering
                if ioc_id:
                    emitter.emit_kv(ioc_node, "ioc_id", ioc_id)
                if confidence_level:
                    emitter.emit_kv(ioc_node, "confidence_level", confidence_level)
                if is_compromised:
                    emitter.emit_kv(ioc_node, "is_compromised", is_compromised)
                if reference:
                    emitter.emit_kv(ioc_node, "reference", reference)

                # HAS_IOC_TYPE: ioc -> ioc_type
                if ioc_type:
                    type_node = emitter.emit_node("ioc_type", ioc_type)
                    emitter.emit_edge(
                        ioc_node, HAS_IOC_TYPE, type_node,
                        first_seen=first_seen,
                        last_seen=last_seen,
                        context="threatfox.dump"
                    )

                # HAS_THREAT: ioc -> threat_type
                if threat_type:
                    threat_node = emitter.emit_node("threat_type", threat_type)
                    emitter.emit_edge(
                        ioc_node, HAS_THREAT, threat_node,
                        first_seen=first_seen,
                        last_seen=last_seen,
                        context="threatfox.dump"
                    )

                # HAS_TAG: ioc -> tag
                if tags:
                    tag_parts = [t.strip() for t in _TAG_SPLIT.split(tags) if t.strip()]
                    for tag in tag_parts[:options.max_tags]:
                        tag_node = emitter.emit_node("tag", tag)
                        emitter.emit_edge(
                            ioc_node, HAS_TAG, tag_node,
                            first_seen=first_seen,
                            last_seen=last_seen,
                            context="threatfox.dump"
                        )

                # REPORTS: reporter -> ioc
                if reporter:
                    reporter_node = emitter.emit_node("reporter", reporter)
                    emitter.emit_edge(
                        reporter_node, REPORTS, ioc_node,
                        first_seen=first_seen,
                        last_seen=last_seen,
                        context="threatfox.dump"
                    )

                # CLASSIFIED_AS: only for filehash IOCs
                if inferred.node_type == "filehash":
                    malware = malware_printable
                    if not malware or malware.lower() in {"n/a", "none"}:
                        malware = malware_alias

                    if malware and malware.lower() not in {"n/a", "none"}:
                        malware_node = emitter.emit_node("malware", malware)
                        emitter.emit_edge(
                            ioc_node, CLASSIFIED_AS, malware_node,
                            first_seen=first_seen,
                            last_seen=last_seen,
                            context="threatfox.dump"
                        )

        return rows_processed

    def run(
        self,
        input_path: Path,
        output_dir: Path,
        options: ConverterOptions
    ) -> ConversionResult:
        """Run the full conversion pipeline."""
        import time
        start = time.time()
        
        try:
            emitter = StandaloneGraphEmitter(source=SOURCE_NAME, emit_mode=options.emit_mode)
            rows_processed = self.convert(input_path, emitter, options)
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
        description="Convert ThreatFox dump to graph format (append-only, no duplicates)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python threatfox_DUMP.py
  python threatfox_DUMP.py /path/to/rawthreatfox.csv
  python threatfox_DUMP.py --max-rows 10000
  python threatfox_DUMP.py -o /custom/output/dir

Output files (static names, reused on every run):
  - threatFox_nodes.csv
  - threatFox_edges.csv
  - threatFox_node_kv.csv
  - threatFox.sqlite

Data is appended to existing files. Duplicates are automatically avoided.
        """
    )

    parser.add_argument(
        "input_file",
        type=Path,
        nargs="?",
        default=None,
        help="Path to ThreatFox CSV dump (uses default if not specified)"
    )

    parser.add_argument(
        "-o", "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: backend/data/processed/threatfox/)"
    )

    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Maximum rows to process (0 = no limit)"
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
    converter = ThreatFoxConverter()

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
    print(f"[*] Converting ThreatFox (append-only mode)")
    print(f"{'='*70}")
    print(f"    Input: {input_path}")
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
        print(f"    Nodes emitted: {result.nodes_emitted:,}")
        print(f"    Edges emitted: {result.edges_emitted:,}")
        print(f"    KV pairs: {result.kv_emitted:,}")
        print(f"    Duration: {result.duration_seconds:.2f}s")
        print(f"\n    Output files (append-only, duplicates skipped):")
        if result.output_paths.nodes_file:
            print(f"      - {result.output_paths.nodes_file}")
        if result.output_paths.edges_file:
            print(f"      - {result.output_paths.edges_file}")
        if result.output_paths.kv_file:
            print(f"      - {result.output_paths.kv_file}")
        if result.output_paths.db_file:
            print(f"      - {result.output_paths.db_file}")
    else:
        print(f"\n[FAILED] Conversion failed: {result.error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
