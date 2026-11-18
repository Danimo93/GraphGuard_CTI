"""
Neo4j Loader

Load unified CTI graph data into Neo4j database.
"""

from __future__ import annotations

import logging

from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from cti_pipeline.config import PipelineConfig, get_config


logger = logging.getLogger(__name__)

try:
    from neo4j import GraphDatabase
    HAS_NEO4J = True
except ImportError:
    HAS_NEO4J = False
    GraphDatabase = None


class Neo4jLoader:
    """
    Load CTI graph data into Neo4j.

    Supports loading:
    - Nodes with types and properties
    - Edges (relationships) with types and properties
    - Key-value attributes as node properties

    Example:
        >>> loader = Neo4jLoader()
        >>> loader.load_from_unified(Path("./unified"))
        >>> loader.close()
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        if not HAS_NEO4J:
            raise ImportError(
                "neo4j driver is required. Install with: pip install neo4j"
            )

        self.config = config or get_config()

        self._driver = GraphDatabase.driver(
            self.config.neo4j.uri,
            auth=(self.config.neo4j.user, self.config.neo4j.password),
        )

        logger.info(f"Connected to Neo4j at {self.config.neo4j.uri}")

    def close(self) -> None:
        """Close the Neo4j connection."""
        if self._driver:
            self._driver.close()
            self._driver = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def clear_database(self) -> None:
        """Clear all nodes and relationships from the database."""
        logger.warning("Clearing all data from Neo4j database...")

        with self._driver.session(database=self.config.neo4j.database) as session:
            # Delete in batches to avoid memory issues with large graphs
            while True:
                result = session.run(
                    "MATCH (n) WITH n LIMIT 10000 DETACH DELETE n RETURN count(n) AS deleted"
                )
                deleted = result.single()["deleted"]
                if deleted == 0:
                    break
                logger.info(f"  Deleted {deleted:,} nodes...")

        logger.info("Database cleared")

    def create_indexes(self) -> None:
        """Create indexes for better query performance."""

        indexes = [
            # node_id indexes on every label — used by edge/KV MATCH lookups
            "CREATE INDEX IF NOT EXISTS FOR (n:Node) ON (n.node_id)",
            "CREATE INDEX IF NOT EXISTS FOR (n:Domain) ON (n.node_id)",
            "CREATE INDEX IF NOT EXISTS FOR (n:IP) ON (n.node_id)",
            "CREATE INDEX IF NOT EXISTS FOR (n:URL) ON (n.node_id)",
            "CREATE INDEX IF NOT EXISTS FOR (n:FileHash) ON (n.node_id)",
            "CREATE INDEX IF NOT EXISTS FOR (n:Malware) ON (n.node_id)",
            "CREATE INDEX IF NOT EXISTS FOR (n:Tag) ON (n.node_id)",
            "CREATE INDEX IF NOT EXISTS FOR (n:ThreatType) ON (n.node_id)",
            "CREATE INDEX IF NOT EXISTS FOR (n:FileType) ON (n.node_id)",
            "CREATE INDEX IF NOT EXISTS FOR (n:IOCType) ON (n.node_id)",
            "CREATE INDEX IF NOT EXISTS FOR (n:Reporter) ON (n.node_id)",
            # value indexes
            "CREATE INDEX IF NOT EXISTS FOR (n:Domain) ON (n.value)",
            "CREATE INDEX IF NOT EXISTS FOR (n:IP) ON (n.value)",
            "CREATE INDEX IF NOT EXISTS FOR (n:URL) ON (n.value)",
            "CREATE INDEX IF NOT EXISTS FOR (n:FileHash) ON (n.value)",
            "CREATE INDEX IF NOT EXISTS FOR (n:Malware) ON (n.value)",
            # Trigram text index on the lowercased value — makes the
            # dashboard's case-insensitive "contains" search use an index
            # instead of scanning every node.
            "CREATE TEXT INDEX node_value_lc IF NOT EXISTS FOR (n:Node) ON (n.value_lc)",
        ]

        with self._driver.session(database=self.config.neo4j.database) as session:
            for idx in indexes:
                try:
                    session.run(idx)
                except Exception as e:
                    logger.warning(f"Failed to create index: {e}")

        logger.info("Created indexes")

    def load_nodes(
        self,
        nodes_path: Path,
        batch_size: int = 5000,
        use_create: bool = False,
    ) -> int:
        """
        Load nodes from CSV file.

        Args:
            nodes_path: Path to nodes CSV file
            batch_size: Number of nodes to load per batch
            use_create: Use CREATE instead of MERGE (faster when DB is empty)

        Returns:
            Number of nodes loaded
        """
        logger.info(f"Loading nodes from {nodes_path}")

        df = pd.read_csv(nodes_path)
        has_source = "source" in df.columns
        # Lowercased copy of value for indexed case-insensitive search
        # (NaN / non-string values get no value_lc).
        df["value_lc"] = df["value"].map(lambda v: v.lower() if isinstance(v, str) else None)
        total = 0

        for node_type, group in df.groupby("node_type"):
            label = self._node_type_to_label(node_type)
            records = group.to_dict("records")

            if use_create:
                query = f"""
                UNWIND $nodes AS node
                CREATE (n:Node:{label} {{
                    node_id: node.node_id,
                    value: node.value,
                    value_lc: node.value_lc,
                    node_type: node.node_type
                    {", source: node.source" if has_source else ""}
                }})
                """
            else:
                query = f"""
                UNWIND $nodes AS node
                MERGE (n:Node:{label} {{node_id: node.node_id}})
                SET n.value = node.value,
                    n.value_lc = node.value_lc,
                    n.node_type = node.node_type
                    {", n.source = node.source" if has_source else ""}
                """

            with self._driver.session(database=self.config.neo4j.database) as session:
                for i in range(0, len(records), batch_size):
                    session.run(query, nodes=records[i:i + batch_size])
                    total += min(batch_size, len(records) - i)

        logger.info(f"Loaded {total:,} nodes")
        return total

    def load_edges(
        self,
        edges_path: Path,
        batch_size: int = 5000,
    ) -> int:
        """
        Load edges from CSV file.

        Args:
            edges_path: Path to edges CSV file
            batch_size: Number of edges to load per batch

        Returns:
            Number of edges loaded
        """
        logger.info(f"Loading edges from {edges_path}")

        df = pd.read_csv(edges_path)
        df = df.fillna("")

        total = 0

        for relation, group in df.groupby("relation"):
            records = group.to_dict("records")

            # Use Node label so the node_id index is used
            query = f"""
            UNWIND $edges AS edge
            MATCH (src:Node {{node_id: edge.src_id}})
            MATCH (dst:Node {{node_id: edge.dst_id}})
            MERGE (src)-[r:{relation}]->(dst)
            SET r.first_seen = edge.first_seen,
                r.last_seen = edge.last_seen,
                r.context = edge.context,
                r.source = edge.source
            """

            with self._driver.session(database=self.config.neo4j.database) as session:
                for i in range(0, len(records), batch_size):
                    session.run(query, edges=records[i:i + batch_size])
                    total += min(batch_size, len(records) - i)

        logger.info(f"Loaded {total:,} edges")
        return total

    def load_kv(
        self,
        kv_path: Path,
        batch_size: int = 5000,
    ) -> int:
        """
        Load key-value attributes from CSV file.

        Args:
            kv_path: Path to node_kv CSV file
            batch_size: Number of KV pairs to load per batch

        Returns:
            Number of KV pairs loaded
        """
        logger.info(f"Loading KV attributes from {kv_path}")

        df = pd.read_csv(kv_path)
        df = df.fillna("")

        total = 0

        for key, group in df.groupby("key"):
            prop_name = self._sanitize_property_name(key)
            records = group.to_dict("records")

            # Use Node label so the node_id index is used
            query = f"""
            UNWIND $kvs AS kv
            MATCH (n:Node {{node_id: kv.node_id}})
            SET n.`{prop_name}` = kv.value
            """

            with self._driver.session(database=self.config.neo4j.database) as session:
                for i in range(0, len(records), batch_size):
                    session.run(query, kvs=records[i:i + batch_size])
                    total += min(batch_size, len(records) - i)

        logger.info(f"Loaded {total:,} KV attributes")
        return total

    def load_node_sources(
        self,
        node_sources_path: Path,
        batch_size: int = 5000,
    ) -> int:
        """
        Load node_sources.csv — appends each source to a `sources` list property.

        Args:
            node_sources_path: Path to node_sources CSV file
            batch_size: Number of rows to process per batch

        Returns:
            Number of source entries loaded
        """
        logger.info(f"Loading node sources from {node_sources_path}")

        df = pd.read_csv(node_sources_path)
        records = df.to_dict("records")
        total = 0

        query = """
        UNWIND $rows AS row
        MATCH (n:Node {node_id: row.node_id})
        SET n.sources = CASE
            WHEN n.sources IS NULL THEN [row.source]
            WHEN NOT row.source IN n.sources THEN n.sources + row.source
            ELSE n.sources
        END
        """

        with self._driver.session(database=self.config.neo4j.database) as session:
            for i in range(0, len(records), batch_size):
                session.run(query, rows=records[i:i + batch_size])
                total += min(batch_size, len(records) - i)

        logger.info(f"Loaded {total:,} node source entries")
        return total

    def load_edge_sources(
        self,
        edge_sources_path: Path,
        batch_size: int = 5000,
    ) -> int:
        """
        Load edge_sources.csv — appends each source to a `sources` list property on relationships.

        Args:
            edge_sources_path: Path to edge_sources CSV file
            batch_size: Number of rows to process per batch

        Returns:
            Number of source entries loaded
        """
        logger.info(f"Loading edge sources from {edge_sources_path}")

        df = pd.read_csv(edge_sources_path)
        total = 0

        for relation, group in df.groupby("relation"):
            records = group.to_dict("records")

            query = f"""
            UNWIND $rows AS row
            MATCH (src:Node {{node_id: row.src_id}})-[r:{relation}]->(dst:Node {{node_id: row.dst_id}})
            SET r.sources = CASE
                WHEN r.sources IS NULL THEN [row.source]
                WHEN NOT row.source IN r.sources THEN r.sources + row.source
                ELSE r.sources
            END
            """

            with self._driver.session(database=self.config.neo4j.database) as session:
                for i in range(0, len(records), batch_size):
                    session.run(query, rows=records[i:i + batch_size])
                    total += min(batch_size, len(records) - i)

        logger.info(f"Loaded {total:,} edge source entries")
        return total

    def load_from_unified(
        self,
        unified_dir: Path,
        timestamp: Optional[str] = None,
        clear_first: bool = False,
    ) -> Dict[str, int]:
        """
        Load unified CTI data into Neo4j.

        Args:
            unified_dir: Directory containing unified CSV files
            timestamp: Specific timestamp to load (None = latest)
            clear_first: Whether to clear the database first

        Returns:
            Dict with counts of loaded entities
        """
        unified_dir = Path(unified_dir)

        # Find files - try new naming convention first, fall back to old
        if timestamp:
            nodes_path = unified_dir / f"canonical_nodes_{timestamp}.csv"
            edges_path = unified_dir / f"canonical_edges_{timestamp}.csv"
            kv_path = unified_dir / f"canonical_node_kv_{timestamp}.csv"
        else:
            nodes_path = unified_dir / "nodes.csv"
            edges_path = unified_dir / "edges.csv"
            # Support both "kv.csv" and "node_kv.csv"
            kv_path = unified_dir / "kv.csv"
            if not kv_path.exists():
                kv_path = unified_dir / "node_kv.csv"

            if not nodes_path.exists():
                node_files = sorted(unified_dir.glob("canonical_nodes_*.csv"), reverse=True)
                if not node_files:
                    node_files = sorted(unified_dir.glob("cti_nodes_*.csv"), reverse=True)

                if not node_files:
                    raise FileNotFoundError(
                        f"No nodes file found in {unified_dir}. "
                        f"Expected: nodes.csv, canonical_nodes_*.csv, or cti_nodes_*.csv"
                    )

                nodes_path = node_files[0]
                stem = nodes_path.stem
                if "canonical_nodes_" in stem:
                    ts = stem.replace("canonical_nodes_", "")
                    edges_path = unified_dir / f"canonical_edges_{ts}.csv"
                    kv_path = unified_dir / f"canonical_node_kv_{ts}.csv"
                elif "cti_nodes_" in stem:
                    ts = stem.replace("cti_nodes_", "")
                    edges_path = unified_dir / f"cti_edges_{ts}.csv"
                    kv_path = unified_dir / f"cti_node_kv_{ts}.csv"

        if clear_first:
            self.clear_database()

        self.create_indexes()

        node_sources_path = unified_dir / "node_sources.csv"

        results = {"nodes": 0, "edges": 0, "kv": 0, "node_sources": 0}

        # Load sequentially to avoid deadlocks: concurrent writers on the same
        # nodes acquire exclusive locks in unpredictable order → deadlock cycle.
        if nodes_path.exists():
            results["nodes"] = self.load_nodes(nodes_path, use_create=clear_first)

        if edges_path.exists():
            results["edges"] = self.load_edges(edges_path)

        if kv_path.exists():
            results["kv"] = self.load_kv(kv_path)

        # node_sources stores multi-source info per node (genuinely additive).
        # edge_sources is skipped — it's a 1:1 mirror of edges.csv and r.source
        # is already set during load_edges, so loading it again is redundant and slow.
        if node_sources_path.exists():
            results["node_sources"] = self.load_node_sources(node_sources_path)

        logger.info(f"Load complete: {results}")
        return results

    def backfill_search_index(self) -> None:
        """
        Add value_lc to nodes loaded before the loader set it, then build
        the text index and wait for it to come online. Safe to re-run.
        """
        logger.info("Backfilling value_lc on existing nodes...")
        with self._driver.session(database=self.config.neo4j.database) as session:
            session.run(
                "MATCH (n:Node) WHERE n.value IS :: STRING AND n.value_lc IS NULL "
                "CALL (n) { SET n.value_lc = toLower(n.value) } "
                "IN TRANSACTIONS OF 50000 ROWS"
            ).consume()

        self.create_indexes()

        logger.info("Waiting for the text index to finish building...")
        with self._driver.session(database=self.config.neo4j.database) as session:
            session.run("CALL db.awaitIndexes(3600)").consume()
        logger.info("Search index ready")

    def _node_type_to_label(self, node_type: str) -> str:
        """Convert node type to Neo4j label."""
        return node_type_to_label(node_type)

    def _sanitize_property_name(self, name: str) -> str:
        """Sanitize a string to be a valid Neo4j property name."""
        return sanitize_property_name(name)


# Module-level so other exporters (scripts/build_site_graph.py) apply the
# exact same rules as the Neo4j load.
NODE_TYPE_TO_LABEL = {
    "domain": "Domain",
    "ipv4": "IP",
    "ipv6": "IP",
    "url": "URL",
    "filehash": "FileHash",
    "malware": "Malware",
    "tag": "Tag",
    "threat_type": "ThreatType",
    "file_type": "FileType",
    "ioc_type": "IOCType",
    "reporter": "Reporter",
}


def node_type_to_label(node_type: str) -> str:
    """node_type → Neo4j label; types without their own label get 'Node'."""
    return NODE_TYPE_TO_LABEL.get(node_type.lower(), "Node")


def sanitize_property_name(name: str) -> str:
    """Sanitize a string to be a valid Neo4j property name."""
    result = "".join(c if c.isalnum() else "_" for c in name)
    if result and result[0].isdigit():
        result = "_" + result
    return result or "prop"


def main():
    """CLI entry point for Neo4j loader."""
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )

    parser = argparse.ArgumentParser(
        description="Load unified CTI graph into Neo4j",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Load data (keeps existing)
  python -m cti_pipeline.loaders.neo4j_loader

  # Clear database first, then load
  python -m cti_pipeline.loaders.neo4j_loader --clear

  # Load specific timestamp
  python -m cti_pipeline.loaders.neo4j_loader --timestamp 20260205_120000

  # Add the search index to an already-loaded database (no reload)
  python -m cti_pipeline.loaders.neo4j_loader --backfill-search
        """
    )
    parser.add_argument("--clear", action="store_true", help="Clear database before loading")
    parser.add_argument("--timestamp", default=None, help="Load specific timestamped files")
    parser.add_argument("--unified-dir", default=None, help="Path to unified data directory")
    parser.add_argument("--backfill-search", action="store_true",
                        help="Only add value_lc + text search index to the existing data, then exit")

    args = parser.parse_args()

    if not HAS_NEO4J:
        print("[ERROR] neo4j package not installed. Run: pip install neo4j")
        return

    if args.backfill_search:
        with Neo4jLoader(get_config()) as loader:
            loader.backfill_search_index()
        return

    print("=" * 70)
    print("NEO4J LOADER - Load CTI Graph")
    print("=" * 70)

    config = get_config()
    unified_dir = Path(args.unified_dir) if args.unified_dir else config.paths.unified_dir

    print(f"  Unified dir: {unified_dir}")
    print(f"  Neo4j URI: {config.neo4j.uri}")
    print(f"  Clear first: {args.clear}")
    print()

    try:
        loader = Neo4jLoader(config)
        results = loader.load_from_unified(
            unified_dir=unified_dir,
            timestamp=args.timestamp,
            clear_first=args.clear
        )
        loader.close()

        print()
        print("=" * 70)
        print("LOAD COMPLETE")
        print("=" * 70)
        print(f"  Nodes loaded:        {results['nodes']:,}")
        print(f"  Edges loaded:        {results['edges']:,}")
        print(f"  KV pairs loaded:     {results['kv']:,}")
        print(f"  Node sources loaded: {results['node_sources']:,}")

    except Exception as e:
        print(f"\n[ERROR] {e}")
        raise


if __name__ == "__main__":
    main()
