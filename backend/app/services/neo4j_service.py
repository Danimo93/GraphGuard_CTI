"""
Neo4j Service

Business logic for querying the CTI graph in Neo4j.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

from cti_pipeline.config import get_config

try:
    from neo4j import GraphDatabase
    HAS_NEO4J = True
except ImportError:
    HAS_NEO4J = False
    GraphDatabase = None

logger = logging.getLogger(__name__)

# All Neo4j labels — matches loader's _node_type_to_label mapping exactly
ALL_LABELS = [
    "Domain", "IP", "URL", "FileHash", "Malware",
    "Tag", "ThreatType", "FileType", "IOCType", "Reporter",
]

# All relationship types present in the database (confirmed from Neo4j Browser)
ALL_RELATIONS = [
    "REPORTS", "HOSTED_ON", "DELIVERS", "CLASSIFIED_AS",
    "HAS_THREAT", "HAS_TAG", "HAS_FILE_TYPE", "HAS_IOC_TYPE",
    "LOCATED_IN", "IN_ASN", "ATTRIBUTED_TO", "MENTIONS",
    "ASSOCIATED_WITH_URL",
]

# The 8 core CTI relations used in GNN training (ML-relevant subset)
CORE_RELATIONS = [
    "REPORTS", "HOSTED_ON", "DELIVERS", "CLASSIFIED_AS",
    "HAS_THREAT", "HAS_TAG", "HAS_FILE_TYPE", "HAS_IOC_TYPE",
]


class Neo4jService:
    """Service for querying the CTI Neo4j graph."""

    def __init__(self):
        if not HAS_NEO4J:
            raise ImportError("neo4j driver required: pip install neo4j")

        cfg = get_config().neo4j
        self._driver = GraphDatabase.driver(
            cfg.uri, auth=(cfg.user, cfg.password)
        )
        self._database = cfg.database
        logger.info(f"Neo4j service connected to {cfg.uri}")

    def close(self):
        if self._driver:
            self._driver.close()
            self._driver = None

    @contextmanager
    def _session(self):
        with self._driver.session(database=self._database) as session:
            yield session

    # ── Stats ────────────────────────────────────────────────────────────

    def _rel_type_counts(self, s) -> Dict[str, int]:
        """
        Relationship counts per type (non-zero only, largest first).

        Grouping with `MATCH ()-[r]->() RETURN type(r), count(r)` reads every
        relationship (~1.2 s on this graph). A count with a fixed type is
        answered from Neo4j's count store instead, so we list the types and
        count each one in a single UNION ALL query.
        """
        types = [
            rec["relationshipType"]
            for rec in s.run("CALL db.relationshipTypes() YIELD relationshipType")
        ]
        if not types:
            return {}
        params = {f"t{i}": t for i, t in enumerate(types)}
        # count(r) must be aggregated on its own (WITH) — returning it next
        # to $t makes it a grouped aggregation that scans the relationships.
        query = " UNION ALL ".join(
            f"MATCH ()-[r:`{t.replace('`', '``')}`]->() WITH count(r) AS c RETURN $t{i} AS t, c"
            for i, t in enumerate(types)
        )
        counts = [(rec["t"], rec["c"]) for rec in s.run(query, **params)]
        return dict(sorted((tc for tc in counts if tc[1] > 0), key=lambda tc: -tc[1]))

    def get_stats(self) -> Dict[str, Any]:
        """Get summary statistics of the graph."""
        with self._session() as s:
            # Node counts by label
            node_counts = {}
            for label in ALL_LABELS:
                result = s.run(f"MATCH (n:{label}) RETURN count(n) AS c")
                node_counts[label] = result.single()["c"]
            total_node_labels = len(node_counts)

            # Node types without their own label (hostname, cve, threat_actor,
            # email, asn, country) only carry :Node, so the per-label counts
            # miss them. Report them as "Other" so the cards add up to the
            # real total. Display only — node_type in Neo4j/CSVs is untouched.
            total_nodes = s.run("MATCH (n) RETURN count(n) AS c").single()["c"]
            other = total_nodes - sum(node_counts.values())
            if other > 0:
                node_counts["Other"] = other

            # Total edges
            result = s.run("MATCH ()-[r]->() RETURN count(r) AS c")
            total_edges = result.single()["c"]

            # Edge counts by type (from the count store)
            edge_counts = self._rel_type_counts(s)

            # Distribution by node_type (avoids Neo4j warnings when
            # the 'source' property does not exist in the schema)
            try:
                result = s.run(
                    "MATCH (n:Node) WHERE n.node_type IS NOT NULL "
                    "RETURN n.node_type AS source, count(n) AS c ORDER BY c DESC "
                    "LIMIT 20"
                )
                sources = {rec["source"]: rec["c"] for rec in result}
            except Exception:
                sources = {}

        return {
            "total_nodes": total_nodes,
            "total_edges": total_edges,
            "total_node_labels": total_node_labels,
            "total_relation_types": len(edge_counts),
            "node_counts": node_counts,
            "edge_counts": edge_counts,
            "sources": sources,
        }

    # ── Nodes ────────────────────────────────────────────────────────────

    def get_nodes(
        self,
        label: Optional[str] = None,
        source: Optional[str] = None,
        search: Optional[str] = None,
        skip: int = 0,
        limit: int = 50,
    ) -> Dict[str, Any]:
        """Fetch nodes with optional filters."""
        # Validate label
        if label and label not in ALL_LABELS:
            raise ValueError(f"Invalid label: {label}. Must be one of {ALL_LABELS}")

        match_clause = f"MATCH (n:{label})" if label else "MATCH (n)"
        where_parts: List[str] = []
        params: Dict[str, Any] = {"skip": skip, "limit": limit}

        if source:
            where_parts.append("n.source = $source")
            params["source"] = source

        if search:
            where_parts.append("n.value CONTAINS $search")
            params["search"] = search

        where_clause = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""

        # Count query
        count_query = f"{match_clause}{where_clause} RETURN count(n) AS total"

        # Data query
        data_query = (
            f"{match_clause}{where_clause} "
            f"RETURN n ORDER BY n.value SKIP $skip LIMIT $limit"
        )

        with self._session() as s:
            total = s.run(count_query, **params).single()["total"]
            records = s.run(data_query, **params)
            nodes = [_node_to_dict(rec["n"]) for rec in records]

        return {"nodes": nodes, "total": total, "skip": skip, "limit": limit}

    def get_node(self, node_id: str) -> Optional[Dict[str, Any]]:
        """Get a single node by node_id."""
        with self._session() as s:
            result = s.run(
                "MATCH (n:Node {node_id: $node_id}) RETURN n, labels(n) AS labels",
                node_id=node_id,
            )
            rec = result.single()
            if not rec:
                return None
            node = _node_to_dict(rec["n"])
            node["labels"] = rec["labels"]
            return node

    # ── Edges ────────────────────────────────────────────────────────────

    def get_edges(
        self,
        rel_type: Optional[str] = None,
        source_id: Optional[str] = None,
        skip: int = 0,
        limit: int = 50,
    ) -> Dict[str, Any]:
        """Fetch edges with optional filters."""
        if rel_type:
            match_clause = f"MATCH (a:Node)-[r:{rel_type}]->(b)"
        else:
            match_clause = "MATCH (a:Node)-[r]->(b)"

        where_parts: List[str] = []
        params: Dict[str, Any] = {"skip": skip, "limit": limit}

        if source_id:
            where_parts.append("a.node_id = $source_id")
            params["source_id"] = source_id

        where_clause = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""

        count_query = f"{match_clause}{where_clause} RETURN count(r) AS total"
        data_query = (
            f"{match_clause}{where_clause} "
            f"RETURN a.node_id AS src, type(r) AS rel, b.node_id AS dst, "
            f"r.first_seen AS first_seen, r.last_seen AS last_seen, r.context AS context "
            f"SKIP $skip LIMIT $limit"
        )

        with self._session() as s:
            total = s.run(count_query, **params).single()["total"]
            records = s.run(data_query, **params)
            edges = [
                {
                    "source": rec["src"],
                    "relation": rec["rel"],
                    "target": rec["dst"],
                    "first_seen": rec["first_seen"],
                    "last_seen": rec["last_seen"],
                    "context": rec["context"],
                }
                for rec in records
            ]

        return {"edges": edges, "total": total, "skip": skip, "limit": limit}

    # ── Subgraph (neighborhood) ──────────────────────────────────────────

    def get_subgraph(
        self,
        node_id: str,
        depth: int = 1,
        limit: int = 100,
    ) -> Dict[str, Any]:
        """
        Get a neighborhood subgraph around a node.
        Returns nodes and edges within `depth` hops.
        """
        depth = min(depth, 3)  # Cap at 3 to prevent explosion

        query = (
            "MATCH (center:Node {node_id: $node_id}) "
            f"CALL apoc.path.subgraphAll(center, {{maxLevel: {depth}}}) "
            "YIELD nodes, relationships "
            "RETURN nodes, relationships"
        )

        # Fallback if APOC is not installed
        fallback_query = (
            "MATCH path = (center:Node {node_id: $node_id})-[*1.."
            + str(depth)
            + "]-(neighbor) "
            "WITH collect(DISTINCT neighbor) AS neighbors, "
            "     collect(DISTINCT relationships(path)) AS all_rels "
            "MATCH (center:Node {node_id: $node_id}) "
            "WITH center, neighbors, all_rels "
            "UNWIND neighbors AS n "
            "WITH center, collect(DISTINCT n)[0..$limit] AS limited_neighbors, all_rels "
            "RETURN center, limited_neighbors, all_rels"
        )

        with self._session() as s:
            try:
                result = s.run(query, node_id=node_id)
                rec = result.single()
                if rec:
                    nodes = [_node_to_dict(n) for n in rec["nodes"]]
                    edges = [_rel_to_dict(r) for r in rec["relationships"]]
                    return {"nodes": nodes[:limit], "edges": edges}
            except Exception:
                pass

            # Fallback: manual traversal without APOC
            result = s.run(
                "MATCH (center:Node {node_id: $node_id})-[r]-(neighbor) "
                "RETURN center, r, neighbor "
                "LIMIT $limit",
                node_id=node_id,
                limit=limit,
            )

            nodes_map: Dict[str, Dict] = {}
            edges_list: List[Dict] = []

            for rec in result:
                center = _node_to_dict(rec["center"])
                neighbor = _node_to_dict(rec["neighbor"])
                nodes_map[center["node_id"]] = center
                nodes_map[neighbor["node_id"]] = neighbor
                edges_list.append(_rel_to_dict(rec["r"]))

            return {
                "nodes": list(nodes_map.values()),
                "edges": edges_list,
            }

    # ── Connected graph (edges + their nodes in one query) ───────────────

    def get_graph(
        self,
        limit: int = 200,
        rel_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Fetch a heterogeneous subgraph sampled across all relation types that
        actually exist in the database.  Discovers live relation types first
        so we never waste a query slot on a type that returns 0 rows.
        """
        nodes_map: Dict[str, Dict] = {}
        edges_list: List[Dict] = []

        with self._session() as s:
            if rel_type:
                rel_types = [rel_type]
                per_rel = limit
            else:
                # Discover which relation types actually exist
                try:
                    discovered = list(self._rel_type_counts(s))[:20]
                except Exception:
                    discovered = []

                canonical = [
                    "REPORTS", "HOSTED_ON", "DELIVERS", "CLASSIFIED_AS",
                    "HAS_THREAT", "HAS_TAG", "HAS_FILE_TYPE", "HAS_IOC_TYPE",
                ]
                # Core relations first, then extras (LOCATED_IN, IN_ASN, etc.)
                rel_types = (
                    [r for r in canonical if r in discovered] +
                    [r for r in discovered if r not in canonical]
                )
                if not rel_types:
                    rel_types = ALL_RELATIONS  # fallback

                per_rel = max(25, limit // max(len(rel_types), 1))

            for rtype in rel_types:
                query = (
                    f"MATCH (a)-[r:{rtype}]->(b) "
                    f"WHERE a.node_id IS NOT NULL AND b.node_id IS NOT NULL "
                    f"RETURN a, r, b LIMIT $per_rel"
                )
                try:
                    records = list(s.run(query, per_rel=per_rel))
                except Exception:
                    continue

                for rec in records:
                    a = _node_to_dict(rec["a"])
                    b = _node_to_dict(rec["b"])
                    r = rec["r"]
                    nodes_map[a["node_id"]] = a
                    nodes_map[b["node_id"]] = b
                    edges_list.append({
                        "source":      a["node_id"],
                        "relation":    r.type,
                        "target":      b["node_id"],
                        "first_seen":  r.get("first_seen"),
                        "last_seen":   r.get("last_seen"),
                        "context":     r.get("context"),
                        "data_source": r.get("source"),
                        "sources":     list(r.get("sources") or []),
                    })

        return {
            "nodes": list(nodes_map.values()),
            "edges": edges_list,
            "rel_types_found": list({e["relation"] for e in edges_list}),
        }

    # ── Search ───────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        label: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """
        Search nodes by value (case-insensitive contains) or node_id prefix.

        Uses the node_value_lc text index on n.value_lc (lowercased value,
        written by the loader) and the :Node(node_id) range index, so no
        full scan. Exact value matches come first, then node_id prefix
        matches (pasted IDs), then substring matches.
        """
        if label and label not in ALL_LABELS:
            raise ValueError(f"Invalid label: {label}")

        m = f"MATCH (n:Node:{label})" if label else "MATCH (n:Node)"
        cypher = (
            "CALL () { "
            f"{m} WHERE n.value_lc = $q RETURN n "
            f"UNION {m} WHERE n.node_id STARTS WITH $q RETURN n "
            f"UNION {m} WHERE n.value_lc CONTAINS $q RETURN n "
            "} "
            "RETURN n LIMIT $max_results"
        )

        with self._session() as s:
            # node_ids are all lowercase, so one lowercased term serves both
            records = s.run(cypher, q=query.lower(), max_results=limit)
            return [_node_to_dict(rec["n"]) for rec in records]

    # ── Health ───────────────────────────────────────────────────────────

    def health_check(self) -> Dict[str, Any]:
        """Check Neo4j connectivity."""
        try:
            with self._session() as s:
                result = s.run("RETURN 1 AS ok")
                result.single()
            return {"status": "connected", "database": self._database}
        except Exception as e:
            return {"status": "error", "error": str(e)}


# ── Helpers ──────────────────────────────────────────────────────────────

def _node_to_dict(node) -> Dict[str, Any]:
    """Convert a Neo4j Node to a dict."""
    props = dict(node)
    props.pop("value_lc", None)  # internal search key, not a CTI property
    props["labels"] = list(node.labels) if hasattr(node, "labels") else []
    return props


def _rel_to_dict(rel) -> Dict[str, Any]:
    """Convert a Neo4j Relationship to a dict."""
    props = dict(rel)
    # Edge property 'source' (data source name) must not overwrite
    # the 'source' key we use for the start-node ID.
    data_source = props.pop("source", None)
    return {
        **props,
        "source": rel.start_node["node_id"] if "node_id" in rel.start_node else str(rel.start_node.id),
        "relation": rel.type,
        "target": rel.end_node["node_id"] if "node_id" in rel.end_node else str(rel.end_node.id),
        "data_source": data_source,
    }


# ── Singleton ────────────────────────────────────────────────────────────

_service: Optional[Neo4jService] = None


class Neo4jUnavailable(Exception):
    """Raised when Neo4j cannot be reached."""
    pass


def get_neo4j_service() -> Neo4jService:
    """Get or create the singleton Neo4j service.

    Raises ``Neo4jUnavailable`` if the driver cannot connect so that
    callers (e.g. FastAPI routes) can return a clean 503 instead of a
    500 stack-trace.
    """
    global _service
    if _service is None:
        try:
            _service = Neo4jService()
        except Exception as exc:
            raise Neo4jUnavailable(
                f"Neo4j is not reachable: {exc}"
            ) from exc
    return _service
