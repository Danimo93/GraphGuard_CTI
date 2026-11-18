"""
Local graph service (no Neo4j).

Serves the GNN training graph from the SQLite file built by
scripts/build_site_graph.py. It has the same methods and return shapes as
Neo4jService, so the graph routes and the frontend work unchanged.
Enabled with GRAPH_BACKEND=local (see app/services/graph_service.py).
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.services.neo4j_service import ALL_LABELS, CORE_RELATIONS

logger = logging.getLogger(__name__)

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "site" / "site_graph.sqlite"

_NODE_COLS = "idx, node_id, node_type, label, value, sources, props"


def _node(row: sqlite3.Row) -> Dict[str, Any]:
    """Row -> node dict shaped like Neo4jService's _node_to_dict."""
    node = json.loads(row["props"]) if row["props"] else {}
    node.update(
        node_id=row["node_id"],
        value=row["value"],
        node_type=row["node_type"],
        sources=json.loads(row["sources"]),
        labels=["Node"] if row["label"] == "Node" else ["Node", row["label"]],
    )
    return node


def _edge(row: sqlite3.Row, ids: Dict[int, str]) -> Dict[str, Any]:
    """Row -> edge dict shaped like Neo4jService's edges."""
    return {
        "source": ids[row["src"]],
        "relation": row["relation"],
        "target": ids[row["dst"]],
        "first_seen": None,
        "last_seen": None,
        "context": None,
        "data_source": row["source"],
        "sources": [],
    }


class LocalGraphService:
    """Read-only graph queries against site_graph.sqlite."""

    def __init__(self, path: Optional[Path] = None):
        self._path = Path(path or os.getenv("SITE_GRAPH_PATH") or DEFAULT_PATH)
        if not self._path.exists():
            raise FileNotFoundError(
                f"Site graph not found at {self._path}. "
                f"Build it with: python scripts/build_site_graph.py"
            )
        self._db = sqlite3.connect(
            f"file:{self._path}?mode=ro", uri=True, check_same_thread=False
        )
        self._db.row_factory = sqlite3.Row
        logger.info("Local graph service using %s", self._path)

    def close(self):
        if self._db:
            self._db.close()
            self._db = None

    # ── helpers ──────────────────────────────────────────────────────────

    def _nodes_by_idx(self, idxs) -> Dict[int, sqlite3.Row]:
        idxs = list(set(idxs))
        rows: Dict[int, sqlite3.Row] = {}
        for i in range(0, len(idxs), 900):
            part = idxs[i:i + 900]
            q = f"SELECT {_NODE_COLS} FROM nodes WHERE idx IN ({','.join('?' * len(part))})"
            rows.update({r["idx"]: r for r in self._db.execute(q, part)})
        return rows

    def _rel_type_counts(self) -> Dict[str, int]:
        return {r["relation"]: r["c"] for r in self._db.execute(
            "SELECT relation, count(*) AS c FROM edges GROUP BY relation ORDER BY c DESC")}

    # ── Stats ────────────────────────────────────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        by_label = dict(self._db.execute("SELECT label, count(*) FROM nodes GROUP BY label").fetchall())
        node_counts = {label: by_label.get(label, 0) for label in ALL_LABELS}
        other = by_label.get("Node", 0)
        if other > 0:
            node_counts["Other"] = other
        edge_counts = self._rel_type_counts()
        sources = dict(self._db.execute(
            "SELECT node_type, count(*) AS c FROM nodes GROUP BY node_type ORDER BY c DESC LIMIT 20"
        ).fetchall())
        return {
            "total_nodes": sum(by_label.values()),
            "total_edges": sum(edge_counts.values()),
            "total_node_labels": len(ALL_LABELS),
            "total_relation_types": len(edge_counts),
            "node_counts": node_counts,
            "edge_counts": edge_counts,
            "sources": sources,
        }

    # ── Nodes ────────────────────────────────────────────────────────────

    def get_nodes(self, label: Optional[str] = None, source: Optional[str] = None,
                  search: Optional[str] = None, skip: int = 0, limit: int = 50) -> Dict[str, Any]:
        if label and label not in ALL_LABELS:
            raise ValueError(f"Invalid label: {label}. Must be one of {ALL_LABELS}")
        where, params = [], []
        if label:
            where.append("label = ?"); params.append(label)
        if source:
            where.append("EXISTS (SELECT 1 FROM json_each(nodes.sources) WHERE value = ?)")
            params.append(source)
        if search:
            where.append("instr(value, ?) > 0"); params.append(search)
        w = f" WHERE {' AND '.join(where)}" if where else ""
        total = self._db.execute(f"SELECT count(*) FROM nodes{w}", params).fetchone()[0]
        rows = self._db.execute(
            f"SELECT {_NODE_COLS} FROM nodes{w} ORDER BY value LIMIT ? OFFSET ?", [*params, limit, skip])
        return {"nodes": [_node(r) for r in rows], "total": total, "skip": skip, "limit": limit}

    def get_node(self, node_id: str) -> Optional[Dict[str, Any]]:
        row = self._db.execute(f"SELECT {_NODE_COLS} FROM nodes WHERE node_id = ?", (node_id,)).fetchone()
        return _node(row) if row else None

    # ── Edges ────────────────────────────────────────────────────────────

    def get_edges(self, rel_type: Optional[str] = None, source_id: Optional[str] = None,
                  skip: int = 0, limit: int = 50) -> Dict[str, Any]:
        where, params = [], []
        if rel_type:
            where.append("e.relation = ?"); params.append(rel_type)
        if source_id:
            where.append("a.node_id = ?"); params.append(source_id)
        w = f" WHERE {' AND '.join(where)}" if where else ""
        base = "FROM edges e JOIN nodes a ON a.idx = e.src JOIN nodes b ON b.idx = e.dst"
        total = self._db.execute(f"SELECT count(*) {base}{w}", params).fetchone()[0]
        rows = self._db.execute(
            f"SELECT a.node_id AS src, e.relation AS rel, b.node_id AS dst {base}{w} "
            f"ORDER BY e.id LIMIT ? OFFSET ?", [*params, limit, skip])
        edges = [{"source": r["src"], "relation": r["rel"], "target": r["dst"],
                  "first_seen": None, "last_seen": None, "context": None} for r in rows]
        return {"edges": edges, "total": total, "skip": skip, "limit": limit}

    # ── Subgraph (neighborhood) ──────────────────────────────────────────

    def get_subgraph(self, node_id: str, depth: int = 1, limit: int = 100) -> Dict[str, Any]:
        """
        Direct neighbours of a node (up to `limit` edges). `depth` is accepted
        for API compatibility; like Neo4jService without APOC, one hop.
        """
        center = self._db.execute("SELECT idx FROM nodes WHERE node_id = ?", (node_id,)).fetchone()
        if not center:
            return {"nodes": [], "edges": []}
        c = center["idx"]
        rows = self._db.execute(
            "SELECT * FROM (SELECT id, src, dst, relation, source FROM edges WHERE src = ? "
            "UNION ALL SELECT id, src, dst, relation, source FROM edges WHERE dst = ?) "
            "ORDER BY id LIMIT ?", (c, c, limit)).fetchall()
        nodes = self._nodes_by_idx([c] + [r["src"] for r in rows] + [r["dst"] for r in rows])
        ids = {i: n["node_id"] for i, n in nodes.items()}
        ordered = [nodes[c]] + [n for i, n in nodes.items() if i != c]
        return {"nodes": [_node(n) for n in ordered], "edges": [_edge(r, ids) for r in rows]}

    # ── Connected sample (initial Graph Explorer view) ───────────────────

    def get_graph(self, limit: int = 200, rel_type: Optional[str] = None) -> Dict[str, Any]:
        if rel_type:
            rel_types, per_rel = [rel_type], limit
        else:
            discovered = list(self._rel_type_counts())[:20]
            rel_types = ([r for r in CORE_RELATIONS if r in discovered] +
                         [r for r in discovered if r not in CORE_RELATIONS])
            per_rel = max(25, limit // max(len(rel_types), 1))

        rows: List[sqlite3.Row] = []
        for rtype in rel_types:
            rows += self._db.execute(
                "SELECT id, src, dst, relation, source FROM edges WHERE relation = ? "
                "ORDER BY id LIMIT ?", (rtype, per_rel)).fetchall()
        nodes = self._nodes_by_idx([r["src"] for r in rows] + [r["dst"] for r in rows])
        ids = {i: n["node_id"] for i, n in nodes.items()}
        edges = [_edge(r, ids) for r in rows]
        return {
            "nodes": [_node(n) for n in nodes.values()],
            "edges": edges,
            "rel_types_found": list({e["relation"] for e in edges}),
        }

    # ── Search ───────────────────────────────────────────────────────────

    def search(self, query: str, label: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
        """Exact value, then node_id prefix, then case-insensitive contains."""
        if label and label not in ALL_LABELS:
            raise ValueError(f"Invalid label: {label}")
        q = query.lower()
        lab, lp = (" AND label = ?", [label]) if label else ("", [])
        steps = [
            ("value_lc = ?", [q]),
            ("node_id >= ? AND node_id < ?", [q, q + "\U0010ffff"]),
            ("instr(value_lc, ?) > 0", [q]),
        ]
        found: Dict[str, Dict[str, Any]] = {}
        for cond, params in steps:
            if len(found) >= limit:
                break
            for r in self._db.execute(
                    f"SELECT {_NODE_COLS} FROM nodes WHERE {cond}{lab} LIMIT ?", [*params, *lp, limit]):
                found.setdefault(r["node_id"], _node(r))
        return list(found.values())[:limit]

    # ── Health ───────────────────────────────────────────────────────────

    def health_check(self) -> Dict[str, Any]:
        try:
            self._db.execute("SELECT 1").fetchone()
            return {"status": "connected", "database": f"local:{self._path.name}"}
        except Exception as e:
            return {"status": "error", "error": str(e)}


    def meta(self, key: str) -> Optional[str]:
        row = self._db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None


def site_graph_max_nodes() -> int:
    """max_nodes of the GNN graph cache the site graph was built from."""
    svc = get_local_graph_service()
    return int(svc.meta("gnn_max_nodes") or svc.meta("num_nodes"))


_service: Optional[LocalGraphService] = None


def get_local_graph_service() -> LocalGraphService:
    global _service
    if _service is None:
        _service = LocalGraphService()
    return _service
