#!/usr/bin/env python3
"""
Build the website's graph file, so the live site needs no Neo4j.

Reads the GNN training graph (data/ml/gnn_graph_n<N>.pt): the exact nodes,
edges, relation types and type pairs the models were trained on. Adds each
node's original-case value (data/unified/nodes.csv) and its properties
(data/unified/node_kv.csv), and writes one SQLite file that
app/services/local_graph_service.py serves when GRAPH_BACKEND=local.

Node and edge identity, direction and relation types are copied as-is from
the training graph, never re-derived, so type pairs and relation types match
the trained models exactly. The script checks this at the end.

Usage (needs torch, only for this build step):
    cd backend
    python scripts/build_site_graph.py
    python scripts/build_site_graph.py --graph data/ml/gnn_graph_n57433.pt \
                                       --out data/site/site_graph.sqlite
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from cti_pipeline.loaders.neo4j_loader import (  # noqa: E402
    node_type_to_label,
    sanitize_property_name,
)

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE nodes (
    idx       INTEGER PRIMARY KEY,   -- same index as the GNN graph
    node_id   TEXT NOT NULL UNIQUE,
    node_type TEXT NOT NULL,
    label     TEXT NOT NULL,         -- Neo4j-style label, 'Node' if none
    value     TEXT,
    value_lc  TEXT,                  -- lowercased value, for search
    sources   TEXT NOT NULL,         -- JSON list of CTI sources
    props     TEXT                   -- JSON object of node_kv properties
);
CREATE TABLE edges (
    id       INTEGER PRIMARY KEY,
    src      INTEGER NOT NULL REFERENCES nodes(idx),
    dst      INTEGER NOT NULL REFERENCES nodes(idx),
    relation TEXT NOT NULL,
    source   TEXT                    -- CTI source the edge came from
);
"""

INDEXES = """
CREATE INDEX nodes_label    ON nodes(label);
CREATE INDEX nodes_value_lc ON nodes(value_lc);
CREATE INDEX edges_src      ON edges(src);
CREATE INDEX edges_dst      ON edges(dst);
CREATE INDEX edges_relation ON edges(relation);
"""


def find_graph_file() -> Path:
    candidates = sorted((BACKEND / "data" / "ml").glob("gnn_graph_n*.pt"))
    if len(candidates) != 1:
        found = ", ".join(p.name for p in candidates) or "none"
        sys.exit(f"Expected exactly one data/ml/gnn_graph_n*.pt (found: {found}). Pass --graph.")
    return candidates[0]


def read_values(nodes_csv: Path, wanted: set) -> dict:
    """node_id -> (node_type, original value) for the wanted nodes."""
    out = {}
    for chunk in pd.read_csv(nodes_csv, usecols=["node_id", "node_type", "value"],
                             dtype=str, chunksize=500_000):
        hit = chunk[chunk["node_id"].isin(wanted)]
        for node_id, node_type, value in hit.itertuples(index=False):
            out[node_id] = (node_type, None if pd.isna(value) else value)
    return out


def read_props(kv_csv: Path, wanted: set) -> dict:
    """
    node_id -> {property: value}, with the same rules as the Neo4j load:
    missing values become "", and the last row for a (node, key) wins even
    when it is empty. Empty values are then dropped (the UI hides them).
    """
    out: dict = {}
    for chunk in pd.read_csv(kv_csv, usecols=["node_id", "key", "value"],
                             dtype=str, chunksize=1_000_000):
        hit = chunk[chunk["node_id"].isin(wanted)]
        for node_id, key, value in hit.itertuples(index=False):
            if pd.isna(key):
                continue
            out.setdefault(node_id, {})[sanitize_property_name(key)] = "" if pd.isna(value) else value
    cleaned = {n: {k: v for k, v in p.items() if v != ""} for n, p in out.items()}
    return {n: p for n, p in cleaned.items() if p}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the website graph (SQLite) from the GNN graph")
    parser.add_argument("--graph", type=Path, default=None, help="GNN graph cache (.pt)")
    parser.add_argument("--unified-dir", type=Path, default=BACKEND / "data" / "unified")
    parser.add_argument("--out", type=Path, default=BACKEND / "data" / "site" / "site_graph.sqlite")
    args = parser.parse_args()

    import torch  # only needed here, not on the website server

    t0 = time.time()
    graph_path = args.graph or find_graph_file()
    print(f"[1/5] Loading GNN graph {graph_path.name} ...")
    g = torch.load(graph_path, weights_only=False)
    num_nodes = int(g["num_nodes"])
    idx_to_node = g["idx_to_node"]
    type_idx = g["node_type_indices"].tolist()
    idx_to_type = g["idx_to_node_type"]
    node_types = [idx_to_type[t] for t in type_idx]
    node_ids = [idx_to_node[i] for i in range(num_nodes)]
    src, dst = (t.tolist() for t in g["edge_index"])
    rels = [g["idx_to_rel"][r] for r in g["edge_type"].tolist()]
    edge_sources = g.get("edge_source_labels") or [None] * len(src)
    node_sources = g.get("node_sources") or {}
    print(f"      {num_nodes:,} nodes, {len(src):,} edges, {len(set(rels))} relation types")

    wanted = set(node_ids)
    print("[2/5] Reading original values from nodes.csv ...")
    values = read_values(args.unified_dir / "nodes.csv", wanted)
    missing = [n for n in node_ids if n not in values]
    type_mismatch = [n for i, n in enumerate(node_ids)
                     if n in values and values[n][0] != node_types[i]]
    print(f"      found {len(values):,}/{num_nodes:,} "
          f"(missing: {len(missing)}, node_type mismatches: {len(type_mismatch)})")

    print("[3/5] Reading node properties from node_kv.csv ...")
    kv_path = args.unified_dir / "node_kv.csv"
    props = read_props(kv_path, wanted) if kv_path.exists() else {}
    print(f"      properties for {len(props):,} nodes")

    print(f"[4/5] Writing {args.out} ...")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.executescript(SCHEMA)

    def node_row(i: int):
        node_id = node_ids[i]
        value = values.get(node_id, (None, None))[1]
        return (
            i, node_id, node_types[i], node_type_to_label(node_types[i]),
            value, value.lower() if isinstance(value, str) else None,
            json.dumps(sorted(node_sources.get(i, ()))),
            json.dumps(props[node_id]) if node_id in props else None,
        )

    db.executemany("INSERT INTO nodes VALUES (?,?,?,?,?,?,?,?)", (node_row(i) for i in range(num_nodes)))
    db.executemany("INSERT INTO edges VALUES (?,?,?,?,?)",
                   zip(range(len(src)), src, dst, rels, edge_sources))
    db.executescript(INDEXES)
    meta = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "built_from": graph_path.name,
        "num_nodes": num_nodes,
        "num_edges": len(src),
        # tells the model loader which gnn_graph_n<N>.pt matches this site graph
        "gnn_max_nodes": g.get("_meta", {}).get("max_nodes", num_nodes),
    }
    db.executemany("INSERT INTO meta VALUES (?,?)", ((k, str(v)) for k, v in meta.items()))
    db.commit()

    print("[5/5] Checking against the trained models' labels ...")
    pairs = {f"{t}→{u}" for t, u in db.execute(
        "SELECT DISTINCT a.node_type, b.node_type FROM edges e "
        "JOIN nodes a ON a.idx = e.src JOIN nodes b ON b.idx = e.dst")}
    trained_pairs = set(g.get("label_mappings", {}).get("type_pair_to_idx", {})) - {"no_edge"}
    site_rels = {r for (r,) in db.execute("SELECT DISTINCT relation FROM edges")}
    trained_rels = set(g["idx_to_rel"].values())
    db.close()
    tmp.replace(args.out)

    ok_pairs = not trained_pairs or pairs == trained_pairs
    ok_rels = site_rels == trained_rels
    print(f"      type pairs:     {len(pairs)} {'= trained labels' if ok_pairs else '!= trained labels'}")
    print(f"      relation types: {len(site_rels)} {'= trained labels' if ok_rels else '!= trained labels'}")
    size_mb = args.out.stat().st_size / 1e6
    print(f"\nDone in {time.time() - t0:.0f}s -> {args.out} ({size_mb:.1f} MB)")
    if not (ok_pairs and ok_rels) or missing or type_mismatch:
        sys.exit("WARNING: differences found, see above")


if __name__ == "__main__":
    main()
