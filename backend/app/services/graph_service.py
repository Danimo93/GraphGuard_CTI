"""
Graph backend selection.

    GRAPH_BACKEND=neo4j  (default)  full graph in Neo4j, for local development
    GRAPH_BACKEND=local             GNN training graph from data/site/site_graph.sqlite,
                                    for the public website (no Neo4j needed)

Both services have the same methods and return shapes.
"""

from __future__ import annotations

import os


class GraphUnavailable(Exception):
    """Raised when the configured graph backend cannot be used."""


def graph_backend() -> str:
    return "local" if os.getenv("GRAPH_BACKEND", "neo4j").strip().lower() == "local" else "neo4j"


def get_graph_service():
    """Return the configured graph service, or raise GraphUnavailable."""
    try:
        if graph_backend() == "local":
            from app.services.local_graph_service import get_local_graph_service
            return get_local_graph_service()
        from app.services.neo4j_service import get_neo4j_service
        return get_neo4j_service()
    except Exception as exc:
        raise GraphUnavailable(str(exc)) from exc
