"""
Pydantic schemas for graph API responses.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ── Node schemas ─────────────────────────────────────────────────────────

class NodeResponse(BaseModel):
    """A single graph node."""
    node_id: str
    node_type: Optional[str] = None
    value: Optional[str] = None
    source: Optional[str] = None
    sources: List[str] = Field(default_factory=list)
    labels: List[str] = Field(default_factory=list)

    model_config = {"extra": "allow"}  # Allow extra KV properties


class NodeListResponse(BaseModel):
    """Paginated list of nodes."""
    nodes: List[NodeResponse]
    total: int
    skip: int
    limit: int


# ── Edge schemas ─────────────────────────────────────────────────────────

class EdgeResponse(BaseModel):
    """A single graph edge."""
    source: str
    relation: str
    target: str
    first_seen: Optional[str] = None
    last_seen: Optional[str] = None
    context: Optional[str] = None
    data_source: Optional[str] = None
    sources: List[str] = Field(default_factory=list)


class EdgeListResponse(BaseModel):
    """Paginated list of edges."""
    edges: List[EdgeResponse]
    total: int
    skip: int
    limit: int


# ── Subgraph schema ─────────────────────────────────────────────────────

class SubgraphResponse(BaseModel):
    """A subgraph with nodes and edges."""
    nodes: List[NodeResponse]
    edges: List[EdgeResponse]
    rel_types_found: List[str] = Field(default_factory=list)


# ── Stats schema ─────────────────────────────────────────────────────────

class StatsResponse(BaseModel):
    """Graph statistics."""
    total_nodes: int
    total_edges: int
    total_node_labels: int = 0
    total_relation_types: int = 0
    node_counts: Dict[str, int]
    edge_counts: Dict[str, int]
    sources: Dict[str, int]


# ── Health schema ────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    components: Dict[str, Any]
