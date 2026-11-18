"""
Graph utilities for CTI data.

This module contains:
- Node ID generation and normalization
- Relation vocabulary (STIX-aligned)
- Graph emission (to CSV/SQLite)
- CSV streaming utilities
"""

from cti_pipeline.graph.relations import (
    REPORTS,
    HOSTED_ON,
    DELIVERS,
    CLASSIFIED_AS,
    HAS_THREAT,
    HAS_TAG,
    HAS_FILE_TYPE,
    HAS_IOC_TYPE,
    REL_VOCAB,
    normalize_relation,
)

from cti_pipeline.graph.node_utils import (
    make_node_id,
    normalize_entity,
    infer_ioc_node,
    parse_host_from_url,
    InferredNode,
)

from cti_pipeline.graph.emitter import GraphEmitter, OutputPaths

__all__ = [
    # Relations
    "REPORTS",
    "HOSTED_ON",
    "DELIVERS",
    "CLASSIFIED_AS",
    "HAS_THREAT",
    "HAS_TAG",
    "HAS_FILE_TYPE",
    "HAS_IOC_TYPE",
    "REL_VOCAB",
    "normalize_relation",
    # Node utilities
    "make_node_id",
    "normalize_entity",
    "infer_ioc_node",
    "parse_host_from_url",
    "InferredNode",
    # Emitter
    "GraphEmitter",
    "OutputPaths",
]

