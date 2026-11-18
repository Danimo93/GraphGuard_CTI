"""
Graph API Routes

Endpoints for querying the CTI graph in Neo4j.
"""

from __future__ import annotations

import logging
import math
import threading
from collections import OrderedDict
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query, Request, Response

logger = logging.getLogger(__name__)

from app.schemas.graph import (
    EdgeListResponse,
    NodeListResponse,
    NodeResponse,
    StatsResponse,
    SubgraphResponse,
)
from app.services.graph_service import get_graph_service, GraphUnavailable

router = APIRouter()


# ── NaN sanitization ─────────────────────────────────────────────────────────
# Neo4j can return NaN/None in string fields (e.g. node.value), which causes
# Pydantic ResponseValidationError: 'Input should be a valid string'.

def _sanitize_val(val):
    """Replace NaN / None with empty string for Pydantic string fields."""
    if val is None:
        return ""
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return ""
    return val


_NODE_STR_KEYS = ("value", "node_id", "node_type", "label")


def _sanitize_node(node: dict) -> dict:
    """Sanitize a single node dict in-place."""
    for k in _NODE_STR_KEYS:
        if k in node:
            node[k] = _sanitize_val(node[k])
    props = node.get("properties")
    if isinstance(props, dict):
        for k in props:
            props[k] = _sanitize_val(props[k])
    return node


def _sanitize_subgraph(data) -> dict:
    """Sanitize all nodes in a subgraph / node-list response."""
    if isinstance(data, dict):
        for node in data.get("nodes", []):
            _sanitize_node(node)
    return data


def _neo4j_or_503():
    """Helper: get the graph service (Neo4j or local file) or raise HTTP 503."""
    try:
        return get_graph_service()
    except GraphUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@router.get("/stats", response_model=StatsResponse)
async def get_stats():
    """Get graph summary statistics (node/edge counts by type)."""
    svc = _neo4j_or_503()
    try:
        return svc.get_stats()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Neo4j query failed: {exc}")


@router.get("/nodes", response_model=NodeListResponse)
async def get_nodes(
    label: Optional[str] = Query(None, description="Filter by node label (e.g. Domain, IP, Malware)"),
    source: Optional[str] = Query(None, description="Filter by data source"),
    search: Optional[str] = Query(None, description="Search by value (contains)"),
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=500),
):
    """Fetch nodes with optional filters and pagination."""
    try:
        svc = _neo4j_or_503()
        result = svc.get_nodes(label=label, source=source, search=search, skip=skip, limit=limit)
        return _sanitize_subgraph(result)
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Neo4j query failed: {exc}")


@router.get("/nodes/{node_id:path}", response_model=NodeResponse)
async def get_node(node_id: str):
    """Get a single node by its node_id."""
    svc = _neo4j_or_503()
    try:
        node = svc.get_node(node_id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Neo4j query failed: {exc}")
    if not node:
        raise HTTPException(status_code=404, detail=f"Node not found: {node_id}")
    _sanitize_node(node)
    return node


@router.get("/edges", response_model=EdgeListResponse)
async def get_edges(
    rel_type: Optional[str] = Query(None, description="Filter by relationship type (e.g. HOSTED_ON)"),
    source_id: Optional[str] = Query(None, description="Filter edges from this node"),
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=500),
):
    """Fetch edges with optional filters and pagination."""
    svc = _neo4j_or_503()
    try:
        return svc.get_edges(rel_type=rel_type, source_id=source_id, skip=skip, limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Neo4j query failed: {exc}")


@router.get("/subgraph/{node_id:path}", response_model=SubgraphResponse)
async def get_subgraph(
    node_id: str,
    depth: int = Query(1, ge=1, le=3, description="Traversal depth (max 3)"),
    limit: int = Query(100, ge=1, le=500, description="Max nodes to return"),
):
    """Get a neighborhood subgraph around a node."""
    svc = _neo4j_or_503()
    try:
        center = svc.get_node(node_id)
        if not center:
            raise HTTPException(status_code=404, detail=f"Node not found: {node_id}")
        return _sanitize_subgraph(
            svc.get_subgraph(node_id=node_id, depth=depth, limit=limit)
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Neo4j query failed: {exc}")


@router.get("/graph", response_model=SubgraphResponse)
async def get_graph(
    limit: int = Query(200, ge=1, le=5000, description="Max edges to return"),
    rel_type: Optional[str] = Query(None, description="Filter by relation type"),
):
    """
    Return a connected heterogeneous subgraph. Discovers actual relation types
    in Neo4j first, then samples evenly across each.
    """
    svc = _neo4j_or_503()
    try:
        return _sanitize_subgraph(
            svc.get_graph(limit=limit, rel_type=rel_type)
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Neo4j query failed: {exc}")


@router.get("/rel-types")
async def get_rel_types():
    """Debug: return all relation types that actually exist in Neo4j with counts."""
    svc = _neo4j_or_503()
    try:
        stats = svc.get_stats()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Neo4j query failed: {exc}")
    return {
        "rel_types": stats.get("edge_counts", {}),
        "total_edges": stats.get("total_edges", 0),
    }


@router.get("/pipeline-stats")
async def get_pipeline_stats():
    """
    Return ML pipeline stats.

    Priority:
      1. Model service (live — num_nodes, num_edges, feature dim, class counts)
      2. data/ml/multiclass_link_prediction*.json sidecar (total_samples, classes)
      3. data/unified/summary.json (canonical counts as fallback for nodes/edges)
      4. data/ml_results.json (number of trained models)
    """
    import pathlib, json, time

    t0 = time.perf_counter()
    base = pathlib.Path.cwd() / "data"
    stats: dict = {}

    # 1. Live stats from model service — only if it's already loaded.
    # Using get_model_service() here would import torch (~3-5 GB) on the very
    # first fetchPipelineStats() call from the frontend, even if no model has
    # been loaded.  We check the singleton directly to avoid that.
    try:
        from app.services.model_service import _instance as _svc_instance
        if _svc_instance is not None:
            info = _svc_instance.loaded_model_info
            if info is not None:
                stats["num_nodes"] = info.get("num_nodes")
                stats["num_edges"] = info.get("num_edges")
                stats["num_features"] = info.get("in_channels")

                lm = _svc_instance._label_mappings or {}
                idx_to_rel = lm.get("idx_to_relation", {})
                idx_to_tp = lm.get("idx_to_type_pair", {})
                if idx_to_rel:
                    stats["num_relation_classes"] = len(idx_to_rel)
                    stats["relation_classes"] = list(idx_to_rel.values())
                if idx_to_tp:
                    stats["num_type_pair_classes"] = len(idx_to_tp)
    except Exception:
        pass

    # 2. Sidecar JSON (for total_samples + fallbacks)
    # The sidecar is a small metadata file — it must NOT contain a "samples"
    # array (old versions did, which caused json.load() to pull a 10-30 GB
    # structure into RAM on every fetchPipelineStats call).
    sidecars = sorted(
        (base / "ml").glob("multiclass_link_prediction*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for sidecar in sidecars:
        try:
            with open(sidecar) as f:
                meta = json.load(f)
            # Reject old-format sidecars that embed the full sample rows —
            # they could be 10-30 GB in RAM.
            if "samples" in meta:
                import os
                size_mb = os.path.getsize(sidecar) / (1024 * 1024)
                if size_mb > 10:
                    logger.warning(
                        "Skipping oversized sidecar %s (%.0f MB, contains 'samples' array). "
                        "Re-run create_multiclass_link_dataset.py to regenerate a small metadata sidecar.",
                        sidecar.name, size_mb,
                    )
                    continue
            classes = meta.get("classes", {})
            stats.setdefault("total_samples", meta.get("num_samples"))
            stats.setdefault("num_type_pair_classes", len(classes.get("type_pair", [])))
            stats.setdefault("num_relation_classes",  len(classes.get("relation_type", [])))
            stats.setdefault("relation_classes",      classes.get("relation_type", []))
            stats["source_json"] = sidecar.name
            # num_features: prefer the explicit key written by the new exporter
            if "num_features" not in stats:
                if meta.get("num_features"):
                    stats["num_features"] = meta["num_features"]
                elif meta.get("feature_names"):
                    stats["num_features"] = len(meta["feature_names"])
            break
        except Exception:
            continue

    # 2b. EDA summary (subsampled graph counts — matches what EDA tab shows)
    eda_path = base / "eda" / "eda_summary.json"
    if eda_path.exists():
        try:
            with open(eda_path) as f:
                eda = json.load(f)
            gc = (eda.get("graph") or {}).get("counts") or {}
            if gc.get("nodes"):
                stats.setdefault("num_nodes", gc["nodes"])
            if gc.get("edges"):
                stats.setdefault("num_edges", gc["edges"])
        except Exception:
            pass

    # 3. Unified graph summary (fallback for nodes/edges if model not loaded)
    summary_path = base / "unified" / "summary.json"
    if summary_path.exists():
        with open(summary_path) as f:
            unified = json.load(f)
            stats["canonical_nodes"] = unified.get("canonical_nodes")
            stats["total_input_edges"] = unified.get("total_input_edges")
            stats.setdefault("num_nodes", unified.get("canonical_nodes"))
            stats.setdefault("num_edges", unified.get("total_input_edges"))

    # 4. ML results metadata
    results_path = base / "ml_results.json"
    if results_path.exists():
        with open(results_path) as f:
            ml = json.load(f)
            stats["num_models"] = len(ml.get("models", []))
            stats["ml_status"] = ml.get("status", "unknown")

    # Expose subsampling setting so frontend can show correct stats
    import os
    max_nodes = int(os.environ.get("CTI_MAX_NODES", "0"))
    if max_nodes > 0:
        stats["cti_max_nodes"] = max_nodes

    stats["compute_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return stats


@router.get("/search", response_model=List[NodeResponse])
async def search_nodes(
    q: str = Query(..., min_length=1, description="Search query"),
    label: Optional[str] = Query(None, description="Filter by label"),
    limit: int = Query(20, ge=1, le=100),
):
    """Search nodes by value (case-insensitive contains)."""
    try:
        svc = _neo4j_or_503()
        results = svc.search(query=q, label=label, limit=limit)
        for node in results:
            _sanitize_node(node)
        return results
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=503, detail=str(e))

# ── Geo cache (loaded once, served from memory) ──────────────────────────
_geo_cache: dict = {}
_geo_load_lock = threading.Lock()


def _load_geo_cache():
    """Load and pre-process geo data once into memory (thread-safe: the
    startup preload and an early /geo request never load it twice)."""
    if _geo_cache.get("loaded"):
        return _geo_cache
    with _geo_load_lock:
        return _load_geo_cache_locked()


def _load_geo_cache_locked():
    import pathlib
    if _geo_cache.get("loaded"):  # another thread finished while we waited
        return _geo_cache

    geo_dir = pathlib.Path.cwd() / "data" / "geolocation"

    # ── Fastest path: compact columnar file (scripts/build_geo_compact.py) ──
    # Same data as geo_cache.pkl in ~0.1 GB of RAM instead of ~2.5 GB.
    compact_path = geo_dir / "geo_compact.pkl"
    if compact_path.exists():
        import time
        from app.services import geo_compact
        t0 = time.perf_counter()
        c = geo_compact.load(compact_path)
        _geo_cache.update({k: c[k] for k in geo_compact.SUMMARY_KEYS})
        _geo_cache["compact"] = c
        _geo_cache["loaded"] = True
        logger.info("[Geo] Loaded compact cache (%d points) in %.1fs", c["n"], time.perf_counter() - t0)
        return _geo_cache

    # ── Fast path: pre-built pickle cache (~1-2s vs 10-30s) ──────────
    pkl_path = geo_dir / "geo_cache.pkl"
    if pkl_path.exists():
        import pickle, time
        t0 = time.perf_counter()
        with open(pkl_path, "rb") as f:
            _geo_cache.update(pickle.load(f))
        _geo_cache["loaded"] = True
        logger.info("[Geo] Loaded pickle cache in %.1fs", time.perf_counter() - t0)
        return _geo_cache

    # Slow path: build from the geolocation JSON files (10-30 s, ~2.5 GB RAM).
    # scripts/build_geo_compact.py turns the same data into geo_compact.pkl.
    import time
    from app.services import geo_compact
    t0 = time.perf_counter()
    built = geo_compact.cache_from_json(geo_dir)
    if built is None:
        return None
    _geo_cache.update(built)
    _geo_cache["loaded"] = True
    logger.info("[Geo] Cached %d features in %.1fs", len(built["all_features"]), time.perf_counter() - t0)
    return _geo_cache


# Encoded /geo responses, keyed by (limit, country). The sample is
# deterministic (seed 42), so a repeated request gets identical bytes:
# encode (orjson) + gzip once (~0.3 s for 100K points) instead of the
# ~2 s FastAPI's default JSON encoding took on every request. Stored
# gzipped (100K points: 26 MB raw -> 2.3 MB), so the cache stays small.
_geo_responses: "OrderedDict[tuple, bytes]" = OrderedDict()
_geo_responses_lock = threading.Lock()
_GEO_RESPONSES_MAX = 6


@router.get("/geo")
def get_geo(
    request: Request,
    limit: int = Query(8000, ge=100, le=1500000, description="Max IPs to return (sampled, 0=all)"),
    country: Optional[str] = Query(None, description="Filter by 2-letter country code"),
):
    """
    Serve geolocated IPs as GeoJSON, sampled server-side so the browser
    never receives more than `limit` points (default 8000).
    Full totals and country_counts always reflect the real dataset.
    Data is cached in memory after first load.

    A plain `def` on purpose: FastAPI runs it in a worker thread, so loading
    the geo cache or building a large response doesn't stall other requests.
    """
    import gzip
    import random

    key = (limit, (country or "").upper())
    with _geo_responses_lock:
        gz = _geo_responses.get(key)
        if gz is not None:
            _geo_responses.move_to_end(key)

    if gz is None:
        cache = _load_geo_cache()
        if cache is None:
            raise HTTPException(status_code=404, detail="geolocated_ips.json not found")

        if "compact" in cache:
            # Compact columns: choose indices exactly as the feature list
            # would be filtered and sampled (sample() depends only on the
            # length), then build GeoJSON for just those points.
            from app.services import geo_compact
            c = cache["compact"]
            idx = geo_compact.country_indices(c, country.upper()) if country else range(c["n"])
            if len(idx) > limit:
                idx = random.Random(42).sample(idx, limit)
            features = geo_compact.features(c, idx)
        else:
            features = cache["all_features"]

            # Country filter
            if country:
                cc_upper = country.upper()
                features = [f for f in features if f["properties"]["countryCode"] == cc_upper]

            # Random sample (same sample as random.seed(42) + random.sample,
            # but without reseeding the global random module)
            if len(features) > limit:
                features = random.Random(42).sample(features, limit)

        body = {
            "type":           "FeatureCollection",
            "features":       features,
            "total":          cache["real_total"],
            "sampled":        len(features),
            "country_counts": cache["country_counts"],
            "source_counts":  cache["source_counts"],
            "federation_stats": cache["federation_stats"],
        }
        try:
            import orjson
            raw = orjson.dumps(body)
        except ImportError:
            import json
            raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
        gz = gzip.compress(raw, compresslevel=5)
        with _geo_responses_lock:
            _geo_responses[key] = gz
            while len(_geo_responses) > _GEO_RESPONSES_MAX:
                _geo_responses.popitem(last=False)

    headers = {"Vary": "Accept-Encoding"}
    if "gzip" in request.headers.get("accept-encoding", "").lower():
        return Response(gz, media_type="application/json",
                        headers={**headers, "Content-Encoding": "gzip"})
    return Response(gzip.decompress(gz), media_type="application/json", headers=headers)
