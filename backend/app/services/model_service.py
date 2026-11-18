"""
Model Service — Real GNN Inference for Link Prediction
-------------------------------------------------------

Singleton service that:
1. Scans data/experiments/ for available model checkpoints
2. Loads a selected model + graph data on demand
3. Pre-computes node embeddings (encode once, decode per query)
4. Provides predict_relation() and predict_links()

Supports both centralized (gnn_*/) and federated (federated_*/) checkpoints.
Falls back gracefully if no model is loaded or a node isn't in the graph.
"""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from functools import wraps
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# torch, numpy, and torch.nn.functional are NOT imported at module level.
# Importing torch loads the full PyTorch library (~3-5 GB on Apple Silicon)
# even when no model is being used.  Instead they are imported lazily inside
# load_model() and the predict methods, which are only called when the user
# explicitly loads a GNN model via POST /api/v1/predict/load.

logger = logging.getLogger(__name__)


def _lazy_no_grad(fn):
    """
    Drop-in replacement for @torch.no_grad() that defers the torch import
    until the decorated function is actually called.  Prevents torch from
    being loaded at class-definition time just because of the decorator.
    """
    @wraps(fn)
    def wrapper(*args, **kwargs):
        import torch
        with torch.no_grad():
            return fn(*args, **kwargs)
    return wrapper


# =============================================================================
# Singleton
# =============================================================================

_instance: Optional["ModelService"] = None


def get_model_service() -> "ModelService":
    global _instance
    if _instance is None:
        _instance = ModelService()
    return _instance


def peek_model_status() -> str:
    """
    Return ML model status WITHOUT creating the ModelService singleton or
    importing torch.  Call this from health-check and pipeline-stats endpoints
    so PyTorch is never loaded just because someone opened the dashboard.

    Returns "loaded" if a model is currently loaded, "not_loaded" otherwise.
    """
    if _instance is not None and _instance.is_loaded:
        return "loaded"
    return "not_loaded"


# =============================================================================
# Winners manifest (shared with results_routes)
# =============================================================================
# When data/experiments/_winners.json exists, the dashboard surfaces ONLY the
# explicit winners declared in final_results.md. The same file drives this
# service so the Graph Explorer dropdown lists the same checkpoints.

def _load_winners_manifest(experiments_dir: Path) -> Dict[str, str]:
    """Load _winners.json from data/experiments/.

    Format:
        {
            "R-GCN": "gnn_rgcn_20260508/results_20260508_235823.json",
            "Fed R-GCN (FedProx)": "federated_rgcn_20260509/results_20260509_182619.json",
            ...
        }

    Keys are display names (must match _display_name() output in
    results_routes.py). Values are paths relative to experiments_dir.
    Underscore-prefixed keys are ignored (allowing inline comments).
    Returns {} if the file is absent or malformed — callers should fall back
    to the auto-pick scan in that case.
    """
    manifest_path = experiments_dir / "_winners.json"
    if not manifest_path.exists():
        return {}
    try:
        with open(manifest_path) as f:
            raw = json.load(f)
        return {
            k: v
            for k, v in raw.items()
            if not k.startswith("_") and isinstance(v, str)
        }
    except Exception:
        return {}


def _checkpoint_for_result(result_path: Path) -> Optional[Path]:
    """Derive the .pt checkpoint filename matching a results JSON.

    Centralized GNN runs save  model_<TS>.pt  next to  results_<TS>.json.
    Federated runs save        global_model_<TS>.pt.

    The two prefixes are tried in directory-appropriate order, then the
    other as a fallback in case naming conventions diverge in older runs.
    Returns the first existing path, or None if neither variant is on disk.
    """
    run_dir = result_path.parent
    ts_part = result_path.stem.replace("results_", "", 1)
    is_fed = run_dir.name.lower().startswith("federated_")
    primary = "global_model" if is_fed else "model"
    secondary = "model" if is_fed else "global_model"
    for prefix in (primary, secondary):
        candidate = run_dir / f"{prefix}_{ts_part}.pt"
        if candidate.exists():
            return candidate
    return None


# =============================================================================
# Model Service
# =============================================================================

class ModelService:
    """
    Manages GNN model loading and inference.

    Lifecycle:
        svc = get_model_service()
        models = svc.scan_models()          # list available checkpoints
        svc.load_model("gnn_rgcn_20260310") # load a specific model
        result = svc.predict_relation(src_type, src_value, dst_type, dst_value)
    """

    def __init__(self):
        self._loaded_run: Optional[str] = None
        self._model = None
        self._embeddings: Optional[torch.Tensor] = None  # cached z = encode(x, ei, et)
        self._graph_data: Optional[Dict] = None
        self._label_mappings: Optional[Dict] = None
        self._ef_structs: Optional[Dict] = None  # edge feature structures
        self._num_edge_features: int = 0
        self._model_info: Optional[Dict] = None
        self._available_models: Optional[List[Dict]] = None

        # ── Concurrency guard ────────────────────────────────────────
        # Prevents two simultaneous load_model() calls (e.g. startup
        # autoload racing with a manual API request) from double-reading
        # the large CSV files and spiking memory.
        import asyncio
        self._load_lock: asyncio.Lock = asyncio.Lock()

        # ── Graph feature cache (survives model switches) ────────────
        # Caches the built feature tensors so switching between
        # R-GCN / GraphSAGE / GAT skips CSV parsing + feature build.
        # Raw DataFrames are NOT cached — they're freed after build.
        self._cached_features: Optional[Dict] = None
        self._cached_feature_key: Optional[tuple] = None  # (use_kv, use_value, max_nodes)

        # ── Local-dev subsampling ────────────────────────────────────
        # Set CTI_MAX_NODES=500000 (or any int) to subsample for local dev.
        # Unset = use the GNN graph cache (data/ml/gnn_graph_n<N>.pt, the
        # graph the models were trained on) when exactly one exists.
        # CTI_MAX_NODES=0 = full graph from the CSVs (30-60 GB of RAM).
        import os
        env_max = os.environ.get("CTI_MAX_NODES")
        self._max_nodes = int(env_max) if env_max else 0
        # Website mode (GRAPH_BACKEND=local): the model must run on the same
        # graph the site shows — the GNN training graph cache — never the
        # full CSVs (30-60 GB of RAM, and not present on a web server).
        from app.services.graph_service import graph_backend
        self._site_mode = graph_backend() == "local"
        if self._site_mode and not self._max_nodes:
            from app.services.local_graph_service import site_graph_max_nodes
            self._max_nodes = site_graph_max_nodes()
            logger.info("Website mode: using the %d-node GNN graph cache", self._max_nodes)
        elif env_max is None:
            from cti_pipeline.config import get_config as _get_config
            caches = sorted((_get_config().paths.data_dir / "ml").glob("gnn_graph_n*.pt"))
            if len(caches) == 1:
                self._max_nodes = int(caches[0].stem.split("_n", 1)[1])
                logger.info("Using the %d-node GNN graph cache (%s); set CTI_MAX_NODES=0 "
                            "for the full graph", self._max_nodes, caches[0].name)
            else:
                logger.warning("CTI_MAX_NODES not set and %d graph caches found: loading a "
                               "model will read the FULL graph from CSVs", len(caches))
        elif self._max_nodes:
            logger.info("Local dev mode: subsampling to %d nodes (CTI_MAX_NODES)", self._max_nodes)

        # Paths
        from cti_pipeline.config import get_config
        cfg = get_config()
        self._data_dir = cfg.paths.unified_dir
        self._experiments_dir = cfg.paths.data_dir / "experiments"

    # ─────────────────────────────────────────────────────────────────────
    # Scan available models
    # ─────────────────────────────────────────────────────────────────────

    def scan_models(self, force: bool = False) -> List[Dict]:
        """
        Scan data/experiments/ for available model checkpoints.

        If data/experiments/_winners.json exists, the dropdown surfaces ONLY
        the runs it declares — one entry per manifest line, even if two share
        a directory (e.g. Fed R-GCN FedAvg and FedProx in the same dated
        federated_rgcn_<date>/ folder). Without a manifest, falls back to the
        legacy per-directory scan that picks the lex-last .pt and latest
        results JSON.

        Returns list of:
            {
                "run":             unique identifier (display_name when
                                   manifest is active, else directory name),
                "run_dir":         directory name where the .pt lives,
                "model_type":      "rgcn" | "graphsage" | "gat",
                "group":           "gnn" | "federated",
                "display_name":    "R-GCN", "Fed R-GCN (FedProx)", ...,
                "checkpoint_file": "model_20260310_143000.pt",
                "results_file":    "results_20260310_143000.json",
                "is_loaded":       bool,
                "metrics":         { "rel_acc": 0.71, "joint_acc": 0.68, ... },
                "from_manifest":   bool
            }
        """
        if self._available_models is not None and not force:
            for m in self._available_models:
                m["is_loaded"] = m["run"] == self._loaded_run
            return self._available_models

        if not self._experiments_dir.exists():
            self._available_models = []
            return self._available_models

        manifest = _load_winners_manifest(self._experiments_dir)
        if manifest:
            models = self._scan_models_via_manifest(manifest)
        else:
            models = self._scan_models_legacy()

        self._available_models = models
        return models

    def _scan_models_via_manifest(self, manifest: Dict[str, str]) -> List[Dict]:
        """Build dropdown entries from explicit manifest lines.

        Skips manifest entries whose result file or .pt checkpoint isn't on
        disk, and skips baseline / deep-learning entries (no GNN checkpoint
        to load — those are scored via the schema fallback in predict).
        """
        DISPLAY_NAMES = {"rgcn": "R-GCN", "gat": "GAT", "graphsage": "GraphSAGE"}
        models: List[Dict] = []

        for display_name, rel_path in manifest.items():
            result_path = self._experiments_dir / rel_path
            if not result_path.exists():
                logger.warning(
                    "[scan_models] manifest references missing file: %s -> %s",
                    display_name, rel_path,
                )
                continue

            run_dir = result_path.parent
            dirname = run_dir.name.lower()
            # Only GNN-family runs have a .pt to load; baseline/DL skip.
            if not (dirname.startswith("gnn_") or dirname.startswith("federated_")):
                continue

            checkpoint = _checkpoint_for_result(result_path)
            if checkpoint is None:
                logger.warning(
                    "[scan_models] no matching .pt for %s in %s",
                    result_path.name, run_dir,
                )
                continue

            try:
                with open(result_path) as f:
                    results_data = json.load(f)
            except Exception as e:
                logger.warning("[scan_models] could not read %s: %s", result_path, e)
                continue

            model_type = (results_data.get("model") or "").lower()
            if not model_type:
                for mt in ("rgcn", "graphsage", "gat"):
                    if mt in dirname:
                        model_type = mt
                        break

            group = "federated" if dirname.startswith("federated_") else "gnn"
            strategy = results_data.get("strategy", "")

            test_m = results_data.get("test_metrics") or results_data.get("metrics") or {}
            rt = test_m.get("relation_type", {})
            metrics = {
                "rel_acc":   round(rt.get("accuracy", 0) * 100, 2) if rt.get("accuracy") else None,
                "macro_f1":  round(rt.get("macro_f1", 0) * 100, 2) if rt.get("macro_f1") else None,
                "joint_acc": round(test_m.get("joint_accuracy", 0) * 100, 2) if test_m.get("joint_accuracy") else None,
            }

            # Use display_name as the unique 'run' identifier so two manifest
            # entries that share a directory (e.g. FedAvg and FedProx in
            # federated_rgcn_20260509/) each get their own dropdown row.
            models.append({
                "run":             display_name,
                "run_dir":         run_dir.name,
                "model_type":      model_type,
                "group":           group,
                "strategy":        strategy,
                "display_name":    display_name,
                "checkpoint_file": checkpoint.name,
                "results_file":    result_path.name,
                "is_loaded":       display_name == self._loaded_run,
                "metrics":         metrics,
                "from_manifest":   True,
            })

        # Sort to match the dashboard's preferred order: GNN before federated,
        # then by display name within each group.
        models.sort(key=lambda m: (m["group"] != "gnn", m["display_name"]))
        return models

    def _scan_models_legacy(self) -> List[Dict]:
        """Original per-directory scan: lex-last .pt + latest results JSON."""
        DISPLAY_NAMES = {
            "rgcn": "R-GCN", "gat": "GAT", "graphsage": "GraphSAGE",
        }
        models: List[Dict] = []

        for run_dir in sorted(self._experiments_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            dirname = run_dir.name.lower()

            pt_files = sorted(run_dir.glob("global_model_*.pt")) + \
                       sorted(run_dir.glob("model_*.pt"))
            if not pt_files:
                continue

            result_files = sorted(run_dir.glob("results_*.json"), reverse=True)
            results_data = None
            for rf in result_files:
                try:
                    with open(rf) as f:
                        results_data = json.load(f)
                    break
                except Exception:
                    continue

            if results_data is None:
                continue

            model_type = results_data.get("model", "")
            if not model_type:
                for mt in ["rgcn", "graphsage", "gat"]:
                    if mt in dirname:
                        model_type = mt
                        break

            group = "federated" if dirname.startswith("federated_") else "gnn"
            strategy = results_data.get("strategy", "")

            display_name = DISPLAY_NAMES.get(model_type.lower(), model_type)
            if group == "federated":
                strat_label = {"fedavg": "FedAvg", "fedprox": "FedProx"}.get(
                    strategy.lower(), strategy or "FedAvg"
                )
                display_name = f"Fed {display_name} ({strat_label})"

            test_m = results_data.get("test_metrics") or results_data.get("metrics") or {}
            rt = test_m.get("relation_type", {})
            metrics = {
                "rel_acc": round(rt.get("accuracy", 0) * 100, 2) if rt.get("accuracy") else None,
                "macro_f1": round(rt.get("macro_f1", 0) * 100, 2) if rt.get("macro_f1") else None,
                "joint_acc": round(test_m.get("joint_accuracy", 0) * 100, 2) if test_m.get("joint_accuracy") else None,
            }

            models.append({
                "run":             run_dir.name,
                "run_dir":         run_dir.name,
                "model_type":      model_type.lower(),
                "group":           group,
                "strategy":        strategy,
                "display_name":    display_name,
                "checkpoint_file": pt_files[-1].name,
                "results_file":    result_files[0].name if result_files else None,
                "is_loaded":       run_dir.name == self._loaded_run,
                "metrics":         metrics,
                "from_manifest":   False,
            })

        return models

    # ─────────────────────────────────────────────────────────────────────
    # Load model
    # ─────────────────────────────────────────────────────────────────────

    def load_model(self, run_name: str) -> Dict:
        """
        Load a model checkpoint and precompute node embeddings.

        This is the expensive operation (~30s–2min on CPU for 565K nodes).
        After this, predict_relation() and predict_links() are fast.

        Returns summary dict with model info and timing.

        Note: this method is intentionally synchronous.  The asyncio lock
        is acquired by the async wrapper ``load_model_async`` so that
        concurrent calls (startup autoload vs manual API request) don't
        double-load the large CSV files.
        """
        # ── Skip reload if same model is already loaded ──────────────
        if self._loaded_run == run_name and self.is_loaded:
            logger.info("Model '%s' already loaded — skipping reload", run_name)
            return self._model_info

        # Lazy imports — torch is only loaded when a model is actually being
        # loaded, not at backend startup or on health checks.
        import numpy as np
        import torch
        import torch.nn.functional as F

        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

        from ml.models.shared import (
            LinkPredictionModel, NUM_EDGE_FEATURES,
            build_value_pattern_features,
            build_edge_feature_structures,
        )
        from ml.models.GNN.data import (
            load_data, build_features, add_degree_features, load_graph_cache,
        )

        run_dir = self._experiments_dir / run_name
        checkpoint_path: Optional[Path] = None
        result_path: Optional[Path] = None
        results_data: Optional[Dict] = None

        # ── Manifest-aware resolution ───────────────────────────────────
        # When data/experiments/_winners.json is active, run_name will be a
        # display name like "Fed R-GCN (FedProx)" rather than a directory.
        # The manifest pins the exact result file, and the matching .pt is
        # derived from its timestamp. This bypasses the lex-last fallback
        # that would otherwise load a later (worse) run that happens to
        # share a directory.
        manifest = _load_winners_manifest(self._experiments_dir)
        manifest_rel = manifest.get(run_name) if manifest else None
        if manifest_rel:
            candidate = self._experiments_dir / manifest_rel
            if candidate.exists():
                result_path = candidate
                run_dir = candidate.parent
                cp = _checkpoint_for_result(candidate)
                if cp is None:
                    raise FileNotFoundError(
                        f"Manifest entry '{run_name}' has no matching .pt for "
                        f"{candidate.name} in {run_dir}"
                    )
                checkpoint_path = cp

        # ── Legacy resolution (no manifest hit) ─────────────────────────
        if checkpoint_path is None:
            if not run_dir.exists():
                raise FileNotFoundError(f"Run directory not found: {run_dir}")
            pt_files = sorted(run_dir.glob("global_model_*.pt")) + \
                       sorted(run_dir.glob("model_*.pt"))
            if not pt_files:
                raise FileNotFoundError(f"No model checkpoint in {run_dir}")
            checkpoint_path = pt_files[-1]

            result_files = sorted(run_dir.glob("results_*.json"), reverse=True)
            for rf in result_files:
                try:
                    with open(rf) as f:
                        results_data = json.load(f)
                    result_path = rf
                    break
                except Exception:
                    continue
        else:
            try:
                with open(result_path) as f:
                    results_data = json.load(f)
            except Exception as e:
                raise FileNotFoundError(
                    f"Could not read manifest result file {result_path}: {e}"
                )

        logger.info(
            "Resolved '%s' → checkpoint=%s, results=%s",
            run_name, checkpoint_path.name,
            result_path.name if result_path else "(none)",
        )

        t_start = time.perf_counter()
        logger.info("Loading model from %s...", run_dir)

        # ── Load checkpoint ──────────────────────────────────────────────
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model_type = checkpoint.get("model_type", "")
        model_kwargs = checkpoint.get("model_kwargs")
        label_mappings = checkpoint.get("label_mappings", {})

        # Centralized checkpoints don't save model_kwargs directly —
        # reconstruct from results config
        if model_kwargs is None and results_data:
            cfg = results_data.get("config", {})
            data_info = results_data.get("data", {})
            model_kwargs = {
                "model_type": model_type or cfg.get("model_type", "rgcn"),
                "in_channels": cfg.get("input_dim", 44),
                "hidden_channels": cfg.get("hidden_dim", 256),
                "num_relations": data_info.get("num_relations", 9),
                "num_type_pairs": data_info.get("num_type_pairs", 22),
                "num_relation_types": data_info.get("num_relation_types",
                                                    label_mappings.get("num_relations", 9)),
                "num_layers": cfg.get("num_layers", 3),
                "dropout": cfg.get("dropout", 0.3),
                "num_bases": cfg.get("num_bases", 8),
                "predictor_hidden": cfg.get("predictor_hidden", 512),
                "num_edge_features": NUM_EDGE_FEATURES,
            }
            if not label_mappings and results_data.get("label_mappings"):
                label_mappings = results_data["label_mappings"]

        # num_edge_features / num_node_types are solved from the checkpoint's
        # predictor weights further down (see "Solve predictor input").

        if not model_type:
            model_type = model_kwargs.get("model_type", "rgcn")

        # Federated status from the actual directory the .pt lives in,
        # not run_name (which may be a manifest display name like
        # "Fed R-GCN (FedProx)" rather than a directory).
        is_federated = run_dir.name.lower().startswith("federated_")
        group = "federated" if is_federated else "gnn"

        # ── Load graph data ────────────────────────────────────────────
        cfg = results_data.get("config", {}) if results_data else {}
        use_kv = cfg.get("use_kv_features", False)
        use_value = cfg.get("use_value_features", True)
        add_degree = cfg.get("add_degree_features", True)
        # In local-dev mode skip node_sources.csv (939 MB) — 4 source-flag
        # features are zero-padded, acceptable for local inference.
        use_sources = (self._max_nodes == 0)
        feature_key = (use_kv, use_value, use_sources, self._max_nodes)

        # Reuse cached features if config hasn't changed
        if self._cached_features is not None and self._cached_feature_key == feature_key:
            logger.info("Reusing cached features (skipping CSV load + feature build)")
        else:
            # Clear stale cache first to avoid old + new tensors in RAM at once.
            if self._cached_features is not None:
                logger.info("Feature config changed (%s → %s) — releasing stale cache",
                            self._cached_feature_key, feature_key)
                self._cached_features = None
                self._cached_feature_key = None
                import gc; gc.collect()

            max_n = self._max_nodes or 0

            # ── Try the pre-built graph cache first ─────────────────────
            # create_gnn_dataset.py writes gnn_graph_n<N>.pt which contains
            # all tensors (x, edge_index, edge_type, label_mappings …) ready
            # to use — loading it takes ~1 s vs minutes for the CSV path.
            cached = load_graph_cache(max_n, seed=42)
            if cached is not None:
                logger.info(
                    "✓ Loaded from gnn_graph cache (%d nodes, %d edges) — "
                    "skipped all CSV reading",
                    cached.get("num_nodes", 0),
                    cached.get("edge_index", [[]])[0].__len__() if "edge_index" in cached else 0,
                )
                self._cached_features = cached
                self._cached_feature_key = feature_key
            else:
                if self._site_mode:
                    raise RuntimeError(
                        f"Website mode: graph cache gnn_graph_n{max_n}.pt not found in "
                        f"data/ml/. Refusing to build the graph from the full CSVs."
                    )
                # ── Fallback: read CSVs → build features ─────────────────
                logger.info(
                    "Graph cache not found — loading CSVs from %s "
                    "(max_nodes=%d, use_kv=%s, use_sources=%s). "
                    "Run create_gnn_dataset.py to build the cache for faster loads.",
                    self._data_dir, max_n, use_kv, use_sources,
                )
                nodes_df, edges_df, kv_df, sources_df = load_data(
                    self._data_dir, max_nodes=max_n,
                    use_kv=use_kv, use_sources=use_sources,
                )
                logger.info("Building features (use_kv=%s, use_value=%s, max_nodes=%d)...",
                             use_kv, use_value, max_n)
                self._cached_features = build_features(
                    nodes_df, edges_df, kv_df, sources_df,
                    max_nodes=0,  # already subsampled in load_data
                    use_kv_features=use_kv,
                    use_value_features=use_value,
                )
                self._cached_feature_key = feature_key

                del nodes_df, edges_df, kv_df, sources_df
                self._cached_features.pop("nodes_df", None)
                self._cached_features.pop("edges_df", None)
                import gc; gc.collect()
                logger.info("Freed raw DataFrames from memory")

        # Clone tensors so model-specific adjustments don't mutate cache
        import copy
        data = {k: (v.clone() if isinstance(v, torch.Tensor) else copy.copy(v))
                for k, v in self._cached_features.items()}

        # Federated pipeline EXCLUDES node-type one-hot but centralized INCLUDES it.
        # build_features always includes it. Check if we need to strip it.
        expected_in = model_kwargs.get("in_channels", 0)
        actual_in = data["x"].shape[1]

        if add_degree:
            # Add degree features using all edges as "training" edges
            # (at inference time we use the full graph for message passing)
            data["x"] = add_degree_features(
                data["x"], data["edge_index"], data["num_nodes"]
            )
            actual_in = data["x"].shape[1]

        # If dimensions still don't match, the federated model was trained
        # WITHOUT type_onehot. Strip the first num_node_types columns.
        if actual_in != expected_in:
            num_node_types = len(data["node_types"])
            if actual_in - num_node_types == expected_in:
                logger.info("Stripping node-type one-hot (%d dims) to match federated model",
                            num_node_types)
                data["x"] = data["x"][:, num_node_types:]
                actual_in = data["x"].shape[1]

        if actual_in != expected_in:
            logger.warning(
                "Feature dim mismatch: model expects %d, got %d. "
                "Padding/truncating to match.", expected_in, actual_in
            )
            if actual_in < expected_in:
                pad = torch.zeros(data["x"].shape[0], expected_in - actual_in)
                data["x"] = torch.cat([data["x"], pad], dim=1)
            else:
                data["x"] = data["x"][:, :expected_in]

        # ── Auto-detect hyperparameters from checkpoint ───────────────────
        state = checkpoint.get("model_state_dict", {})

        # Detect num_bases from R-GCN encoder weights: shape [num_bases, *, *]
        rgcn_key = "encoder.convs.0.weight"
        if rgcn_key in state:
            ckpt_num_bases = state[rgcn_key].shape[0]
            if ckpt_num_bases != model_kwargs.get("num_bases", 4):
                logger.info("[AutoLoad] Adjusting num_bases: %d → %d (from checkpoint)",
                            model_kwargs.get("num_bases", 4), ckpt_num_bases)
                model_kwargs["num_bases"] = ckpt_num_bases

        # Detect GAT attention heads: att_src shape [1, heads, channels].
        # Results configs don't record heads, so the weights are the source.
        gat_key = "encoder.convs.0.att_src"
        if gat_key in state:
            ckpt_heads = state[gat_key].shape[1]
            if ckpt_heads != model_kwargs.get("gat_heads", 4):
                logger.info("[AutoLoad] Adjusting gat_heads: %d → %d (from checkpoint)",
                            model_kwargs.get("gat_heads", 4), ckpt_heads)
                model_kwargs["gat_heads"] = ckpt_heads

        # Detect predictor_hidden from first predictor layer: shape [predictor_hidden, *]
        predictor_key = "predictor.shared.0.weight"
        if predictor_key in state:
            ckpt_predictor_hidden = state[predictor_key].shape[0]
            if ckpt_predictor_hidden != model_kwargs.get("predictor_hidden", 512):
                logger.info("[AutoLoad] Adjusting predictor_hidden: %d → %d (from checkpoint)",
                            model_kwargs.get("predictor_hidden", 512), ckpt_predictor_hidden)
                model_kwargs["predictor_hidden"] = ckpt_predictor_hidden

            # ── Solve predictor input ─────────────────────────────────────
            # LinkPredictionModel's predictor input is
            #     4*hidden + num_edge_features + 2*max(0, in_channels - num_node_types)
            # (the last term: per-endpoint node features after the type
            # one-hot; 0 for checkpoints from before those were added).
            # Centralized checkpoints don't store these settings, so pick the
            # combination that reproduces the saved weight shape exactly.
            ckpt_rest = state[predictor_key].shape[1] - model_kwargs.get("hidden_channels", 256) * 4
            in_ch = model_kwargs["in_channels"]
            ef_options = list(dict.fromkeys([model_kwargs.get("num_edge_features", 0), NUM_EDGE_FEATURES, 0]))
            nt_options = list(dict.fromkeys([len(data["node_types"]), in_ch]))
            match = next(((ef, nt) for ef in ef_options for nt in nt_options
                          if ef + 2 * max(0, in_ch - nt) == ckpt_rest), None)
            if match is None:
                raise RuntimeError(
                    f"Checkpoint predictor input {state[predictor_key].shape[1]} does not match "
                    f"any known feature layout (in_channels={in_ch}, node_types={len(data['node_types'])})"
                )
            logger.info("[AutoLoad] Predictor input: num_edge_features=%d, num_node_types=%d (from checkpoint)",
                        *match)
            model_kwargs["num_edge_features"], model_kwargs["num_node_types"] = match

        # ── Create model and load weights ────────────────────────────────
        model = LinkPredictionModel(**model_kwargs)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        # ── Clamp edge_type to valid range ───────────────────────────────
        # Current data may have more relation types than the checkpoint was
        # trained with.  Mask out unknown edge types to avoid index OOB.
        max_rel = model_kwargs.get("num_relations", 9)
        if data["edge_type"].max().item() >= max_rel:
            valid_mask = data["edge_type"] < max_rel
            n_dropped = int((~valid_mask).sum().item())
            logger.warning("[AutoLoad] Dropping %d edges with unknown relation type "
                           "(edge_type >= %d)", n_dropped, max_rel)
            data["edge_index"] = data["edge_index"][:, valid_mask]
            data["edge_type"] = data["edge_type"][valid_mask]

        # ── Encode: compute node embeddings (the expensive step) ─────────
        logger.info("Computing node embeddings (encode)...")
        t_encode = time.perf_counter()
        with torch.no_grad():
            z = model.encode(
                data["x"],
                data["edge_index"],
                data["edge_type"],
            )
        encode_time = time.perf_counter() - t_encode
        logger.info("Encode complete: %.1fs for %d nodes", encode_time, data["num_nodes"])

        # ── Build edge feature structures ────────────────────────────────
        # Same inputs as training (train.py / create_gnn_dataset.py): node types
        # and values feed type_pair_density and value_substring.
        node_sources = data.get("node_sources", {})
        node_types_arr = data.get("node_type_indices")
        if isinstance(node_types_arr, torch.Tensor):
            node_types_arr = node_types_arr.numpy()
        node_values = {idx: val for val, entries in data.get("value_lookup", {}).items()
                       for idx, _ in entries}
        ef_structs = build_edge_feature_structures(
            data["edge_index"], node_sources, data["num_nodes"],
            node_types=node_types_arr, node_values=node_values or None,
        )

        # ── Store everything ─────────────────────────────────────────────
        self._model = model
        self._embeddings = z
        self._graph_data = data
        self._label_mappings = label_mappings
        self._ef_structs = ef_structs
        self._num_edge_features = model_kwargs.get("num_edge_features", 0)
        self._loaded_run = run_name
        self._model_info = {
            "run": run_name,
            "model_type": model_type,
            "group": group,
            "display_name": self._make_display_name(model_type, group,
                                                     results_data.get("strategy", "")),
            "num_nodes": data["num_nodes"],
            "num_edges": data["edge_index"].shape[1],
            "in_channels": model_kwargs["in_channels"],
            "hidden_channels": model_kwargs.get("hidden_channels", 256),
            "num_parameters": sum(p.numel() for p in model.parameters()),
            "encode_time_seconds": round(encode_time, 2),
            "total_load_time_seconds": round(time.perf_counter() - t_start, 2),
        }

        # Update available models list
        if self._available_models:
            for m in self._available_models:
                m["is_loaded"] = m["run"] == run_name

        logger.info("Model ready: %s (%s)", run_name, model_type)
        return self._model_info

    async def load_model_async(self, run_name: str) -> Dict:
        """Async wrapper around load_model that serialises concurrent calls.

        Uses an asyncio.Lock so that the startup autoload and a simultaneous
        manual API request can't both enter the CSV-loading path at the same
        time, which would double memory usage during the most expensive phase.
        """
        async with self._load_lock:
            # Re-check inside the lock: if a previous waiter already loaded
            # the same model, there's nothing to do.
            if self._loaded_run == run_name and self.is_loaded:
                logger.info("Model '%s' already loaded by concurrent caller — skipping", run_name)
                return self._model_info

            import asyncio
            # load_model is synchronous and CPU-bound; run in a thread so we
            # don't block the event loop while reading hundreds of MB of CSVs.
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, self.load_model, run_name)

    # ─────────────────────────────────────────────────────────────────────
    # Status
    # ─────────────────────────────────────────────────────────────────────

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._embeddings is not None

    @property
    def loaded_model_info(self) -> Optional[Dict]:
        return self._model_info

    def unload(self, clear_cache: bool = False):
        """Free model memory. Feature cache is preserved by default for fast reloads."""
        self._model = None
        self._embeddings = None
        self._graph_data = None
        self._label_mappings = None
        self._ef_structs = None
        self._loaded_run = None
        self._model_info = None
        if clear_cache:
            self._cached_features = None
            self._cached_feature_key = None
        if self._available_models:
            for m in self._available_models:
                m["is_loaded"] = False
        import gc; gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        logger.info("Model unloaded%s", " (cache cleared)" if clear_cache else "")

    # ─────────────────────────────────────────────────────────────────────
    # Predict relation between two nodes
    # ─────────────────────────────────────────────────────────────────────

    @_lazy_no_grad
    def predict_relation(
        self,
        src_type: str, src_value: str,
        dst_type: str, dst_value: str,
    ) -> Optional[Dict]:
        """
        Predict the relation between two nodes using the loaded GNN model.

        Returns None if model not loaded or nodes not found in graph.
        Returns dict matching the frontend RelationResponse schema when
        successful.
        """
        if not self.is_loaded:
            return None

        import torch
        import torch.nn.functional as F
        from ml.models.shared import compute_edge_features

        data = self._graph_data
        lm = self._label_mappings
        z = self._embeddings

        # Look up nodes by value (case-insensitive search)
        src_idx = self._find_node(src_value, src_type)
        dst_idx = self._find_node(dst_value, dst_type)

        if src_idx is None or dst_idx is None:
            return None  # fallback to rule-based

        # Build edge tensors for this pair
        src_t = torch.tensor([src_idx], dtype=torch.long)
        dst_t = torch.tensor([dst_idx], dtype=torch.long)

        # Compute edge features (only if model was trained with them)
        pair_ei = torch.stack([src_t, dst_t], dim=0)
        if self._num_edge_features > 0:
            edge_features = compute_edge_features(pair_ei, self._ef_structs)
        else:
            edge_features = None

        # Decode (x supplies the per-endpoint node features, as in training)
        tp_logits, rel_logits = self._model.decode(z, src_t, dst_t, edge_features,
                                                   x=self._graph_data["x"])
        tp_probs = F.softmax(tp_logits, dim=1)[0]
        rel_probs = F.softmax(rel_logits, dim=1)[0]

        # Get top predictions
        rel_topk = torch.topk(rel_probs, k=min(5, rel_probs.shape[0]))
        tp_top = tp_probs.argmax().item()

        idx_to_rel = lm.get("idx_to_relation", {})
        idx_to_tp = lm.get("idx_to_type_pair", {})

        predictions = []
        for i in range(rel_topk.indices.shape[0]):
            rel_idx = rel_topk.indices[i].item()
            conf = rel_topk.values[i].item()
            rel_name = idx_to_rel.get(rel_idx, idx_to_rel.get(str(rel_idx), f"class_{rel_idx}"))
            if conf < 0.01:
                continue
            predictions.append({
                "relation": rel_name,
                "confidence": round(conf * 100, 1),
                "reasoning": f"GNN model predicts {rel_name} with {conf*100:.1f}% confidence "
                             f"based on learned node embeddings and graph structure.",
            })

        if not predictions:
            return None

        top = predictions[0]
        tp_name = idx_to_tp.get(tp_top, idx_to_tp.get(str(tp_top), "unknown"))
        tp_conf = tp_probs[tp_top].item()

        info = self._model_info
        model_label = info["display_name"] if info else "GNN"

        summary = (
            f"{model_label} predicts '{src_value}' → '{dst_value}' "
            f"is most likely {top['relation']} ({top['confidence']}% confidence). "
            f"Type pair: {tp_name} ({tp_conf*100:.1f}%)."
        )

        return {
            "predictions": predictions,
            "summary": summary,
            "threat_context": (
                f"Prediction from {model_label} trained on the CTI knowledge graph "
                f"({info['num_nodes']:,} nodes, {info['num_edges']:,} edges). "
                f"Node embeddings capture structural patterns across "
                f"AlienVault OTX, MalwareBazaar, ThreatFox, and URLhaus."
            ),
            "model_note": (
                f"Real GNN inference ({model_label}, "
                f"{info['num_parameters']:,} parameters). "
                f"Encode: {info['encode_time_seconds']}s."
            ),
        }

    # ─────────────────────────────────────────────────────────────────────
    # Predict new links for a node
    # ─────────────────────────────────────────────────────────────────────

    @_lazy_no_grad
    def predict_links(
        self,
        node_id: str, node_type: str, node_value: str,
        top_k: int = 5,
    ) -> Optional[List[Dict]]:
        """
        Predict likely new edges for a given node.

        Samples random candidate targets, scores them with the model,
        and returns top-k predictions that are NOT existing edges.

        Returns None if model not loaded or node not found.
        """
        if not self.is_loaded:
            return None

        import numpy as np
        import torch
        import torch.nn.functional as F
        from ml.models.shared import compute_edge_features

        data = self._graph_data
        lm = self._label_mappings
        z = self._embeddings
        idx_to_node = data.get("idx_to_node", {})
        idx_to_rel = lm.get("idx_to_relation", {})

        src_idx = self._find_node(node_value, node_type)
        if src_idx is None:
            return None

        # Existing edges from this node
        ei = data["edge_index"]
        existing = set()
        mask_src = (ei[0] == src_idx)
        mask_dst = (ei[1] == src_idx)
        existing.update(ei[1][mask_src].tolist())
        existing.update(ei[0][mask_dst].tolist())

        # Sample random candidates (excluding existing neighbors and self)
        num_nodes = data["num_nodes"]
        num_candidates = min(top_k * 40, num_nodes)
        candidates = np.random.choice(num_nodes, size=num_candidates, replace=False)
        candidates = [c for c in candidates if c != src_idx and c not in existing]

        if not candidates:
            return None

        candidates = candidates[:top_k * 20]  # cap for speed

        # Score all candidates at once
        src_t = torch.full((len(candidates),), src_idx, dtype=torch.long)
        dst_t = torch.tensor(candidates, dtype=torch.long)

        pair_ei = torch.stack([src_t, dst_t], dim=0)
        if self._num_edge_features > 0:
            edge_features = compute_edge_features(pair_ei, self._ef_structs)
        else:
            edge_features = None

        tp_logits, rel_logits = self._model.decode(z, src_t, dst_t, edge_features,
                                                   x=self._graph_data["x"])
        rel_probs = F.softmax(rel_logits, dim=1)
        tp_probs = F.softmax(tp_logits, dim=1)

        rel_preds = rel_probs.argmax(dim=1)
        rel_confs = rel_probs.max(dim=1).values
        tp_confs = tp_probs.max(dim=1).values

        # Filter: exclude no_edge predictions, require reasonable confidence
        no_edge_idx = lm.get("relation_to_idx", {}).get("no_edge", -1)
        no_edge_tp_idx = lm.get("type_pair_to_idx", {}).get("no_edge", -1)

        combined_conf = (rel_confs + tp_confs) / 2

        valid_mask = (rel_preds != no_edge_idx) & (combined_conf > 0.3)
        valid_indices = valid_mask.nonzero(as_tuple=True)[0]

        if len(valid_indices) == 0:
            return None

        # Sort by combined confidence
        sorted_by_conf = valid_indices[combined_conf[valid_indices].argsort(descending=True)]
        top_indices = sorted_by_conf[:top_k]

        results = []
        for idx in top_indices:
            i = idx.item()
            dst_node_idx = candidates[i]
            dst_node_id = idx_to_node.get(dst_node_idx, f"node_{dst_node_idx}")
            rel_idx = rel_preds[i].item()
            rel_name = idx_to_rel.get(rel_idx, idx_to_rel.get(str(rel_idx), f"class_{rel_idx}"))

            results.append({
                "sourceId": node_id,
                "targetId": dst_node_id,
                "relation": rel_name,
                "confidence": round(rel_confs[i].item() * 100, 1),
                "reason": f"GNN predicts {rel_name} ({rel_confs[i].item()*100:.1f}% confidence) "
                          f"based on learned structural patterns.",
            })

        return results if results else None

    # ─────────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────────

    def _find_node(self, value: str, node_type: str = "") -> Optional[int]:
        """Find a node index by value (exact match on node_id or value column)."""
        if self._graph_data is None:
            return None

        node_to_idx = self._graph_data.get("node_to_idx", {})

        # Try direct node_id lookup
        if value in node_to_idx:
            return node_to_idx[value]

        # Try case-insensitive lookup on node_id
        value_lower = value.lower().strip()
        if value_lower in node_to_idx:
            return node_to_idx[value_lower]

        # Fast compact value-lookup dict (replaces full nodes_df scan)
        value_lookup = self._graph_data.get("value_lookup")
        if value_lookup is not None:
            candidates = value_lookup.get(value_lower)
            if candidates:
                if node_type:
                    nt_lower = node_type.lower()
                    typed = [idx for idx, ntype in candidates if ntype == nt_lower]
                    if typed:
                        return typed[0]
                return candidates[0][0]

        return None

    @staticmethod
    def _make_display_name(model_type: str, group: str, strategy: str) -> str:
        names = {"rgcn": "R-GCN", "gat": "GAT", "graphsage": "GraphSAGE"}
        name = names.get(model_type.lower(), model_type)
        if group == "federated":
            strat = {"fedavg": "FedAvg", "fedprox": "FedProx"}.get(
                strategy.lower(), strategy or "FedAvg"
            )
            name = f"Fed {name} ({strat})"
        return name
