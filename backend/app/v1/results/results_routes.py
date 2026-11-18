"""
Results API Routes

GET  /           → Returns all ML results (scans data/experiments/** directories)
POST /upload     → HPC pushes results here (needs HPC_RESULTS_TOKEN; disabled without it)
GET  /scan       → Re-scan experiment directories and rebuild the cache

Supports TWO experiment directory layouts:
  1. data/experiments/<group>_<model>_<date>/results_*.json   (per-model dirs)
  2. ml/results/<run_name>/<summary>_results.json             (legacy grouped)
"""

import hmac
import json
import math
import os
import time
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from .anova import compute_anova

router = APIRouter()


def _sanitize(obj):
    """Replace NaN/Infinity with None so JSON serialization doesn't crash."""
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    return obj

# ── Paths ────────────────────────────────────────────────────────────────────
_ROOT = Path(__file__).parent.parent.parent.parent          # backend/
RESULTS_FILE = _ROOT / "data" / "ml_results.json"           # canonical cache
EXPERIMENTS_DIR = _ROOT / "data" / "experiments"             # per-run experiment dirs
WINNERS_MANIFEST = EXPERIMENTS_DIR / "_winners.json"         # optional explicit winners
ML_RESULTS_DIR = _ROOT / "ml" / "results"                   # legacy grouped dirs

# ── Auth token for POST /upload — set HPC_RESULTS_TOKEN in backend/.env ─────
# Unset (the default) = the upload endpoint is switched off, so a public
# deployment can't be written to with a guessable built-in token.
HPC_TOKEN = os.getenv("HPC_RESULTS_TOKEN", "").strip()


# ── Model name mapping ──────────────────────────────────────────────────────

_MODEL_DISPLAY_NAMES = {
    "baseline_xgboost": "XGBoost",
    "baseline_random_forest": "Random Forest",
    "baseline_logistic_regression": "Logistic Regression",
    "dl_cnn": "CNN",     "cnn": "CNN",
    "dl_lstm": "LSTM",   "lstm": "LSTM",
    "dl_mlp": "MLP",     "mlp": "MLP",
    "gnn_rgcn": "R-GCN",         "rgcn": "R-GCN",
    "gnn_graphsage": "GraphSAGE", "graphsage": "GraphSAGE",
    "gnn_gat": "GAT",             "gat": "GAT",
}


def _display_name(raw_model: str, group: str, strategy: str = "") -> str:
    """Map raw model identifier to display name."""
    name = _MODEL_DISPLAY_NAMES.get(raw_model.lower(), raw_model)
    if group == "federated":
        strat_map = {"fedavg": "FedAvg", "fedprox": "FedProx"}
        strat_label = strat_map.get(strategy.lower(), strategy or "FedAvg")
        if not name.startswith("Fed "):
            name = f"Fed {name} ({strat_label})"
    return name


def _classify_dir(dirname: str) -> str:
    """Classify experiment directory into group by prefix."""
    d = dirname.lower()
    if d.startswith("federated_"):
        return "federated"
    if d.startswith("gnn_"):
        return "gnn"
    if d.startswith("dl_"):
        return "deep_learning"
    if d.startswith("baseline_"):
        return "baselines"
    if any(k in d for k in ["rgcn", "graphsage", "gat"]):
        return "federated" if "fed" in d else "gnn"
    if any(k in d for k in ["mlp", "cnn", "lstm"]):
        return "deep_learning"
    return "baselines"


def _ts_key(ts: str) -> str:
    """
    Normalize timestamps to a comparable string regardless of source format.

    Training scripts write timestamps in two incompatible formats:
      - federated: "2026-05-02T16:29:24" (datetime.isoformat)
      - baseline / deep_learning / GNN: "20260502_162924" (strftime compact)

    Lexicographic comparison breaks across formats because '-' (0x2D) sorts
    before '0' (0x30): "20260413_120000" > "2026-05-02T16:29:24" lex-wise,
    so an older compact-formatted run can win a max() comparison against a
    newer ISO-formatted one.

    Strip separators so both shapes collapse to "YYYYMMDDHHMMSS"-style and
    compare correctly. Also tolerates trailing fractional seconds, timezone
    suffixes, and missing values (empty input → empty key).
    """
    if not ts:
        return ""
    # Drop fractional seconds and TZ markers
    ts = ts.split(".")[0].split("+")[0].split("Z")[0]
    # Strip ISO separators so compact and ISO collapse to the same shape
    return ts.replace("-", "").replace(":", "").replace("T", "").replace("_", "")


# Canonical CM key prefixes — maps variant spellings to the standard key
_CM_KEY_ALIASES = {
    "rgcn": "r_gcn",
    "fed_rgcn": "fed_r_gcn",
    "fed_rgcn_fedprox": "fed_r_gcn_fedprox",
}


def _normalize_cm_key(key: str) -> str:
    """Normalize a confusion matrix key so variant spellings share one slot."""
    for alias, canonical in _CM_KEY_ALIASES.items():
        if key.startswith(alias + "_"):
            return canonical + key[len(alias):]
    return key


# ── Winners manifest ────────────────────────────────────────────────────────

def _load_winners_manifest() -> dict:
    """Load explicit winners manifest if present.

    Format (data/experiments/_winners.json):
        {
            "R-GCN": "gnn_rgcn_20260508/results_20260508_235823.json",
            "Fed R-GCN (FedProx)": "federated_rgcn_20260509/results_20260509_182619.json",
            ...
        }

    Keys must match the display name produced by _display_name(). Paths are
    relative to EXPERIMENTS_DIR. Underscore-prefixed keys (e.g. "_comment")
    are ignored, so the file can carry comments inline.

    When this file exists, the scanner surfaces ONLY the named runs in the
    model cards, per_relation_f1, and confusion_matrices — the dashboard
    cannot be silently overridden by a later debug or sweep run.
    """
    if not WINNERS_MANIFEST.exists():
        return {}
    try:
        with open(WINNERS_MANIFEST) as f:
            raw = json.load(f)
        return {
            k: v
            for k, v in raw.items()
            if not k.startswith("_") and isinstance(v, str)
        }
    except Exception:
        return {}


# ── Scanner ──────────────────────────────────────────────────────────────────

def _scan_experiments_dir() -> dict:
    """
    Walk data/experiments/** and ml/results/** and build a unified results
    payload for the frontend dashboard.
    """
    payload = {
        "status": "pending",
        "scanned_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "models": [],
        "baselines": [],
        "deep_learning": [],
        "gnn": [],
        "federated": [],
        "per_relation_f1": {},
        "confusion_matrices": {},
        "raw_runs": [],
    }

    any_results = False

    # ── Primary: data/experiments/ (per-model dirs) ──────────────────────
    if EXPERIMENTS_DIR.exists():
        for run_dir in sorted(EXPERIMENTS_DIR.iterdir(), reverse=True):
            if not run_dir.is_dir():
                continue
            found = _scan_experiment_dir(run_dir, payload)
            if found:
                any_results = True

    # ── Legacy fallback: ml/results/ (grouped format) ────────────────────
    if ML_RESULTS_DIR.exists():
        for run_dir in sorted(ML_RESULTS_DIR.iterdir(), reverse=True):
            if not run_dir.is_dir():
                continue
            found = _scan_legacy_dir(run_dir, payload)
            if found:
                any_results = True

    # ── Pick the winning entry per (group, display_name) ───────────────
    # If data/experiments/_winners.json exists, it is authoritative — only
    # the result files it names are surfaced. This is the recommended mode
    # for thesis-finalisation, because the dashboard mirrors the explicit
    # winners table in final_results.md and can't be quietly clobbered by
    # later debug or sweep runs.
    #
    # Without a manifest, fall back to best-by-joint-accuracy with latest
    # timestamp as the tiebreaker. This is more robust than the previous
    # latest-by-timestamp behaviour, which silently picked debug runs over
    # winning runs whenever the debug ran later.
    manifest = _load_winners_manifest()

    if manifest:
        # Normalise expected paths once so OS path separators don't matter.
        expected = {
            name: str(Path(rel)).replace("\\", "/")
            for name, rel in manifest.items()
        }
        missing = set(expected.keys())
        for key in ("baselines", "deep_learning", "gnn", "federated"):
            kept = []
            for e in payload[key]:
                want = expected.get(e["name"])
                if want and e.get("source_file") == want:
                    kept.append(e)
                    missing.discard(e["name"])
            payload[key] = kept
        if missing:
            payload["winners_manifest_missing"] = sorted(missing)
        payload["winners_manifest_active"] = True
    else:
        for key in ("baselines", "deep_learning", "gnn", "federated"):
            entries = payload[key]
            best = {}
            for e in entries:
                uid = e["name"]
                existing = best.get(uid)
                if existing is None:
                    best[uid] = e
                    continue
                e_joint = e.get("joint_acc") or 0
                ex_joint = existing.get("joint_acc") or 0
                if e_joint > ex_joint:
                    best[uid] = e
                elif e_joint == ex_joint:
                    # Tie-break on latest timestamp using _ts_key() to
                    # normalise ISO and compact formats consistently.
                    ts_norm = _ts_key(e.get("timestamp", ""))
                    ex_ts = _ts_key(existing.get("timestamp", ""))
                    if ts_norm > ex_ts:
                        best[uid] = e
            payload[key] = list(best.values())
        payload["winners_manifest_active"] = False

    # ── Rebuild per_relation_f1 and confusion_matrices from kept entries ─
    # Both were populated during the streaming scan and reflected whichever
    # run happened to be processed first/last, not the per-model winner.
    # Rebuild them from the surviving entries so heatmaps and CM panels
    # match the model-card numbers.
    payload["per_relation_f1"] = {}
    rebuilt_cms = {}
    for key in ("baselines", "deep_learning", "gnn", "federated"):
        for e in payload[key]:
            for rel, f1 in e.get("per_class_f1", {}).items():
                if rel == "no_edge":
                    continue
                payload["per_relation_f1"].setdefault(rel, {})[e["name"]] = f1
            for cm_key, cm_data in (e.get("_cms") or {}).items():
                rebuilt_cms[cm_key] = cm_data
    # Keep separate-file CMs that no winning entry overrode.
    for cm_key, cm_data in payload["confusion_matrices"].items():
        rebuilt_cms.setdefault(cm_key, cm_data)
    payload["confusion_matrices"] = rebuilt_cms

    payload["models"] = (
        payload["baselines"]
        + payload["deep_learning"]
        + payload["gnn"]
        + payload["federated"]
    )
    payload["status"] = "complete" if any_results else "pending"

    # ── Dataset summary: aggregate from first model with data info ────────
    ds = {"total_samples": None, "num_features": None, "num_classes": None}
    for m in payload["models"]:
        if ds["total_samples"] is None and m.get("train_samples"):
            ts = (m.get("train_samples") or 0) + (m.get("val_samples") or 0) + (m.get("test_samples") or 0)
            if ts > 0:
                ds["total_samples"] = ts
        if ds["num_features"] is None and m.get("num_features"):
            ds["num_features"] = m["num_features"]
        if ds["num_classes"] is None and m.get("num_classes"):
            ds["num_classes"] = m["num_classes"]
        if all(v is not None for v in ds.values()):
            break
    # Fallback: derive num_classes from per_relation_f1 keys + no_edge
    if ds["num_classes"] is None and payload["per_relation_f1"]:
        ds["num_classes"] = len(payload["per_relation_f1"]) + 1
    payload["dataset_summary"] = ds

    return payload


def _scan_experiment_dir(run_dir: Path, payload: dict) -> bool:
    """
    Scan a single data/experiments/<name>/ directory.
    Looks for results_*.json files (per-run format).
    Returns True if any results were found.
    """
    run_name = run_dir.name
    group = _classify_dir(run_name)
    run_info = {"run": run_name, "files": []}
    found = False

    result_files = sorted(run_dir.glob("results_*.json"), reverse=True)

    for result_file in result_files:
        run_info["files"].append(result_file.name)
        try:
            with open(result_file) as f:
                data = json.load(f)
        except Exception:
            continue

        # Metrics location: "metrics" (baseline/DL/GNN) or "test_metrics" (federated)
        # Prefer full_graph_test_metrics (fair comparison) over per-client test_metrics
        metrics = data.get("metrics") or data.get("full_graph_test_metrics") or data.get("test_metrics") or {}
        if not metrics:
            continue

        found = True
        rt = metrics.get("relation_type", {})
        tp = metrics.get("type_pair", {})

        raw_model = data.get("model", run_name)
        strategy = data.get("strategy", "")
        model_name = _display_name(raw_model, group, strategy)

        entry = {
            "name": model_name,
            "run": run_name,
            "task": data.get("task", ""),
            "timestamp": data.get("timestamp", ""),
            "group": group,
            # Track origin so the manifest filter can match exactly.
            "source_file": f"{run_name}/{result_file.name}",
        }

        # Data info
        data_info = data.get("data", {})
        entry["train_samples"] = data_info.get("train_samples")
        entry["val_samples"] = data_info.get("val_samples")
        entry["test_samples"] = data_info.get("test_samples")
        entry["num_features"] = data_info.get("num_features")
        entry["num_classes"] = data_info.get("num_classes")

        # ── relation_type metrics ────────────────────────────────────
        if rt:
            entry["rel_acc"] = round(rt.get("accuracy", 0) * 100, 2)
            entry["macro_f1"] = round(rt.get("macro_f1", 0) * 100, 2)
            entry["weighted_f1"] = round(rt.get("weighted_f1", 0) * 100, 2)
            entry["precision"] = round(rt.get("macro_precision", 0) * 100, 2)
            entry["recall"] = round(rt.get("macro_recall", 0) * 100, 2)
            entry["cohen_kappa"] = round(rt.get("cohen_kappa", 0) * 100, 2)
            entry["mcc"] = round(rt.get("mcc", 0) * 100, 2)
            entry["roc_auc"] = round(rt.get("roc_auc", 0) * 100, 2)
            entry["per_class_f1"] = {
                k: round(v * 100, 2)
                for k, v in rt.get("per_class_f1", {}).items()
            }

        # ── type_pair metrics ────────────────────────────────────────
        if tp:
            entry["type_pair_acc"] = round(tp.get("accuracy", 0) * 100, 2)
            entry["type_pair_macro_f1"] = round(tp.get("macro_f1", 0) * 100, 2)
            entry["type_pair_precision"] = round(tp.get("macro_precision", 0) * 100, 2)
            entry["type_pair_recall"] = round(tp.get("macro_recall", 0) * 100, 2)
            entry["type_pair_weighted_f1"] = round(tp.get("weighted_f1", 0) * 100, 2)
            entry["type_pair_kappa"] = round(tp.get("cohen_kappa", 0) * 100, 2)
            entry["type_pair_mcc"] = round(tp.get("mcc", 0) * 100, 2)

        # ── Link detection (TPR / TNR) ───────────────────────────────
        ld = metrics.get("link_detection", {})
        if ld:
            entry["link_detection"] = ld
        elif rt and isinstance(rt.get("confusion_matrix"), list):
            # Fallback: compute TPR/TNR from the relation_type confusion matrix.
            # TPR = recall on real edges (all classes except no_edge)
            # TNR = recall on no_edge class
            cm = rt["confusion_matrix"]
            classes = sorted(rt.get("per_class_f1", {}).keys())
            if "no_edge" in classes and len(classes) == len(cm):
                ne_idx = classes.index("no_edge")
                # TNR = correctly predicted no_edge / total actual no_edge
                ne_row = cm[ne_idx]
                ne_total = sum(ne_row)
                tnr = ne_row[ne_idx] / ne_total if ne_total > 0 else 0.0
                # TPR = correctly predicted real edges / total actual real edges
                tp_correct = sum(cm[i][i] for i in range(len(cm)) if i != ne_idx)
                tp_total = sum(sum(cm[i]) for i in range(len(cm)) if i != ne_idx)
                tpr = tp_correct / tp_total if tp_total > 0 else 0.0
                entry["link_detection"] = {
                    "true_positive_rate": round(tpr, 6),
                    "true_negative_rate": round(tnr, 6),
                    "derived_from": "confusion_matrix",
                }

        # ── Joint accuracy & threshold ───────────────────────────────
        entry["joint_acc"] = round(metrics.get("joint_accuracy", 0) * 100, 2)
        # Federated runs store validation in data["best_avg_joint_accuracy"] and
        # data["history"][-1]["avg_val_joint_accuracy"], not inside test_metrics.
        # Fall back through those paths so the dashboard card doesn't show 0.0%.
        val_joint = (
            metrics.get("val_joint_accuracy")
            or metrics.get("val_best_joint_accuracy")
            or data.get("best_avg_joint_accuracy")
        )
        if not val_joint:
            hist = data.get("history") or []
            if hist and isinstance(hist[-1], dict):
                val_joint = hist[-1].get("avg_val_joint_accuracy")
        entry["val_joint_acc"] = round((val_joint or 0) * 100, 2)
        tm = metrics.get("threshold_metrics", {})
        if tm:
            entry["threshold"] = tm.get("threshold")
            entry["pct_above_threshold"] = tm.get("pct_above_threshold")
            entry["joint_acc_above_threshold"] = round(
                tm.get("joint_accuracy_above_threshold", 0) * 100, 2
            )

        # ── Federated-specific ───────────────────────────────────────
        if group == "federated":
            entry["num_clients"] = data.get("num_clients")
            entry["rounds"] = data.get("num_rounds")
            entry["strategy"] = data.get("strategy", "FedAvg")

        # ── Training diagnostics ────────────────────────────────────
        td = data.get("training_diagnostics", {})
        if td:
            entry["training_diagnostics"] = td

        # ── Training history (DL per-epoch or Federated per-round) ──
        history = data.get("training_history") or data.get("history") or []
        if history:
            entry["training_history"] = history

        # ── Config / hyperparameters ────────────────────────────────
        cfg = data.get("config", {})
        if cfg:
            entry["config"] = cfg

        # ── Federated extras ────────────────────────────────────────
        if group == "federated":
            fm = data.get("fairness_metrics")
            if fm:
                entry["fairness_metrics"] = fm
            cm_fed = data.get("communication_metrics")
            if cm_fed:
                entry["communication_metrics"] = cm_fed

        payload[group].append(entry)

        # ── Per-relation F1 aggregation ──────────────────────────────
        for rel, f1 in entry.get("per_class_f1", {}).items():
            if rel == "no_edge":
                continue
            if rel not in payload["per_relation_f1"]:
                payload["per_relation_f1"][rel] = {}
            payload["per_relation_f1"][rel][model_name] = f1

        # ── Inline confusion matrices (GNN/federated embed these) ────
        # Convert raw 2D list + class labels into {classes, matrix} format
        # matching the separate *_confusion_matrix.json files.
        # Keys must match frontend's cmOrder/properNames exactly.
        _CM_KEY_MAP = {
            "XGBoost": "xgboost", "Random Forest": "random_forest",
            "Logistic Regression": "logistic_regression",
            "MLP": "mlp", "LSTM": "lstm", "CNN": "cnn",
            "R-GCN": "r_gcn", "GraphSAGE": "graphsage", "GAT": "gat",
            "Fed R-GCN (FedAvg)": "fed_r_gcn", "Fed R-GCN (FedProx)": "fed_r_gcn_fedprox",
            "Fed GraphSAGE (FedAvg)": "fed_graphsage", "Fed GraphSAGE (FedProx)": "fed_graphsage_fedprox",
            "Fed GAT (FedAvg)": "fed_gat", "Fed GAT (FedProx)": "fed_gat_fedprox",
        }
        cm_prefix = _CM_KEY_MAP.get(model_name, model_name.lower().replace(" ", "_").replace("-", "_"))
        rt_cm_key = _normalize_cm_key(f"{cm_prefix}_relation_type_confusion_matrix")
        entry_cms = {}
        if rt and isinstance(rt.get("confusion_matrix"), list):
            classes = sorted(rt.get("per_class_f1", {}).keys())
            cm_value = {
                "classes": classes,
                "matrix": rt["confusion_matrix"],
            }
            entry_cms[rt_cm_key] = cm_value
            payload["confusion_matrices"].setdefault(rt_cm_key, cm_value)
        tp_cm_key = _normalize_cm_key(f"{cm_prefix}_type_pair_confusion_matrix")
        if tp and isinstance(tp.get("confusion_matrix"), list):
            classes = sorted(tp.get("per_class_f1", {}).keys())
            cm_value = {
                "classes": classes,
                "matrix": tp["confusion_matrix"],
            }
            entry_cms[tp_cm_key] = cm_value
            payload["confusion_matrices"].setdefault(tp_cm_key, cm_value)
        # Stash on the entry so the post-dedupe rebuild can attribute each
        # CM to the chosen winning entry, not whichever file streamed in first.
        if entry_cms:
            entry["_cms"] = entry_cms

    # ── Confusion matrices ───────────────────────────────────────────
    for cm_file in run_dir.glob("*_confusion_matrix.json"):
        run_info["files"].append(cm_file.name)
        cm_key = _normalize_cm_key(cm_file.stem)
        if cm_key in payload["confusion_matrices"]:
            continue  # newer run already wrote this key
        try:
            with open(cm_file) as f:
                payload["confusion_matrices"][cm_key] = json.load(f)
        except Exception:
            pass

    for rpt in run_dir.glob("*_report.json"):
        run_info["files"].append(rpt.name)

    if run_info["files"]:
        payload["raw_runs"].append(run_info)

    return found


def _scan_legacy_dir(run_dir: Path, payload: dict) -> bool:
    """
    Scan a single ml/results/<run_name>/ directory (legacy grouped format).
    Looks for baseline_results.json, deep_learning_results.json, etc.
    Returns True if any results were found.
    """
    run_name = run_dir.name
    run_info = {"run": run_name, "files": []}
    found = False

    for summary_name in [
        "baseline_results.json",
        "deep_learning_results.json",
        "gnn_results.json",
        "federated_results.json",
        "centralized_results.json",
    ]:
        summary_path = run_dir / summary_name
        if not summary_path.exists():
            continue

        try:
            with open(summary_path) as f:
                data = json.load(f)
        except Exception:
            continue

        found = True
        run_info["files"].append(summary_name)

        for model_result in data.get("results", []):
            model_name = model_result.get("model", "Unknown")
            task = data.get("task", "")

            entry = {
                "name": model_name,
                "run": run_name,
                "task": task,
                "timestamp": data.get("timestamp", ""),
                "train_samples": data.get("train_samples"),
                "val_samples": data.get("val_samples"),
                "test_samples": data.get("test_samples"),
                "num_features": data.get("num_features"),
                "num_classes": data.get("num_classes"),
                # Track origin so the manifest filter can match this entry.
                "source_file": f"{run_name}/{summary_name}",
            }

            rt = model_result.get("relation_type", {})
            if not rt and "accuracy" in model_result:
                entry["type_pair_acc"] = round(
                    model_result.get("accuracy", 0) * 100, 2
                )
                entry["type_pair_macro_f1"] = round(
                    model_result.get("macro_f1", 0) * 100, 2
                )
                entry["cohen_kappa"] = round(
                    model_result.get("cohen_kappa", 0) * 100, 2
                )
                entry["mcc"] = round(model_result.get("mcc", 0) * 100, 2)
            elif rt:
                entry["rel_acc"] = round(rt.get("accuracy", 0) * 100, 2)
                entry["macro_f1"] = round(rt.get("macro_f1", 0) * 100, 2)
                entry["weighted_f1"] = round(rt.get("weighted_f1", 0) * 100, 2)
                entry["precision"] = round(rt.get("macro_precision", 0) * 100, 2)
                entry["recall"] = round(rt.get("macro_recall", 0) * 100, 2)
                entry["cohen_kappa"] = round(rt.get("cohen_kappa", 0) * 100, 2)
                entry["mcc"] = round(rt.get("mcc", 0) * 100, 2)
                entry["roc_auc"] = round(rt.get("roc_auc", 0) * 100, 2)
                entry["per_class_f1"] = {
                    k: round(v * 100, 2)
                    for k, v in rt.get("per_class_f1", {}).items()
                }

            tp = model_result.get("type_pair", {})
            if tp:
                entry["type_pair_acc"] = round(tp.get("accuracy", 0) * 100, 2)
                entry["type_pair_macro_f1"] = round(tp.get("macro_f1", 0) * 100, 2)
                entry["type_pair_precision"] = round(tp.get("macro_precision", 0) * 100, 2)
                entry["type_pair_recall"] = round(tp.get("macro_recall", 0) * 100, 2)
                entry["type_pair_weighted_f1"] = round(tp.get("weighted_f1", 0) * 100, 2)
                entry["type_pair_kappa"] = round(tp.get("cohen_kappa", 0) * 100, 2)
                entry["type_pair_mcc"] = round(tp.get("mcc", 0) * 100, 2)

            entry["joint_acc"] = round(
                model_result.get("joint_accuracy", 0) * 100, 2
            )
            # Federated: validation lives in history / best_avg_joint_accuracy,
            # not directly on model_result. Fall back through those paths.
            val_joint_mr = (
                model_result.get("val_joint_accuracy")
                or model_result.get("val_best_joint_accuracy")
                or data.get("best_avg_joint_accuracy")
            )
            if not val_joint_mr:
                hist = data.get("history") or model_result.get("history") or []
                if hist and isinstance(hist[-1], dict):
                    val_joint_mr = hist[-1].get("avg_val_joint_accuracy")
            entry["val_joint_acc"] = round((val_joint_mr or 0) * 100, 2)
            tm = model_result.get("threshold_metrics", {})
            if tm:
                entry["threshold"] = tm.get("threshold")
                entry["pct_above_threshold"] = tm.get("pct_above_threshold")
                entry["joint_acc_above_threshold"] = round(
                    tm.get("joint_accuracy_above_threshold", 0) * 100, 2
                )

            # ── Link detection (TPR / TNR) ───────────────────────────
            ld = model_result.get("link_detection", {})
            if ld:
                entry["link_detection"] = ld
            elif rt and isinstance(rt.get("confusion_matrix"), list):
                cm = rt["confusion_matrix"]
                classes = sorted(rt.get("per_class_f1", {}).keys())
                if "no_edge" in classes and len(classes) == len(cm):
                    ne_idx = classes.index("no_edge")
                    ne_row = cm[ne_idx]
                    ne_total = sum(ne_row)
                    tnr = ne_row[ne_idx] / ne_total if ne_total > 0 else 0.0
                    tp_correct = sum(cm[i][i] for i in range(len(cm)) if i != ne_idx)
                    tp_total = sum(sum(cm[i]) for i in range(len(cm)) if i != ne_idx)
                    tpr = tp_correct / tp_total if tp_total > 0 else 0.0
                    entry["link_detection"] = {
                        "true_positive_rate": round(tpr, 6),
                        "true_negative_rate": round(tnr, 6),
                        "derived_from": "confusion_matrix",
                    }

            if "num_clients" in model_result:
                entry["num_clients"] = model_result["num_clients"]
                entry["rounds"] = model_result.get("rounds")
                entry["strategy"] = model_result.get("strategy", "FedAvg")

            group = _classify_legacy_model(model_name, run_name, task)
            entry["group"] = group
            payload[group].append(entry)

            for rel, f1 in entry.get("per_class_f1", {}).items():
                if rel == "no_edge":
                    continue
                if rel not in payload["per_relation_f1"]:
                    payload["per_relation_f1"][rel] = {}
                payload["per_relation_f1"][rel][model_name] = f1

    for cm_file in run_dir.glob("*_confusion_matrix.json"):
        run_info["files"].append(cm_file.name)
        cm_key = _normalize_cm_key(cm_file.stem)
        if cm_key in payload["confusion_matrices"]:
            continue  # newer run already wrote this key
        try:
            with open(cm_file) as f:
                payload["confusion_matrices"][cm_key] = json.load(f)
        except Exception:
            pass

    for rpt in run_dir.glob("*_report.json"):
        run_info["files"].append(rpt.name)

    if run_info["files"]:
        payload["raw_runs"].append(run_info)

    return found


def _classify_legacy_model(model_name: str, run_name: str, task: str) -> str:
    """Classify a model from the legacy ml/results format."""
    name_lower = model_name.lower()
    run_lower = run_name.lower()

    if any(k in run_lower for k in ["federated", "fed_"]) or "fed " in name_lower:
        return "federated"
    if any(k in run_lower for k in ["gnn", "centralized_gnn"]):
        return "gnn"
    if any(k in name_lower for k in ["r-gcn", "rgcn", "graphsage", "gat"]):
        return "gnn"
    if any(k in run_lower for k in ["deep_learning"]):
        return "deep_learning"
    if any(k in name_lower for k in ["mlp", "cnn", "lstm"]):
        return "deep_learning"
    return "baselines"


def _save_cache(data: dict):
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w") as f:
        json.dump(data, f, indent=2)


# ── GET / ────────────────────────────────────────────────────────────────────

@router.get("/")
async def get_ml_results():
    """
    Returns all ML benchmark results.
    Scans data/experiments/ and ml/results/ on every call to detect new output.
    """
    try:
        data = _sanitize(_scan_experiments_dir())
        _save_cache(data)
        return data
    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "models": [],
        }


# ── GET /federated/clients ───────────────────────────────────────────────────

@router.get("/federated/clients")
async def get_federated_client_results():
    """
    Returns per-client federated learning results for the client dashboard.

    Scans data/experiments/federated_*/ for results files that contain
    'client_results' arrays (saved by train_federated.py).

    Returns:
        {
            "status": "complete" | "pending",
            "experiments": [
                {
                    "model": "rgcn",
                    "strategy": "fedavg",
                    "run": "federated_rgcn_20260316",
                    "num_clients": 4,
                    "client_ratios": [0.5, 0.33, 0.15, 0.02],
                    "global_test_metrics": { ... },
                    "clients": [
                        {
                            "client_id": 0,
                            "num_train_edges": 500000,
                            "num_nodes": 300000,
                            "ratio": 0.5,
                            "source_distribution": {"malwarebazaar": 1234, ...},
                            "test_metrics": { ... }
                        },
                        ...
                    ],
                    "history": [ ... per-round with per_client arrays ... ]
                }
            ]
        }
    """
    try:
        payload = {
            "status": "pending",
            "experiments": [],
        }

        # Collect candidates keyed by (model_name, strategy) so multiple run dirs
        # for the same federated config (e.g. federated_rgcn_20260501 and
        # federated_rgcn_20260502) collapse to the latest by data["timestamp"].
        best_by_key: dict[tuple[str, str], dict] = {}

        # Scan data/experiments/federated_*/ directories
        if EXPERIMENTS_DIR.exists():
            for run_dir in sorted(EXPERIMENTS_DIR.iterdir(), reverse=True):
                if not run_dir.is_dir():
                    continue
                dirname = run_dir.name.lower()
                if not dirname.startswith("federated_"):
                    continue

                # Find the most recent results file in this run dir
                result_files = sorted(run_dir.glob("results_*.json"), reverse=True)
                for result_file in result_files:
                    try:
                        with open(result_file) as f:
                            data = json.load(f)
                    except Exception:
                        continue

                    client_results = data.get("client_results")
                    if not client_results:
                        continue

                    raw_model = data.get("model", "")
                    strategy = data.get("strategy", "fedavg")
                    model_name = _display_name(raw_model, "federated", strategy)
                    ts = data.get("timestamp", "")

                    experiment = {
                        "model": raw_model,
                        "model_name": model_name,
                        "strategy": strategy,
                        "run": run_dir.name,
                        "timestamp": ts,
                        "num_clients": data.get("num_clients", len(client_results)),
                        "client_ratios": data.get("client_ratios", []),
                        "best_avg_joint_accuracy": data.get("best_avg_joint_accuracy", 0),
                        "global_test_metrics": data.get("full_graph_test_metrics") or data.get("test_metrics", {}),
                        "fairness_metrics": data.get("fairness_metrics", {}),
                        "communication_metrics": data.get("communication_metrics", {}),
                        "training_diagnostics": data.get("training_diagnostics", {}),
                        "clients": client_results,
                        "history": data.get("history", []),
                    }

                    key = (model_name, (strategy or "fedavg").lower())
                    existing = best_by_key.get(key)
                    if existing is None or _ts_key(ts) > _ts_key(existing.get("timestamp", "")):
                        best_by_key[key] = experiment
                    break  # Only take the latest results file per run dir

        # Sort experiments deterministically: by model name, then strategy
        payload["experiments"] = sorted(
            best_by_key.values(),
            key=lambda e: (e.get("model_name", ""), e.get("strategy", "")),
        )
        payload["status"] = "complete" if payload["experiments"] else "pending"
        return _sanitize(payload)

    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "experiments": [],
        }


# ── GET /scan ────────────────────────────────────────────────────────────────

@router.get("/scan")
async def scan_results():
    """Force re-scan and return summary."""
    data = _scan_experiments_dir()
    _save_cache(data)
    return {
        "status": "rescanned",
        "model_count": len(data["models"]),
        "runs": len(data["raw_runs"]),
        "groups": {
            "baselines": len(data["baselines"]),
            "deep_learning": len(data["deep_learning"]),
            "gnn": len(data["gnn"]),
            "federated": len(data["federated"]),
        },
    }


# ── POST /upload — HPC pushes result files here ─────────────────────────────

@router.post("/upload")
async def upload_results(
    request: Request,
    authorization: Optional[str] = Header(None),
):
    """
    HPC cluster pushes result JSON files here.

    Headers:
        Authorization: Bearer <HPC_RESULTS_TOKEN>

    Body:
        {
            "run_name": "gnn_rgcn_20260310",
            "filename": "results_20260310_143000.json",
            "data": { ... the JSON content ... }
        }

    Writes into data/experiments/<run_name>/<filename> and rebuilds cache.
    """
    if not HPC_TOKEN:
        raise HTTPException(status_code=404, detail="Upload disabled (HPC_RESULTS_TOKEN not set)")
    token = ""
    if authorization and authorization.startswith("Bearer "):
        token = authorization[7:]
    if not hmac.compare_digest(token.encode(), HPC_TOKEN.encode()):
        raise HTTPException(status_code=401, detail="Invalid or missing HPC_RESULTS_TOKEN")

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    run_name = body.get("run_name")
    filename = body.get("filename")
    data = body.get("data")

    if not run_name or not filename or data is None:
        raise HTTPException(status_code=400, detail="Need run_name, filename, data")

    if any(c in run_name for c in "/\\..") or any(c in filename for c in "/\\.."):
        raise HTTPException(status_code=400, detail="Invalid path component")

    target_dir = EXPERIMENTS_DIR / run_name
    target_dir.mkdir(parents=True, exist_ok=True)

    with open(target_dir / filename, "w") as f:
        json.dump(data, f, indent=2)

    cache = _scan_experiments_dir()
    _save_cache(cache)

    return {
        "status": "ok",
        "written": f"data/experiments/{run_name}/{filename}",
        "model_count": len(cache["models"]),
    }


# ── GET /anova ───────────────────────────────────────────────────────────
@router.get("/anova")
async def get_anova_results():
    """
    Returns ANOVA statistical tests on per-relation F1 scores across:
      1. tier_anova            — one-way across {Baseline, DL, GNN, Federated}
      2. two_way_anova         — paradigm (Centralized/Federated) × architecture
      3. client_fairness_anova — per-run, across the 4 federated clients

    Each test reports F-statistic, p-value, df, eta-squared (effect size),
    and Tukey HSD post-hoc where applicable.
    """
    try:
        payload = compute_anova(EXPERIMENTS_DIR)
        return _sanitize(payload)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ANOVA failed: {e}")
