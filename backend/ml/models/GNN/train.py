#!/usr/bin/env python3
"""
GNN Training for CTI Knowledge Graphs — Multi-Output Link Prediction

Trains R-GCN, GAT, and GraphSAGE for joint type_pair + relation_type prediction.

Data loading:     data.py  (build_features → precompute_training_data)
Training loop:    engine.py
Model + decoder:  shared.py (LinkPredictionModel, MultiOutputLinkPredictor)

Pre-computed dataset (recommended):
    python -m cti_pipeline.unification.create_gnn_dataset --max-nodes 100000
    python -m ml.models.GNN.train --model rgcn

Full graph (requires GPU):
    python -m cti_pipeline.unification.create_gnn_dataset
    python -m ml.models.GNN.train --all

Output: data/experiments/gnn_{model}_{date}/results_*.json
"""

import argparse
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore", category=UserWarning,
                        message=".*Only one class is present in y_true.*")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from cti_pipeline.config import get_config
from ml.models.shared import (
    LinkPredictionModel,
    build_edge_feature_structures, compute_edge_features,
)
from ml.models.GNN.data import (
    load_data, build_features,
    get_edge_labels, get_negative_labels,
    split_edges, add_degree_features,
    precompute_negatives, precompute_training_data,
    load_graph_cache,
)
from ml.models.GNN.engine import train_epoch, evaluate, CONFIDENCE_THRESHOLD
from cti_pipeline.unification.debiased_negative_sampling import (
    build_negative_sampling_structures,
    sample_negatives_debiased,
)

_pipeline_config = get_config()


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class TrainConfig:
    """Training configuration — single source of truth for hyperparameters."""

    data_dir: str = str(_pipeline_config.paths.unified_dir)
    max_nodes: int = 0          # 0 = full graph. Use GPU for full graph runs.

    model_type: str = "rgcn"
    hidden_dim: int = 256
    num_layers: int = 2
    dropout: float = 0.3
    num_bases: int = 8          # R-GCN only: basis decomposition (matches federated)
    gat_heads: int = 4          # GAT only: attention heads
    sage_aggr: str = "mean"     # GraphSAGE only: aggregator
    predictor_hidden: int = 512

    loss_weight_type_pair: float = 1.0
    loss_weight_relation: float = 1.0   # scalar multiplier on relation-head loss
    use_class_weights: bool = False      # per-class inverse-frequency weighting — keep True for best results
    use_focal_loss: bool = True          # focal loss to up-weight rare classes (DELIVERS, REPORTS)
    focal_gamma: float = 2.0             # focusing parameter; 0 = standard cross-entropy
    weight_cap: float = 5.0             # max class weight — prevents rare classes from dominating gradient
    weight_floor: float = 0.0           # min class weight — ensures no_edge never gets near-zero gradient

    epochs: int = 300
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    neg_ratio: int = 1
    use_debiased: bool = True
    val_ratio: float = 0.10
    test_ratio: float = 0.10
    patience: int = 80

    # Re-sample TRAIN negatives every epoch with an epoch-specific seed.
    # Default OFF for backward-compat with existing cached runs.  When ON,
    # val/test negatives stay fixed (loaded from cache) but train negatives
    # are regenerated each epoch — matching federated train_local() and
    # standard link-prediction practice (R-GCN, GraphSAGE, GAT papers).
    # See also: ml/models/federated/client.py:_resample_negatives.
    resample_train_negatives: bool = False
    # When resampling is on, regenerate negatives every K epochs instead of
    # every epoch.  K=2 matches the federated client's default behaviour
    # (local_epochs=2 → one resample per round, two grad steps per set).
    # K=1 = resample every epoch (more aggressive; can be too noisy under
    # full-batch training where each negative set gets only one grad step).
    resample_every_k_epochs: int = 2

    seed: int = 42
    device: str = "auto"
    save_dir: str = str(_pipeline_config.paths.data_dir / "experiments")


# =============================================================================
# Training
# =============================================================================

def train_model(
    model_type: str,
    data: Dict,
    config: TrainConfig,
    precomputed_data: Optional[Dict] = None,
) -> Tuple[LinkPredictionModel, Dict]:
    """Train a single GNN model end-to-end."""

    print(f"\n{'=' * 70}")
    print(f"Training {model_type.upper()} (Multi-Output)")
    print(f"{'=' * 70}")

    device = torch.device(
        "cuda" if config.device == "auto" and torch.cuda.is_available()
        else "mps" if config.device == "auto" and torch.backends.mps.is_available()
        else config.device if config.device != "auto" else "cpu"
    )
    print(f"  Device: {device}")

    label_mappings = data["label_mappings"]

    # ── Prepare splits + negatives ────────────────────────────────────────
    # precomputed_data comes from precompute_training_data() which tries
    # gnn_splits.pt first, then falls back to computing from scratch.
    splits_data = dict(precomputed_data) if precomputed_data is not None else {}

    if not splits_data:
        splits = split_edges(data["edge_index"], data["edge_type"],
                             config.val_ratio, config.test_ratio, config.seed)
        x = add_degree_features(data["x"], splits["train"]["edge_index"], data["num_nodes"])

        print("  Building debiased sampling structures...")
        sampling_structures = build_negative_sampling_structures(
            data["edge_index"], data["edge_type"],
            data["node_type_indices"], data["node_sources"])

        neg = precompute_negatives(
            splits["train"]["edge_index"], splits["train"]["edge_type"],
            splits["val"]["edge_index"],   splits["val"]["edge_type"],
            splits["test"]["edge_index"],  splits["test"]["edge_type"],
            data["num_nodes"], sampling_structures, config.neg_ratio, config.seed)

        itn, itr = data["idx_to_node_type"], data["idx_to_rel"]
        splits_data = {"x": x}
        for sn in ["train", "val", "test"]:
            ei, et = splits[sn]["edge_index"], splits[sn]["edge_type"]
            pos_tp, pos_rel = get_edge_labels(ei[0], ei[1], et,
                                               data["node_type_indices"], itn, itr, label_mappings)
            nei = neg[sn]["neg_edge_index"]
            neg_tp, neg_rel = get_negative_labels(nei.shape[1], nei[0], nei[1],
                                                   data["node_type_indices"], itn, label_mappings)
            splits_data.update({
                f"{sn}_ei": ei, f"{sn}_et": et, f"{sn}_neg_ei": nei,
                f"{sn}_pos_tp": pos_tp, f"{sn}_pos_rel": pos_rel,
                f"{sn}_neg_tp": neg_tp, f"{sn}_neg_rel": neg_rel,
            })

    def s(key): return splits_data[key].to(device)
    x = splits_data["x"].to(device)

    has_ef = "train_pos_ef" in splits_data
    num_ef  = splits_data["train_pos_ef"].shape[1] if has_ef else 0
    if has_ef:
        print(f"  Edge features: {num_ef} dims (jaccard, adamic_adar, shared_sources, log_degree_product, common_neighbours, type_pair_density, value_substring)")

    # ── Per-epoch negative resampling setup ───────────────────────────────
    # When enabled, train negatives are regenerated each epoch with an
    # epoch-specific seed.  Matches the federated client (which resamples
    # per round) and is the standard regimen in link-prediction literature.
    # val/test negatives stay fixed (reproducibility), so val/test caches
    # are untouched.
    sampling_structures = None
    ef_structs = None
    node_values_for_ef: Dict[int, str] = {}
    if config.resample_train_negatives:
        print("  [resample] Building debiased sampling structures (full graph)...")
        sampling_structures = build_negative_sampling_structures(
            data["edge_index"], data["edge_type"],
            data["node_type_indices"], data["node_sources"],
        )
        if has_ef:
            # Reconstruct node_values dict from data["value_lookup"] which
            # maps lowercased value -> [(idx, type)].  This matches what
            # create_gnn_dataset.py passes into build_edge_feature_structures
            # (see cti_pipeline/unification/create_gnn_dataset.py line 565-571).
            for val, entries in data.get("value_lookup", {}).items():
                for idx, _ in entries:
                    node_values_for_ef[idx] = val
            train_ei_for_ef = splits_data["train_ei"]
            node_types_for_ef = data["node_type_indices"]
            if isinstance(node_types_for_ef, torch.Tensor):
                node_types_for_ef = node_types_for_ef.numpy()
            print(f"  [resample] Building edge-feature structures from {train_ei_for_ef.shape[1]:,} train edges...")
            ef_structs = build_edge_feature_structures(
                train_ei_for_ef,
                data["node_sources"],
                data["num_nodes"],
                node_types=node_types_for_ef,
                node_values=node_values_for_ef,
            )
        print("  [resample] Train negatives WILL be resampled each epoch (val/test stay fixed)")

    # ── Model ─────────────────────────────────────────────────────────────
    model = LinkPredictionModel(
        model_type=model_type, in_channels=x.shape[1],
        hidden_channels=config.hidden_dim,
        num_relations=data["num_relations"],
        num_type_pairs=label_mappings["num_type_pairs"],
        num_relation_types=label_mappings["num_relations"],
        num_layers=config.num_layers, dropout=config.dropout,
        gat_heads=config.gat_heads, sage_aggr=config.sage_aggr,
        num_bases=config.num_bases, predictor_hidden=config.predictor_hidden,
        num_edge_features=num_ef,
        num_node_types=len(data["node_types"]),
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {num_params:,}  Input dim: {x.shape[1]}")

    optimizer = torch.optim.AdamW(model.parameters(),
                                   lr=config.learning_rate,
                                   weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.epochs, eta_min=1e-6)

    print(f"\n  Training ({config.epochs} epochs, patience={config.patience})...")

    # ── Training loop ─────────────────────────────────────────────────────
    best_val_joint, best_state, best_epoch = 0.0, None, 0
    no_improve, history = 0, []
    t_start = time.perf_counter()

    for epoch in range(1, config.epochs + 1):
        # ── Per-epoch negative resampling ─────────────────────────────────
        # If enabled, regenerate train negatives with epoch-specific seed
        # before computing loss.  Pattern matches federated client
        # (seed = base_seed + step * 1000); large multiplier ensures the
        # per-epoch seed sequence does not alias with config.seed.
        # Resamples every K epochs (K=2 default, matching federated's
        # local_epochs=2 cadence — gives each negative set K grad steps).
        if config.resample_train_negatives and (
            epoch == 1 or (epoch - 1) % config.resample_every_k_epochs == 0
        ):
            train_pos_ei = splits_data["train_ei"]
            train_pos_et = splits_data["train_et"]
            epoch_seed = config.seed + epoch * 1000
            new_neg_ei, _ = sample_negatives_debiased(
                pos_edge_index=train_pos_ei,
                pos_edge_type=train_pos_et,
                sampling_structures=sampling_structures,
                neg_ratio=config.neg_ratio,
                seed=epoch_seed,
            )
            new_neg_tp, new_neg_rel = get_negative_labels(
                new_neg_ei.shape[1], new_neg_ei[0], new_neg_ei[1],
                data["node_type_indices"], data["idx_to_node_type"],
                label_mappings,
            )
            splits_data["train_neg_ei"] = new_neg_ei
            splits_data["train_neg_tp"] = new_neg_tp
            splits_data["train_neg_rel"] = new_neg_rel
            if has_ef:
                splits_data["train_neg_ef"] = compute_edge_features(
                    new_neg_ei, ef_structs,
                )

        loss = train_epoch(
            model, x, s("train_ei"), s("train_et"),
            splits_data["train_pos_tp"], splits_data["train_pos_rel"],
            s("train_neg_ei"), splits_data["train_neg_tp"], splits_data["train_neg_rel"],
            optimizer, device,
            use_class_weights=config.use_class_weights,
            loss_weight_tp=config.loss_weight_type_pair,
            loss_weight_rel=config.loss_weight_relation,
            weight_cap=config.weight_cap,
            weight_floor=config.weight_floor,
            use_focal_loss=config.use_focal_loss,
            focal_gamma=config.focal_gamma,
            pos_edge_features=splits_data.get("train_pos_ef"),
            neg_edge_features=splits_data.get("train_neg_ef"),
        )
        scheduler.step()

        val = evaluate(
            model, x, s("train_ei"), s("train_et"), s("val_ei"),
            splits_data["val_pos_tp"], splits_data["val_pos_rel"],
            s("val_neg_ei"), splits_data["val_neg_tp"], splits_data["val_neg_rel"],
            label_mappings, device,
            pos_edge_features=splits_data.get("val_pos_ef"),
            neg_edge_features=splits_data.get("val_neg_ef"),
        )

        history.append({
            "epoch": epoch,
            "train_loss": loss["total_loss"],
            "val_joint_accuracy": val["joint_accuracy"],
            "val_tp_accuracy": val["type_pair"]["accuracy"],
            "val_rel_accuracy": val["relation_type"]["accuracy"],
        })

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}: loss={loss['total_loss']:.4f} | "
                  f"tp={val['type_pair']['accuracy']:.4f} "
                  f"rel={val['relation_type']['accuracy']:.4f} "
                  f"joint={val['joint_accuracy']:.4f}")

        if val["joint_accuracy"] > best_val_joint:
            best_val_joint = val["joint_accuracy"]
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= config.patience:
            print(f"  Early stopping at epoch {epoch} (best epoch={best_epoch})")
            break

    train_time = time.perf_counter() - t_start
    if best_state:
        model.load_state_dict(best_state)

    # ── Test evaluation ───────────────────────────────────────────────────
    print("\n  Evaluating on test set...")
    t_infer = time.perf_counter()
    test_metrics = evaluate(
        model, x, s("train_ei"), s("train_et"), s("test_ei"),
        splits_data["test_pos_tp"], splits_data["test_pos_rel"],
        s("test_neg_ei"), splits_data["test_neg_tp"], splits_data["test_neg_rel"],
        label_mappings, device,
        pos_edge_features=splits_data.get("test_pos_ef"),
        neg_edge_features=splits_data.get("test_neg_ef"),
    )
    infer_time = time.perf_counter() - t_infer

    return model, {
        "model_type": model_type,
        "test": test_metrics,
        "_x_with_degree": splits_data["x"],     # for export_predictions only
        "val_best_joint_accuracy": best_val_joint,
        "training_diagnostics": {
            "training_time_seconds": round(train_time, 2),
            "inference_time_seconds": round(infer_time, 4),
            "total_epochs": epoch, "best_epoch": best_epoch,
            "num_parameters": num_params,
        },
        "training_history": history,
        "config": {
            "model_type": model_type, "max_nodes": config.max_nodes,
            "hidden_dim": config.hidden_dim, "num_layers": config.num_layers,
            "epochs": config.epochs, "learning_rate": config.learning_rate,
            "dropout": config.dropout, "input_dim": x.shape[1],
            "loss_weight_relation": config.loss_weight_relation,
            "use_class_weights": config.use_class_weights,
            "use_focal_loss": config.use_focal_loss,
            "focal_gamma": config.focal_gamma,
            "weight_cap": config.weight_cap,
            "weight_floor": config.weight_floor,
            "resample_train_negatives": config.resample_train_negatives,
            "resample_every_k_epochs": config.resample_every_k_epochs,
        },
        "data": {
            "num_nodes": data["num_nodes"], "num_relations": data["num_relations"],
            "relations": data["relations"],
            "num_type_pairs": label_mappings["num_type_pairs"],
            "num_relation_types": label_mappings["num_relations"],
            "num_train_edges": splits_data["train_ei"].shape[1],
            "num_val_edges":   splits_data["val_ei"].shape[1],
            "num_test_edges":  splits_data["test_ei"].shape[1],
        },
        "label_mappings": label_mappings,
    }


# =============================================================================
# Prediction Export
# =============================================================================

@torch.no_grad()
def export_predictions(model, data, config, save_dir, timestamp, results):
    """Export top-1000 predicted links to JSON."""
    print("\n  Exporting predictions...")
    model.eval()
    device = next(model.parameters()).device
    x = results.pop("_x_with_degree", data["x"]).to(device)
    edge_index = data["edge_index"].to(device)
    edge_type  = data["edge_type"].to(device)
    lm = results["label_mappings"]

    z = model.encode(x, edge_index, edge_type)
    existing = set(zip(edge_index[0].cpu().tolist(), edge_index[1].cpu().tolist()))

    np.random.seed(config.seed)
    candidates = [
        (np.random.randint(0, data["num_nodes"]), np.random.randint(0, data["num_nodes"]))
        for _ in range(20_000)
    ]
    candidates = [(s, d) for s, d in candidates if s != d and (s, d) not in existing]
    if not candidates:
        print("    No valid candidates"); return None

    cs = torch.tensor([c[0] for c in candidates], dtype=torch.long, device=device)
    cd = torch.tensor([c[1] for c in candidates], dtype=torch.long, device=device)

    # If the model was trained with edge features, pass zeros here.
    # We don't have the full ef_structs available at prediction time, and
    # the predictor Linear layer will reject a mismatched input dimension.
    ef = None
    n_ef = model.predictor.num_edge_features
    if n_ef > 0:
        ef = torch.zeros(len(candidates), n_ef, device=device)

    tp_logits, rel_logits = model.decode(z, cs, cd, edge_features=ef, x=x)
    tp_probs  = torch.softmax(tp_logits,  dim=1)
    rel_probs = torch.softmax(rel_logits, dim=1)
    tp_preds,  tp_confs  = tp_probs.argmax(1),  tp_probs.max(1).values
    rel_preds, rel_confs = rel_probs.argmax(1), rel_probs.max(1).values

    no_tp  = lm["type_pair_to_idx"].get("no_edge", -1)
    no_rel = lm["relation_to_idx"].get("no_edge", -1)
    valid  = (tp_confs >= CONFIDENCE_THRESHOLD) & (rel_confs >= CONFIDENCE_THRESHOLD) \
           & (tp_preds != no_tp) & (rel_preds != no_rel)
    combined  = (tp_confs + rel_confs) / 2
    valid_idx = torch.where(valid)[0]

    predictions = []
    if len(valid_idx) > 0:
        sorted_idx = valid_idx[combined[valid_idx].argsort(descending=True)]
        for idx in sorted_idx[:1000]:
            i = idx.item()
            si, di = candidates[i]
            predictions.append({
                "src_id":  data["idx_to_node"][si],
                "dst_id":  data["idx_to_node"][di],
                "type_pair": lm["idx_to_type_pair"][tp_preds[i].item()],
                "relation":  lm["idx_to_relation"][rel_preds[i].item()],
                "confidence": float(combined[i]),
            })

    pred_file = save_dir / f"predictions_{timestamp}.json"
    with open(pred_file, "w") as f:
        json.dump({"model": config.model_type, "num_predictions": len(predictions),
                   "threshold": CONFIDENCE_THRESHOLD, "predictions": predictions}, f, indent=2)
    print(f"    Exported {len(predictions)} predictions → {pred_file.name}")
    return pred_file


# =============================================================================
# Save + Print Results
# =============================================================================

def save_results(model, results, data, config):
    """Save model checkpoint and results JSON to experiments folder."""
    save_dir = Path(config.save_dir) / f"gnn_{config.model_type}_{datetime.now():%Y%m%d}"
    save_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    with open(save_dir / f"results_{ts}.json", "w") as f:
        json.dump({
            "task": "multi_output_link_prediction",
            "model": config.model_type,
            "timestamp": ts,
            "metrics": {
                "type_pair":              results["test"]["type_pair"],
                "relation_type":          results["test"]["relation_type"],
                "relation_type_raw":      results["test"].get("relation_type_raw", {}),
                "joint_accuracy":         results["test"]["joint_accuracy"],
                "joint_accuracy_raw":     results["test"].get("joint_accuracy_raw", 0.0),
                "val_best_joint_accuracy": results["val_best_joint_accuracy"],
                "threshold_metrics":      results["test"].get("threshold_metrics", {}),
                "sample_counts":          results["test"].get("sample_counts", {}),
                "positive_only":          results["test"].get("positive_only", {}),
                "negative_only":          results["test"].get("negative_only", {}),
                "link_detection":         results["test"].get("link_detection", {}),
            },
            "training_diagnostics": results.get("training_diagnostics", {}),
            "training_history": results.get("training_history", []),
            "config": results["config"],
            "data":   results["data"],
        }, f, indent=2)

    torch.save({
        "model_state_dict": model.state_dict(),
        "model_type": config.model_type,
        "config": results["config"],
        "label_mappings": results["label_mappings"],
    }, save_dir / f"model_{ts}.pt")

    export_predictions(model, data, config, save_dir, ts, results)

    print(f"  Saved → {save_dir}/")
    return save_dir


def print_results(model_type, results):
    """Print test results in the same format as baseline/DL."""
    print(f"\n{'=' * 70}\nRESULTS: {model_type.upper()}\n{'=' * 70}")
    for task in ["type_pair", "relation_type"]:
        m = results["test"][task]
        print(f"  {task:<16} acc={m['accuracy']:.4f}  f1={m['macro_f1']:.4f}  "
              f"auc={m['roc_auc']:.4f}  kappa={m['cohen_kappa']:.4f}")
    print(f"  {'joint':<16} test={results['test']['joint_accuracy']:.4f}  "
          f"val_best={results['val_best_joint_accuracy']:.4f}")
    pos = results["test"].get("positive_only")
    if pos:
        print(f"  {'positive-only':<16} "
              f"rel={pos['relation_type']['accuracy']:.4f}  "
              f"joint={pos['joint_accuracy']:.4f}")


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="GNN training — CTI link prediction")
    parser.add_argument("--model", choices=["rgcn", "gat", "graphsage"], default="rgcn",
                        help="GNN architecture to train")
    parser.add_argument("--all", action="store_true",
                        help="Train all three architectures sequentially")
    parser.add_argument("--max-nodes", type=int, default=0,
                        help="Node limit (0=full graph). Must match create_gnn_dataset --max-nodes.")
    parser.add_argument("--epochs",     type=int,   default=300)
    parser.add_argument("--hidden-dim", type=int,   default=256,
                        help="GNN hidden dimension (default 256; must match gnn_splits.pt if pre-computed)")
    parser.add_argument("--num-layers", type=int, default=2,
                        help="Number of GNN layers (default 2)")
    parser.add_argument("--gat-heads", type=int, default=None,
                        help="GAT only: number of attention heads (default: 4). "
                             "Higher = more diverse attention but more parameters.")
    parser.add_argument("--no-class-weights", action="store_true",
                        help="Disable per-class inverse-frequency weighting (ablation only). "
                             "Default is ON — this is the March 9 baseline setting.")
    parser.add_argument("--loss-weight-relation", type=float, default=None,
                        help="Scalar multiplier on relation-head loss (default: 1.0). "
                             "Values >1 upweight relation prediction relative to type-pair. "
                             "Only useful for ablation studies.")
    parser.add_argument("--weight-cap", type=float, default=None,
                        help="Max class weight for inverse-frequency weighting (default: 5.0). "
                             "Prevents rare positive classes from dominating gradient. "
                             "Set lower (e.g. 3.0) to compress the class-weight range.")
    parser.add_argument("--weight-floor", type=float, default=None,
                        help="Min class weight for inverse-frequency weighting (default: 0.5). "
                             "Ensures no_edge never receives near-zero gradient weight, "
                             "which would collapse TNR. Set to 0.0 to disable floor.")
    parser.add_argument("--no-focal-loss", action="store_true",
                        help="Disable focal loss (use standard cross-entropy). "
                             "Default is ON — focal loss up-weights rare classes like DELIVERS/REPORTS.")
    parser.add_argument("--focal-gamma", type=float, default=None,
                        help="Focal loss gamma parameter (default: 2.0). "
                             "Higher values focus more on hard/rare examples.")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device: auto, cpu, cuda, or mps (default: auto)")
    parser.add_argument("--neg-ratio", type=int, default=1,
                        help="Negative sampling ratio (default: 1, matches federated pipeline)")
    parser.add_argument("--val-ratio", type=float, default=0.05,
                        help="Validation split ratio (default: 0.05)")
    parser.add_argument("--test-ratio", type=float, default=0.05,
                        help="Test split ratio (default: 0.05)")
    parser.add_argument("--resample-train-negatives", action="store_true",
                        help="Re-sample TRAIN negatives every epoch with epoch-specific "
                             "seed.  Val/test negatives stay fixed.  Matches the federated "
                             "client and standard link-prediction practice (R-GCN, GraphSAGE, "
                             "GAT papers).  Default OFF preserves legacy behaviour.")
    parser.add_argument("--resample-every-k-epochs", type=int, default=2,
                        help="When --resample-train-negatives is on, regenerate negatives "
                             "every K epochs (default 2, matching federated's local_epochs).  "
                             "K=1 is the most aggressive (and noisiest under full-batch); "
                             "K=2 gives the model two grad steps per negative set.")
    args = parser.parse_args()

    print("=" * 70)
    print("GNN MULTI-OUTPUT LINK PREDICTION — CTI Knowledge Graphs")
    print("=" * 70)

    config = TrainConfig(
        max_nodes=args.max_nodes,
        epochs=args.epochs,
        hidden_dim=args.hidden_dim,
        use_class_weights=not args.no_class_weights,
        use_focal_loss=not args.no_focal_loss,
        device=args.device,
        neg_ratio=args.neg_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        num_layers=args.num_layers,
        resample_train_negatives=args.resample_train_negatives,
        resample_every_k_epochs=args.resample_every_k_epochs,
    )
    if args.focal_gamma is not None:
        config.focal_gamma = args.focal_gamma
    if args.loss_weight_relation is not None:
        config.loss_weight_relation = args.loss_weight_relation
    if args.weight_cap is not None:
        config.weight_cap = args.weight_cap
    if args.weight_floor is not None:
        config.weight_floor = args.weight_floor
    if args.gat_heads is not None:
        config.gat_heads = args.gat_heads

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    nodes_df, edges_df, kv_df, sources_df = None, None, None, None

    # V2: Try loading cached graph (written by create_gnn_dataset.py).
    # The cache contains the exact connected-node feature matrix that matches
    # gnn_splits.pt, so we skip loading the full 2.6M-node unified CSV.
    # Cache filename uses the connected-node count (e.g. gnn_graph_n167309.pt).
    data = None
    if config.max_nodes > 0:
        data = load_graph_cache(config.max_nodes, config.seed)

    if data is None:
        # Try auto-discovering the cache: read connected-node count from
        # gnn_splits.pt and look for the matching graph cache file.
        _splits_path = Path(config.data_dir)
        if not _splits_path.is_absolute():
            _splits_path = (
                Path(__file__).resolve().parent.parent.parent.parent / config.data_dir
            )
        _splits_path = _splits_path.parent / "ml" / "gnn_splits.pt"
        if _splits_path.exists():
            try:
                _cached = torch.load(_splits_path, weights_only=False)
                _num_connected = int(_cached.get("num_nodes", 0))
                if _num_connected > 0:
                    print(f"  Auto-discovered connected node count from gnn_splits.pt: "
                          f"{_num_connected:,}")
                    data = load_graph_cache(_num_connected, config.seed)
                    if data is not None:
                        config.max_nodes = _num_connected
            except Exception as exc:
                print(f"  Could not auto-discover from gnn_splits.pt: {exc}")

    if data is None:
        # Fallback: legacy CSV load + build_features path.  This runs the
        # legacy node-first stratified subsampling, which does NOT match the
        # edge-first subsampling used by create_gnn_dataset.py V2.  Only use
        # this path when you know you want the legacy behavior (ad-hoc runs).
        data_dir = Path(config.data_dir)
        if not data_dir.is_absolute():
            data_dir = Path(__file__).resolve().parent.parent.parent.parent / config.data_dir

        nodes_df, edges_df, kv_df, sources_df = load_data(data_dir)
        data = build_features(
            nodes_df, edges_df, kv_df, sources_df,
            max_nodes=config.max_nodes,
            seed=config.seed,
            use_kv_features=False,      # KV features excluded from standard runs
            use_value_features=True,
        )

    # Precompute splits + negatives ONCE — all models reuse the same splits
    precomputed = precompute_training_data(data, config)

    # Strip hand-crafted edge features. They leak the positive/negative label
    # (logistic regression on them alone hits 93% binary accuracy / 0.97 AUC,
    # log_degree_product alone gets 90%), so concatenating them into the
    # predictor MLP lets the model solve the task without the GNN learning
    # graph structure. Removed for parity with federated.
    for k in list(precomputed.keys()):
        if k.endswith("_ef"):
            del precomputed[k]

    models = ["rgcn", "gat", "graphsage"] if args.all else [args.model]
    all_results = {}

    for mt in models:
        config.model_type = mt
        model, results = train_model(mt, data, config, precomputed)
        print_results(mt, results)
        save_results(model, results, data, config)
        all_results[mt] = results
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if len(models) > 1:
        print(f"\n{'=' * 70}\nMODEL COMPARISON\n{'=' * 70}")
        print(f"{'Model':<12} {'TP Acc':>10} {'Rel Acc':>10} {'Joint':>10} {'Val Joint':>10}")
        print("-" * 55)
        for mt, r in all_results.items():
            print(f"{mt:<12} "
                  f"{r['test']['type_pair']['accuracy']:>10.4f} "
                  f"{r['test']['relation_type']['accuracy']:>10.4f} "
                  f"{r['test']['joint_accuracy']:>10.4f} "
                  f"{r['val_best_joint_accuracy']:>10.4f}")

    print(f"\n{'=' * 70}\nTRAINING COMPLETE\n{'=' * 70}")


if __name__ == "__main__":
    main()