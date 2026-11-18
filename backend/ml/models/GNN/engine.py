"""
GNN Training Engine — train_epoch() and evaluate()

Extracted from train.py for readability. Contains the core
training loop and evaluation logic for multi-output link prediction.
"""

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ml.models.helpers import compute_classification_metrics
from ml.models.shared import LinkPredictionModel, apply_vocabulary_consistency
from ml.models.GNN.data import compute_class_weights

# Confidence threshold for high-confidence evaluation
CONFIDENCE_THRESHOLD = 0.8


# =============================================================================
# Focal Loss
# =============================================================================

def focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Focal loss for multi-class classification.

    Down-weights easy/abundant examples (e.g. no_edge, HAS_FILE_TYPE) and
    forces the model to focus on hard rare classes (DELIVERS, REPORTS).

    FL(p_t) = -(1 - p_t)^gamma * log(p_t)

    gamma=0 → standard cross-entropy. gamma=2 is the standard default.
    """
    ce = F.cross_entropy(logits, targets, weight=weight, reduction="none")
    pt = torch.exp(-ce)                        # probability of correct class
    focal_weight = (1.0 - pt) ** gamma
    return (focal_weight * ce).mean()


# =============================================================================
# Training
# =============================================================================

def train_epoch(
    model: LinkPredictionModel,
    x: torch.Tensor,
    train_edge_index: torch.Tensor,
    train_edge_type: torch.Tensor,
    pos_type_pair_labels: torch.Tensor,
    pos_relation_labels: torch.Tensor,
    neg_edge_index: torch.Tensor,
    neg_type_pair_labels: torch.Tensor,
    neg_relation_labels: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_class_weights: bool = False,
    loss_weight_tp: float = 1.0,
    loss_weight_rel: float = 1.0,
    pos_edge_features: Optional[torch.Tensor] = None,
    neg_edge_features: Optional[torch.Tensor] = None,
    weight_cap: float = 5.0,    # passed through to compute_class_weights for API compat
    weight_floor: float = 0.0,  # not used by log-inverse scheme, kept for compat
    use_focal_loss: bool = False,  # focal loss to up-weight rare classes (DELIVERS, REPORTS)
    focal_gamma: float = 2.0,      # focusing parameter; 0 = standard cross-entropy
    # When supplied, skip recomputation from this batch's labels and use these
    # tensors directly. Lets federated clients share one global class-weight
    # vector instead of each computing weights from its own slice — see
    # ml/models/federated/train_federated.py for the federated wiring.
    class_weights_tp: Optional[torch.Tensor] = None,
    class_weights_rel: Optional[torch.Tensor] = None,
) -> Dict:
    """
    Train for one epoch with multi-output classification.

    Both type_pair and relation_type losses are computed on ALL edges
    (positive + negative), matching baseline/DL evaluation protocol.
    """
    model.train()

    # Combine positive and negative (on CPU to save GPU memory)
    all_src = torch.cat([train_edge_index[0].cpu(), neg_edge_index[0].cpu()])
    all_dst = torch.cat([train_edge_index[1].cpu(), neg_edge_index[1].cpu()])
    all_type_pair = torch.cat([pos_type_pair_labels.cpu(), neg_type_pair_labels.cpu()])
    all_relation = torch.cat([pos_relation_labels.cpu(), neg_relation_labels.cpu()])
    all_edge_features = None
    if pos_edge_features is not None and neg_edge_features is not None:
        all_edge_features = torch.cat([pos_edge_features.cpu(), neg_edge_features.cpu()])

    # Encode once (node embeddings)
    x_dev = x.to(device)
    ei_dev = train_edge_index.to(device)
    et_dev = train_edge_type.to(device)
    z = model.encode(x_dev, ei_dev, et_dev)

    # Mini-batch decode to avoid OOM
    edge_batch_size = 300_000
    num_edges = all_src.shape[0]
    total_loss_tp, total_loss_rel = 0.0, 0.0

    # Pre-compute class weights once if needed.
    # If the caller supplied precomputed weights, use them as-is — that lets
    # the federated pipeline broadcast a single global weight vector to every
    # client instead of recomputing per-slice (see Finding 1 in the audit).
    w_tp = w_rel = None
    if use_class_weights:
        if class_weights_tp is not None and class_weights_rel is not None:
            w_tp = class_weights_tp.to(device)
            w_rel = class_weights_rel.to(device)
        else:
            w_tp  = compute_class_weights(
                all_type_pair, model.num_type_pairs,
                weight_cap=weight_cap, weight_floor=weight_floor,
            ).to(device)
            w_rel = compute_class_weights(
                all_relation, model.num_relation_types,
                weight_cap=weight_cap, weight_floor=weight_floor,
            ).to(device)

    optimizer.zero_grad()
    num_batches = (num_edges + edge_batch_size - 1) // edge_batch_size

    for b_start in range(0, num_edges, edge_batch_size):
        b_end = min(b_start + edge_batch_size, num_edges)
        b_src = all_src[b_start:b_end].to(device)
        b_dst = all_dst[b_start:b_end].to(device)
        b_tp = all_type_pair[b_start:b_end].to(device)
        b_rel = all_relation[b_start:b_end].to(device)
        b_ef = all_edge_features[b_start:b_end].to(device) if all_edge_features is not None else None

        tp_logits, rel_logits = model.decode(z, b_src, b_dst, b_ef, x=x_dev)

        if w_tp is not None:
            if use_focal_loss:
                loss_tp  = focal_loss(tp_logits, b_tp,  gamma=focal_gamma, weight=w_tp)
                loss_rel = focal_loss(rel_logits, b_rel, gamma=focal_gamma, weight=w_rel)
            else:
                loss_tp  = F.cross_entropy(tp_logits, b_tp,  weight=w_tp)
                loss_rel = F.cross_entropy(rel_logits, b_rel, weight=w_rel)
        else:
            if use_focal_loss:
                loss_tp  = focal_loss(tp_logits, b_tp,  gamma=focal_gamma)
                loss_rel = focal_loss(rel_logits, b_rel, gamma=focal_gamma)
            else:
                loss_tp  = F.cross_entropy(tp_logits, b_tp)
                loss_rel = F.cross_entropy(rel_logits, b_rel)

        batch_loss = (loss_weight_tp * loss_tp + loss_weight_rel * loss_rel) / num_batches
        batch_loss.backward(retain_graph=(b_end < num_edges))

        total_loss_tp += loss_tp.item() / num_batches
        total_loss_rel += loss_rel.item() / num_batches

    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    return {
        "total_loss": total_loss_tp * loss_weight_tp + total_loss_rel * loss_weight_rel,
        "loss_type_pair": total_loss_tp,
        "loss_relation": total_loss_rel,
    }


# =============================================================================
# Evaluation
# =============================================================================

@torch.no_grad()
def evaluate(
    model: LinkPredictionModel,
    x: torch.Tensor,
    train_edge_index: torch.Tensor,
    train_edge_type: torch.Tensor,
    eval_edge_index: torch.Tensor,
    pos_type_pair_labels: torch.Tensor,
    pos_relation_labels: torch.Tensor,
    neg_edge_index: torch.Tensor,
    neg_type_pair_labels: torch.Tensor,
    neg_relation_labels: torch.Tensor,
    label_mappings: Dict,
    device: torch.device,
    pos_edge_features: Optional[torch.Tensor] = None,
    neg_edge_features: Optional[torch.Tensor] = None,
) -> Dict:
    """
    Evaluate multi-output link prediction on ALL edges (pos + neg).

    Returns three evaluation views:
    1. Full (pos + neg): measures link prediction capability
    2. Positive-only: comparable to baseline/DL (no negatives)
    3. Negative-only: link detection capability
    """
    model.eval()

    num_pos = eval_edge_index.shape[1]
    num_neg = neg_edge_index.shape[1]
    num_total = num_pos + num_neg

    # Combine on CPU to save GPU memory
    all_src = torch.cat([eval_edge_index[0].cpu(), neg_edge_index[0].cpu()])
    all_dst = torch.cat([eval_edge_index[1].cpu(), neg_edge_index[1].cpu()])
    all_type_pair = torch.cat([pos_type_pair_labels.cpu(), neg_type_pair_labels.cpu()])
    all_relation = torch.cat([pos_relation_labels.cpu(), neg_relation_labels.cpu()])
    all_edge_features = None
    if pos_edge_features is not None and neg_edge_features is not None:
        all_edge_features = torch.cat([pos_edge_features.cpu(), neg_edge_features.cpu()])

    # Encode once
    x_dev = x.to(device)
    ei_dev = train_edge_index.to(device)
    et_dev = train_edge_type.to(device)
    z = model.encode(x_dev, ei_dev, et_dev)

    # Mini-batch decode
    edge_batch_size = 300_000
    all_tp_preds = []
    all_rel_preds = []
    all_tp_probs = []
    all_rel_probs = []

    for b_start in range(0, num_total, edge_batch_size):
        b_end = min(b_start + edge_batch_size, num_total)
        b_src = all_src[b_start:b_end].to(device)
        b_dst = all_dst[b_start:b_end].to(device)
        b_ef = all_edge_features[b_start:b_end].to(device) if all_edge_features is not None else None

        tp_logits, rel_logits = model.decode(z, b_src, b_dst, b_ef, x=x_dev)

        all_tp_preds.append(tp_logits.argmax(dim=1).cpu())
        all_rel_preds.append(rel_logits.argmax(dim=1).cpu())
        all_tp_probs.append(F.softmax(tp_logits, dim=1).cpu())
        all_rel_probs.append(F.softmax(rel_logits, dim=1).cpu())

    tp_preds_t = torch.cat(all_tp_preds)
    rel_preds_t = torch.cat(all_rel_preds)

    # ── Vocabulary consistency: tp == no_edge ⇒ rel = no_edge ────────────
    # Capture raw predictions before the rule is applied so we can report
    # both pre- and post-consistency relation accuracy.
    rel_preds_raw_t = rel_preds_t.clone()
    rel_preds_t = apply_vocabulary_consistency(tp_preds_t, rel_preds_t, label_mappings)

    y_pred_tp = tp_preds_t.numpy()
    y_pred_rel = rel_preds_t.numpy()
    y_pred_rel_raw = rel_preds_raw_t.numpy()
    y_prob_tp = torch.cat(all_tp_probs).numpy()
    y_prob_rel = torch.cat(all_rel_probs).numpy()
    y_true_tp = all_type_pair.numpy()
    y_true_rel = all_relation.numpy()
    conf_tp = y_prob_tp.max(axis=1)
    conf_rel = y_prob_rel.max(axis=1)

    # --- Type pair metrics ---
    tp_metrics = compute_classification_metrics(
        y_true_tp, y_pred_tp, y_prob_tp,
        label_mappings["num_type_pairs"],
        list(label_mappings["idx_to_type_pair"].values()),
    )

    # --- Relation metrics ---
    rel_metrics = compute_classification_metrics(
        y_true_rel, y_pred_rel, y_prob_rel,
        label_mappings["num_relations"],
        list(label_mappings["idx_to_relation"].values()),
    )
    # Pre-consistency relation metrics — for ablation reporting
    rel_metrics_raw = compute_classification_metrics(
        y_true_rel, y_pred_rel_raw, y_prob_rel,
        label_mappings["num_relations"],
        list(label_mappings["idx_to_relation"].values()),
    )

    # --- Joint accuracy ---
    both_correct = (y_pred_tp == y_true_tp) & (y_pred_rel == y_true_rel)
    joint_accuracy = float(both_correct.mean())
    both_correct_raw = (y_pred_tp == y_true_tp) & (y_pred_rel_raw == y_true_rel)
    joint_accuracy_raw = float(both_correct_raw.mean())

    # Threshold-based metrics
    hc_mask = (conf_tp >= CONFIDENCE_THRESHOLD) & (conf_rel >= CONFIDENCE_THRESHOLD)
    hc_count = int(hc_mask.sum())
    hc_joint = float(both_correct[hc_mask].mean()) if hc_count > 0 else 0.0

    # --- Positive-only (comparable to baseline/DL) ---
    pos_tp_m = compute_classification_metrics(
        y_true_tp[:num_pos], y_pred_tp[:num_pos], y_prob_tp[:num_pos],
        label_mappings["num_type_pairs"], list(label_mappings["idx_to_type_pair"].values()))
    pos_rel_m = compute_classification_metrics(
        y_true_rel[:num_pos], y_pred_rel[:num_pos], y_prob_rel[:num_pos],
        label_mappings["num_relations"], list(label_mappings["idx_to_relation"].values()))
    pos_bc = (y_pred_tp[:num_pos] == y_true_tp[:num_pos]) & (y_pred_rel[:num_pos] == y_true_rel[:num_pos])
    pos_joint = float(pos_bc.mean())

    pos_hc = (conf_tp[:num_pos] >= CONFIDENCE_THRESHOLD) & (conf_rel[:num_pos] >= CONFIDENCE_THRESHOLD)
    pos_hc_count = int(pos_hc.sum())
    pos_hc_joint = float(pos_bc[pos_hc].mean()) if pos_hc_count > 0 else 0.0

    # --- Negative-only (link detection) ---
    neg_tp_m = compute_classification_metrics(
        y_true_tp[num_pos:], y_pred_tp[num_pos:], y_prob_tp[num_pos:],
        label_mappings["num_type_pairs"], list(label_mappings["idx_to_type_pair"].values()))
    neg_rel_m = compute_classification_metrics(
        y_true_rel[num_pos:], y_pred_rel[num_pos:], y_prob_rel[num_pos:],
        label_mappings["num_relations"], list(label_mappings["idx_to_relation"].values()))
    neg_bc = (y_pred_tp[num_pos:] == y_true_tp[num_pos:]) & (y_pred_rel[num_pos:] == y_true_rel[num_pos:])
    neg_joint = float(neg_bc.mean())

    # --- Binary link detection ---
    no_edge_rel_idx = label_mappings["relation_to_idx"].get("no_edge")
    if no_edge_rel_idx is not None:
        binary_true = np.array([1] * num_pos + [0] * num_neg)
        binary_pred = (y_pred_rel != no_edge_rel_idx).astype(int)
        link_acc = float((binary_true == binary_pred).mean())
        link_tpr = float(binary_pred[:num_pos].mean()) if num_pos > 0 else 0.0
        link_tnr = float((1 - binary_pred[num_pos:]).mean()) if num_neg > 0 else 0.0
    else:
        link_acc = link_tpr = link_tnr = 0.0

    return {
        "type_pair": tp_metrics,
        "relation_type": rel_metrics,
        "relation_type_raw": rel_metrics_raw,    # pre-consistency, for ablation
        "joint_accuracy": joint_accuracy,
        "joint_accuracy_raw": joint_accuracy_raw,  # pre-consistency, for ablation
        "threshold_metrics": {
            "threshold": CONFIDENCE_THRESHOLD,
            "num_above_threshold": hc_count,
            "pct_above_threshold": round(100 * hc_count / num_total, 1) if num_total > 0 else 0.0,
            "joint_accuracy_above_threshold": hc_joint,
        },
        "sample_counts": {
            "positive": num_pos, "negative": num_neg, "total": num_total,
            "ratio": f"{num_pos}:{num_neg}",
        },
        "positive_only": {
            "type_pair": pos_tp_m, "relation_type": pos_rel_m,
            "joint_accuracy": pos_joint, "num_positive_edges": num_pos,
            "threshold_metrics": {
                "threshold": CONFIDENCE_THRESHOLD,
                "num_above_threshold": pos_hc_count,
                "pct_above_threshold": round(100 * pos_hc_count / num_pos, 1) if num_pos > 0 else 0.0,
                "joint_accuracy_above_threshold": pos_hc_joint,
            },
        },
        "negative_only": {
            "type_pair": neg_tp_m, "relation_type": neg_rel_m,
            "joint_accuracy": neg_joint, "num_negative_edges": num_neg,
        },
        "link_detection": {
            "accuracy": link_acc,
            "true_positive_rate": link_tpr,
            "true_negative_rate": link_tnr,
        },
    }