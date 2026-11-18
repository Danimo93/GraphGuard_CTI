"""
ML Helpers — Shared Metrics

Single source of truth for classification metrics used by ALL four
pipelines (Baseline, Deep Learning, GNN Centralized, GNN Federated).

Also provides the shared ``evaluate_multi_output`` function and its
printer, so Baseline and DL don't duplicate ~250 lines each.
"""

from typing import Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    top_k_accuracy_score,
)


# ============================================================================
# Metrics — Single source of truth for ALL pipelines
# ============================================================================

def _expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Expected Calibration Error (ECE).

    Measures how well-calibrated the predicted probabilities are.
    Lower is better (0 = perfectly calibrated).
    """
    if y_prob.ndim == 2:
        confidences = y_prob.max(axis=1)
        predictions = y_prob.argmax(axis=1)
        accuracies = (predictions == y_true).astype(float)
    else:
        confidences = np.where(y_prob >= 0.5, y_prob, 1.0 - y_prob)
        predictions = (y_prob >= 0.5).astype(int)
        accuracies = (predictions == y_true).astype(float)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        in_bin = (confidences > lo) & (confidences <= hi)
        count = in_bin.sum()
        if count == 0:
            continue
        avg_conf = confidences[in_bin].mean()
        avg_acc = accuracies[in_bin].mean()
        ece += (count / len(confidences)) * abs(avg_acc - avg_conf)

    return float(ece)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int,
    class_names: List[str],
) -> Dict:
    """
    Comprehensive classification metrics used by ALL four pipelines.

    This is the **single source of truth** — every pipeline calls this
    function to guarantee identical metric definitions for fair comparison.

    Returns:
        Dict with accuracy, f1 variants, kappa, mcc, roc_auc, log_loss,
        top_k_accuracy, ECE, per_class breakdowns, classification_report,
        and confusion_matrix.
    """
    import warnings

    all_labels = list(range(num_classes))

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
        warnings.filterwarnings("ignore", message="Only one class is present in y_true")

        metrics: Dict = {}

        # ── 1. Accuracy variants ─────────────────────────────────────────
        metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
        metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))

        # ── 2. F1 / Precision / Recall ───────────────────────────────────
        for avg in ("macro", "weighted", "micro"):
            metrics[f"{avg}_f1"] = float(
                f1_score(y_true, y_pred, average=avg,
                         labels=all_labels, zero_division=0)
            )
            metrics[f"{avg}_precision"] = float(
                precision_score(y_true, y_pred, average=avg,
                                labels=all_labels, zero_division=0)
            )
            metrics[f"{avg}_recall"] = float(
                recall_score(y_true, y_pred, average=avg,
                             labels=all_labels, zero_division=0)
            )

        # ── 3. Agreement / correlation ───────────────────────────────────
        metrics["cohen_kappa"] = float(cohen_kappa_score(y_true, y_pred))
        metrics["mcc"] = float(matthews_corrcoef(y_true, y_pred))

        # ── 4. ROC-AUC (one-vs-rest, macro) ──────────────────────────────
        try:
            unique_classes = np.unique(y_true)
            if len(unique_classes) > 1 and y_prob.shape[1] == num_classes:
                per_class_auc = []
                for cls in unique_classes:
                    binary_true = (y_true == cls).astype(int)
                    if binary_true.sum() == 0 or binary_true.sum() == len(binary_true):
                        continue
                    per_class_auc.append(roc_auc_score(binary_true, y_prob[:, cls]))
                metrics["roc_auc"] = float(np.mean(per_class_auc)) if per_class_auc else 0.0
            else:
                metrics["roc_auc"] = 0.0
        except (ValueError, IndexError):
            metrics["roc_auc"] = 0.0

        # ── 5. Log-loss ──────────────────────────────────────────────────
        try:
            y_prob_clipped = np.clip(y_prob, 1e-15, 1.0 - 1e-15)
            metrics["log_loss"] = float(
                log_loss(y_true, y_prob_clipped, labels=all_labels)
            )
        except (ValueError, IndexError):
            metrics["log_loss"] = float("nan")

        # ── 6. Top-K accuracy ────────────────────────────────────────────
        for k in (3, 5):
            if num_classes > k:
                try:
                    metrics[f"top_{k}_accuracy"] = float(
                        top_k_accuracy_score(y_true, y_prob, k=k, labels=all_labels)
                    )
                except (ValueError, IndexError):
                    metrics[f"top_{k}_accuracy"] = float("nan")
            else:
                metrics[f"top_{k}_accuracy"] = 1.0

        # ── 7. Expected Calibration Error ────────────────────────────────
        metrics["expected_calibration_error"] = _expected_calibration_error(
            y_true, y_prob, n_bins=10
        )

        # ── 8. Per-class F1, Precision, Recall ───────────────────────────
        per_f1 = f1_score(y_true, y_pred, average=None,
                          labels=all_labels, zero_division=0)
        per_prec = precision_score(y_true, y_pred, average=None,
                                   labels=all_labels, zero_division=0)
        per_rec = recall_score(y_true, y_pred, average=None,
                               labels=all_labels, zero_division=0)

        metrics["per_class_f1"] = {
            class_names[i]: float(per_f1[i]) for i in range(num_classes)
        }
        metrics["per_class_precision"] = {
            class_names[i]: float(per_prec[i]) for i in range(num_classes)
        }
        metrics["per_class_recall"] = {
            class_names[i]: float(per_rec[i]) for i in range(num_classes)
        }

        # ── 9. Classification report ─────────────────────────────────────
        metrics["classification_report"] = classification_report(
            y_true, y_pred,
            labels=all_labels,
            target_names=class_names[:num_classes],
            zero_division=0,
            output_dict=True,
        )

        # ── 10. Confusion matrix ─────────────────────────────────────────
        metrics["confusion_matrix"] = confusion_matrix(
            y_true, y_pred, labels=all_labels,
        ).tolist()

    return metrics


# ============================================================================
# Multi-Output Evaluation — shared by Baseline and Deep Learning
# ============================================================================

# Default confidence threshold for threshold-based metrics
CONFIDENCE_THRESHOLD = 0.8


def evaluate_multi_output(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob_tp: np.ndarray,
    y_prob_rel: np.ndarray,
    le_type_pair,
    le_relation,
    pos_mask: np.ndarray = None,
) -> dict:
    """
    Evaluate multi-output classification with per-task + joint metrics.

    Used by both Baseline and DL pipelines. Computes:
    - Per-task metrics (type_pair, relation_type)
    - Joint accuracy (both tasks correct)
    - Threshold-based metrics
    - Positive-only, negative-only, and binary link detection metrics
    """
    y_true_tp = y_true[:, 0]
    y_true_rel = y_true[:, 1]
    y_pred_tp = y_pred[:, 0]
    y_pred_rel = y_pred[:, 1]

    num_tp_classes = len(le_type_pair.classes_)
    num_rel_classes = len(le_relation.classes_)
    tp_names = list(le_type_pair.classes_)
    rel_names = list(le_relation.classes_)

    tp_metrics = compute_classification_metrics(
        y_true_tp, y_pred_tp, y_prob_tp, num_tp_classes, tp_names,
    )
    rel_metrics = compute_classification_metrics(
        y_true_rel, y_pred_rel, y_prob_rel, num_rel_classes, rel_names,
    )

    both_correct = (y_pred_tp == y_true_tp) & (y_pred_rel == y_true_rel)
    joint_accuracy = float(both_correct.mean())

    # Threshold-based metrics
    conf_tp = y_prob_tp.max(axis=1)
    conf_rel = y_prob_rel.max(axis=1)
    high_conf_mask = (conf_tp >= CONFIDENCE_THRESHOLD) & (conf_rel >= CONFIDENCE_THRESHOLD)

    if high_conf_mask.sum() > 0:
        hc_joint_acc = float(both_correct[high_conf_mask].mean())
        hc_count = int(high_conf_mask.sum())
    else:
        hc_joint_acc = 0.0
        hc_count = 0

    result = {
        "type_pair": tp_metrics,
        "relation_type": rel_metrics,
        "joint_accuracy": joint_accuracy,
        "threshold_metrics": {
            "threshold": CONFIDENCE_THRESHOLD,
            "num_above_threshold": hc_count,
            "pct_above_threshold": round(100 * hc_count / len(y_true), 1),
            "joint_accuracy_above_threshold": hc_joint_acc,
        },
    }

    if pos_mask is not None and pos_mask.any():
        pm = pos_mask
        p_tp_metrics = compute_classification_metrics(
            y_true_tp[pm], y_pred_tp[pm], y_prob_tp[pm], num_tp_classes, tp_names,
        )
        p_rel_metrics = compute_classification_metrics(
            y_true_rel[pm], y_pred_rel[pm], y_prob_rel[pm], num_rel_classes, rel_names,
        )
        p_both = (y_pred_tp[pm] == y_true_tp[pm]) & (y_pred_rel[pm] == y_true_rel[pm])
        p_joint = float(p_both.mean())

        p_conf_tp = conf_tp[pm]
        p_conf_rel = conf_rel[pm]
        p_hc_mask = (p_conf_tp >= CONFIDENCE_THRESHOLD) & (p_conf_rel >= CONFIDENCE_THRESHOLD)
        p_hc_count = int(p_hc_mask.sum())
        p_hc_joint = float(p_both[p_hc_mask].mean()) if p_hc_count > 0 else 0.0

        result["positive_only"] = {
            "type_pair": p_tp_metrics, "relation_type": p_rel_metrics,
            "joint_accuracy": p_joint,
            "num_positive_edges": int(pm.sum()),
            "threshold_metrics": {
                "threshold": CONFIDENCE_THRESHOLD,
                "num_above_threshold": p_hc_count,
                "pct_above_threshold": round(100 * p_hc_count / pm.sum(), 1) if pm.sum() > 0 else 0.0,
                "joint_accuracy_above_threshold": p_hc_joint,
            },
        }

        nm = ~pos_mask
        num_neg = int(nm.sum())
        if num_neg > 0:
            n_tp_metrics = compute_classification_metrics(
                y_true_tp[nm], y_pred_tp[nm], y_prob_tp[nm], num_tp_classes, tp_names,
            )
            n_rel_metrics = compute_classification_metrics(
                y_true_rel[nm], y_pred_rel[nm], y_prob_rel[nm], num_rel_classes, rel_names,
            )
            n_both = (y_pred_tp[nm] == y_true_tp[nm]) & (y_pred_rel[nm] == y_true_rel[nm])
            result["negative_only"] = {
                "type_pair": n_tp_metrics, "relation_type": n_rel_metrics,
                "joint_accuracy": float(n_both.mean()),
                "num_negative_edges": num_neg,
            }

        no_edge_rel_idx = None
        for idx, cls in enumerate(le_relation.classes_):
            if cls == "no_edge":
                no_edge_rel_idx = idx
                break

        num_pos = int(pm.sum())
        if no_edge_rel_idx is not None:
            binary_true = pos_mask.astype(int)
            binary_pred = (y_pred_rel != no_edge_rel_idx).astype(int)
            link_det_acc = float((binary_true == binary_pred).mean())
            link_tpr = float(binary_pred[pm].mean()) if num_pos > 0 else 0.0
            link_tnr = float((1 - binary_pred[nm]).mean()) if num_neg > 0 else 0.0
        else:
            link_det_acc, link_tpr, link_tnr = 0.0, 0.0, 0.0

        result["link_detection"] = {
            "accuracy": link_det_acc,
            "true_positive_rate": link_tpr,
            "true_negative_rate": link_tnr,
        }
        result["sample_counts"] = {
            "positive": num_pos, "negative": num_neg,
            "total": len(y_true), "ratio": f"{num_pos}:{num_neg}",
        }

    return result


def print_multi_output_results(model_name: str, metrics: dict):
    """Pretty-print multi-output evaluation results."""
    print()
    print("=" * 70)
    print(f"RESULTS: {model_name} (Multi-Output)")
    print("=" * 70)

    for task_name in ["type_pair", "relation_type"]:
        m = metrics[task_name]
        label = "Task 1: type_pair" if task_name == "type_pair" else "Task 2: relation_type"
        print(f"\n--- {label} ---")
        print(f"  Accuracy:     {m['accuracy']:.4f}")
        print(f"  Macro F1:     {m['macro_f1']:.4f}")
        print(f"  Weighted F1:  {m['weighted_f1']:.4f}")
        print(f"  ROC-AUC:      {m['roc_auc']:.4f}")
        print(f"  Kappa:        {m['cohen_kappa']:.4f}")
        print(f"  MCC:          {m['mcc']:.4f}")

    print(f"\n--- Joint Metrics ---")
    print(f"  Joint Accuracy (test):             {metrics['joint_accuracy']:.4f}")
    print(f"  Joint Accuracy (val):              {metrics.get('val_joint_accuracy', 0.0):.4f}")
    tm = metrics["threshold_metrics"]
    print(f"  Predictions above threshold ({tm['threshold']}): {tm['num_above_threshold']:,} "
          f"({tm['pct_above_threshold']:.1f}%)")
    print(f"  Joint Accuracy (above threshold):  {tm['joint_accuracy_above_threshold']:.4f}")

    sc = metrics.get("sample_counts")
    if sc:
        print(f"\n  Samples: {sc['positive']} pos + {sc['negative']} neg = "
              f"{sc['total']} (ratio {sc['ratio']})")

    pos = metrics.get("positive_only")
    if pos:
        print(f"\n--- Positive-Only (real edges only) ---")
        print(f"  Type pair accuracy:    {pos['type_pair']['accuracy']:.4f}  "
              f"macro F1: {pos['type_pair']['macro_f1']:.4f}")
        print(f"  Relation accuracy:     {pos['relation_type']['accuracy']:.4f}  "
              f"macro F1: {pos['relation_type']['macro_f1']:.4f}")
        print(f"  Joint accuracy:        {pos['joint_accuracy']:.4f}")

    neg = metrics.get("negative_only")
    if neg:
        print(f"\n--- Negative-Only (link detection capability) ---")
        print(f"  Type pair accuracy:    {neg['type_pair']['accuracy']:.4f}  "
              f"macro F1: {neg['type_pair']['macro_f1']:.4f}")
        print(f"  Relation accuracy:     {neg['relation_type']['accuracy']:.4f}  "
              f"macro F1: {neg['relation_type']['macro_f1']:.4f}")
        print(f"  Joint accuracy:        {neg['joint_accuracy']:.4f}")

    ld = metrics.get("link_detection")
    if ld:
        print(f"\n--- Binary Link Detection (real vs fake) ---")
        print(f"  Overall accuracy:      {ld['accuracy']:.4f}")
        print(f"  True positive rate:    {ld['true_positive_rate']:.4f}  (real edges → real)")
        print(f"  True negative rate:    {ld['true_negative_rate']:.4f}  (fake edges → fake)")

