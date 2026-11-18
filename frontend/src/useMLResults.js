/**
 * useMLResults.js — Fetches live ML results from /api/v1/results/
 * and transforms them into the shape the dashboard components expect.
 *
 * Replaces the hardcoded MULTICLASS_RESULTS, KAPPA_LOOKUP, RELATION_F1
 * constants that were previously in App.jsx.
 */

import { useState, useEffect, useMemo } from "react";
import { fetchResults } from "./api.js";

const GROUP_ORDER = { baselines: 0, deep_learning: 1, gnn: 2, federated: 3 };

export function useMLResults() {
  const [raw, setRaw] = useState(null);
  const [status, setStatus] = useState("loading"); // loading | complete | pending | error

  // ── Fetch on mount + allow refetch ─────────────────────────────────────
  const refetch = () => {
    setStatus("loading");
    fetchResults()
      .then((data) => {
        setRaw(data);
        setStatus(data.status || "pending");
      })
      .catch(() => setStatus("error"));
  };

  useEffect(() => {
    refetch();
    // Poll every 30s if results are pending (HPC might push any moment)
    const id = setInterval(() => {
      fetchResults()
        .then((data) => {
          setRaw(data);
          setStatus(data.status || "pending");
        })
        .catch(() => {});
    }, 30000);
    return () => clearInterval(id);
  }, []);

  // ── Transform into chart-ready shapes ──────────────────────────────────

  /** Flat list of all models for the bar chart + table (matches old MULTICLASS_RESULTS shape) */
  const allModels = useMemo(() => {
    if (!raw?.models?.length) return [];
    return raw.models
      .map((m) => ({
        model: m.name,
        group: m.group === "baselines" ? "baseline" : m.group === "deep_learning" ? "deep" : m.group,
        accuracy: m.rel_acc ?? null,
        macroF1: m.macro_f1 ?? null,
        precision: m.precision ?? null,
        recall: m.recall ?? null,
        kappa: m.cohen_kappa ?? null,
        mcc: m.mcc ?? null,
        rocAuc: m.roc_auc ?? null,
        jointAcc: m.joint_acc ?? null,
        valJoint: m.val_joint_acc ?? null,
        weightedF1: m.weighted_f1 ?? null,
        typePairAcc: m.type_pair_acc ?? null,
        typePairMacroF1: m.type_pair_macro_f1 ?? null,
        typePairPrecision: m.type_pair_precision ?? null,
        typePairRecall: m.type_pair_recall ?? null,
        typePairWeightedF1: m.type_pair_weighted_f1 ?? null,
        typePairKappa: m.type_pair_kappa ?? null,
        typePairMcc: m.type_pair_mcc ?? null,
        tpr: m.link_detection?.true_positive_rate != null ? +(m.link_detection.true_positive_rate * 100).toFixed(2) : null,
        tnr: m.link_detection?.true_negative_rate != null ? +(m.link_detection.true_negative_rate * 100).toFixed(2) : null,
        pctAboveThreshold: m.pct_above_threshold ?? null,
        jointAccAboveThreshold: m.joint_acc_above_threshold ?? null,
        perClassF1: m.per_class_f1 || {},
        run: m.run,
        timestamp: m.timestamp,
        // For the overview model cards
        rel_acc: m.rel_acc,
        joint_acc: m.joint_acc,
        macro_f1: m.macro_f1,
        name: m.name,
        // Training diagnostics & history
        trainingDiagnostics: m.training_diagnostics || null,
        trainingHistory: m.training_history || null,
        config: m.config || null,
        fairnessMetrics: m.fairness_metrics || null,
        communicationMetrics: m.communication_metrics || null,
        link_detection: m.link_detection || null,
      }))
      .sort((a, b) => {
        // Sort by group order, then by accuracy descending
        const ga = GROUP_ORDER[a.group] ?? GROUP_ORDER[a.group === "baseline" ? "baselines" : a.group] ?? 99;
        const gb = GROUP_ORDER[b.group] ?? GROUP_ORDER[b.group === "baseline" ? "baselines" : b.group] ?? 99;
        if (ga !== gb) return ga - gb;
        return (b.accuracy ?? 0) - (a.accuracy ?? 0);
      });
  }, [raw]);

  /** Per-relation F1 for the horizontal bar chart (matches old RELATION_F1 shape) */
  const relationF1 = useMemo(() => {
    if (!raw?.per_relation_f1) return [];
    return Object.entries(raw.per_relation_f1)
      .map(([rel, models]) => ({ relation: rel, ...models }))
      .sort((a, b) => {
        // Sort by first model's F1 descending
        const aMax = Math.max(...Object.values(a).filter((v) => typeof v === "number"));
        const bMax = Math.max(...Object.values(b).filter((v) => typeof v === "number"));
        return bMax - aMax;
      });
  }, [raw]);

  /** Model names that have per-relation F1 data (for bar chart dataKeys) */
  const relationF1Models = useMemo(() => {
    if (!relationF1.length) return [];
    const names = new Set();
    relationF1.forEach((r) => {
      Object.keys(r).forEach((k) => {
        if (k !== "relation") names.add(k);
      });
    });
    const order = { "XGBoost": 0, "Random Forest": 1, "Logistic Regression": 2, "MLP": 3, "LSTM": 4, "CNN": 5, "R-GCN": 6, "GraphSAGE": 7, "GAT": 8, "Fed R-GCN": 9, "Fed GraphSAGE": 10 };
    return [...names].sort((a, b) => (order[a] ?? 99) - (order[b] ?? 99));
  }, [relationF1]);

  /** Kappa lookup (matches old KAPPA_LOOKUP shape) */
  const kappaLookup = useMemo(() => {
    const out = {};
    allModels.forEach((m) => {
      if (m.kappa != null) out[m.model] = m.kappa;
    });
    return out;
  }, [allModels]);

  /** Summary stats for the hero cards */
  const summaryStats = useMemo(() => {
    if (!allModels.length) return null;
    const withData = allModels.filter((m) => m.accuracy != null);
    if (!withData.length) return null;

    const bestAcc = withData.reduce((a, b) => ((a.accuracy ?? 0) > (b.accuracy ?? 0) ? a : b));
    const bestF1 = withData.reduce((a, b) => ((a.macroF1 ?? 0) > (b.macroF1 ?? 0) ? a : b));
    const bestAuc = withData.reduce((a, b) => ((a.rocAuc ?? 0) > (b.rocAuc ?? 0) ? a : b));
    const bestJoint = withData.reduce((a, b) =>
      (a.jointAccAboveThreshold ?? 0) > (b.jointAccAboveThreshold ?? 0) ? a : b
    );

    return {
      bestAccuracy: { value: bestAcc.accuracy, model: bestAcc.model },
      bestMacroF1: { value: bestF1.macroF1, model: bestF1.model },
      bestRocAuc: { value: bestAuc.rocAuc, model: bestAuc.model },
      bestJointThreshold: {
        value: bestJoint.jointAccAboveThreshold,
        model: bestJoint.model,
        threshold: bestJoint.pctAboveThreshold,
      },
    };
  }, [allModels]);

  /** Grouped models for the overview model cards */
  const gnnModels = useMemo(
    () => allModels.filter((m) => m.group === "gnn"),
    [allModels]
  );
  const federatedModels = useMemo(
    () => allModels.filter((m) => m.group === "federated"),
    [allModels]
  );

  /** GNN + Federated pending model names (models expected but not yet available) */
  const pendingModels = useMemo(() => {
    const expected = ["R-GCN", "GraphSAGE", "GAT", "Fed R-GCN", "Fed GraphSAGE", "Fed GAT"];
    const haveNames = allModels.map((m) => m.model);
    // Use prefix matching: "Fed R-GCN" matches "Fed R-GCN (FedAvg)"
    return expected.filter(
      (name) => !haveNames.some((h) => h === name || h.startsWith(name + " "))
    );
  }, [allModels]);

  /** Dataset summary (samples, features, classes) from backend */
  const datasetSummary = useMemo(() => raw?.dataset_summary || {}, [raw]);

  return {
    status,
    raw,
    refetch,
    allModels,
    relationF1,
    relationF1Models,
    kappaLookup,
    confusionMatrices: raw?.confusion_matrices || {},
    summaryStats,
    datasetSummary,
    gnnModels,
    federatedModels,
    pendingModels,
  };
}
