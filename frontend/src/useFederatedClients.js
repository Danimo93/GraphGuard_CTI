/**
 * useFederatedClients.js — Fetches per-client federated learning results
 * from /api/v1/results/federated/clients and transforms them for the
 * client-specific dashboard views.
 */

import { useState, useEffect, useMemo, useCallback } from "react";

/**
 * Safely fetch federated client results.
 * Falls back to direct fetch if the api.js export is missing.
 */
async function safeFetch() {
  try {
    const mod = await import("./api.js");
    if (typeof mod.fetchFederatedClients === "function") {
      return await mod.fetchFederatedClients();
    }
  } catch (_) { /* fall through */ }
  // Fallback: direct fetch
  try {
    const res = await fetch("/api/v1/results/federated/clients");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (err) {
    console.warn("[FedClients] fetch failed:", err.message);
    return { status: "error", experiments: [] };
  }
}

export function useFederatedClients() {
  const [raw, setRaw] = useState(null);
  const [status, setStatus] = useState("loading");
  const [selectedExpIdx, setSelectedExpIdx] = useState(0);
  const [selectedClientId, setSelectedClientId] = useState(null);

  const refetch = useCallback(() => {
    setStatus("loading");
    safeFetch()
      .then((data) => {
        setRaw(data || {});
        setStatus(data?.status || "pending");
        if (data?.experiments?.length > 0 && selectedClientId === null) {
          setSelectedClientId(0);
        }
      })
      .catch(() => setStatus("error"));
  }, []);

  useEffect(() => {
    refetch();
    const id = setInterval(() => {
      safeFetch()
        .then((data) => {
          if (data?.experiments) {
            setRaw(data);
            setStatus(data.status || "pending");
          }
        })
        .catch(() => {});
    }, 30000);
    return () => clearInterval(id);
  }, []);

  const experiments = useMemo(() => raw?.experiments || [], [raw]);

  const selectedExperiment = useMemo(
    () => experiments[selectedExpIdx] || null,
    [experiments, selectedExpIdx]
  );

  const setSelectedExperiment = useCallback((idx) => {
    setSelectedExpIdx(idx);
    setSelectedClientId(0);
  }, []);

  const allClientsData = useMemo(
    () => selectedExperiment?.clients || [],
    [selectedExperiment]
  );

  const clientData = useMemo(() => {
    if (selectedClientId === null || !allClientsData.length) return null;
    return allClientsData.find((c) => c.client_id === selectedClientId) || null;
  }, [allClientsData, selectedClientId]);

  const clientHistory = useMemo(() => {
    if (selectedClientId === null || !selectedExperiment?.history) return [];
    return selectedExperiment.history
      .filter((r) => r?.per_client)
      .map((round) => {
        const cr = (round.per_client || []).find((c) => c.client_id === selectedClientId);
        return {
          round: round.round,
          train_loss: cr?.train_loss ?? null,
          val_joint_accuracy: cr?.val_joint_accuracy ?? null,
          val_type_pair_accuracy: cr?.val_type_pair_accuracy ?? null,
          val_relation_accuracy: cr?.val_relation_accuracy ?? null,
        };
      });
  }, [selectedExperiment, selectedClientId]);

  const globalHistory = useMemo(() => {
    if (!selectedExperiment?.history) return [];
    return selectedExperiment.history.map((r) => ({
      round: r.round,
      avg_train_loss: r.avg_train_loss,
      avg_val_joint_accuracy: r.avg_val_joint_accuracy,
      avg_val_type_pair_accuracy: r.avg_val_type_pair_accuracy,
      avg_val_relation_accuracy: r.avg_val_relation_accuracy,
    }));
  }, [selectedExperiment]);

  const allClientsHistory = useMemo(() => {
    if (!selectedExperiment?.history) return [];
    return selectedExperiment.history
      .filter((r) => r?.per_client)
      .map((round) => {
        const row = { round: round.round };
        (round.per_client || []).forEach((c) => {
          row[`c${c.client_id}_loss`] = c.train_loss;
          row[`c${c.client_id}_joint`] = c.val_joint_accuracy;
          row[`c${c.client_id}_rel`] = c.val_relation_accuracy;
          row[`c${c.client_id}_tp`] = c.val_type_pair_accuracy;
        });
        return row;
      });
  }, [selectedExperiment]);

  const clientSummaries = useMemo(() => {
    if (!allClientsData.length) return [];
    return allClientsData.map((c) => {
      const tm = c?.test_metrics || {};
      const rt = tm?.relation_type || {};
      const tp = tm?.type_pair || {};
      return {
        client_id: c.client_id ?? 0,
        num_train_edges: c.num_train_edges || 0,
        num_nodes: c.num_nodes || 0,
        ratio: c.ratio || 0,
        source_distribution: c.source_distribution || {},
        rel_acc: rt.accuracy ?? null,
        rel_f1: rt.macro_f1 ?? null,
        tp_acc: tp.accuracy ?? null,
        joint_acc: tm.joint_accuracy ?? null,
        per_class_f1: rt.per_class_f1 || {},
        confusion_matrix: rt.confusion_matrix || null,
        confusion_classes: rt.per_class_f1 ? Object.keys(rt.per_class_f1).sort() : [],
      };
    });
  }, [allClientsData]);

  return {
    status, experiments, selectedExperiment, setSelectedExperiment,
    selectedClientId, setSelectedClientId, clientData, allClientsData,
    clientHistory, globalHistory, allClientsHistory, clientSummaries, refetch,
  };
}
