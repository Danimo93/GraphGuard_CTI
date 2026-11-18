"""
ANOVA analysis on ML model results.

Place at: backend/app/v1/results/anova.py

Computes three statistical tests on per-relation F1 scores from
data/experiments/*/results_*.json:

  1. One-way ANOVA across the 4 tiers (baseline / DL / centralized GNN / federated)
     - tests whether tier explains variation in per-relation F1
     - Tukey HSD post-hoc identifies which tier pairs differ
  2. Two-way ANOVA: paradigm (Centralized vs Federated) × architecture (R-GCN/GraphSAGE/GAT)
     - tests main effects + interaction (e.g. "does FL hurt GAT more than R-GCN?")
  3. One-way ANOVA across federated clients (per-relation F1 across clients within a run)
     - tests whether federated clients converge to comparable performance (fairness)

Each test reports F-statistic, p-value, df, effect size (eta-squared),
and Tukey HSD post-hoc for significant one-way tests.

NOTE: With per-relation F1 as the unit of analysis, n=23-26 obs per group is typical.
This is appropriate sample size for ANOVA — large enough for the F distribution,
small enough that effect sizes (η²) carry as much weight as p-values in interpretation.
"""

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd


# ── Tier classification (matches results_routes.py) ────────────────────────
def _classify_dir(dirname: str) -> str:
    d = dirname.lower()
    if d.startswith("federated_"):
        return "federated"
    if d.startswith("gnn_"):
        return "gnn"
    if d.startswith("dl_"):
        return "deep_learning"
    if d.startswith("baseline_"):
        return "baselines"
    return "baselines"


_ARCH_MAP = {
    "rgcn": "R-GCN",
    "graphsage": "GraphSAGE",
    "gat": "GAT",
    "xgboost": "XGBoost",
    "random_forest": "Random Forest",
    "logistic_regression": "Logistic Regression",
    "cnn": "CNN",
    "lstm": "LSTM",
    "mlp": "MLP",
}

_TIER_LABEL = {
    "baselines": "Baseline",
    "deep_learning": "Deep Learning",
    "gnn": "Centralized GNN",
    "federated": "Federated GNN",
}


# ── Effect size: eta-squared (one-way) and partial eta-squared (two-way) ──
def _eta_squared(ss_between: float, ss_total: float) -> float:
    return float(ss_between / ss_total) if ss_total > 0 else 0.0


def _effect_label(eta_sq: float) -> str:
    """Cohen's conventional thresholds for eta-squared."""
    if eta_sq < 0.01:
        return "negligible"
    if eta_sq < 0.06:
        return "small"
    if eta_sq < 0.14:
        return "medium"
    return "large"


def _signif_label(p: float) -> str:
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"


# ── Data loader: walk experiments dir → tidy long-format DataFrame ────────
def _load_long_format(experiments_dir: Path) -> pd.DataFrame:
    """
    Build a long-format DataFrame:
        tier | paradigm | architecture | model | strategy | run | relation | f1
    One row per (latest_run, relation_type) combination per model.
    """
    rows = []
    if not experiments_dir.exists():
        return pd.DataFrame(rows)

    for run_dir in sorted(experiments_dir.iterdir(), reverse=True):
        if not run_dir.is_dir():
            continue
        tier = _classify_dir(run_dir.name)
        # Take the latest results file per run dir (matches existing dashboard logic)
        result_files = sorted(run_dir.glob("results_*.json"), reverse=True)
        if not result_files:
            continue
        latest = result_files[0]
        try:
            with open(latest) as f:
                data = json.load(f)
        except Exception:
            continue

        raw_model = (data.get("model") or "").lower()
        strategy = (data.get("strategy") or "").lower()
        architecture = _ARCH_MAP.get(raw_model, raw_model)
        paradigm = "Federated" if tier == "federated" else "Centralized"
        model_label = (
            f"Fed {architecture} ({strategy.capitalize() or 'FedAvg'})"
            if tier == "federated"
            else architecture
        )

        # Prefer full-graph eval for federated (fair vs centralized); fall back
        metrics = (
            data.get("metrics")
            or data.get("full_graph_test_metrics")
            or data.get("test_metrics")
            or {}
        )
        rt = metrics.get("relation_type", {})
        per_class_f1 = rt.get("per_class_f1") or {}
        if not per_class_f1:
            continue

        for relation, f1 in per_class_f1.items():
            try:
                f1f = float(f1)
            except Exception:
                continue
            if math.isnan(f1f):
                continue
            rows.append({
                "tier": tier,
                "tier_label": _TIER_LABEL.get(tier, tier),
                "paradigm": paradigm,
                "architecture": architecture,
                "model": model_label,
                "strategy": strategy,
                "run": run_dir.name,
                "relation": relation,
                "f1": f1f,
            })

    return pd.DataFrame(rows)


def _load_federated_clients(experiments_dir: Path) -> pd.DataFrame:
    """
    Build a long-format DataFrame of per-client per-relation F1:
        run | model | strategy | client_id | ratio | relation | f1
    Used for the client fairness ANOVA (one-way, factor=client).
    """
    rows = []
    if not experiments_dir.exists():
        return pd.DataFrame(rows)

    for run_dir in sorted(experiments_dir.iterdir(), reverse=True):
        if not run_dir.is_dir() or not run_dir.name.lower().startswith("federated_"):
            continue
        result_files = sorted(run_dir.glob("results_*.json"), reverse=True)
        if not result_files:
            continue
        try:
            with open(result_files[0]) as f:
                data = json.load(f)
        except Exception:
            continue

        client_results = data.get("client_results") or []
        if not client_results:
            continue

        raw_model = (data.get("model") or "").lower()
        strategy = (data.get("strategy") or "fedavg").lower()
        arch = _ARCH_MAP.get(raw_model, raw_model)

        for c in client_results:
            cid = c.get("client_id")
            ratio = c.get("ratio")
            rt = (c.get("test_metrics") or {}).get("relation_type", {})
            per_class_f1 = rt.get("per_class_f1") or {}
            for relation, f1 in per_class_f1.items():
                try:
                    f1f = float(f1)
                except Exception:
                    continue
                if math.isnan(f1f):
                    continue
                rows.append({
                    "run": run_dir.name,
                    "architecture": arch,
                    "strategy": strategy,
                    "client_id": int(cid) if cid is not None else -1,
                    "ratio": ratio,
                    "relation": relation,
                    "f1": f1f,
                })

    return pd.DataFrame(rows)


# ── Test 1: One-way ANOVA across tiers ────────────────────────────────────
def _test_one_way_tiers(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"status": "empty"}

    tiers = ["baselines", "deep_learning", "gnn", "federated"]
    groups = [df.loc[df["tier"] == t, "f1"].values for t in tiers]
    groups = [g for g in groups if len(g) >= 2]
    if len(groups) < 2:
        return {"status": "insufficient_data", "tiers_present": [t for t in tiers if len(df[df.tier == t]) >= 2]}

    # F-test
    F, p = stats.f_oneway(*groups)
    # Eta-squared via the OLS path (cleaner — gives df + SS in one place)
    model = ols("f1 ~ C(tier)", data=df).fit()
    table = anova_lm(model, typ=2)
    ss_between = float(table.loc["C(tier)", "sum_sq"])
    ss_resid = float(table.loc["Residual", "sum_sq"])
    df_between = int(table.loc["C(tier)", "df"])
    df_resid = int(table.loc["Residual", "df"])
    eta_sq = _eta_squared(ss_between, ss_between + ss_resid)

    # Group means + n
    group_summary = []
    for t in tiers:
        sub = df.loc[df["tier"] == t, "f1"]
        if len(sub) == 0:
            continue
        group_summary.append({
            "tier": t,
            "label": _TIER_LABEL.get(t, t),
            "n": int(len(sub)),
            "mean_f1": round(float(sub.mean()), 4),
            "std_f1": round(float(sub.std(ddof=1)) if len(sub) > 1 else 0.0, 4),
            "median_f1": round(float(sub.median()), 4),
            "q25": round(float(sub.quantile(0.25)), 4),
            "q75": round(float(sub.quantile(0.75)), 4),
            "min_f1": round(float(sub.min()), 4),
            "max_f1": round(float(sub.max()), 4),
            "f1_values": [round(float(v), 4) for v in sub.values],
        })

    # Tukey HSD post-hoc — uses tier labels for readability
    tukey_rows = []
    try:
        labels = df["tier"].map(_TIER_LABEL).fillna(df["tier"]).values
        tk = pairwise_tukeyhsd(df["f1"].values, labels, alpha=0.05)
        for row in tk.summary().data[1:]:  # skip header
            g1, g2, meandiff, p_adj, lower, upper, reject = row
            tukey_rows.append({
                "group_a": str(g1),
                "group_b": str(g2),
                "mean_diff": round(float(meandiff), 4),
                "p_adj": round(float(p_adj), 6),
                "ci_low": round(float(lower), 4),
                "ci_high": round(float(upper), 4),
                "reject_h0": bool(reject),
                "signif": _signif_label(float(p_adj)),
            })
    except Exception as e:
        tukey_rows = [{"error": str(e)}]

    return {
        "status": "ok",
        "test": "one_way_anova",
        "factor": "tier",
        "F": round(float(F), 4),
        "p_value": float(p) if not math.isnan(p) else None,
        "df_between": df_between,
        "df_residual": df_resid,
        "eta_squared": round(eta_sq, 4),
        "effect_size": _effect_label(eta_sq),
        "signif": _signif_label(float(p)) if not math.isnan(p) else "ns",
        "n_total": int(len(df)),
        "groups": group_summary,
        "tukey_hsd": tukey_rows,
        "interpretation": (
            f"Tier explains {eta_sq*100:.1f}% of variation in per-relation F1 "
            f"({_effect_label(eta_sq)} effect)."
        ),
    }


# ── Test 2: Two-way ANOVA — paradigm × architecture ──────────────────────
def _test_two_way_paradigm_arch(df: pd.DataFrame) -> dict:
    """
    Restrict to the architectures present in BOTH centralized and federated
    paradigms (i.e. R-GCN, GraphSAGE, GAT). This makes the design balanced.
    """
    if df.empty:
        return {"status": "empty"}

    gnn_archs = ["R-GCN", "GraphSAGE", "GAT"]
    sub = df[df["architecture"].isin(gnn_archs) & df["tier"].isin(["gnn", "federated"])].copy()
    if sub.empty or sub["paradigm"].nunique() < 2 or sub["architecture"].nunique() < 2:
        return {"status": "insufficient_data"}

    # Two-way with interaction
    model = ols("f1 ~ C(paradigm) * C(architecture)", data=sub).fit()
    table = anova_lm(model, typ=2)

    rows = {}
    ss_resid = float(table.loc["Residual", "sum_sq"])
    df_resid = int(table.loc["Residual", "df"])

    for term in ["C(paradigm)", "C(architecture)", "C(paradigm):C(architecture)"]:
        if term not in table.index:
            continue
        ss = float(table.loc[term, "sum_sq"])
        df_t = int(table.loc[term, "df"])
        F = float(table.loc[term, "F"])
        p = float(table.loc[term, "PR(>F)"])
        # Partial eta squared = SS_effect / (SS_effect + SS_residual)
        partial_eta = ss / (ss + ss_resid) if (ss + ss_resid) > 0 else 0.0
        label = {
            "C(paradigm)": "Paradigm (main effect)",
            "C(architecture)": "Architecture (main effect)",
            "C(paradigm):C(architecture)": "Paradigm × Architecture (interaction)",
        }[term]
        rows[term] = {
            "label": label,
            "F": round(F, 4),
            "p_value": round(p, 6),
            "df": df_t,
            "df_residual": df_resid,
            "partial_eta_squared": round(partial_eta, 4),
            "effect_size": _effect_label(partial_eta),
            "signif": _signif_label(p),
        }

    # Cell means (paradigm × architecture)
    cell_means = []
    for paradigm in ["Centralized", "Federated"]:
        for arch in gnn_archs:
            cell = sub[(sub["paradigm"] == paradigm) & (sub["architecture"] == arch)]
            if len(cell) == 0:
                continue
            cell_means.append({
                "paradigm": paradigm,
                "architecture": arch,
                "label": f"{paradigm[0]}·{arch}",  # e.g. "C·GAT" / "F·GAT"
                "n": int(len(cell)),
                "mean_f1": round(float(cell["f1"].mean()), 4),
                "std_f1": round(float(cell["f1"].std(ddof=1)) if len(cell) > 1 else 0.0, 4),
                "median_f1": round(float(cell["f1"].median()), 4),
                "q25": round(float(cell["f1"].quantile(0.25)), 4),
                "q75": round(float(cell["f1"].quantile(0.75)), 4),
                "min_f1": round(float(cell["f1"].min()), 4),
                "max_f1": round(float(cell["f1"].max()), 4),
                "f1_values": [round(float(v), 4) for v in cell["f1"].values],
            })

    return {
        "status": "ok",
        "test": "two_way_anova",
        "factors": ["paradigm", "architecture"],
        "n_total": int(len(sub)),
        "effects": rows,
        "cell_means": cell_means,
        "interpretation": _two_way_interpretation(rows),
    }


def _two_way_interpretation(rows: dict) -> str:
    parts = []
    for term, info in rows.items():
        if info["p_value"] < 0.05:
            parts.append(
                f"{info['label']}: F={info['F']}, p={info['p_value']:.4f} "
                f"({info['effect_size']} effect)"
            )
    if not parts:
        return "No significant main effects or interaction at α=0.05."
    return "Significant: " + "; ".join(parts) + "."


# ── Test 3: One-way ANOVA across federated clients (fairness) ────────────
def _test_client_fairness(df_clients: pd.DataFrame) -> dict:
    """
    For each federated run, test whether per-relation F1 differs significantly
    across the 4 clients. Non-significant → fairness; significant → unequal.
    """
    if df_clients.empty:
        return {"status": "empty"}

    per_run = []
    for run, run_df in df_clients.groupby("run"):
        groups = [run_df.loc[run_df["client_id"] == c, "f1"].values
                  for c in sorted(run_df["client_id"].unique())]
        groups = [g for g in groups if len(g) >= 2]
        if len(groups) < 2:
            continue

        F, p = stats.f_oneway(*groups)
        # Eta-squared
        try:
            model = ols("f1 ~ C(client_id)", data=run_df).fit()
            tbl = anova_lm(model, typ=2)
            ss_b = float(tbl.loc["C(client_id)", "sum_sq"])
            ss_r = float(tbl.loc["Residual", "sum_sq"])
            eta_sq = _eta_squared(ss_b, ss_b + ss_r)
        except Exception:
            eta_sq = 0.0

        meta = run_df.iloc[0]
        per_run.append({
            "run": run,
            "architecture": meta["architecture"],
            "strategy": meta["strategy"],
            "n_clients": int(run_df["client_id"].nunique()),
            "n_observations": int(len(run_df)),
            "F": round(float(F), 4) if not math.isnan(F) else None,
            "p_value": round(float(p), 6) if not math.isnan(p) else None,
            "eta_squared": round(eta_sq, 4),
            "effect_size": _effect_label(eta_sq),
            "signif": _signif_label(float(p)) if not math.isnan(p) else "ns",
            "fairness": "fair" if (not math.isnan(p) and p >= 0.05) else "unfair",
            "client_means": [
                {
                    "client_id": int(cid),
                    "n": int(len(run_df[run_df["client_id"] == cid])),
                    "mean_f1": round(float(run_df.loc[run_df["client_id"] == cid, "f1"].mean()), 4),
                    "std_f1": round(float(run_df.loc[run_df["client_id"] == cid, "f1"].std(ddof=1))
                                    if len(run_df[run_df["client_id"] == cid]) > 1 else 0.0, 4),
                    "ratio": float(run_df.loc[run_df["client_id"] == cid, "ratio"].iloc[0])
                             if len(run_df[run_df["client_id"] == cid]) > 0 else None,
                    "f1_values": [round(float(v), 4) for v in run_df.loc[run_df["client_id"] == cid, "f1"].values],
                }
                for cid in sorted(run_df["client_id"].unique())
            ],
        })

    # ── Aggregate violin: per-client F1 across ALL runs ───────────────────
    # Answers "does client position systematically affect F1?"
    aggregate_per_client = []
    if not df_clients.empty:
        for cid in sorted(df_clients["client_id"].unique()):
            sub = df_clients.loc[df_clients["client_id"] == cid, "f1"]
            if len(sub) < 2:
                continue
            aggregate_per_client.append({
                "client_id": int(cid),
                "label": f"Client {int(cid)}",
                "n": int(len(sub)),
                "mean_f1": round(float(sub.mean()), 4),
                "std_f1": round(float(sub.std(ddof=1)), 4),
                "median_f1": round(float(sub.median()), 4),
                "q25": round(float(sub.quantile(0.25)), 4),
                "q75": round(float(sub.quantile(0.75)), 4),
                "min_f1": round(float(sub.min()), 4),
                "max_f1": round(float(sub.max()), 4),
                "f1_values": [round(float(v), 4) for v in sub.values],
            })

    return {
        "status": "ok" if per_run else "insufficient_data",
        "test": "one_way_anova_per_run",
        "factor": "client_id",
        "runs": per_run,
        "aggregate_per_client": aggregate_per_client,
        "interpretation": (
            f"{sum(1 for r in per_run if r['fairness'] == 'fair')}/{len(per_run)} "
            f"federated runs show client fairness (no significant per-client F1 differences at α=0.05)."
            if per_run else "No federated runs available."
        ),
    }


# ── Public entry point ────────────────────────────────────────────────────
def compute_anova(experiments_dir: Path) -> dict:
    """
    Runs all three ANOVA tests and returns a single payload.
    """
    df = _load_long_format(experiments_dir)
    df_clients = _load_federated_clients(experiments_dir)

    return {
        "n_models": int(df["model"].nunique()) if not df.empty else 0,
        "n_relations": int(df["relation"].nunique()) if not df.empty else 0,
        "n_observations": int(len(df)),
        "tier_anova": _test_one_way_tiers(df),
        "two_way_anova": _test_two_way_paradigm_arch(df),
        "client_fairness_anova": _test_client_fairness(df_clients),
    }
