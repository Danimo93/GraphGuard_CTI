"""
EDA ANOVA precompute.

Place at: backend/ml/eda/anova_precompute.py

Computes one-way ANOVAs on numeric features in the flat-CSV dataset, grouped by:
  • relation_type   — does feature X discriminate between relation classes?
  • src_type        — does feature X differ across source-node types?
  • dst_type        — does feature X differ across destination-node types?

For each (feature, grouping) pair we report:
  F-statistic, p-value, eta-squared (effect size), per-group means/stds.

Also computes Tukey HSD post-hoc for the top-K most discriminative features
(sorted by eta-squared, since with N=250k+ all p-values become numerically zero).

Output: data/eda/anova_summary.json

Run:
    cd backend
    python -m ml.eda.anova_precompute
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd


# ── Paths ─────────────────────────────────────────────────────────────────
_ROOT = Path(__file__).parent.parent.parent       # backend/
DATA_DIR = _ROOT / "data"
ML_DIR = DATA_DIR / "ml"
OUT_FILE = DATA_DIR / "eda" / "anova_summary.json"

# Subsample so ANOVA isn't dominated by trivially-significant p-values.
# With N=250k and 24 groups, F-tests become numerically unstable — eta² is the
# real signal anyway. We keep a representative random sample for the test.
SAMPLE_SIZE = 20000  # rows
RANDOM_STATE = 42

# Numeric features with semantic meaning to test (auto-detected from CSV).
# These are graph-topology and structural features.
TOPOLOGY_FEATURES = [
    "adamic_adar", "common_neighbours", "jaccard_index", "shared_sources",
    "src_degree", "dst_degree", "type_pair_density", "value_substring",
]
FLAG_FEATURES = [
    "src_has_dot", "src_has_slash", "src_has_colon", "src_is_hash",
    "dst_has_dot", "dst_has_slash", "dst_has_colon", "dst_is_hash",
]
SOURCE_FEATURES = [
    "src_from_alienvault", "src_from_malwarebazaar",
    "src_from_threatfox", "src_from_urlhaus",
    "dst_from_alienvault", "dst_from_malwarebazaar",
    "dst_from_threatfox", "dst_from_urlhaus",
]


# ── Helpers ───────────────────────────────────────────────────────────────
def _signif_label(p: float) -> str:
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"


def _effect_label(eta_sq: float) -> str:
    if eta_sq < 0.01: return "negligible"
    if eta_sq < 0.06: return "small"
    if eta_sq < 0.14: return "medium"
    return "large"


def _sanitize(obj):
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    return obj


def find_dataset_csv() -> Path:
    """Find the flat-CSV dataset under data/ml/."""
    for name in ("multiclass_link_prediction.csv", "multiclass_link_prediction_250k.csv"):
        p = ML_DIR / name
        if p.exists():
            return p
    # Fallback: any CSV with 'multiclass' in the name
    matches = list(ML_DIR.glob("*multiclass*.csv"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"No flat-CSV dataset found under {ML_DIR}")


# ── One-way ANOVA per (feature, grouping) ────────────────────────────────
def _one_way_anova(df: pd.DataFrame, feature: str, grouping: str) -> dict:
    """
    One-way ANOVA: feature ~ grouping.
    Returns F, p, eta_sq, per-group summaries. Skips if degenerate.
    """
    sub = df[[feature, grouping]].dropna()
    # Drop groups with <5 obs (won't survive ANOVA assumptions)
    counts = sub[grouping].value_counts()
    keep = counts[counts >= 5].index
    sub = sub[sub[grouping].isin(keep)]
    if sub[grouping].nunique() < 2 or len(sub) < 30:
        return {"status": "insufficient_data"}

    # Skip constant features (zero variance)
    if sub[feature].std(ddof=1) == 0:
        return {"status": "zero_variance"}

    groups = [sub.loc[sub[grouping] == g, feature].values for g in sub[grouping].unique()]
    try:
        F, p = stats.f_oneway(*groups)
    except Exception as e:
        return {"status": "error", "message": str(e)}

    # Perfect separation: zero within-group variance ⇒ F=∞, p=0.
    # f_oneway returns nan/inf in this case. Flag it so the UI can render meaningfully.
    perfect_separation = False
    if math.isnan(F) or math.isinf(F):
        within_var = sum(float(np.var(g, ddof=1)) for g in groups if len(g) > 1)
        if within_var == 0.0:
            perfect_separation = True
            F = float("inf")
            p = 0.0
        else:
            return {"status": "nan_result"}

    # ── Histogram per group for violin plots (uses global feature range) ─────
    HIST_BINS = 20
    feat_min = float(sub[feature].min())
    feat_max = float(sub[feature].max())
    hist_range = (feat_min, feat_max if feat_max > feat_min else feat_min + 1.0)

    # Eta-squared via OLS
    try:
        # Use Q() to handle awkward column names
        formula = f'Q("{feature}") ~ C(Q("{grouping}"))'
        model = ols(formula, data=sub).fit()
        tbl = anova_lm(model, typ=2)
        ss_between = float(tbl.iloc[0]["sum_sq"])
        ss_resid = float(tbl.loc["Residual", "sum_sq"])
        df_between = int(tbl.iloc[0]["df"])
        df_resid = int(tbl.loc["Residual", "df"])
        eta_sq = ss_between / (ss_between + ss_resid) if (ss_between + ss_resid) > 0 else 0.0
    except Exception:
        eta_sq, df_between, df_resid = 0.0, 0, 0

    # Per-group summaries (top-12 groups by size to keep payload small)
    grp_summary = []
    for g, count in counts.items():
        if g not in keep:
            continue
        s = sub.loc[sub[grouping] == g, feature]
        # Histogram for violin plot
        try:
            hist, _ = np.histogram(s.values, bins=HIST_BINS, range=hist_range)
            hist_list = [int(c) for c in hist.tolist()]
        except Exception:
            hist_list = [0] * HIST_BINS
        grp_summary.append({
            "group": str(g),
            "n": int(len(s)),
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std(ddof=1)) if len(s) > 1 else 0.0, 4),
            "median": round(float(s.median()), 4),
            "q25": round(float(s.quantile(0.25)), 4),
            "q75": round(float(s.quantile(0.75)), 4),
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
            "histogram": hist_list,
        })
    grp_summary.sort(key=lambda r: -r["n"])

    return {
        "status": "ok",
        "F": "inf" if perfect_separation else round(float(F), 4),
        "p_value": float(p),
        "perfect_separation": perfect_separation,
        "df_between": df_between,
        "df_residual": df_resid,
        "eta_squared": round(float(eta_sq), 4),
        "effect_size": _effect_label(eta_sq),
        "signif": _signif_label(float(p)),
        "n_total": int(len(sub)),
        "n_groups": int(len(grp_summary)),
        "feat_min": round(feat_min, 4),
        "feat_max": round(feat_max, 4),
        "hist_bins": HIST_BINS,
        "groups": grp_summary[:24],   # cap to avoid huge payloads for type_pair (24 groups is plenty)
    }


# ── Tukey HSD for top features ───────────────────────────────────────────
def _tukey_hsd(df: pd.DataFrame, feature: str, grouping: str, max_pairs: int = 30) -> list:
    """Run Tukey HSD; return up to max_pairs pairs (sorted by mean diff)."""
    sub = df[[feature, grouping]].dropna()
    counts = sub[grouping].value_counts()
    keep = counts[counts >= 5].index
    sub = sub[sub[grouping].isin(keep)]
    if sub[grouping].nunique() < 2:
        return []
    try:
        tk = pairwise_tukeyhsd(sub[feature].values, sub[grouping].astype(str).values, alpha=0.05)
        rows = []
        for r in tk.summary().data[1:]:
            g1, g2, meandiff, p_adj, lower, upper, reject = r
            rows.append({
                "group_a": str(g1),
                "group_b": str(g2),
                "mean_diff": round(float(meandiff), 4),
                "p_adj": round(float(p_adj), 6),
                "ci_low": round(float(lower), 4),
                "ci_high": round(float(upper), 4),
                "reject_h0": bool(reject),
                "signif": _signif_label(float(p_adj)),
            })
        rows.sort(key=lambda r: -abs(r["mean_diff"]))
        return rows[:max_pairs]
    except Exception:
        return []


# ── Main ──────────────────────────────────────────────────────────────────
def main():
    t0 = time.perf_counter()
    csv_path = find_dataset_csv()
    print(f"[anova] Reading {csv_path.name}...")
    df = pd.read_csv(csv_path, low_memory=False)
    print(f"[anova]   {len(df):,} rows · {len(df.columns)} columns")

    # Subsample
    if len(df) > SAMPLE_SIZE:
        df = df.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE).reset_index(drop=True)
        print(f"[anova]   Subsampled to {len(df):,} rows for ANOVA stability")

    # Auto-detect numeric features actually present
    available = [c for c in TOPOLOGY_FEATURES + FLAG_FEATURES + SOURCE_FEATURES if c in df.columns]
    print(f"[anova]   Testing {len(available)} numeric features")

    # Available groupings
    groupings = [g for g in ["relation_type", "src_type", "dst_type", "type_pair"] if g in df.columns]
    print(f"[anova]   Groupings: {groupings}")

    summary = {
        "config": {
            "csv": csv_path.name,
            "sample_size": int(len(df)),
            "random_state": RANDOM_STATE,
            "alpha": 0.05,
            "computed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "tests": {},      # {grouping: [{feature, F, p, eta_sq, ...}, ...]}
        "tukey_hsd": {},  # {grouping: {feature: [...]}} for top-3 features per grouping
    }

    for grouping in groupings:
        print(f"[anova] Grouping by {grouping}...")
        results = []
        for feat in available:
            r = _one_way_anova(df, feat, grouping)
            if r.get("status") == "ok":
                r["feature"] = feat
                results.append(r)
        # Sort by effect size (η² is the meaningful metric at high N)
        results.sort(key=lambda r: -r.get("eta_squared", 0))
        summary["tests"][grouping] = results

        # Tukey HSD for the top-3 most discriminative features
        summary["tukey_hsd"][grouping] = {}
        for r in results[:3]:
            feat = r["feature"]
            print(f"[anova]   Tukey HSD for {feat} × {grouping}...")
            summary["tukey_hsd"][grouping][feat] = _tukey_hsd(df, feat, grouping)

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_FILE, "w") as f:
        json.dump(_sanitize(summary), f, indent=2, default=str)

    print(f"[anova] Wrote {OUT_FILE.relative_to(_ROOT)} in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
