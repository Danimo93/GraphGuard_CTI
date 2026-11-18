"""
ML Configuration - All models read from this file.

Central configuration for link prediction models:
- Baseline (Random Forest, XGBoost, Logistic Regression)
- Deep Learning (MLP, CNN, LSTM)
- GNN (GCN, R-GCN)

Edit the config dictionaries below to change training parameters.
No CLI arguments needed - just run the scripts.
"""

from pathlib import Path


# =============================================================================
# PATHS
# =============================================================================

def _get_backend_dir() -> Path:
    """Find the backend directory."""
    current = Path(__file__).resolve().parent
    for p in [current] + list(current.parents):
        if p.name == "backend":
            return p
    return current.parent


PATHS = {
    "backend_dir": _get_backend_dir(),
    "unified_dir": _get_backend_dir() / "data" / "unified",
    "ml_ready_dir": _get_backend_dir() / "data" / "dataset",
    "experiments_dir": _get_backend_dir() / "data" / "experiments",
    "results_dir": _get_backend_dir() / "data" / "experiments",  # Same as experiments_dir
    "models_dir": _get_backend_dir() / "data" / "models",
}


# =============================================================================
# COMPARISON CONFIG
# =============================================================================

COMPARISON_CONFIG = {
    "results_dir": PATHS["results_dir"],
    "output_file": "comparison_report.md",

    # Metrics to compare
    "metrics": ["auc_roc", "f1", "precision", "recall", "accuracy"],

    # Primary metric for ranking
    "primary_metric": "auc_roc",
}


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def ensure_dirs():
    """Create all output directories if they don't exist."""
    for name, path in PATHS.items():
        if isinstance(path, Path) and name != "backend_dir":
            path.mkdir(parents=True, exist_ok=True)

# Ensure directories exist when module is imported
ensure_dirs()
