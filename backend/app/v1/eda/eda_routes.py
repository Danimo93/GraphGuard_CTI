"""
EDA API Routes
GET  /            → Returns pre-computed EDA summary JSON
GET  /plots       → Lists available PNG plot filenames
GET  /plots/{name} → Serves a specific PNG plot file

Pre-compute the summary first:
    python -m ml.eda.eda_precompute
"""

import json
import math
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

router = APIRouter()

# ── Paths ────────────────────────────────────────────────────────────────
_ROOT = Path(__file__).parent.parent.parent.parent          # backend/
EDA_SUMMARY = _ROOT / "data" / "eda" / "eda_summary.json"
EDA_PLOTS_DIR = _ROOT / "data" / "eda" / "plots"
EDA_ANOVA = _ROOT / "data" / "eda" / "anova_summary.json"


# ── NaN / Infinity sanitizer ─────────────────────────────────────────────
def _sanitize(obj):
    """Recursively replace NaN/Infinity with None for JSON compliance."""
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    return obj


@router.get("/")
async def get_eda_summary():
    """
    Returns the pre-computed EDA summary JSON.
    Run `python -m ml.eda.eda_precompute` to generate/update.
    """
    if not EDA_SUMMARY.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                "EDA summary not found. Run: "
                "python -m ml.eda.eda_precompute"
            ),
        )
    try:
        with open(EDA_SUMMARY) as f:
            data = json.load(f)
        return _sanitize(data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/plots")
async def list_plots():
    """List all available EDA plot PNG files."""
    if not EDA_PLOTS_DIR.exists():
        return {"plots": []}
    plots = sorted(
        f.name for f in EDA_PLOTS_DIR.iterdir()
        if f.suffix.lower() in (".png", ".svg", ".jpg")
    )
    return {"plots": plots, "count": len(plots)}


@router.get("/plots/{filename}")
async def get_plot(filename: str):
    """Serve a specific EDA plot image."""
    if any(c in filename for c in "/\\.."):
        raise HTTPException(status_code=400, detail="Invalid filename")

    plot_path = EDA_PLOTS_DIR / filename
    if not plot_path.exists():
        raise HTTPException(status_code=404, detail=f"Plot not found: {filename}")

    media_type = {
        ".png": "image/png",
        ".svg": "image/svg+xml",
        ".jpg": "image/jpeg",
    }.get(plot_path.suffix.lower(), "application/octet-stream")

    return FileResponse(plot_path, media_type=media_type)


@router.get("/anova")
async def get_eda_anova():
    """
    Returns precomputed ANOVA results on numeric features grouped by
    relation_type, src_type, dst_type, and type_pair.

    Run `python -m ml.eda.anova_precompute` to generate/update.
    """
    if not EDA_ANOVA.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                "EDA ANOVA summary not found. Run: "
                "python -m ml.eda.anova_precompute"
            ),
        )
    try:
        with open(EDA_ANOVA) as f:
            data = json.load(f)
        return _sanitize(data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
