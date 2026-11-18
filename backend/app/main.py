"""
CTI Graph API

FastAPI backend for CTI Graph visualization and AI-powered relationship prediction.
"""

import logging
import os
from pathlib import Path

# Load .env from backend root (next to app/)
from dotenv import load_dotenv
_env_file = Path(__file__).parent.parent / ".env"
if _env_file.exists():
    load_dotenv(_env_file)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles

from app.v1.graphs.graphs_routes import router as graphs_router
from app.v1.predict import router as predict_router
from app.v1.results import router as results_router
from app.v1.eda import router as eda_router

logger = logging.getLogger(__name__)

app = FastAPI(
    title="CTI Graph API",
    description="API for CTI Graph visualization and AI-powered relationship prediction",
    version="0.1.0",
)

# ── CORS ──────────────────────────────────────────────────────────────────
# Allow the React dev server (Vite :5173) and the old Angular dev server (:4200)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",   # Vite / React dev server
        "http://localhost:4200",   # Angular dev server (legacy)
        "http://127.0.0.1:5173",
        "http://127.0.0.1:4200",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Compression ───────────────────────────────────────────────────────────
# Several responses are MBs of JSON (results ~2 MB, federated clients ~1 MB).
# Responses that are already gzipped (e.g. /graphs/geo) are passed through.
app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=5)

# ── Routers ──────────────────────────────────────────────────────────────

app.include_router(graphs_router,  prefix="/api/v1/graphs",   tags=["graphs"])
app.include_router(predict_router, prefix="/api/v1/predict",  tags=["predict"])
app.include_router(results_router, prefix="/api/v1/results",  tags=["results"])
app.include_router(eda_router,     prefix="/api/v1/eda",      tags=["eda"])

# Built React bundle (production): `npm run build` in frontend/ writes it to
# app/static/. It is mounted at the END of this file so the API routes below
# (e.g. /api/v1/health) are matched first.
_static_dir = Path(__file__).parent / "static"


# ── Startup ───────────────────────────────────────────────────────────────────
#
# GNN model auto-loading on startup has been REMOVED.
#
# The large unified CSV files (nodes.csv 287 MB, edges.csv 1.27 GB,
# node_kv.csv 666 MB, node_sources.csv 939 MB) were being read on every
# server start, consuming 30-60 GB of RAM before any page was opened.
#
# Model loading is now LAZY: the GNN model is only loaded when a user
# explicitly clicks "Load Model" in the dashboard (POST /api/v1/predict/load).
# All predict endpoints fall back to schema-based predictions with real F1
# confidence from experiment results until a model is explicitly loaded.

@app.on_event("startup")
async def _startup():
    """
    Lightweight startup: pre-warm only the geo cache (~30 MB JSON).
    GNN model + large CSVs are loaded lazily on first explicit request.
    """
    import asyncio
    asyncio.create_task(_preload_geo_cache())
    asyncio.create_task(_preload_site_model())


async def _preload_site_model():
    """
    Website mode only (GRAPH_BACKEND=local): load the one GNN model the site
    uses, in the background, since visitors can't switch models there.
    SITE_MODEL picks it (default "R-GCN", the best joint accuracy);
    SITE_MODEL=none runs the site with rule-based predictions only.
    """
    import asyncio, os
    from app.services.graph_service import graph_backend
    if graph_backend() != "local":
        return
    name = os.getenv("SITE_MODEL", "R-GCN").strip()
    if not name or name.lower() in ("none", "off", "0"):
        logger.info("[SiteModel] SITE_MODEL=%r: no GNN model, rule-based predictions only", name)
        return
    try:
        from app.services.model_service import get_model_service
        svc = get_model_service()
        await asyncio.to_thread(svc.load_model, name)
        logger.info("[SiteModel] Loaded %s", name)
    except Exception as e:
        logger.warning("[SiteModel] Could not load %r (%s): using rule-based predictions", name, e)


async def _preload_geo_cache():
    """Background task: preload geo data into memory so first Threat Map click is instant."""
    import asyncio
    await asyncio.sleep(0.5)
    try:
        from app.v1.graphs.graphs_routes import _load_geo_cache
        # ~5 s pickle load: run it off the event loop so the rest of the API
        # stays responsive right after a start/reload
        await asyncio.to_thread(_load_geo_cache)
    except Exception as e:
        logger.warning("[GeoPreload] Could not preload geo cache: %s", e)


# ── Root / Health ────────────────────────────────────────────────────────

if not _static_dir.exists():
    # With a built frontend, "/" serves the dashboard instead (mounted below).
    @app.get("/")
    async def root():
        """Health check endpoint."""
        return {"status": "ok", "message": "CTI Graph API is running"}


@app.get("/api/v1/health")
async def health_check():
    """Detailed health check including Neo4j connectivity and ML model status."""
    from app.services.graph_service import get_graph_service, graph_backend
    neo4j_status = "not_connected"
    try:
        svc = get_graph_service()
        result = svc.health_check()
        neo4j_status = result["status"]
    except Exception as e:
        neo4j_status = f"error: {e}"

    # Peek at the model_service singleton WITHOUT creating it.
    # get_model_service() would import torch (~3-5 GB) the first time it's
    # called.  We only want that to happen when a model is explicitly loaded.
    ml_status = "not_loaded"
    try:
        from app.services.model_service import peek_model_status
        ml_status = peek_model_status()
    except Exception:
        pass

    return {
        "status": "healthy",
        "version": "0.1.0",
        "components": {
            "api": "ok",
            "neo4j": neo4j_status,          # status of the graph backend in use
            "graph_backend": graph_backend(),  # "neo4j" or "local"
            "ml_model": ml_status,
        },
    }


# ── Serve built React bundle (production) ────────────────────────────────
# Mounted last: a mount at "/" matches every path, so any route registered
# after it would be unreachable.
if _static_dir.exists():
    app.mount("/", StaticFiles(directory=str(_static_dir), html=True), name="static")
    logger.info("Serving React bundle from %s", _static_dir)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
