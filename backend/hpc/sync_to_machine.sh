#!/usr/bin/env bash
# =============================================================================
# sync_to_machine.sh — Pull the project from HPC back to local machine
#
# Interactive sync with a menu to choose what gets pulled.
# Uses rsync so only changed files are transferred.
#
# Usage:
#   ./backend/hpc/sync_to_machine.sh              # Interactive menu
#   ./backend/hpc/sync_to_machine.sh --dry-run    # Dry-run mode (preview only)
#   ./backend/hpc/sync_to_machine.sh --load-neo4j # Also reload Neo4j after sync
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/config.sh"

# --- Parse arguments ---
DRY_RUN=""
LOAD_NEO4J=false
for arg in "$@"; do
    case "$arg" in
        --dry-run)      DRY_RUN="--dry-run" ;;
        --load-neo4j)   LOAD_NEO4J=true ;;
        *)
            echo "Unknown argument: $arg"
            echo "Usage: $0 [--dry-run] [--load-neo4j]"
            exit 1
            ;;
    esac
done

# --- Header ---
echo ""
echo "=============================================="
echo "  Sync from HPC → Local Machine"
echo "=============================================="
echo "  Remote: ${HPC_USER}@${HPC_HOST}:${HPC_PROJECT_DIR}"
echo "  Local : ${LOCAL_PROJECT_DIR}"
if $LOAD_NEO4J; then
    echo "  Neo4j : Will reload after sync"
fi
echo "=============================================="

if [[ -n "$DRY_RUN" ]]; then
    echo "  ** DRY-RUN MODE — nothing will be transferred **"
    echo "=============================================="
fi

# --- Interactive menu ---
echo ""
echo "What do you want to pull?"
echo ""
echo "  1) Everything            Full sync: code + data + results + logs"
echo "  2) Data only             All data/ + ml/results/ + logs (skip code)"
echo "  3) Results only          ml/results/ + data/experiments/ + data/models/ + logs"
echo "  4) Graph data only       data/unified/ only (for Neo4j reload)"
echo ""
read -rp "Choose [1-4]: " choice

# --- Always-excluded paths (junk) ---
EXCLUDES=(
    --exclude='.git/'
    --exclude='__pycache__/'
    --exclude='*.pyc'
    --exclude='.DS_Store'
    --exclude='__MACOSX/'
    --exclude='node_modules/'
    --exclude='.venv/'
    --exclude='venv/'
    --exclude='*.egg-info/'
    --exclude='.mypy_cache/'
    --exclude='.pytest_cache/'
    --exclude='.idea/'
)

# --- Apply choice ---
case "$choice" in
    1)
        MODE="Everything (code + data + results + logs)"
        ;;
    2)
        MODE="Data only"
        EXCLUDES+=(
            --exclude='backend/app/'
            --exclude='backend/cti_pipeline/'
            --exclude='backend/ml/models/'
            --exclude='backend/ml/compare_models.py'
            --exclude='backend/ml/config.py'
            --exclude='backend/ml/README.md'
            --exclude='backend/hpc/*.sh'
            --exclude='backend/hpc/config.sh'
            --exclude='backend/hpc/README.md'
            --exclude='backend/scripts/'
            --exclude='backend/docs/'
            --exclude='backend/*.py'
            --exclude='backend/*.md'
            --exclude='backend/*.txt'
            --exclude='backend/*.ipynb'
            --exclude='frontend/'
        )
        ;;
    3)
        MODE="Results only"
        EXCLUDES+=(
            --exclude='backend/app/'
            --exclude='backend/cti_pipeline/'
            --exclude='backend/ml/models/'
            --exclude='backend/ml/compare_models.py'
            --exclude='backend/ml/config.py'
            --exclude='backend/ml/README.md'
            --exclude='backend/hpc/*.sh'
            --exclude='backend/hpc/config.sh'
            --exclude='backend/hpc/README.md'
            --exclude='backend/scripts/'
            --exclude='backend/docs/'
            --exclude='backend/*.py'
            --exclude='backend/*.md'
            --exclude='backend/*.txt'
            --exclude='backend/*.ipynb'
            --exclude='backend/data/raw/'
            --exclude='backend/data/processed/'
            --exclude='backend/data/unified/'
            --exclude='backend/data/dataset/'
            --exclude='frontend/'
        )
        ;;
    4)
        MODE="Graph data only (data/unified/)"
        EXCLUDES+=(
            --exclude='backend/app/'
            --exclude='backend/cti_pipeline/'
            --exclude='backend/ml/'
            --exclude='backend/hpc/*.sh'
            --exclude='backend/hpc/config.sh'
            --exclude='backend/hpc/README.md'
            --exclude='backend/hpc/logs/'
            --exclude='backend/scripts/'
            --exclude='backend/docs/'
            --exclude='backend/*.py'
            --exclude='backend/*.md'
            --exclude='backend/*.txt'
            --exclude='backend/*.ipynb'
            --exclude='backend/data/raw/'
            --exclude='backend/data/processed/'
            --exclude='backend/data/dataset/'
            --exclude='backend/data/experiments/'
            --exclude='backend/data/models/'
            --exclude='frontend/'
        )
        # Auto-enable Neo4j reload for graph-only sync
        LOAD_NEO4J=true
        ;;
    *)
        echo "Invalid choice. Exiting."
        exit 1
        ;;
esac

# --- Summary & confirmation ---
echo ""
echo "----------------------------------------------"
echo "  Mode: ${MODE}"
echo "----------------------------------------------"
echo "  Key directories:"

case "$choice" in
    1)
        echo "    ✓ backend/  (all code + data + results)"
        echo "    ✓ frontend/ (React app)"
        echo "    ✓ hpc/logs/ (SLURM output)"
        ;;
    2)
        echo "    ✓ data/unified/      (graph CSVs for Neo4j)"
        echo "    ✓ data/raw/          (API dumps)"
        echo "    ✓ data/processed/    (per-source CSVs)"
        echo "    ✓ data/dataset/      (ML datasets)"
        echo "    ✓ data/experiments/  (experiment results)"
        echo "    ✓ data/models/       (trained checkpoints)"
        echo "    ✓ ml/results/        (result JSONs)"
        echo "    ✓ hpc/logs/          (SLURM output)"
        ;;
    3)
        echo "    ✓ data/experiments/  (experiment results)"
        echo "    ✓ data/models/       (trained checkpoints)"
        echo "    ✓ ml/results/        (result JSONs)"
        echo "    ✓ hpc/logs/          (SLURM output)"
        ;;
    4)
        echo "    ✓ data/unified/      (graph CSVs for Neo4j)"
        echo "    → Neo4j reload will run automatically"
        ;;
esac

echo ""
read -rp "Proceed? [Y/n]: " confirm
if [[ "$(echo "$confirm" | tr '[:upper:]' '[:lower:]')" == "n" ]]; then
    echo "Aborted."
    exit 0
fi

# --- Create local directory structure ---
echo ""
echo "--- Creating local directories ---"
mkdir -p "${LOCAL_PROJECT_DIR}/backend/hpc/logs"
mkdir -p "${LOCAL_PROJECT_DIR}/backend/data"

# --- Sync ---
echo ""
echo "--- Syncing (${MODE}) ---"
rsync \
    --archive \
    --compress \
    --human-readable \
    --progress \
    --stats \
    --itemize-changes \
    --inplace \
    --whole-file \
    ${DRY_RUN} \
    "${EXCLUDES[@]}" \
    "${HPC_USER}@${HPC_HOST}:${HPC_PROJECT_DIR}/" \
    "${LOCAL_PROJECT_DIR}/"

if [[ -n "$DRY_RUN" ]]; then
    echo ""
    echo "=== DRY RUN — no files transferred ==="
else
    echo ""
    echo "=== Sync complete (${MODE}) ==="
fi

# --- Optional: Reload Neo4j ---
if $LOAD_NEO4J && [[ -z "$DRY_RUN" ]]; then
    echo ""
    echo "=============================================="
    echo "  Reloading Neo4j with unified graph data"
    echo "=============================================="

    cd "${LOCAL_PROJECT_DIR}/backend"

    # Activate local venv if it exists
    if [ -f "${LOCAL_PROJECT_DIR}/venv/bin/activate" ]; then
        source "${LOCAL_PROJECT_DIR}/venv/bin/activate"
    elif [ -f "${LOCAL_PROJECT_DIR}/.venv/bin/activate" ]; then
        source "${LOCAL_PROJECT_DIR}/.venv/bin/activate"
    fi

    python -m cti_pipeline.loaders.neo4j_loader --clear 2>&1 | tail -20

    echo ""
    echo "=== Neo4j reload complete ==="
fi
