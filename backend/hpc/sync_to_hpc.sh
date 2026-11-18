#!/usr/bin/env bash
# =============================================================================
# sync_to_hpc.sh — Push the project to the HPC cluster
#
# Interactive sync with a menu to choose what gets sent.
# Uses rsync so only changed files are transferred.
#
# Usage:
#   ./backend/hpc/sync_to_hpc.sh              # Interactive menu
#   ./backend/hpc/sync_to_hpc.sh --dry-run    # Dry-run mode (preview only)
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/config.sh"

# --- Parse arguments ---
DRY_RUN=""
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN="--dry-run" ;;
        *)
            echo "Unknown argument: $arg"
            echo "Usage: $0 [--dry-run]"
            exit 1
            ;;
    esac
done

# --- Header ---
echo ""
echo "=============================================="
echo "  Sync to HPC"
echo "=============================================="
echo "  Local : ${LOCAL_PROJECT_DIR}"
echo "  Remote: ${HPC_USER}@${HPC_HOST}:${HPC_PROJECT_DIR}"
echo "=============================================="

if [[ -n "$DRY_RUN" ]]; then
    echo "  ** DRY-RUN MODE — nothing will be transferred **"
    echo "=============================================="
fi

# --- Interactive menu ---
echo ""
echo "What do you want to sync?"
echo ""
echo "  1) Everything            First-time setup: code + data + results"
echo "  2) Code only             Code & config changes (skip data/ and ml/results/)"
echo "  3) Code + data           Code & pipeline data (skip ml/results/)"
echo "  4) Code + ML results     Code & training results (skip data/)"
echo ""
read -rp "Choose [1-4]: " choice

# --- Always-excluded paths (junk / local-only) ---
EXCLUDES=(
    --exclude='.git/'
    --exclude='__pycache__/'
    --exclude='*.pyc'
    --exclude='.DS_Store'
    --exclude='__MACOSX/'
    --exclude='node_modules/'
    --exclude='.env'
    --exclude='.venv/'
    --exclude='venv/'
    --exclude='*.egg-info/'
    --exclude='.mypy_cache/'
    --exclude='.pytest_cache/'
    --exclude='.idea/'
    --exclude='backend/hpc/logs/'
)

# --- Apply choice ---
case "$choice" in
    1)
        MODE="Everything (code + data + results)"
        ;;
    2)
        MODE="Code only"
        EXCLUDES+=(
            --exclude='backend/data/'
            --exclude='backend/ml/results/'
        )
        ;;
    3)
        MODE="Code + data"
        EXCLUDES+=(
            --exclude='backend/ml/results/'
        )
        ;;
    4)
        MODE="Code + ML results"
        EXCLUDES+=(
            --exclude='backend/data/'
        )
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
echo "  Excluding:"
for ex in "${EXCLUDES[@]}"; do
    # Only show the user-facing excludes, skip the junk ones
    val="${ex#--exclude=}"
    case "$val" in
        "backend/data/"*|"backend/ml/results/"*)
            echo "    - $val"
            ;;
    esac
done

if [[ "$choice" == "1" ]]; then
    echo "    (none — sending everything)"
fi

echo ""
read -rp "Proceed? [Y/n]: " confirm
if [[ "$(echo "$confirm" | tr '[:upper:]' '[:lower:]')" == "n" ]]; then
    echo "Aborted."
    exit 0
fi

# --- Create remote directory structure ---
echo ""
echo "--- Creating remote directories ---"
ssh "${HPC_USER}@${HPC_HOST}" "mkdir -p ${HPC_PROJECT_DIR}/backend/hpc/logs"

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
    "${LOCAL_PROJECT_DIR}/" \
    "${HPC_USER}@${HPC_HOST}:${HPC_PROJECT_DIR}/"

if [[ -n "$DRY_RUN" ]]; then
    echo ""
    echo "=== DRY RUN — no files transferred ==="
else
    echo ""
    echo "=== Sync complete (${MODE}) ==="
fi
