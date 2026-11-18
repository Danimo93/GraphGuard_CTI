#!/usr/bin/env bash
# =============================================================================
# HPC Configuration — Shared by all scripts
# Edit these variables to match your setup
# =============================================================================

# --- SSH / HPC Connection ---
HPC_USER="..."
HPC_HOST="..."

# --- Remote paths (on HPC) ---
HPC_PROJECT_DIR="/cluster/home/.../..."

# --- Local paths (on your machine) ---
# Auto-detect: go up two levels from hpc/ (backend/hpc -> backend -> MS404-1_Thesis)
_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_PROJECT_DIR="$(cd "${_SCRIPT_DIR}/../.." && pwd)"

# --- Slurm defaults ---
SLURM_PARTITION_CPU="CPUQ"
SLURM_PARTITION_GPU="HGXQ"

# --- Python / environment ---
CONDA_ENV=""
VENV_PATH="/cluster/home/.../.../venv"

# --- Logs ---
HPC_LOG_DIR="${HPC_PROJECT_DIR}/backend/hpc/logs"
