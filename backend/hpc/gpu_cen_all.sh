#!/bin/bash
#SBATCH --job-name=cen-all
#SBATCH --partition=HGXQ
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/cen_all_%j.out
#SBATCH --error=logs/cen_all_%j.err

# =============================================================================
# CENTRALIZED ALL -- 5 tasks across 4 GPUs + CPU, run in parallel
#
# Reproduces every centralized row in final_results.md:
#   - Tier 1 baseline (LogReg + RandomForest + XGBoost) -- one command, CPU
#   - Tier 2 deep learning (MLP + CNN + LSTM)           -- one command, GPU 3
#   - Tier 3 centralized GNN (R-GCN / GraphSAGE / GAT)  -- one per GPU 0/1/2
#
# Federated tier is intentionally out of scope -- it has its own script.
#
# Wall time bound: max(R-GCN run) ~ 25-35 min. Baseline and DL finish earlier
# and idle until the GNN group is done.
# =============================================================================

set -u

echo "=== CENTRALIZED ALL -- 5 tasks across 4 GPUs + CPU ==="
echo "Node: $(hostname)"
echo "Date: $(date)"
echo ""

mkdir -p logs

export PATH="/cluster/home/.../miniconda3/bin:$PATH"
eval "$(conda shell.bash hook)"
conda activate /cluster/home/.../miniconda3/envs/thesis

# 16 CPUs split across 5 parallel processes -- give the classical baseline the
# most threads since it's the only CPU-bound task; the four GPU jobs get 3 each.
export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3

# ── Sanity check: splits file present, GPUs visible ──────────────────────────
python - <<'PY'
import torch
d = torch.load('data/ml/gnn_splits.pt', weights_only=False)
print(f'  splits OK -- nodes={d["num_nodes"]} relations={d["num_relations"]}')
print(f'  GPUs available: {torch.cuda.device_count()}')
PY

if [ $? -ne 0 ]; then
    echo "FATAL: sanity check failed"
    exit 1
fi

# Helper to run one command and log timing.
# Usage: run_one <name> <cuda_device|cpu> <log_file> -- <command...>
run_one () {
    local name="$1"; shift
    local gpu="$1"; shift
    local logf="$1"; shift
    {
        echo ""
        echo "=========================================="
        echo "  ${name}  --  GPU ${gpu}  --  $(date)"
        echo "=========================================="
        local t0=$SECONDS
        if [ "${gpu}" = "cpu" ]; then
            CUDA_VISIBLE_DEVICES="" "$@"
        else
            CUDA_VISIBLE_DEVICES=${gpu} "$@"
        fi
        local rc=$?
        local dt=$((SECONDS - t0))
        if [ $rc -ne 0 ]; then
            echo "!! ${name} FAILED (exit ${rc}) after ${dt}s"
        else
            echo "++ ${name} OK in ${dt}s ($((dt/60))m)"
        fi
    } >> "${logf}" 2>&1
}

# =============================================================================
# GPU 0  -- R-GCN  (hd=256, l=2, no focal, lwr=3, wf=0)
# =============================================================================
(
    LOG="logs/cen_all_gpu0_rgcn_${SLURM_JOB_ID}.out"
    echo "=== GPU 0 (R-GCN) starting $(date) ===" > "${LOG}"

    run_one "R-GCN winner" 0 "${LOG}" \
        python -m ml.models.GNN.train --model rgcn \
            --neg-ratio 1 \
            --hidden-dim 256 --num-layers 2 \
            --no-focal-loss \
            --loss-weight-relation 3.0 \
            --weight-floor 0.0 --weight-cap 5.0 \
            --epochs 400 --device auto

    echo "=== GPU 0 done $(date) ===" >> "${LOG}"
) &
GPU0_PID=$!

# =============================================================================
# GPU 1  -- GraphSAGE  (hd=128, l=2, no focal, lwr=3, wf=0)
# =============================================================================
(
    LOG="logs/cen_all_gpu1_graphsage_${SLURM_JOB_ID}.out"
    echo "=== GPU 1 (GraphSAGE) starting $(date) ===" > "${LOG}"

    run_one "GraphSAGE winner" 1 "${LOG}" \
        python -m ml.models.GNN.train --model graphsage \
            --neg-ratio 1 \
            --hidden-dim 128 --num-layers 2 \
            --no-focal-loss \
            --loss-weight-relation 3.0 \
            --weight-floor 0.0 --weight-cap 5.0 \
            --epochs 400 --device auto

    echo "=== GPU 1 done $(date) ===" >> "${LOG}"
) &
GPU1_PID=$!

# =============================================================================
# GPU 2  -- GAT  (hd=128, l=2, heads=8, no focal, lwr=3, wf=0)
# =============================================================================
(
    LOG="logs/cen_all_gpu2_gat_${SLURM_JOB_ID}.out"
    echo "=== GPU 2 (GAT) starting $(date) ===" > "${LOG}"

    run_one "GAT winner" 2 "${LOG}" \
        python -m ml.models.GNN.train --model gat \
            --neg-ratio 1 \
            --hidden-dim 128 --num-layers 2 \
            --gat-heads 8 \
            --no-focal-loss \
            --loss-weight-relation 3.0 \
            --weight-floor 0.0 --weight-cap 5.0 \
            --epochs 400 --device auto

    echo "=== GPU 2 done $(date) ===" >> "${LOG}"
) &
GPU2_PID=$!

# =============================================================================
# GPU 3  -- Deep Learning (MLP + CNN + LSTM in one command)
# =============================================================================
(
    LOG="logs/cen_all_gpu3_dl_${SLURM_JOB_ID}.out"
    echo "=== GPU 3 (DL: MLP+CNN+LSTM) starting $(date) ===" > "${LOG}"

    run_one "DL tier (MLP + CNN + LSTM)" 3 "${LOG}" \
        python -m ml.models.deep_learning.deep_learning_train

    echo "=== GPU 3 done $(date) ===" >> "${LOG}"
) &
GPU3_PID=$!

# =============================================================================
# CPU  -- Classical baselines (LogReg + RandomForest + XGBoost in one command)
# =============================================================================
(
    LOG="logs/cen_all_cpu_baseline_${SLURM_JOB_ID}.out"
    echo "=== CPU (baseline) starting $(date) ===" > "${LOG}"

    # Give the baseline more threads since nothing else uses CPU heavily.
    OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
    run_one "Classical baselines (LogReg + RF + XGBoost)" cpu "${LOG}" \
        python -m ml.models.baseline.baseline_train

    echo "=== CPU done $(date) ===" >> "${LOG}"
) &
CPU_PID=$!

echo ""
echo "All 5 tasks dispatched."
echo "  GPU 0 R-GCN     PID ${GPU0_PID}"
echo "  GPU 1 GraphSAGE PID ${GPU1_PID}"
echo "  GPU 2 GAT       PID ${GPU2_PID}"
echo "  GPU 3 DL        PID ${GPU3_PID}"
echo "  CPU   baseline  PID ${CPU_PID}"
echo ""
echo "Per-task logs: logs/cen_all_*_${SLURM_JOB_ID}.out"
echo ""
echo "Waiting for all tasks to finish..."

wait ${GPU0_PID} ${GPU1_PID} ${GPU2_PID} ${GPU3_PID} ${CPU_PID}

echo ""
echo "=== Centralized ALL done: $(date) ==="
echo ""
echo "Per-task summary:"
for f in logs/cen_all_*_${SLURM_JOB_ID}.out; do
    echo "  --- $(basename ${f}) ---"
    grep -E "^\+\+|^!!" "${f}" 2>/dev/null | sed 's/^/    /' || echo "    (no log)"
done
