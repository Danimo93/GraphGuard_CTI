#!/bin/bash
#SBATCH --job-name=fed-all
#SBATCH --partition=HGXQ
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs/fed_all_%j.out
#SBATCH --error=logs/fed_all_%j.err

# =============================================================================
# FEDERATED ALL -- 6 runs across 4 GPUs, run in parallel
#
# Reproduces every federated row in final_results.md (Tier 4):
#   GPU 0 (1 run):  FedRGCN-FedAvg              (hd=256)
#   GPU 1 (1 run):  FedRGCN-FedProx  mu=0.001   (hd=256)   <- only non-default mu
#   GPU 2 (2 runs): FedGraphSAGE-FedAvg -> FedGraphSAGE-FedProx (default mu=0.01)
#   GPU 3 (2 runs): FedGAT-FedAvg       -> FedGAT-FedProx       (default mu=0.01)
#
# R-GCN gets dedicated GPUs since hd=256 makes it the heaviest; SAGE and GAT
# (both hd=128) pair their two strategies sequentially on one GPU each, so all
# four lanes finish at roughly the same time.
#
# Shared params (all 6 runs): --rounds 100 --local-epochs 4
#   --client-ratios 0.5 0.33 0.15 0.02 --num-bases 8 --predictor-hidden 512
#   --patience 30 --seed 42 --device auto
# Shared loss: --no-focal-loss --loss-weight-relation 3.0 --weight-floor 0.0
#   --weight-cap 5.0
# =============================================================================

set -u

echo "=== FEDERATED ALL -- 6 runs across 4 GPUs ==="
echo "Node: $(hostname)"
echo "Date: $(date)"
echo ""

mkdir -p logs

export PATH="/cluster/home/.../miniconda3/bin:$PATH"
eval "$(conda shell.bash hook)"
conda activate /cluster/home/.../miniconda3/envs/thesis

# 16 CPUs split across 4 parallel processes = 4 each
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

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
# Usage: run_one <name> <cuda_device> <log_file> -- <command...>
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
        CUDA_VISIBLE_DEVICES=${gpu} "$@"
        local rc=$?
        local dt=$((SECONDS - t0))
        if [ $rc -ne 0 ]; then
            echo "!! ${name} FAILED (exit ${rc}) after ${dt}s on GPU ${gpu}"
        else
            echo "++ ${name} OK in ${dt}s ($((dt/60))m) on GPU ${gpu}"
        fi
    } >> "${logf}" 2>&1
}

# =============================================================================
# GPU 0  -- FedRGCN-FedAvg  (hd=256)
# =============================================================================
(
    LOG="logs/fed_all_gpu0_rgcn_fedavg_${SLURM_JOB_ID}.out"
    echo "=== GPU 0 (FedRGCN-FedAvg) starting $(date) ===" > "${LOG}"

    run_one "FedRGCN-FedAvg" 0 "${LOG}" \
        python -m ml.models.federated.train_federated --model rgcn \
            --strategy fedavg \
            --hidden-dim 256 --num-layers 2 \
            --no-focal-loss \
            --loss-weight-relation 3.0 \
            --weight-floor 0.0 --weight-cap 5.0 \
            --rounds 100 --local-epochs 4 \
            --client-ratios 0.5 0.33 0.15 0.02 \
            --num-bases 8 --predictor-hidden 512 \
            --patience 30 --seed 42 --device auto

    echo "=== GPU 0 done $(date) ===" >> "${LOG}"
) &
GPU0_PID=$!

# =============================================================================
# GPU 1  -- FedRGCN-FedProx  mu=0.001  (hd=256)
# =============================================================================
(
    LOG="logs/fed_all_gpu1_rgcn_fedprox_${SLURM_JOB_ID}.out"
    echo "=== GPU 1 (FedRGCN-FedProx mu=0.001) starting $(date) ===" > "${LOG}"

    run_one "FedRGCN-FedProx (mu=0.001)" 1 "${LOG}" \
        python -m ml.models.federated.train_federated --model rgcn \
            --strategy fedprox \
            --mu 0.001 \
            --hidden-dim 256 --num-layers 2 \
            --no-focal-loss \
            --loss-weight-relation 3.0 \
            --weight-floor 0.0 --weight-cap 5.0 \
            --rounds 100 --local-epochs 4 \
            --client-ratios 0.5 0.33 0.15 0.02 \
            --num-bases 8 --predictor-hidden 512 \
            --patience 30 --seed 42 --device auto

    echo "=== GPU 1 done $(date) ===" >> "${LOG}"
) &
GPU1_PID=$!

# =============================================================================
# GPU 2  -- FedGraphSAGE-FedAvg  ->  FedGraphSAGE-FedProx (default mu=0.01)
# =============================================================================
(
    LOG="logs/fed_all_gpu2_graphsage_${SLURM_JOB_ID}.out"
    echo "=== GPU 2 (FedGraphSAGE x2) starting $(date) ===" > "${LOG}"

    run_one "FedGraphSAGE-FedAvg" 2 "${LOG}" \
        python -m ml.models.federated.train_federated --model graphsage \
            --strategy fedavg \
            --hidden-dim 128 --num-layers 2 \
            --no-focal-loss \
            --loss-weight-relation 3.0 \
            --weight-floor 0.0 --weight-cap 5.0 \
            --rounds 100 --local-epochs 4 \
            --client-ratios 0.5 0.33 0.15 0.02 \
            --num-bases 8 --predictor-hidden 512 \
            --patience 30 --seed 42 --device auto

    run_one "FedGraphSAGE-FedProx (default mu=0.01)" 2 "${LOG}" \
        python -m ml.models.federated.train_federated --model graphsage \
            --strategy fedprox \
            --hidden-dim 128 --num-layers 2 \
            --no-focal-loss \
            --loss-weight-relation 3.0 \
            --weight-floor 0.0 --weight-cap 5.0 \
            --rounds 100 --local-epochs 4 \
            --client-ratios 0.5 0.33 0.15 0.02 \
            --num-bases 8 --predictor-hidden 512 \
            --patience 30 --seed 42 --device auto

    echo "=== GPU 2 done $(date) ===" >> "${LOG}"
) &
GPU2_PID=$!

# =============================================================================
# GPU 3  -- FedGAT-FedAvg  ->  FedGAT-FedProx (default mu=0.01)
# =============================================================================
(
    LOG="logs/fed_all_gpu3_gat_${SLURM_JOB_ID}.out"
    echo "=== GPU 3 (FedGAT x2) starting $(date) ===" > "${LOG}"

    run_one "FedGAT-FedAvg" 3 "${LOG}" \
        python -m ml.models.federated.train_federated --model gat \
            --strategy fedavg \
            --hidden-dim 128 --num-layers 2 \
            --no-focal-loss \
            --loss-weight-relation 3.0 \
            --weight-floor 0.0 --weight-cap 5.0 \
            --rounds 100 --local-epochs 4 \
            --client-ratios 0.5 0.33 0.15 0.02 \
            --num-bases 8 --predictor-hidden 512 \
            --patience 30 --seed 42 --device auto

    run_one "FedGAT-FedProx (default mu=0.01)" 3 "${LOG}" \
        python -m ml.models.federated.train_federated --model gat \
            --strategy fedprox \
            --hidden-dim 128 --num-layers 2 \
            --no-focal-loss \
            --loss-weight-relation 3.0 \
            --weight-floor 0.0 --weight-cap 5.0 \
            --rounds 100 --local-epochs 4 \
            --client-ratios 0.5 0.33 0.15 0.02 \
            --num-bases 8 --predictor-hidden 512 \
            --patience 30 --seed 42 --device auto

    echo "=== GPU 3 done $(date) ===" >> "${LOG}"
) &
GPU3_PID=$!

echo ""
echo "All 4 lanes dispatched (6 runs total)."
echo "  GPU 0 FedRGCN-FedAvg           PID ${GPU0_PID}"
echo "  GPU 1 FedRGCN-FedProx mu=0.001 PID ${GPU1_PID}"
echo "  GPU 2 FedGraphSAGE x2          PID ${GPU2_PID}"
echo "  GPU 3 FedGAT x2                PID ${GPU3_PID}"
echo ""
echo "Per-lane logs: logs/fed_all_gpu[0-3]_*_${SLURM_JOB_ID}.out"
echo ""
echo "Waiting for all lanes to finish..."

wait ${GPU0_PID} ${GPU1_PID} ${GPU2_PID} ${GPU3_PID}

echo ""
echo "=== Federated ALL done: $(date) ==="
echo ""
echo "Per-lane summary:"
for f in logs/fed_all_gpu*_${SLURM_JOB_ID}.out; do
    echo "  --- $(basename ${f}) ---"
    grep -E "^\+\+|^!!" "${f}" 2>/dev/null | sed 's/^/    /' || echo "    (no log)"
done
