# HPC Scripts

Bash scripts for running the CTI thesis pipeline on Kristiania's HPC cluster.

## Setup

1. Make sure you have SSH key access to the HPC (`ssh daniel@10.10.15.10` should work without a password).
2. Edit `config.sh` if your paths differ.
3. Make scripts executable: `chmod +x hpc/*.sh`

## Scripts

| Script | Where to run | What it does |
|---|---|---|
| `config.sh` | — | Shared config (edit this first) |
| `sync_to_hpc.sh` | **Local machine** | Rsync full project to HPC |
| `fetch_results.sh` | **Local machine** | Pull results & logs back |
| `run_pipeline.sh` | **HPC** (via sbatch) | CTI data pipeline |
| `run_baseline.sh` | **HPC** (via sbatch) | Baseline models (RF, XGB, LR) |
| `run_deep_learning.sh` | **HPC** (via sbatch) | Deep learning (MLP, CNN, LSTM) |
| `run_gnn_centralized.sh` | **HPC** (via sbatch) | Centralized GNN (R-GCN, SAGE, GAT) |
| `run_federated.sh` | **HPC** (via sbatch) | Federated GNN (4 clients) |
| `run_all_models.sh` | **HPC** (direct) | Submit all 4 models sequentially |

## Typical workflow

```bash
# 1. Push code to HPC (from MS404-1_Thesis root)
cd ~/Documents/GitHub/MS404-1_Thesis
./backend/hpc/sync_to_hpc.sh

# 2. SSH into HPC
ssh daniel@10.10.15.10

# 3. Submit jobs (from ~/thesis/backend on HPC)
cd ~/thesis/backend
sbatch hpc/run_pipeline.sh           # Data pipeline first

# Then either submit individually:
sbatch hpc/run_baseline.sh
sbatch hpc/run_gnn_centralized.sh

# Or submit all models as a chain (each waits for the previous):
./hpc/run_all_models.sh

# 4. Monitor
squeue -u $USER
tail -f hpc/logs/baseline_*.out

# 5. Fetch results back (from MS404-1_Thesis root)
cd ~/Documents/GitHub/MS404-1_Thesis
./backend/hpc/fetch_results.sh
```

## Logs

All Slurm output and `tee`-captured training logs go to `hpc/logs/`:
- `*_<jobid>.out` / `*_<jobid>.err` — Slurm stdout/stderr
- `*_output.txt` — Full training output (from `tee`)

The `logs/` directory is excluded from `sync_to_hpc.sh` so HPC logs are never overwritten by syncing.
