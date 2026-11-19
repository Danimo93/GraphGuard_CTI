# CTI Federated Graph Learning Pipeline

End-to-end pipeline for collecting CTI data, building a knowledge graph, training GNN models (centralized and federated), and visualizing results in a dashboard.

Neo4j is optional. The dashboard can run entirely from local files (website mode), and none of the pipeline or training steps need it.

## Dataset

The repository contains the CTI knowledge graph built for the thesis from four public threat-intelligence feeds: MalwareBazaar, ThreatFox and URLhaus ([abuse.ch](https://abuse.ch)) and [AlienVault OTX](https://otx.alienvault.com), collected in January 2026.

| Path | Contents | Unpacked | Used by |
|---|---|---|---|
| `backend/data/processed/<source>/` | One graph per feed: `<source>.sqlite` plus CSV exports (`*_nodes.csv`, `*_edges.csv`, `*_node_kv.csv`, `*_csvflat.csv`) | 3.8 GB | Unification step (reads the `.sqlite`); threat-map scripts (read `*_nodes.csv`) |
| `backend/data/unified/` | Merged graph, 2,606,518 nodes and 7,645,422 edges: `nodes.csv`, `edges.csv`, `node_kv.csv`, `node_sources.csv`, `edge_sources.csv` and `unified.sqlite` | 11 GB | GNN and flat dataset creation, Neo4j loader (read the CSVs); `unified.sqlite` is only used for incremental unification |
| `backend/data/ml/multiclass_link_prediction.csv` | Flat link-prediction dataset built from the GNN splits: 703,834 samples, 25 features | 187 MB | Baseline (LR, RF, XGBoost) and deep-learning (MLP, CNN, LSTM) training, EDA |

Already uncompressed, no unpacking needed: the GNN training graph `data/ml/gnn_graph_n57433.pt` (57,433 nodes, 358,529 edges) and `data/ml/gnn_splits.pt`, the dashboard graph `data/site/site_graph.sqlite`, all experiment runs and model checkpoints in `data/experiments/`, and the threat-map data in `data/geolocation/`.

The files in the table are stored compressed with xz. Files over GitHub's 100 MB limit
are split into parts (`.part-aa`, `.part-ab`, ...). You need `xz`
(macOS: `brew install xz`; Linux: preinstalled) and about 15 GB of free disk space.

From the repository root:

```bash
# 1. Rebuild the split files
for p in $(find backend/data -name '*.xz.part-aa'); do
  b=${p%.part-aa}; cat "$b".part-* > "$b"
done

# 2. Unpack everything (keeps the .xz files)
find backend/data -name '*.xz' -exec xz -dk {} \;
```

## 1. Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt

cd frontend && npm install && cd ..

cp backend/.env.example backend/.env    # then fill in your keys (section 3)
```

All Python commands below are run from `backend/` with the venv active.

## 2. Run the dashboard

The quickest way, from the repository root:

```bash
./run.sh          # one server: http://localhost:8000
./run.sh dev      # live reload while editing the code: http://localhost:5173
```

`run.sh` installs missing packages on first run (`./run.sh setup` does only that), rebuilds the frontend when its code has changed, and uses website mode unless `GRAPH_BACKEND` is set. Unlike a plain `uvicorn` start, it lets you switch GNN models in the dashboard; use `SITE_ALLOW_MODEL_SWITCH=0 ./run.sh` for a public site. `./run.sh help` lists the settings. The sections below show the same steps by hand.

### Website mode (no Neo4j)
Serves the 57,433-node GNN training graph from `backend/data/site/site_graph.sqlite`.

Terminal 1, backend:
```bash
cd backend
GRAPH_BACKEND=local python -m uvicorn app.main:app --reload --port 8000
```

Terminal 2, frontend:
```bash
cd frontend
npm run dev        # http://localhost:5173
```

Needed files: `data/site/site_graph.sqlite`, `data/geolocation/geo_compact.pkl`, `data/ml/gnn_graph_n57433.pt`, `data/ml_results.json`, `data/eda/*.json` and the runs listed in `data/experiments/_winners.json`.

Optional settings (environment or `backend/.env`):

| Variable | Effect |
|---|---|
| `SITE_MODEL` | GNN used for predictions in website mode (default `R-GCN`; `none` = rule-based only, less RAM) |
| `SITE_ALLOW_MODEL_SWITCH=1` | Let visitors switch models in the dashboard |
| `HPC_RESULTS_TOKEN` | Enables `POST /api/v1/results/upload`; unset = disabled |

### One server (production)
```bash
cd frontend && npm run build        # writes backend/app/static/
cd ../backend
GRAPH_BACKEND=local python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```
The backend then serves the dashboard at `/` and the API under `/api/`.

### Neo4j mode
Leave out `GRAPH_BACKEND=local`. Needs a running Neo4j loaded with the graph (section 5, step 4) and `NEO4J_PASSWORD` in `backend/.env`.

## 3. API keys

Keys live in `backend/.env` (ignored by git); `backend/.env.example` lists the names. They are only needed to collect data, not to run the dashboard.

| Source | Variable | Where to get it |
|---|---|---|
| AlienVault OTX | `OTX_API_KEY` | otx.alienvault.com, Settings → API Key |
| MalwareBazaar | `MALWAREBAZAAR_AUTH_KEY` | auth.abuse.ch (one key for all three abuse.ch services) |
| ThreatFox | `THREATFOX_AUTH_KEY` | same abuse.ch key |
| URLhaus | `URLHAUS_AUTH_KEY` | same abuse.ch key |

Shell environment variables override the file. A source whose key is missing is skipped with a message.

## 4. Raw data

Download the dumps (replace `YOUR-AUTH-KEY-HERE` with your abuse.ch key), then **unzip them and save them under these names**. The converters don't read zip files.

```bash
mkdir -p backend/data/raw && cd backend/data/raw
curl -L -o malwarebazaar_full.csv.zip "https://mb-api.abuse.ch/v2/files/exports/YOUR-AUTH-KEY-HERE/full.csv.zip"
curl -L -o threatfox_full.csv.zip     "https://threatfox-api.abuse.ch/v2/files/exports/YOUR-AUTH-KEY-HERE/full.csv.zip"
curl -L -o urlhaus_full.csv.zip       "https://urlhaus-api.abuse.ch/v2/files/exports/YOUR-AUTH-KEY-HERE/full.csv.zip"
```

| Download | Save the unzipped file as |
|---|---|
| `malwarebazaar_full.csv.zip` | `data/raw/malwarebazaar/rawmalwarebazaar.csv` |
| `threatfox_full.csv.zip` | `data/raw/threatfox/rawthreatfox.csv` |
| `urlhaus_full.csv.zip` | `data/raw/urlhaus/rawurlhaus.txt` |
| URLhaus payloads export (header `# firstseen,url,filetype,md5,sha256,signature`), optional | `data/raw/urlhaus/urlhauspayload.txt` |

AlienVault has no dump; it is collected through its API in the next step.

The feeds change daily. New downloads give a different graph than the one in `final_results.md` (data from January 2026).

## 5. Pipeline

```bash
cd backend
python -m cti_pipeline.run_pipeline --fresh
```

This runs, in order:

1. **Converters**: dumps and APIs → `data/processed/<source>/`. Settings in `CONVERTER_CONFIG` and `API_ENRICHMENT_CONFIG` (`cti_pipeline/config.py`). The API stage always fetches the latest data; set `API_ENRICHMENT_CONFIG["enabled"] = False` to skip it.
2. **Unification** → `data/unified/` (CSVs + `unified.sqlite`). Without `--fresh` it is incremental and skips databases it has seen before. `--fresh` first moves the old folder to `data/unified_backup_<timestamp>/` (delete it once the new one looks right).
3. **GNN dataset** → `data/ml/gnn_splits.pt` and `data/ml/gnn_graph_n<N>.pt`, using `GNN_DATASET_CONFIG` in `config.py`. These are the settings of the thesis graph (node-first, `max_nodes` 100,000, k-core 3, seed 42 → 57,433 nodes on the thesis data).
4. **Flat CSV dataset** for the baselines and deep-learning models → `data/ml/multiclass_link_prediction.csv`. Built from the GNN splits, so it runs after step 3.

Single stages: `--converters`, `--unification`, `--gnn-dataset`, `--dataset`.

To reproduce the thesis results from the existing `data/unified/` (unpack it first, see [Dataset](#dataset)), run only the dataset stages:
```bash
python -m cti_pipeline.run_pipeline --gnn-dataset --dataset
```

Optional, Neo4j only: `python -m cti_pipeline.loaders.neo4j_loader --clear`

Unification and dataset creation read multi-GB CSVs and need a lot of RAM; the HPC jobs use 128 GB.

## 6. Training

The baseline and deep-learning models read `data/ml/multiclass_link_prediction.csv`, so unpack the dataset first (see [Dataset](#dataset)). The GNN and federated models use the cached graph files in `data/ml/`, which are already unpacked; they only fall back to the unified CSVs if those files are missing.

### HPC (recommended)
Edit `backend/hpc/config.sh` (`HPC_USER`, `HPC_HOST`, `HPC_PROJECT_DIR`, `VENV_PATH`), then:

```bash
./backend/hpc/sync_to_hpc.sh          # option 1: send all files
# on the HPC, from backend/:
sbatch hpc/gpu_cen_all.sh             # 9 centralized models (~35 min, 4 GPUs)
sbatch hpc/gpu_fed_all.sh             # 6 federated runs (8 h limit)
# back on your machine:
./backend/hpc/sync_to_machine.sh      # option 2
```

The two job scripts contain the exact settings of every winning model in `final_results.md`. Any command in them can also be run locally from `backend/`, e.g.
```bash
python -m ml.models.GNN.train --model rgcn --neg-ratio 1 --hidden-dim 256 --num-layers 2 \
  --no-focal-loss --loss-weight-relation 3.0 --weight-floor 0.0 --weight-cap 5.0 --epochs 400 --device auto
```

Results go to `data/experiments/<model>_<date>/`.

### Show new runs in the dashboard
`data/experiments/_winners.json` names the exact result file per model, so new runs don't appear until you update its paths. Rename it to `_winners.json.disabled` to let the dashboard pick the best run per model automatically.

## 7. Dashboard data

The outputs of these commands are already in the repository. To regenerate them, unpack the dataset first (see [Dataset](#dataset)).

```bash
cd backend
python -m ml.eda.eda_precompute                 # data/eda/eda_summary.json
python -m ml.eda.anova_precompute               # data/eda/anova_summary.json
python scripts/build_site_graph.py --graph data/ml/gnn_graph_n<N>.pt   # data/site/site_graph.sqlite
```

Keep only one `gnn_graph_n*.pt` in `data/ml/`; with several, the model loader outside website mode falls back to reading the full CSVs (30-60 GB RAM).

`data/ml_results.json` is written by the backend itself.

## 8. Threat map

Independent of the steps above; only needed if you want to re-geolocate.

```bash
cd backend
python -m cti_pipeline.Geolocation.collector         # IPs in data/raw → data/raw/geolocation/collected_ips.txt
python -m cti_pipeline.Geolocation.geolocate         # ip-api.com → data/geolocation/geolocated_ips.json
python -m cti_pipeline.Geolocation.build_source_map  # → data/geolocation/ip_source_map.json
python scripts/build_geo_compact.py                  # → data/geolocation/geo_compact.pkl
```

`geolocate.py` uses ip-api.com's free batch endpoint (15 requests of 100 IPs per minute), so ~1.4M IPs take about 16 hours. It can be stopped and re-run; finished IPs are skipped. The collector only finds IPs written literally in the data, so a rebuild gives fewer IPs than the original map, which also included IPs resolved from domains.

## License

- Code: MIT, see [LICENSE](LICENSE).
- Dataset (`backend/data/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). You may share and adapt it, including commercially, as long as you give appropriate credit.

The dataset is derived from MalwareBazaar, ThreatFox and URLhaus ([abuse.ch](https://abuse.ch)) and [AlienVault OTX](https://otx.alienvault.com).
