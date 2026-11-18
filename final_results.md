# Final results — model configurations and result files

All models trained on the same dataset: 57,433 nodes / 358,529 edges, 14 active node types, 10 active relations, 32 active type-pairs (33 incl. no_edge), 7 edge features, splits 70/15/15, neg_ratio 1:1 (debiased sampler, ~3.7% pos/neg asymmetry from skipped positives).

Joint accuracy = both type-pair AND relation-type prediction correct on the same edge. Primary metric throughout.

Edge features stripped post-precompute for all GNN runs (label leakage; LR on edge features alone hits 93%/AUC 0.97). All four model tiers train on identical positive AND negative edges via shared `gnn_splits.pt`.

---

## Tier 1: Classical baselines

```
Logistic Regression
  result: data/experiments/baseline_logistic_regression_20260508/results_20260508_121959.json
  joint: 0.6439

Random Forest
  result: data/experiments/baseline_random_forest_20260508/results_20260508_121959.json
  joint: 0.7103

XGBoost
  result: data/experiments/baseline_xgboost_20260508/results_20260508_121959.json
  joint: 0.7090
```

## Tier 2: Deep learning

```
MLP
  result: data/experiments/dl_mlp_20260508/results_20260508_012704.json
  joint: 0.7179

CNN (1D)
  result: data/experiments/dl_cnn_20260508/results_20260508_012704.json
  joint: 0.6897

LSTM (BiLSTM)
  result: data/experiments/dl_lstm_20260508/results_20260508_012704.json
  joint: 0.7211
```

## Tier 3: Centralized GNNs

```
R-GCN winner
  result: data/experiments/gnn_rgcn_20260508/results_20260508_235823.json
  joint: 0.7281
  command:
    python -m ml.models.GNN.train --model rgcn \
      --neg-ratio 1 \
      --hidden-dim 256 \
      --num-layers 2 \
      --no-focal-loss \
      --loss-weight-relation 3.0 \
      --weight-floor 0.0 \
      --weight-cap 5.0 \
      --epochs 400 \
      --device auto

GraphSAGE winner
  result: data/experiments/gnn_graphsage_20260509/results_20260509_175613.json
  joint: 0.7115
  command:
    python -m ml.models.GNN.train --model graphsage \
      --neg-ratio 1 \
      --hidden-dim 128 \
      --num-layers 2 \
      --no-focal-loss \
      --loss-weight-relation 3.0 \
      --weight-floor 0.0 \
      --weight-cap 5.0 \
      --epochs 400 \
      --device auto

GAT winner
  result: data/experiments/gnn_gat_20260509/results_20260509_201326.json
  joint: 0.7054
  command:
    python -m ml.models.GNN.train --model gat \
      --neg-ratio 1 \
      --hidden-dim 128 \
      --num-layers 2 \
      --gat-heads 8 \
      --no-focal-loss \
      --loss-weight-relation 3.0 \
      --weight-floor 0.0 \
      --weight-cap 5.0 \
      --epochs 400 \
      --device auto
```

## Tier 4: Federated GNNs

All federated runs share these fixed parameters:
```
--rounds 100 --local-epochs 4
--client-ratios 0.5 0.33 0.15 0.02
--num-bases 8 --predictor-hidden 512
--patience 30 --seed 42 --device auto
```

```
FedRGCN-FedAvg winner
  result: data/experiments/federated_rgcn_20260509/results_20260509_150923.json
  joint: 0.6993
  command:
    python -m ml.models.federated.train_federated --model rgcn \
      --strategy fedavg \
      --hidden-dim 256 --num-layers 2 \
      --no-focal-loss \
      --loss-weight-relation 3.0 \
      --weight-floor 0.0 --weight-cap 5.0 \
      [+ shared params above]

FedRGCN-FedProx winner (mu=0.001)
  result: data/experiments/federated_rgcn_20260509/results_20260509_182619.json
  joint: 0.7173
  command:
    python -m ml.models.federated.train_federated --model rgcn \
      --strategy fedprox \
      --mu 0.001 \
      --hidden-dim 256 --num-layers 2 \
      --no-focal-loss \
      --loss-weight-relation 3.0 \
      --weight-floor 0.0 --weight-cap 5.0 \
      [+ shared params above]

FedGraphSAGE-FedAvg winner
  result: data/experiments/federated_graphsage_20260509/results_20260509_205934.json
  joint: 0.6964
  command:
    python -m ml.models.federated.train_federated --model graphsage \
      --strategy fedavg \
      --hidden-dim 128 --num-layers 2 \
      --no-focal-loss \
      --loss-weight-relation 3.0 \
      --weight-floor 0.0 --weight-cap 5.0 \
      [+ shared params above]

FedGraphSAGE-FedProx winner (default mu=0.01)
  result: data/experiments/federated_graphsage_20260509/results_20260509_211856.json
  joint: 0.6998
  command:
    python -m ml.models.federated.train_federated --model graphsage \
      --strategy fedprox \
      --hidden-dim 128 --num-layers 2 \
      --no-focal-loss \
      --loss-weight-relation 3.0 \
      --weight-floor 0.0 --weight-cap 5.0 \
      [+ shared params above]

FedGAT-FedAvg winner
  result: data/experiments/federated_gat_20260509/results_20260509_213838.json
  joint: 0.6509
  command:
    python -m ml.models.federated.train_federated --model gat \
      --strategy fedavg \
      --hidden-dim 128 --num-layers 2 \
      --no-focal-loss \
      --loss-weight-relation 3.0 \
      --weight-floor 0.0 --weight-cap 5.0 \
      [+ shared params above]

FedGAT-FedProx winner (default mu=0.01)
  result: data/experiments/federated_gat_20260509/results_20260509_215818.json
  joint: 0.7104
  command:
    python -m ml.models.federated.train_federated --model gat \
      --strategy fedprox \
      --hidden-dim 128 --num-layers 2 \
      --no-focal-loss \
      --loss-weight-relation 3.0 \
      --weight-floor 0.0 --weight-cap 5.0 \
      [+ shared params above]
```

---

## Summary table for thesis

| Tier | Model | Joint | Config notes |
|---|---|---|---|
| Classical | LogReg | 0.6439 | baseline |
| Classical | XGBoost | 0.7090 | n_estimators=200 (default) |
| Classical | RandomForest | 0.7103 | n_estimators=200 (default) |
| DL | CNN | 0.6897 | 1D conv on flat features |
| DL | MLP | 0.7179 | 3-layer MLP |
| DL | LSTM | 0.7211 | bidirectional |
| GNN centralized | GAT | 0.7054 | hd=128, L=2, heads=8 |
| GNN centralized | GraphSAGE | 0.7115 | hd=128, L=2, mean aggr |
| GNN centralized | **R-GCN** | **0.7281** | hd=256, L=2, num_bases=8 |
| GNN federated | FedGAT-FedAvg | 0.6509 | hd=128, L=2 |
| GNN federated | FedGraphSAGE-FedAvg | 0.6964 | hd=128, L=2 |
| GNN federated | FedGraphSAGE-FedProx | 0.6998 | mu=0.01 |
| GNN federated | FedRGCN-FedAvg | 0.6993 | hd=256, L=2 |
| GNN federated | FedGAT-FedProx | 0.7104 | mu=0.01 |
| GNN federated | **FedRGCN-FedProx** | **0.7173** | mu=0.001 |

All centralized GNNs share the same loss config: `--loss-weight-relation 3.0 --no-focal-loss --weight-floor 0.0 --weight-cap 5.0 --epochs 400 --num-layers 2`.

All federated runs share: `--rounds 100 --local-epochs 4 --client-ratios 0.5 0.33 0.15 0.02 --num-bases 8 --predictor-hidden 512 --patience 30 --seed 42`, plus the same loss config.

Hidden dimension differs only for R-GCN (256) vs GraphSAGE/GAT (128). GAT uses 8 attention heads. R-GCN uses 8 bases.

## Key findings supporting the thesis reframing

1. **Aggregate parity:** R-GCN narrowly leads at 0.7281, LSTM second at 0.7211, MLP third at 0.7179. Within seed-level variance.

2. **Federated cost is small:** R-GCN loses 1.1 pts under federation; GraphSAGE 1.2 pts; GAT actually GAINS 0.5 pts under FedProx.

3. **FedProx mu=0.001 outperforms default mu=0.01 for R-GCN** (+5.1 pts: 0.6663 → 0.7173) but NOT for GraphSAGE (essentially identical at 0.6992 vs 0.6998). Architecture-specific tuning finding.

4. **Per-class trade-off:** GNN family wins on relations driven by structural similarity (HAS_FILE_TYPE, DELIVERS, CLASSIFIED_AS, HAS_TAG, HAS_THREAT). Flat baselines win on bipartite-pattern relations (REPORTS, MENTIONS, HOSTED_ON) where centralized GNNs oversmooth. Federation partially mitigates this — REPORTS F1 jumps 2-4× under federation across all three architectures.

5. **Focal loss does not help any GNN** at the v9-winning loss config. Confirmed for R-GCN, GraphSAGE, GAT centralized and for federated R-GCN (focal makes it worse: 0.6993 → 0.6609).

6. **Patches applied:** see handoff_prompt.md for verification commands.
