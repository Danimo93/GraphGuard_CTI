"""Plot convergence curves for federated, centralized GNN, and DL experiments.

Auto-discovers the most recent run per (model, strategy) combination by parsing
timestamps from result filenames, then plots:

  - Federated: one figure per model (rgcn / gat / graphsage), each with
    FedAvg vs FedProx overlaid (train loss + val relation accuracy).
  - Centralized GNN: one combined figure with all three models overlaid.
  - Deep Learning: one combined figure with all three models overlaid
    (train loss, val loss, val relation accuracy).

Usage (from backend/):
    python -m ml.plot_convergence
    python -m ml.plot_convergence --experiments-dir data/experiments \\
                                  --output-dir data/figures/convergence
    python -m ml.plot_convergence --skip-dl  # only fed + gnn
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

# ---------- styling ----------
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

COLOR_FEDAVG = "#2E86AB"   # blue
COLOR_FEDPROX = "#E63946"  # red
GNN_COLORS = {"rgcn": "#2E86AB", "gat": "#E63946", "graphsage": "#06A77D"}
DL_COLORS = {"mlp": "#2E86AB", "cnn": "#E63946", "lstm": "#06A77D"}

TIMESTAMP_RE = re.compile(r"(\d{8}_\d{6})")


# ---------- discovery ----------
def parse_timestamp(filename: str) -> str:
    m = TIMESTAMP_RE.search(filename)
    return m.group(1) if m else ""


def find_latest_results(experiments_dir: Path, prefix: str) -> dict:
    """Return {key: (timestamp, path, data)} mapping for the latest run per key.

    For prefix='federated' the key is (model, strategy).
    For other prefixes the key is the model name.
    """
    candidates = defaultdict(list)
    for sub in sorted(experiments_dir.glob(f"{prefix}_*")):
        if not sub.is_dir():
            continue
        for f in sub.glob("results_*.json"):
            try:
                with open(f) as fh:
                    data = json.load(fh)
            except (OSError, json.JSONDecodeError) as exc:
                print(f"  [warn] could not read {f}: {exc}")
                continue
            model = data.get("model", "")
            strategy = data.get("strategy", "")
            key = (model, strategy) if prefix == "federated" else model
            ts = parse_timestamp(f.name)
            candidates[key].append((ts, f, data))

    latest = {}
    for key, items in candidates.items():
        items.sort(key=lambda x: x[0], reverse=True)
        latest[key] = items[0]
    return latest


# ---------- plotting ----------
def plot_federated_convergence(latest_fed: dict, output_dir: Path) -> None:
    """One figure per model; FedAvg vs FedProx overlaid."""
    by_model: dict[str, dict] = defaultdict(dict)
    for (model, strategy), (_ts, _path, data) in latest_fed.items():
        by_model[model][strategy] = data

    if not by_model:
        print("  [warn] no federated runs found")
        return

    for model in sorted(by_model):
        strat_dict = by_model[model]
        fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 3.6))

        strategies_present = []
        for strategy in ("fedavg", "fedprox"):
            if strategy not in strat_dict:
                continue
            data = strat_dict[strategy]
            history = data.get("history", [])
            if not history:
                continue
            rounds = [h["round"] for h in history]
            loss = [h["avg_train_loss"] for h in history]
            acc = [h["avg_val_relation_accuracy"] for h in history]

            if strategy == "fedprox":
                color = COLOR_FEDPROX
                mu = data.get("fedprox_mu", "?")
                label = f"FedProx (μ={mu})"
            else:
                color = COLOR_FEDAVG
                label = "FedAvg"

            ax_loss.plot(rounds, loss, color=color, label=label, linewidth=1.6)
            ax_acc.plot(rounds, acc, color=color, label=label, linewidth=1.6)
            strategies_present.append(strategy)

        if not strategies_present:
            plt.close(fig)
            continue

        ax_loss.set_xlabel("Communication round")
        ax_loss.set_ylabel("Avg. client train loss")
        ax_loss.set_title(f"{model.upper()} — Training loss")
        ax_loss.legend(frameon=False)

        ax_acc.set_xlabel("Communication round")
        ax_acc.set_ylabel("Val. relation_type accuracy")
        ax_acc.set_title(f"{model.upper()} — Relation accuracy")
        ax_acc.legend(frameon=False, loc="lower right")
        ax_acc.set_ylim(0, 1)

        if len(strategies_present) == 1:
            fig.suptitle(
                f"(only {strategies_present[0]} available for {model.upper()})",
                fontsize=9, y=1.02, color="#888",
            )

        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(output_dir / f"federated_convergence_{model}.{ext}")
        plt.close(fig)
        print(f"  wrote federated_convergence_{model}.{{pdf,png}}  "
              f"({', '.join(strategies_present)})")


def plot_gnn_convergence(latest_gnn: dict, output_dir: Path) -> None:
    """All centralized GNN models overlaid on one figure."""
    if not latest_gnn:
        print("  [warn] no centralized GNN runs found")
        return

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 3.6))
    plotted = []
    for model in sorted(latest_gnn):
        _ts, _path, data = latest_gnn[model]
        history = data.get("training_history", [])
        if not history:
            continue
        epochs = [h["epoch"] for h in history]
        loss = [h["train_loss"] for h in history]
        acc = [h["val_rel_accuracy"] for h in history]
        color = GNN_COLORS.get(model)
        ax_loss.plot(epochs, loss, color=color, label=model.upper(), linewidth=1.4)
        ax_acc.plot(epochs, acc, color=color, label=model.upper(), linewidth=1.4)
        plotted.append(model)

    if not plotted:
        plt.close(fig)
        print("  [warn] no GNN history to plot")
        return

    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Train loss")
    ax_loss.set_title("Centralized GNN — Training loss")
    ax_loss.legend(frameon=False)

    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Val. relation_type accuracy")
    ax_acc.set_title("Centralized GNN — Relation accuracy")
    ax_acc.legend(frameon=False, loc="lower right")
    ax_acc.set_ylim(0, 1)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(output_dir / f"centralized_gnn_convergence.{ext}")
    plt.close(fig)
    print(f"  wrote centralized_gnn_convergence.{{pdf,png}}  ({', '.join(plotted)})")


def plot_dl_convergence(latest_dl: dict, output_dir: Path) -> None:
    """All DL models overlaid; train loss + val loss + val relation accuracy."""
    if not latest_dl:
        print("  [warn] no DL runs found")
        return

    fig, (ax_tl, ax_vl, ax_acc) = plt.subplots(1, 3, figsize=(13.5, 3.6))
    plotted = []
    for model in sorted(latest_dl):
        _ts, _path, data = latest_dl[model]
        history = data.get("training_history", [])
        if not history:
            continue
        epochs = [h["epoch"] for h in history]
        tloss = [h["train_loss"] for h in history]
        vloss = [h["val_loss"] for h in history]
        acc = [h["val_relation_accuracy"] for h in history]
        # JSON stores 'dl_cnn'/'dl_lstm'/'dl_mlp'; strip prefix for display + color
        short = model[3:] if model.startswith("dl_") else model
        color = DL_COLORS.get(short)
        ax_tl.plot(epochs, tloss, color=color, label=short.upper(), linewidth=1.4)
        ax_vl.plot(epochs, vloss, color=color, label=short.upper(), linewidth=1.4)
        ax_acc.plot(epochs, acc, color=color, label=short.upper(), linewidth=1.4)
        plotted.append(short)

    if not plotted:
        plt.close(fig)
        return

    for ax, title, ylabel in [
        (ax_tl, "Training loss", "Train loss"),
        (ax_vl, "Validation loss", "Val. loss"),
        (ax_acc, "Relation accuracy", "Val. relation_type accuracy"),
    ]:
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(f"DL — {title}")
        ax.legend(frameon=False)
    ax_acc.set_ylim(0, 1)
    ax_acc.legend(frameon=False, loc="lower right")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(output_dir / f"dl_convergence.{ext}")
    plt.close(fig)
    print(f"  wrote dl_convergence.{{pdf,png}}  ({', '.join(plotted)})")


# ---------- entry point ----------
def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--experiments-dir", type=Path,
                        default=Path("data/experiments"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("data/figures/convergence"))
    parser.add_argument("--skip-fed", action="store_true")
    parser.add_argument("--skip-gnn", action="store_true")
    parser.add_argument("--skip-dl", action="store_true")
    args = parser.parse_args()

    if not args.experiments_dir.exists():
        raise SystemExit(f"experiments dir does not exist: {args.experiments_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_fed:
        print("Federated:")
        latest_fed = find_latest_results(args.experiments_dir, "federated")
        for (model, strategy), (ts, path, _) in sorted(latest_fed.items()):
            print(f"  {model:10s} {strategy:8s} -> {path.name}  ({ts})")
        plot_federated_convergence(latest_fed, args.output_dir)
        print()

    if not args.skip_gnn:
        print("Centralized GNN:")
        latest_gnn = find_latest_results(args.experiments_dir, "gnn")
        for model, (ts, path, _) in sorted(latest_gnn.items()):
            print(f"  {model:10s} -> {path.name}  ({ts})")
        plot_gnn_convergence(latest_gnn, args.output_dir)
        print()

    if not args.skip_dl:
        print("Deep learning:")
        latest_dl = find_latest_results(args.experiments_dir, "dl")
        for model, (ts, path, _) in sorted(latest_dl.items()):
            print(f"  {model:10s} -> {path.name}  ({ts})")
        plot_dl_convergence(latest_dl, args.output_dir)
        print()

    print(f"All figures written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
