#!/usr/bin/env python3
"""
Model Comparison for Link Prediction

Compares results from all trained models and generates a report.

Usage:
    cd backend
    python -m dataset.compare_models
"""

import sys
from pathlib import Path
import json
from datetime import datetime
from typing import List, Dict

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from ml.config import COMPARISON_CONFIG, PATHS


def load_results(results_dir: Path) -> Dict[str, List[dict]]:
    """Load all result files from experiment subfolders."""
    all_results = {}

    # Map result file patterns to categories
    result_patterns = {
        "baseline": ("baseline_rf_lr_*", "baseline_results.json"),
        "deep_learning": ("deep_learning_*", "deep_learning_results.json"),
        "gnn": ("gnn_rgcn_*", "link_pred_results_*.json"),
    }

    for category, (folder_pattern, file_pattern) in result_patterns.items():
        # Find the most recent experiment folder
        matching_folders = sorted(results_dir.glob(folder_pattern), reverse=True)

        if matching_folders:
            # Use the most recent folder
            latest_folder = matching_folders[0]

            # Find the result file(s) in this folder
            result_files = list(latest_folder.glob(file_pattern))

            if result_files:
                # Use the most recent result file
                latest_file = max(result_files, key=lambda p: p.stat().st_mtime)

                with open(latest_file) as f:
                    data = json.load(f)

                    # Handle different result formats
                    if "results" in data:
                        all_results[category] = data["results"]
                    elif "metrics" in data:
                        # GNN format - convert to standard format
                        metrics = data["metrics"]
                        all_results[category] = [{
                            "model": "R-GCN",
                            "auc_roc": metrics.get("roc_auc", 0),
                            "f1": metrics.get("f1", 0),
                            "precision": metrics.get("precision", 0),
                            "recall": metrics.get("recall", 0),
                            "avg_precision": metrics.get("average_precision", 0),
                        }]
                    else:
                        all_results[category] = []

                print(f"  Loaded {len(all_results[category])} {category} results from {latest_folder.name}")
            else:
                print(f"  [WARN] No {file_pattern} found in {latest_folder.name}")
                all_results[category] = []
        else:
            print(f"  [WARN] No {folder_pattern} folders found")
            all_results[category] = []

    return all_results


def generate_report(all_results: Dict[str, List[dict]], config: dict) -> str:
    """Generate markdown comparison report."""
    flat_results = []
    for category, results in all_results.items():
        for r in results:
            r["category"] = category
            flat_results.append(r)

    if not flat_results:
        return "# No Results Found\n\nRun training scripts first."

    primary_metric = config.get("primary_metric", "auc_roc")
    flat_results.sort(key=lambda x: x.get(primary_metric, 0), reverse=True)

    lines = [
        "# Link Prediction Model Comparison",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Results",
        "",
        "| Rank | Model | Category | AUC-ROC | F1 | Precision | Recall |",
        "|------|-------|----------|---------|-----|-----------|--------|",
    ]

    for i, r in enumerate(flat_results, 1):
        lines.append(
            f"| {i} | {r.get('model', 'Unknown')} | {r.get('category', '')} | "
            f"{r.get('auc_roc', 0):.4f} | {r.get('f1', 0):.4f} | "
            f"{r.get('precision', 0):.4f} | {r.get('recall', 0):.4f} |"
        )

    lines.extend([
        "",
        "## Category Summary",
        "",
    ])

    for category in ["baseline", "deep_learning", "gnn"]:
        results = all_results.get(category, [])
        if results:
            best = max(results, key=lambda x: x.get(primary_metric, 0))
            lines.append(f"### {category.replace('_', ' ').title()}")
            lines.append(f"- Best: {best.get('model')} (AUC-ROC: {best.get('auc_roc', 0):.4f})")
            lines.append("")

    lines.extend([
        "## Conclusion",
        "",
        f"Best model: **{flat_results[0].get('model')}** with AUC-ROC of {flat_results[0].get('auc_roc', 0):.4f}",
        "",
        "## Next Steps",
        "",
        "1. Load predictions to Neo4j for visualization",
        "2. Implement federated learning across clients",
        "3. Evaluate cross-source link prediction",
    ])

    return "\n".join(lines)


def main():
    config = COMPARISON_CONFIG
    results_dir = Path(config["results_dir"])

    print("=" * 70)
    print("MODEL COMPARISON - Link Prediction")
    print("=" * 70)
    print()

    all_results = load_results(results_dir)

    total = sum(len(r) for r in all_results.values())
    if total == 0:
        print("\n[ERROR] No results found. Run training scripts first:")
        print("  1. python -m cti_pipeline.unification.create_flattened_csv")
        print("  2. python -m dataset.models.baseline.train")
        print("  3. python -m dataset.models.deep_learning.train")
        print("  4. python -m dataset.models.GNN.train")
        return

    print(f"\nTotal models compared: {total}")

    report = generate_report(all_results, config)

    output_path = results_dir / config.get("output_file", "comparison_report.md")
    with open(output_path, "w") as f:
        f.write(report)

    print(f"\nReport saved to: {output_path}")

    # Print summary
    flat_results = []
    for category, results in all_results.items():
        for r in results:
            r["category"] = category
            flat_results.append(r)

    flat_results.sort(key=lambda x: x.get("auc_roc", 0), reverse=True)

    print("\n" + "=" * 70)
    print("TOP MODELS")
    print("=" * 70)
    print(f"\n{'Rank':<6} {'Model':<20} {'Category':<15} {'AUC-ROC':<10}")
    print("-" * 55)

    for i, r in enumerate(flat_results[:10], 1):
        print(f"{i:<6} {r.get('model', ''):<20} {r.get('category', ''):<15} {r.get('auc_roc', 0):.4f}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
