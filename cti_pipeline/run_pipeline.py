#!/usr/bin/env python3
"""
Run Full CTI Pipeline (Converters + Unification + Datasets)

Converts data from dumps and APIs to graph format, merges and deduplicates
it into one unified graph, then builds the GNN dataset (splits) and the flat
CSV dataset for the baseline / deep-learning models, in that order (the flat
CSV reuses the GNN splits).

Configuration is in cti_pipeline/config.py; API keys go in backend/.env.

Usage:
    cd backend
    python -m cti_pipeline.run_pipeline                  # Run full pipeline
    python -m cti_pipeline.run_pipeline --fresh          # Full run, clean unification
    python -m cti_pipeline.run_pipeline --converters     # Converters only
    python -m cti_pipeline.run_pipeline --unification    # Unification only
    python -m cti_pipeline.run_pipeline --gnn-dataset    # GNN dataset only
    python -m cti_pipeline.run_pipeline --dataset        # Flat CSV only (needs gnn_splits.pt)
"""

import sys
import argparse
import logging
import time
from pathlib import Path
from datetime import datetime

# Ensure we can import from parent
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cti_pipeline.config import (
    get_config, CONVERTER_CONFIG, API_ENRICHMENT_CONFIG, UNIFICATION_CONFIG, GNN_DATASET_CONFIG,
)

# Dump converters
from cti_pipeline.converters.malwarebazaar_dump import MalwareBazaarConverter
from cti_pipeline.converters.malwarebazaar_dump import ConverterOptions as MBConverterOptions
from cti_pipeline.converters.threatfox_dump import ThreatFoxConverter
from cti_pipeline.converters.threatfox_dump import ConverterOptions as TFConverterOptions
from cti_pipeline.converters.urlhaus_dump import URLHausConverter
from cti_pipeline.converters.urlhaus_dump import ConverterOptions as UHConverterOptions

# API converters
from cti_pipeline.converters import malwarebazaar_API
from cti_pipeline.converters import threatfox_API
from cti_pipeline.converters import urlhaus_API
from cti_pipeline.converters import alienvault_API

# Unification
from cti_pipeline.unification.canonicalizer import unify_sources, _resolve_source_dir

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Stage 1: Dump Converters
# ---------------------------------------------------------------------------

def run_dump_converters(config, conv_cfg, force: bool = False):
    """Run dump file converters (one-time bulk conversion)."""
    print()
    print("=" * 70)
    print("[STAGE 1] DUMP CONVERTERS (One-time bulk conversion)")
    print("=" * 70)
    print()

    sources_cfg = conv_cfg["sources"]

    converters = {
        "malwarebazaar": (MalwareBazaarConverter, MBConverterOptions),
        "threatfox": (ThreatFoxConverter, TFConverterOptions),
        "urlhaus": (URLHausConverter, UHConverterOptions),
    }

    print(f"[CONFIG] Dump conversion settings:")
    print(f"  Max rows: {conv_cfg['max_rows'] if conv_cfg['max_rows'] > 0 else 'unlimited'} (PER SOURCE)")
    print(f"  Max tags: {conv_cfg['max_tags']}")
    print(f"  Output mode: {conv_cfg['emit_mode']}")
    print(f"  Force reconvert: {force}")
    print()

    results = []
    for source_name, (converter_class, options_class) in converters.items():
        if not sources_cfg.get(source_name, True):
            print(f"[SKIP] {source_name} dump (disabled in config)")
            continue

        output_dir = config.paths.source_processed_dir(source_name)
        existing_sqlite = list(output_dir.glob("*.sqlite")) if output_dir.exists() else []

        if existing_sqlite and not force:
            latest = max(existing_sqlite, key=lambda p: p.stat().st_mtime)
            print(f"[SKIP] {source_name} dump (already converted: {latest.name})")
            print(f"       Use force_reconvert=True in config to reconvert")
            continue

        print(f"[*] Converting {source_name.upper()} dump...")

        try:
            converter = converter_class()
            input_path = converter.default_input_path()

            if not input_path.exists():
                print(f"    [WARN] Input file not found: {input_path}")
                continue

            output_dir = converter.default_output_dir()
            output_dir.mkdir(parents=True, exist_ok=True)

            options = options_class(
                max_rows=conv_cfg["max_rows"],
                max_tags=conv_cfg["max_tags"],
                emit_mode=conv_cfg["emit_mode"],
            )

            result = converter.run(input_path, output_dir, options)
            results.append((source_name + "_dump", result))

            if result.success:
                print(f"    [OK] {result.nodes_emitted:,} nodes, {result.edges_emitted:,} edges")
            else:
                print(f"    [FAIL] {result.error}")

        except Exception as e:
            print(f"    [ERROR] {e}")

    return results


# ---------------------------------------------------------------------------
# Stage 2: API Converters
# ---------------------------------------------------------------------------

def _has_key(label, value, env_var):
    """True if an API key is set; otherwise print why the source is skipped."""
    if value:
        return True
    print(f"[SKIP] {label} API: {env_var} is not set (add it to backend/.env)")
    return False


def run_api_converters(config, api_cfg):
    """Run API converters (periodic updates, append to existing)."""
    print()
    print("=" * 70)
    print("[STAGE 2] API CONVERTERS (Periodic updates - appends new data)")
    print("=" * 70)
    print()

    if not api_cfg.get("enabled", False):
        print("[SKIP] API enrichment disabled in config (API_ENRICHMENT_CONFIG['enabled'] = False)")
        print("       Set to True in config.py to enable API data collection")
        return []

    sources_cfg = CONVERTER_CONFIG["sources"]
    max_samples = api_cfg.get("max_samples", 100)
    api_delay = api_cfg.get("api_delay", 0.3)

    print(f"[CONFIG] API enrichment settings:")
    print(f"  Max samples per API: {max_samples}")
    print(f"  API delay: {api_delay}s")
    print()

    results = []

    # MalwareBazaar API
    if sources_cfg.get("malwarebazaar", True) and _has_key(
            "MalwareBazaar", malwarebazaar_API.AUTH_KEY, "MALWAREBAZAAR_AUTH_KEY"):
        print(f"[*] Fetching from MalwareBazaar API...")
        try:
            output_dir = config.paths.source_processed_dir("malwarebazaar")
            output_dir.mkdir(parents=True, exist_ok=True)

            data = malwarebazaar_API.collect_from_api(
                selector=api_cfg.get("malwarebazaar_selector", "100"),
                max_samples_to_enrich=max_samples,
                api_delay=api_delay,
            )

            emitter = malwarebazaar_API.StandaloneGraphEmitter(
                source="malwarebazaar_api", emit_mode="both"
            )
            malwarebazaar_API.convert_to_graph(
                data, emitter, max_tags=api_cfg.get("max_tags", 10)
            )
            emitter.finalize(output_dir)

            print(f"    [OK] {emitter.nodes_emitted:,} nodes, {emitter.edges_emitted:,} edges (appended)")
            results.append(("malwarebazaar_api", {"success": True, "nodes": emitter.nodes_emitted, "edges": emitter.edges_emitted}))
        except Exception as e:
            print(f"    [ERROR] {e}")
            results.append(("malwarebazaar_api", {"success": False, "error": str(e)}))

    # ThreatFox API
    if sources_cfg.get("threatfox", True) and _has_key(
            "ThreatFox", threatfox_API.AUTH_KEY, "THREATFOX_AUTH_KEY"):
        print(f"[*] Fetching from ThreatFox API...")
        try:
            output_dir = config.paths.source_processed_dir("threatfox")
            output_dir.mkdir(parents=True, exist_ok=True)

            data = threatfox_API.collect_from_api(
                days=api_cfg.get("threatfox_days", 1), max_iocs=max_samples
            )

            emitter = threatfox_API.StandaloneGraphEmitter(
                source="threatfox_api", emit_mode="both"
            )
            threatfox_API.convert_to_graph(
                data, emitter, max_tags=api_cfg.get("max_tags", 10)
            )
            emitter.finalize(output_dir)

            print(f"    [OK] {emitter.nodes_emitted:,} nodes, {emitter.edges_emitted:,} edges (appended)")
            results.append(("threatfox_api", {"success": True, "nodes": emitter.nodes_emitted, "edges": emitter.edges_emitted}))
        except Exception as e:
            print(f"    [ERROR] {e}")
            results.append(("threatfox_api", {"success": False, "error": str(e)}))

    # URLHaus API
    if sources_cfg.get("urlhaus", True) and _has_key(
            "URLhaus", urlhaus_API.AUTH_KEY, "URLHAUS_AUTH_KEY"):
        print(f"[*] Fetching from URLHaus API...")
        try:
            output_dir = config.paths.source_processed_dir("urlhaus")
            output_dir.mkdir(parents=True, exist_ok=True)

            data = urlhaus_API.collect_from_api(
                limit=1000, max_urls_to_enrich=max_samples, api_delay=api_delay
            )

            emitter = urlhaus_API.StandaloneGraphEmitter(
                source="urlhaus_api", emit_mode="both"
            )
            urlhaus_API.convert_to_graph(
                data, emitter, max_tags=api_cfg.get("max_tags", 10)
            )
            emitter.finalize(output_dir)

            print(f"    [OK] {emitter.nodes_emitted:,} nodes, {emitter.edges_emitted:,} edges (appended)")
            results.append(("urlhaus_api", {"success": True, "nodes": emitter.nodes_emitted, "edges": emitter.edges_emitted}))
        except Exception as e:
            print(f"    [ERROR] {e}")
            results.append(("urlhaus_api", {"success": False, "error": str(e)}))

    # AlienVault OTX API (API only, no dump)
    if sources_cfg.get("alienvault", True) and _has_key(
            "AlienVault OTX", alienvault_API.OTX_API_KEY, "OTX_API_KEY"):
        print(f"[*] Fetching from AlienVault OTX API...")
        try:
            output_dir = config.paths.source_processed_dir("alienvault")
            output_dir.mkdir(parents=True, exist_ok=True)

            data = alienvault_API.collect_from_api(
                max_pulses=api_cfg.get("alienvault_max_pulses", 10),
                indicators_per_pulse=api_cfg.get("alienvault_indicators_per_pulse", 50),
                max_indicators_to_enrich=max_samples,
                api_delay=api_delay,
            )

            emitter = alienvault_API.StandaloneGraphEmitter(
                source="alienvault_api", emit_mode="both"
            )
            alienvault_API.convert_to_graph(
                data, emitter, options_max_tags=api_cfg.get("max_tags", 10)
            )
            emitter.finalize(output_dir)

            print(f"    [OK] {emitter.nodes_emitted:,} nodes, {emitter.edges_emitted:,} edges (appended)")
            results.append(("alienvault_api", {"success": True, "nodes": emitter.nodes_emitted, "edges": emitter.edges_emitted}))
        except Exception as e:
            print(f"    [ERROR] {e}")
            results.append(("alienvault_api", {"success": False, "error": str(e)}))

    return results


def print_converter_summary(all_results):
    """Print summary table for converter stage."""
    print()
    print("-" * 70)
    print("CONVERSION SUMMARY")
    print("-" * 70)

    if not all_results:
        print("  No sources processed")
        return

    dump_count = sum(1 for name, _ in all_results if "_dump" in name)
    api_count = sum(1 for name, _ in all_results if "_api" in name)

    print(f"\n[DUMPS] Processed: {dump_count} sources")
    for name, result in all_results:
        if "_dump" in name:
            if hasattr(result, "success"):
                status = "✓" if result.success else "✗"
                if result.success:
                    print(f"  {status} {name:20} {result.nodes_emitted:,} nodes, {result.edges_emitted:,} edges")
                else:
                    print(f"  {status} {name:20} FAILED")

    print(f"\n[APIs] Processed: {api_count} sources")
    for name, result in all_results:
        if "_api" in name:
            if isinstance(result, dict):
                status = "✓" if result.get("success") else "✗"
                if result.get("success"):
                    print(f"  {status} {name:20} {result['nodes']:,} nodes, {result['edges']:,} edges")
                else:
                    print(f"  {status} {name:20} FAILED: {result.get('error', 'Unknown')}")

    print()
    print("[NOTE] API data is APPENDED to existing files (no duplicates)")
    print("[NOTE] Running this script again will only add NEW data from APIs")


# ---------------------------------------------------------------------------
# Stage 3: Unification
# ---------------------------------------------------------------------------

def run_unification(config, fresh: bool = False):
    """Merge and deduplicate graph data from all sources.

    fresh=True moves the existing unified output aside and rebuilds it from
    all processed databases (see canonicalizer.archive_unified_output).
    """
    print()
    print("=" * 70)
    print("[STAGE 3] UNIFICATION (Merge & deduplicate)")
    print("=" * 70)
    print()

    unify_cfg = UNIFICATION_CONFIG
    sources_cfg = unify_cfg["sources"]

    enabled_sources = [name.lower() for name, enabled in sources_cfg.items() if enabled]

    if not enabled_sources:
        print("[ERROR] No sources enabled in UNIFICATION_CONFIG")
        return False

    print(f"[CONFIG] Unification settings:")
    print(f"  Sources: {', '.join(enabled_sources)}")
    print(f"  Input dir: {config.paths.processed_dir}")
    print(f"  Output dir: {config.paths.unified_dir}")
    print(f"  Fresh rebuild: {fresh}")
    print()

    # Check for processed data (handle case differences in directory names)
    print("[INFO] Checking for processed data...")
    found_sources = []
    for source in enabled_sources:
        # Use canonicalizer's case-aware resolver instead of config path
        source_dir = _resolve_source_dir(config.paths.processed_dir, source)
        if source_dir is not None and any(source_dir.glob("*.sqlite")):
            found_sources.append(source)
            print(f"  ✓ {source}")
        else:
            print(f"  ✗ {source} (no processed data found)")

    if not found_sources:
        print()
        print("[ERROR] No processed data found! Converters may have failed.")
        return False

    print()
    print("[INFO] Starting unification...")
    print()

    start_time = time.time()

    try:
        result = unify_sources(
            input_dir=config.paths.processed_dir,
            output_dir=config.paths.unified_dir,
            sources=found_sources,
            fresh=fresh,
        )

        duration = time.time() - start_time

        if result and result.success:
            node_dedup = 100 * (1 - result.canonical_nodes / result.total_input_nodes) if result.total_input_nodes > 0 else 0
            edge_dedup = 100 * (1 - result.canonical_edges / result.total_input_edges) if result.total_input_edges > 0 else 0

            print()
            print("-" * 70)
            print("UNIFICATION SUMMARY")
            print("-" * 70)
            print(f"  Sources merged: {', '.join(result.sources_processed)}")
            print()
            print(f"  Input nodes:     {result.total_input_nodes:,}")
            print(f"  Canonical nodes: {result.canonical_nodes:,} ({node_dedup:.1f}% deduplicated)")
            print()
            print(f"  Input edges:     {result.total_input_edges:,}")
            print(f"  Canonical edges: {result.canonical_edges:,} ({edge_dedup:.1f}% deduplicated)")
            print()
            print(f"  KV entries:      {result.total_kv:,}")
            print(f"  Duration:        {duration:.2f}s")
            print(f"  Output:          {result.output_dir}")
            return True
        else:
            error_msg = result.error if result else "Unknown error"
            print(f"[FAILED] Unification failed: {error_msg}")
            return False

    except Exception as e:
        print(f"[ERROR] Unification failed: {e}")
        import traceback
        traceback.print_exc()
        return False


# ---------------------------------------------------------------------------
# Stage 5: Create flat CSV dataset for Baseline / Deep Learning
# ---------------------------------------------------------------------------

def run_dataset_creation(config):
    """Create the flat CSV dataset used by Baseline and Deep Learning models."""
    print()
    print("=" * 70)
    print("[STAGE 5] DATASET CREATION (Flat CSV for Baseline / DL)")
    print("=" * 70)
    print()

    try:
        from cti_pipeline.unification.create_multiclass_link_dataset import (
            create_dataset, DEFAULT_CONFIG,
        )

        dataset_config = dict(DEFAULT_CONFIG)
        dataset_config["unified_dir"] = str(config.paths.unified_dir)
        dataset_config["output_dir"] = str(config.paths.data_dir / "ml")

        output_path = create_dataset(dataset_config)
        print(f"\n  Dataset ready: {output_path}")
        return True

    except Exception as e:
        print(f"[ERROR] Dataset creation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


# ---------------------------------------------------------------------------
# Stage 4: Create pre-computed GNN dataset (splits + negatives + edge features)
# ---------------------------------------------------------------------------

def run_gnn_dataset_creation(config):
    """Create pre-computed GNN dataset with splits, negatives, and edge features."""
    print()
    print("=" * 70)
    print("[STAGE 4] GNN DATASET CREATION (Splits + Negatives + Edge Features)")
    print("=" * 70)
    print()

    try:
        from cti_pipeline.unification.create_gnn_dataset import create_gnn_dataset

        print(f"[CONFIG] GNN_DATASET_CONFIG: {GNN_DATASET_CONFIG}")
        output_path = create_gnn_dataset(
            unified_dir=str(config.paths.unified_dir),
            output_dir=str(config.paths.data_dir / "ml"),
            **GNN_DATASET_CONFIG,
        )
        print(f"\n  GNN dataset ready: {output_path}")
        return True

    except Exception as e:
        print(f"[ERROR] GNN dataset creation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Run CTI Pipeline (Converters + Unification + Datasets)"
    )
    parser.add_argument("--converters", action="store_true",
                        help="Run only converter stage (dumps + APIs)")
    parser.add_argument("--unification", action="store_true",
                        help="Run only unification stage")
    parser.add_argument("--dataset", action="store_true",
                        help="Run only flat CSV dataset creation (for Baseline/DL)")
    parser.add_argument("--gnn-dataset", action="store_true",
                        help="Run only GNN dataset creation (splits + negatives)")
    parser.add_argument("--fresh", action="store_true",
                        help="Clean unification: move data/unified/ to "
                             "data/unified_backup_<timestamp>/ first (nothing is "
                             "deleted) and rebuild it from all processed data")
    args = parser.parse_args()

    # If no specific flag → run everything
    run_all = not (args.converters or args.unification or args.dataset or args.gnn_dataset)

    print("=" * 70)
    print("CTI PIPELINE - FULL RUN" if run_all else "CTI PIPELINE")
    print("=" * 70)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    pipeline_start = time.time()

    config = get_config()
    config.ensure_dirs()

    conv_cfg = CONVERTER_CONFIG
    api_cfg = API_ENRICHMENT_CONFIG

    # --- Stage 1-2: Converters ---
    if run_all or args.converters:
        force = conv_cfg.get("force_reconvert", False)
        dump_results = run_dump_converters(config, conv_cfg, force=force)
        api_results = run_api_converters(config, api_cfg)
        all_results = dump_results + api_results
        print_converter_summary(all_results)

    # --- Stage 3: Unification ---
    unified_ok = True
    if run_all or args.unification:
        unified_ok = run_unification(config, fresh=args.fresh)

    # --- Stage 4: GNN dataset (splits + negatives + edge features) ---
    # Runs before the flat CSV: create_multiclass_link_dataset reads its
    # negatives and node set from gnn_splits.pt.
    gnn_ok = True
    if run_all or args.gnn_dataset:
        if unified_ok:
            gnn_ok = run_gnn_dataset_creation(config)
        else:
            gnn_ok = False
            print("\n[SKIP] GNN dataset skipped (unification failed)")

    # --- Stage 5: Flat CSV dataset (Baseline / DL) ---
    dataset_ok = True
    if run_all or args.dataset:
        if unified_ok and gnn_ok:
            dataset_ok = run_dataset_creation(config)
        else:
            dataset_ok = False
            print("\n[SKIP] Flat CSV dataset skipped (needs a successful GNN dataset stage)")

    # --- Final summary ---
    total_duration = time.time() - pipeline_start
    print()
    print("=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print(f"  Total duration: {total_duration:.2f}s")
    print(f"  Finished at:    {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    if run_all:
        print()
        if unified_ok and gnn_ok and dataset_ok:
            print("[SUCCESS] All datasets ready for ML training:")
            print("  - GNN splits:             data/ml/gnn_splits.pt")
            print("  - Flat CSV (Baseline/DL): data/ml/multiclass_link_prediction.csv")
        elif not unified_ok:
            print("[WARNING] Unification had issues - check output above")
        else:
            print("[WARNING] Dataset creation had issues - check output above")

    print()


if __name__ == "__main__":
    main()
