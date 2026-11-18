#!/usr/bin/env python3
"""
Build the compact threat-map data file (data/geolocation/geo_compact.pkl).

Source, in this order:
  1. data/geolocation/geo_cache.pkl, if present (an older hand-built cache), or
  2. the geolocation JSON files the pipeline produces:
       geolocated_ips.json (or geolocated_ips_compact.json)
           <- cti_pipeline/Geolocation/geolocate.py
       ip_source_map.json
           <- cti_pipeline/Geolocation/build_source_map.py
     These are turned into the same features the API builds itself
     (app.services.geo_compact.cache_from_json).

The data is written in columnar form (see app/services/geo_compact.py) and
every rebuilt feature is checked against the source before the file replaces
any existing geo_compact.pkl. The API prefers this file when present.

Usage:
    cd backend
    python scripts/build_geo_compact.py               # geo_cache.pkl if present, else JSON
    python scripts/build_geo_compact.py --from-json   # always build from the JSON files
    python scripts/build_geo_compact.py --geo-dir /path/to/geolocation --out /tmp/geo_compact.pkl
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from app.services import geo_compact  # noqa: E402

GEO_DIR = BACKEND / "data" / "geolocation"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build data/geolocation/geo_compact.pkl")
    parser.add_argument("--geo-dir", type=Path, default=GEO_DIR,
                        help="Folder with geo_cache.pkl or the geolocation JSON files")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output file (default: <geo-dir>/geo_compact.pkl)")
    parser.add_argument("--from-json", action="store_true",
                        help="Ignore geo_cache.pkl and build from the JSON files")
    args = parser.parse_args()

    geo_dir = args.geo_dir
    out = args.out or geo_dir / "geo_compact.pkl"
    pkl = geo_dir / "geo_cache.pkl"

    t0 = time.time()
    if pkl.exists() and not args.from_json:
        print(f"[1/4] Loading {pkl} ...")
        with open(pkl, "rb") as f:
            cache = pickle.load(f)
    else:
        print(f"[1/4] Building features from the geolocation JSON files in {geo_dir} ...")
        cache = geo_compact.cache_from_json(geo_dir)
        if cache is None:
            sys.exit(f"No geolocated_ips.json or geolocated_ips_compact.json in {geo_dir}. "
                     "Run cti_pipeline/Geolocation/geolocate.py first.")
        if not (geo_dir / "ip_source_map.json").exists():
            print("      WARNING: no ip_source_map.json, every IP gets source 'Unknown'. "
                  "Run cti_pipeline/Geolocation/build_source_map.py first.")
    feats = cache["all_features"]
    print(f"      {len(feats):,} features")

    print("[2/4] Building compact columns ...")
    c = geo_compact.build(cache)
    print(f"      vocab sizes: " + ", ".join(f"{k}={len(v)}" for k, v in c["vocab"].items()))

    # Write next to the target first, so a failed check never replaces a good file
    print("[3/4] Writing and re-loading ...")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out.with_name(out.stem + ".check.pkl")
    geo_compact.save(c, tmp_out)
    c = geo_compact.load(tmp_out)

    print("[4/4] Checking every feature against the source ...")
    bad = 0
    for i, f in enumerate(feats):
        g = geo_compact.feature(c, i)
        same = (g == f
                and list(g) == list(f)
                and list(g["properties"]) == list(f["properties"])
                and [type(v) for v in g["geometry"]["coordinates"]] ==
                    [type(v) for v in f["geometry"]["coordinates"]])
        bad += not same
    summary_ok = all(c[k] == cache[k] for k in geo_compact.SUMMARY_KEYS)
    print(f"      features identical: {len(feats) - bad:,}/{len(feats):,} | summary stats identical: {summary_ok}")

    if bad or not summary_ok:
        tmp_out.unlink()
        sys.exit("ERROR: differences found, nothing written")
    tmp_out.replace(out)
    print(f"\nDone in {time.time() - t0:.0f}s -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
