"""
Compact in-memory form of the threat-map geo data.

The original cache keeps 1.4M GeoJSON feature dicts in memory (~2.5 GB,
~5 s to load). Here the same data is held as columns: coordinates and IPs
as numpy arrays, and the repetitive text fields (country, city, source, ...)
as small integer codes plus lookup tables. GeoJSON is only built for the
points actually sent, and feature(c, i) reproduces the original feature
exactly (same keys, order, values and number types).

Built once by scripts/build_geo_compact.py -> data/geolocation/geo_compact.pkl
"""

from __future__ import annotations

import gc
import json
import logging
import pickle
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

VERSION = 1
# Property order in the original features (kept for identical JSON output)
PROPS = ["ip", "country", "countryCode", "city", "region", "timezone", "source", "all_sources"]
CATEGORICAL = PROPS[1:]
SUMMARY_KEYS = ["country_counts", "source_counts", "federation_stats", "real_total"]


def build(cache: Dict) -> Dict:
    """Original cache (with "all_features") -> compact dict."""
    feats = cache["all_features"]
    n = len(feats)
    lon = np.empty(n, dtype=np.float64)
    lat = np.empty(n, dtype=np.float64)
    int_lon: List[int] = []
    int_lat: List[int] = []
    lookup = {col: {} for col in CATEGORICAL}
    codes = {col: np.empty(n, dtype=np.int32) for col in CATEGORICAL}
    ips = []
    for i, f in enumerate(feats):
        x, y = f["geometry"]["coordinates"]
        lon[i], lat[i] = x, y
        if isinstance(x, int):
            int_lon.append(i)
        if isinstance(y, int):
            int_lat.append(i)
        p = f["properties"]
        ips.append(p["ip"].encode("ascii"))
        for col in CATEGORICAL:
            v = p[col]
            key = tuple(v) if col == "all_sources" else v
            table = lookup[col]
            if key not in table:
                table[key] = len(table)
            codes[col][i] = table[key]
    width = max((len(b) for b in ips), default=1)
    return {
        "version": VERSION,
        "n": n,
        "lon": lon,
        "lat": lat,
        "int_lon": np.array(int_lon, dtype=np.int64),
        "int_lat": np.array(int_lat, dtype=np.int64),
        "ip": np.array(ips, dtype=f"S{width}"),
        "codes": codes,
        "vocab": {col: list(table) for col, table in lookup.items()},
        **{k: cache[k] for k in SUMMARY_KEYS},
    }


def save(c: Dict, path: Path) -> None:
    tmp = Path(path).with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(c, f, protocol=5)
    tmp.replace(path)


def load(path: Path) -> Dict:
    with open(path, "rb") as f:
        c = pickle.load(f)
    if c.get("version") != VERSION:
        raise ValueError(f"{path} has version {c.get('version')}, expected {VERSION}")
    c["_int_lon"] = set(c["int_lon"].tolist())
    c["_int_lat"] = set(c["int_lat"].tolist())
    c["_cc_index"] = {cc: k for k, cc in enumerate(c["vocab"]["countryCode"])}
    return c


def feature(c: Dict, i: int) -> Dict:
    """Rebuild original feature i (identical to the source GeoJSON feature)."""
    x, y = float(c["lon"][i]), float(c["lat"][i])
    if i in c["_int_lon"]:
        x = int(x)
    if i in c["_int_lat"]:
        y = int(y)
    props = {"ip": c["ip"][i].decode("ascii")}
    for col in CATEGORICAL:
        v = c["vocab"][col][c["codes"][col][i]]
        props[col] = list(v) if col == "all_sources" else v
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [x, y]}, "properties": props}


def features(c: Dict, idx) -> List[Dict]:
    """Batched feature(): same output for each index, whole columns at once
    (≈5x faster for large requests)."""
    idx = np.asarray(idx, dtype=np.int64)
    if idx.size == 0:
        return []
    xs = c["lon"][idx].tolist()
    ys = c["lat"][idx].tolist()
    for p in np.nonzero(np.isin(idx, c["int_lon"]))[0].tolist():
        xs[p] = int(xs[p])
    for p in np.nonzero(np.isin(idx, c["int_lat"]))[0].tolist():
        ys[p] = int(ys[p])
    ips = [b.decode("ascii") for b in c["ip"][idx].tolist()]
    cols = []
    for col in CATEGORICAL:
        vocab = c["vocab"][col]
        sel = c["codes"][col][idx].tolist()
        cols.append([list(vocab[k]) for k in sel] if col == "all_sources" else [vocab[k] for k in sel])
    # Creating millions of small dicts makes Python's cyclic GC rescan over and
    # over (3x slower); nothing here creates cycles, so pause it briefly.
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        return [
            {"type": "Feature",
             "geometry": {"type": "Point", "coordinates": [x, y]},
             "properties": {"ip": ip, "country": co, "countryCode": cc, "city": ci,
                            "region": re_, "timezone": tz, "source": so, "all_sources": al}}
            for x, y, ip, co, cc, ci, re_, tz, so, al in zip(xs, ys, ips, *cols)
        ]
    finally:
        if gc_was_enabled:
            gc.enable()


def country_indices(c: Dict, country_code: str) -> List[int]:
    """Indices of features with this countryCode, in original order."""
    k = c["_cc_index"].get(country_code)
    if k is None:
        return []
    return np.nonzero(c["codes"]["countryCode"] == k)[0].tolist()


# ── Building the cache from the geolocation JSON files ───────────────────────

HIGH_RISK_CC = {"CN","RU","KP","IR","UA","BR","IN","US","DE","NL","FR","GB","TR","VN","ID"}
CTI_SOURCES = ["OTX", "ThreatFox", "URLhaus", "MalwareBazaar"]


def _read_json(path: Path):
    data_bytes = path.read_bytes()
    try:
        import orjson  # 5-10x faster than the stdlib for these large files
        return orjson.loads(data_bytes)
    except ImportError:
        return json.loads(data_bytes)


def cache_from_json(geo_dir: Path) -> Optional[Dict]:
    """
    Build the threat-map cache from the JSON files in geo_dir:
    geolocated_ips_compact.json (preferred) or geolocated_ips.json from
    cti_pipeline/Geolocation/geolocate.py, plus ip_source_map.json from
    build_source_map.py for each IP's CTI source(s).

    Returns {"all_features": [...GeoJSON features...], **SUMMARY_KEYS}, the
    input build() expects, or None if no geolocation file exists.
    """
    geo_dir = Path(geo_dir)
    # Prefer compact file over raw file (~364MB)
    compact_path = geo_dir / "geolocated_ips_compact.json"
    raw_path = geo_dir / "geolocated_ips.json"
    geo_path = compact_path if compact_path.exists() else raw_path
    is_compact = geo_path == compact_path
    if not geo_path.exists():
        return None

    t0 = time.perf_counter()
    raw = _read_json(geo_path)
    logger.info("[Geo] Parsed %s (%d MB) in %.1fs",
                geo_path.name, geo_path.stat().st_size // 1_000_000, time.perf_counter() - t0)

    all_features = []
    country_counts: dict = {}

    for entry in raw:
        # Compact file already filtered to status=success with valid lat/lon
        if not is_compact and entry.get("status") != "success":
            continue
        lat, lon = entry.get("lat"), entry.get("lon")
        if lat is None or lon is None:
            continue
        cc = entry.get("countryCode", "")
        country_counts[cc] = country_counts.get(cc, 0) + 1
        all_features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {
                "ip":          entry.get("query", ""),
                "country":     entry.get("country", ""),
                "countryCode": cc,
                "city":        entry.get("city", ""),
                "region":      entry.get("regionName", ""),
                "timezone":    entry.get("timezone", ""),
            }
        })
    del raw

    # Load IP→source mapping
    source_map_path = geo_dir / "ip_source_map.json"
    ip_source_map: dict = _read_json(source_map_path) if source_map_path.exists() else {}

    source_counts: dict = {"OTX": 0, "ThreatFox": 0, "URLhaus": 0, "MalwareBazaar": 0}
    source_countries: dict = {}
    for f in all_features:
        ip = f["properties"]["ip"]
        sources = ip_source_map.get(ip, ["Unknown"])
        src = sources[0]
        f["properties"]["source"] = src
        f["properties"]["all_sources"] = sources
        source_counts[src] = source_counts.get(src, 0) + 1
        cc = f["properties"]["countryCode"]
        if cc:
            if src not in source_countries:
                source_countries[src] = set()
            source_countries[src].add(cc)

    real_total = sum(country_counts.values())

    # Federation stats
    all_fed_countries = set()
    for ccs in source_countries.values():
        all_fed_countries |= ccs

    federation_stats = {}
    for src in CTI_SOURCES:
        ccs = source_countries.get(src, set())
        other_union = set()
        for s2 in CTI_SOURCES:
            if s2 != src:
                other_union |= source_countries.get(s2, set())
        federation_stats[src] = {
            "ips": source_counts.get(src, 0),
            "pct": round((source_counts.get(src, 0) / (real_total or 1)) * 100, 1),
            "countries": len(ccs),
            "high_risk": len(ccs & HIGH_RISK_CC),
            "exclusive": len(ccs - other_union),
            "blind_spots": len(all_fed_countries - ccs),
        }
    federation_stats["_federated"] = {
        "countries": len(all_fed_countries),
        "high_risk": len(all_fed_countries & HIGH_RISK_CC),
    }

    return {
        "all_features": all_features,
        "country_counts": country_counts,
        "source_counts": source_counts,
        "federation_stats": federation_stats,
        "real_total": real_total,
    }
