"""
build_source_map.py — Create ip_source_map.json mapping each geolocated IP
                      to its real CTI data source(s).

Strategy (additive — results are MERGED, not either/or):
  1. Unified SQLite DB (node_sources table) — highest confidence
  2. Per-source processed SQLite/CSV in data/processed/
  3. ALL files in data/raw/<source>/ folders — regex extraction

Output: data/geolocation/ip_source_map.json
Format: { "1.2.3.4": ["OTX", "ThreatFox"], ... }

Usage:
    python -m cti_pipeline.Geolocation.build_source_map
"""

import csv
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent.parent
DATA_DIR = BACKEND_DIR / "data"
UNIFIED_DB = DATA_DIR / "unified" / "unified.sqlite"
PROCESSED_DIR = DATA_DIR / "processed"
RAW_DIR = DATA_DIR / "raw"
GEO_FILE = DATA_DIR / "geolocation" / "geolocated_ips.json"
OUTPUT = DATA_DIR / "geolocation" / "ip_source_map.json"

# IPv4 regex
IPV4_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b")

# Map folder/DB names -> canonical display source names
SOURCE_NAMES = {
    "alienvault":        "OTX",
    "alienvault_api":    "OTX",
    "alienvault_dump":   "OTX",
    "alienVault":        "OTX",
    "alien_vault":       "OTX",
    "otx":               "OTX",
    "threatfox":         "ThreatFox",
    "threatfox_api":     "ThreatFox",
    "threatfox_dump":    "ThreatFox",
    "urlhaus":           "URLhaus",
    "urlhaus_api":       "URLhaus",
    "urlhaus_dump":      "URLhaus",
    "malwarebazaar":     "MalwareBazaar",
    "malwarebazaar_api": "MalwareBazaar",
    "malwarebazaar_dump":"MalwareBazaar",
    "malware_bazaar":    "MalwareBazaar",
}

# File extensions to scan for IPs
TEXT_EXTENSIONS = {".txt", ".csv", ".json", ".jsonl", ".tsv", ".xml", ".log", ".md"}
MAX_FILE_SIZE = 2 * 1024 * 1024 * 1024  # 2 GB


def normalize_source(raw: str) -> str:
    key = raw.strip()
    if key in SOURCE_NAMES:
        return SOURCE_NAMES[key]
    return SOURCE_NAMES.get(key.lower().replace(" ", "_"), raw)


def extract_ips_from_file(filepath: Path, limit_to: set = None) -> set:
    ips = set()
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                for match in IPV4_RE.findall(line):
                    if limit_to is None or match in limit_to:
                        ips.add(match)
    except Exception:
        pass
    return ips


# -- Source 1: Unified DB --

def from_unified_db(ip_sources: dict) -> int:
    if not UNIFIED_DB.exists():
        print("  Unified DB not found, skipping")
        return 0

    print(f"  Reading unified DB: {UNIFIED_DB}")
    count = 0
    try:
        conn = sqlite3.connect(str(UNIFIED_DB))
        cur = conn.cursor()

        # 1a: Direct IP nodes with source provenance
        cur.execute("""
            SELECT n.value, ns.source
            FROM nodes n
            JOIN node_sources ns ON n.node_id = ns.node_id
            WHERE n.node_type IN ('ipv4', 'ipv6')
        """)
        for ip, source in cur.fetchall():
            ip_sources[ip.strip()].add(normalize_source(source))
            count += 1
        direct = sum(1 for srcs in ip_sources.values() if srcs)
        print(f"  -> {direct:,} unique IPs from direct node_sources")

        # 1b: IPs reachable via URL -> HOSTED_ON -> IP edges
        #     Inherit source from the URL node that points to the IP
        cur.execute("""
            SELECT DISTINCT n_ip.value, ns.source
            FROM edges e
            JOIN nodes n_ip ON e.dst_id = n_ip.node_id
            JOIN node_sources ns ON e.src_id = ns.node_id
            WHERE e.relation = 'HOSTED_ON'
            AND n_ip.node_type IN ('ipv4', 'ipv6')
        """)
        edge_count = 0
        for ip, source in cur.fetchall():
            ip_sources[ip.strip()].add(normalize_source(source))
            edge_count += 1
        after_edges = sum(1 for srcs in ip_sources.values() if srcs)
        new_from_edges = after_edges - direct
        print(f"  -> {new_from_edges:,} additional IPs via HOSTED_ON edges ({edge_count:,} edge-source pairs)")

        conn.close()
    except Exception as e:
        print(f"  Warning: Unified DB error: {e}")
    return count


# -- Source 2: Processed files (SQLite + CSV) --

def from_processed(ip_sources: dict) -> int:
    if not PROCESSED_DIR.exists():
        print("  Processed dir not found, skipping")
        return 0

    count = 0

    # 2a: SQLite databases
    for db_path in PROCESSED_DIR.glob("**/*.sqlite"):
        source_name = db_path.stem.split("_")[0]
        source = normalize_source(source_name)
        try:
            conn = sqlite3.connect(str(db_path))
            cur = conn.cursor()
            for table in ["nodes", "indicators", "iocs"]:
                try:
                    cur.execute(f"SELECT DISTINCT value FROM {table} WHERE node_type IN ('ipv4', 'ipv6')")
                    for (ip,) in cur.fetchall():
                        ip_sources[ip.strip()].add(source)
                        count += 1
                except sqlite3.OperationalError:
                    continue
            conn.close()
        except Exception as e:
            print(f"  Warning: Skipping {db_path.name}: {e}")

    # 2b: CSV node files
    for csv_path in PROCESSED_DIR.glob("**/*_nodes.csv"):
        stem = csv_path.stem.replace("_nodes", "")
        source = normalize_source(stem)
        try:
            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames is None:
                    continue
                type_col = next((c for c in reader.fieldnames if c.lower() in ("node_type", "type")), None)
                val_col = next((c for c in reader.fieldnames if c.lower() in ("value", "node_value")), None)
                if not type_col or not val_col:
                    continue
                for row in reader:
                    if row.get(type_col, "").lower() in ("ipv4", "ipv6"):
                        ip = row.get(val_col, "").strip()
                        if ip:
                            ip_sources[ip].add(source)
                            count += 1
        except Exception as e:
            print(f"  Warning: Skipping {csv_path.name}: {e}")

    if count:
        print(f"  -> {count:,} IP entries from processed files")
    else:
        print("  No processed files found or no IPs extracted")
    return count


# -- Source 3: Raw data files --

def from_raw_files(ip_sources: dict, geo_ips: set = None) -> int:
    if not RAW_DIR.exists():
        print("  Raw data dir not found, skipping")
        return 0

    count_before = sum(len(srcs) for srcs in ip_sources.values())

    for folder in sorted(RAW_DIR.iterdir()):
        if not folder.is_dir():
            continue
        if folder.name.lower() in ("geolocation", "unified", "__pycache__", ".git"):
            continue

        source = normalize_source(folder.name)
        # If normalize didn't find it, skip unknown folders
        if source == folder.name and folder.name not in SOURCE_NAMES and folder.name not in SOURCE_NAMES.values():
            print(f"  Warning: Unknown source folder: {folder.name}, skipping")
            continue

        print(f"  Scanning {folder.name}/ -> {source}")
        folder_ips = 0

        for filepath in folder.rglob("*"):
            if not filepath.is_file():
                continue
            if filepath.stat().st_size > MAX_FILE_SIZE:
                print(f"    Skipping {filepath.name} (too large)")
                continue
            # Only scan text-like files
            if filepath.suffix.lower() not in TEXT_EXTENSIONS and filepath.suffix != "":
                continue

            ips = extract_ips_from_file(filepath, limit_to=geo_ips)
            for ip in ips:
                ip_sources[ip].add(source)
            folder_ips += len(ips)

        print(f"    {folder_ips:,} IPs extracted")

    count_after = sum(len(srcs) for srcs in ip_sources.values())
    added = count_after - count_before
    if added:
        print(f"  -> {added:,} new IP-source mappings from raw files")
    else:
        print("  No additional IPs found in raw files")
    return added


# -- Main --

def main():
    print("Building IP -> source mapping...\n")

    geo_ips = None
    if GEO_FILE.exists():
        geo = json.loads(GEO_FILE.read_text())
        geo_ips = {entry.get("query", "") for entry in geo if entry.get("status") == "success"}
        geo_ips.discard("")
        print(f"  Geolocated IPs to map: {len(geo_ips):,}\n")
    else:
        print(f"  Warning: {GEO_FILE} not found -- mapping all available IPs\n")

    # Accumulate from ALL sources (additive)
    ip_sources = defaultdict(set)

    print("== Step 1: Unified DB ==")
    from_unified_db(ip_sources)

    print("\n== Step 2: Processed files ==")
    from_processed(ip_sources)

    print("\n== Step 3: Raw data files ==")
    from_raw_files(ip_sources, geo_ips)

    if not ip_sources:
        print("\n  No source data found anywhere.")
        print("  Place raw CTI data in data/raw/<source>/ folders.")
        return

    # Filter to geolocated IPs only
    if geo_ips:
        filtered = {ip: sorted(srcs) for ip, srcs in ip_sources.items() if ip in geo_ips}
        unmapped = geo_ips - set(ip_sources.keys())
        mapped = len(geo_ips) - len(unmapped)
        print(f"\n== Results ==")
        print(f"  Mapped:   {mapped:,} / {len(geo_ips):,} geolocated IPs ({mapped/len(geo_ips)*100:.1f}%)")
        if unmapped:
            print(f"  Unmapped: {len(unmapped):,} IPs (not found in any source)")
    else:
        filtered = {ip: sorted(srcs) for ip, srcs in ip_sources.items()}

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(filtered, indent=2, ensure_ascii=False))

    source_counts = defaultdict(int)
    for srcs in filtered.values():
        for s in srcs:
            source_counts[s] += 1
    multi_source = sum(1 for srcs in filtered.values() if len(srcs) > 1)

    print(f"\n  Saved: {OUTPUT}")
    print(f"  Per-source counts:")
    for src, cnt in sorted(source_counts.items(), key=lambda x: -x[1]):
        print(f"    {src}: {cnt:,}")
    print(f"  Multi-source IPs: {multi_source:,}")


if __name__ == "__main__":
    main()
