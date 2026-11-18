"""
rebuild_source_map.py — Rebuild ip_source_map.json with full provenance.

The original collected_ips.txt merged DNS-resolved IPs from all sources
into one flat file, losing provenance. This script recovers it by:

  1. Loading existing map from build_source_map.py (unified DB)
  2. Reading per-source processed node CSVs for URL + domain nodes
  3. Extracting URLs from raw dump files per source
  4. Parsing hostnames → direct IP matches
  5. DNS-resolving domains → matching against geolocated IP set
  6. Saving merged ip_source_map.json

Usage:
    python -m cti_pipeline.Geolocation.rebuild_source_map
    python -m cti_pipeline.Geolocation.rebuild_source_map --workers 20
"""

import csv
import json
import re
import socket
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent.parent
DATA_DIR = BACKEND_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
RAW_DIR = DATA_DIR / "raw"
GEO_FILE = DATA_DIR / "geolocation" / "geolocated_ips.json"
EXISTING_MAP = DATA_DIR / "geolocation" / "ip_source_map.json"
OUTPUT = DATA_DIR / "geolocation" / "ip_source_map.json"
DNS_CACHE_FILE = DATA_DIR / "geolocation" / "dns_cache.json"

# IPv4 pattern
IPV4_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b")
URL_RE = re.compile(r"https?://[^\s,\"'<>\]]+", re.IGNORECASE)

# Source folder/filename normalization
SOURCE_MAP = {
    "alienvault":    "OTX",
    "alienVault":    "OTX",
    "otx":           "OTX",
    "threatfox":     "ThreatFox",
    "threatFox":     "ThreatFox",
    "urlhaus":       "URLhaus",
    "urlHaus":       "URLhaus",
    "malwarebazaar": "MalwareBazaar",
    "malwareBazaar": "MalwareBazaar",
}

TEXT_EXTENSIONS = {".txt", ".csv", ".json", ".jsonl", ".tsv", ".xml", ".log"}
MAX_FILE_SIZE = 2 * 1024 * 1024 * 1024  # 2 GB — handles urlhauspayload.txt


def normalize_source(name: str) -> str:
    """Map folder/file names to canonical source names."""
    for key, val in SOURCE_MAP.items():
        if key.lower() == name.lower():
            return val
    return name


def parse_host(url: str) -> tuple:
    """Extract (host_type, host) from a URL. Returns ('ip', ip) or ('domain', domain) or (None, None)."""
    try:
        parsed = urlparse(url)
        host = parsed.hostname or ""
        if not host:
            return (None, None)
        parts = host.split(".")
        if len(parts) == 4:
            try:
                if all(0 <= int(p) <= 255 for p in parts):
                    return ("ip", host)
            except ValueError:
                pass
        if ":" in host or host.startswith("["):
            return ("ip", host.strip("[]"))
        return ("domain", host.lower())
    except Exception:
        return (None, None)


def load_geo_ips() -> set:
    """Load the set of geolocated IPs we need to map."""
    if not GEO_FILE.exists():
        print(f"ERROR: {GEO_FILE} not found")
        sys.exit(1)
    data = json.loads(GEO_FILE.read_text())
    ips = {entry.get("query", "") for entry in data if entry.get("status") == "success"}
    ips.discard("")
    return ips


def load_existing_map() -> dict:
    """Load existing ip_source_map.json if present."""
    if EXISTING_MAP.exists():
        return json.loads(EXISTING_MAP.read_text())
    return {}


def load_dns_cache() -> dict:
    """Load cached DNS results to avoid redundant lookups."""
    if DNS_CACHE_FILE.exists():
        try:
            return json.loads(DNS_CACHE_FILE.read_text())
        except Exception:
            pass
    return {}


def save_dns_cache(cache: dict):
    """Save DNS cache to disk."""
    DNS_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    DNS_CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False))


# ── Step 1: Extract URLs from processed node CSVs ──────────────────────────

def urls_from_processed_csvs() -> dict:
    """Read processed *_nodes.csv files, extract URL and domain nodes per source."""
    source_urls = defaultdict(set)  # source → set of URLs/domains

    if not PROCESSED_DIR.exists():
        print("  Processed dir not found, skipping")
        return source_urls

    for csv_path in sorted(PROCESSED_DIR.glob("**/*_nodes.csv")):
        stem = csv_path.stem.replace("_nodes", "")
        source = normalize_source(stem)
        if source == stem:
            continue  # unknown source

        try:
            with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
                reader = csv.DictReader(f)
                if not reader.fieldnames:
                    continue
                type_col = next((c for c in reader.fieldnames if c.lower() in ("node_type", "type")), None)
                val_col = next((c for c in reader.fieldnames if c.lower() in ("value", "node_value")), None)
                if not type_col or not val_col:
                    continue

                count = 0
                for row in reader:
                    ntype = row.get(type_col, "").lower()
                    val = row.get(val_col, "").strip()
                    if not val:
                        continue
                    if ntype in ("url",) and val.startswith("http"):
                        source_urls[source].add(val)
                        count += 1
                    elif ntype == "domain":
                        source_urls[source].add(f"http://{val}")  # wrap so parse_host works
                        count += 1

                print(f"  {csv_path.name}: {count:,} URLs/domains -> {source}")
        except Exception as e:
            print(f"  Warning: {csv_path.name}: {e}")

    return source_urls


# ── Step 2: Extract URLs from raw dump files ────────────────────────────────

def urls_from_raw_files() -> dict:
    """Scan raw/<source>/ files for HTTP URLs."""
    source_urls = defaultdict(set)

    if not RAW_DIR.exists():
        print("  Raw dir not found, skipping")
        return source_urls

    for folder in sorted(RAW_DIR.iterdir()):
        if not folder.is_dir():
            continue
        if folder.name.lower() in ("geolocation", "unified", "__pycache__"):
            continue

        source = normalize_source(folder.name)
        if source == folder.name:
            continue

        count = 0
        for filepath in folder.rglob("*"):
            if not filepath.is_file():
                continue
            if filepath.stat().st_size > MAX_FILE_SIZE:
                print(f"    Skipping {filepath.name} (too large)")
                continue
            if filepath.suffix.lower() not in TEXT_EXTENSIONS:
                continue

            try:
                with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        for url in URL_RE.findall(line):
                            source_urls[source].add(url)
                            count += 1
            except Exception:
                continue

        print(f"  {folder.name}/: {count:,} URLs extracted -> {source}")

    return source_urls


# ── Step 3: Parse + resolve ─────────────────────────────────────────────────

def resolve_domain(domain: str) -> list:
    """Resolve a domain to IPs via DNS. Returns list of IPs or empty list."""
    try:
        results = socket.getaddrinfo(domain, None, socket.AF_INET, socket.SOCK_STREAM)
        return list({r[4][0] for r in results})
    except (socket.gaierror, socket.timeout, OSError):
        return []


def resolve_domains_batch(domains: list, dns_cache: dict, workers: int = 15) -> dict:
    """Resolve a list of domains using thread pool. Returns domain→[ips] dict."""
    to_resolve = [d for d in domains if d not in dns_cache]
    already_cached = len(domains) - len(to_resolve)

    if already_cached:
        print(f"  DNS cache hits: {already_cached:,}")

    if not to_resolve:
        return dns_cache

    print(f"  Resolving {len(to_resolve):,} domains ({workers} workers)...")
    resolved = 0
    failed = 0
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(resolve_domain, d): d for d in to_resolve}

        for i, future in enumerate(as_completed(futures), 1):
            domain = futures[future]
            try:
                ips = future.result()
                dns_cache[domain] = ips
                if ips:
                    resolved += 1
                else:
                    failed += 1
            except Exception:
                dns_cache[domain] = []
                failed += 1

            if i % 5000 == 0:
                elapsed = time.time() - t0
                rate = i / elapsed if elapsed > 0 else 0
                print(f"    {i:,}/{len(to_resolve):,} ({rate:.0f}/s) resolved={resolved:,} failed={failed:,}")

            # Save cache periodically
            if i % 25000 == 0:
                save_dns_cache(dns_cache)

    elapsed = time.time() - t0
    print(f"  Done: {resolved:,} resolved, {failed:,} failed in {elapsed:.1f}s")

    return dns_cache


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Rebuild IP source map with DNS resolution")
    parser.add_argument("--workers", type=int, default=15, help="DNS resolution threads (default: 15)")
    parser.add_argument("--skip-dns", action="store_true", help="Skip DNS resolution (only use direct IP matches)")
    args = parser.parse_args()

    print("Rebuilding IP -> source mapping with full provenance...\n")

    # Load geolocated IPs
    geo_ips = load_geo_ips()
    print(f"  Geolocated IPs to map: {len(geo_ips):,}")

    # Load existing map (from build_source_map.py)
    ip_sources = defaultdict(set)
    existing = load_existing_map()
    for ip, srcs in existing.items():
        for s in srcs:
            ip_sources[ip].add(s)
    print(f"  Existing map: {len(existing):,} IPs")

    already_mapped = sum(1 for ip in geo_ips if ip in ip_sources)
    print(f"  Already mapped: {already_mapped:,} / {len(geo_ips):,}")
    print(f"  Need to find: {len(geo_ips) - already_mapped:,}\n")

    # Step 1: URLs from processed CSVs
    print("== Step 1: URLs from processed node CSVs ==")
    source_urls = urls_from_processed_csvs()

    # Step 2: URLs from raw files
    print("\n== Step 2: URLs from raw dump files ==")
    raw_urls = urls_from_raw_files()

    # Merge
    for src, urls in raw_urls.items():
        source_urls[src] |= urls

    total_urls = sum(len(urls) for urls in source_urls.values())
    print(f"\n  Total URLs across all sources: {total_urls:,}")
    for src in sorted(source_urls.keys()):
        print(f"    {src}: {len(source_urls[src]):,}")

    # Step 3: Parse hostnames, separate IPs from domains
    print("\n== Step 3: Parse URLs and extract hosts ==")
    source_ips_direct = defaultdict(set)   # source → IPs found directly in URLs
    source_domains = defaultdict(set)      # source → domains needing resolution

    for src, urls in source_urls.items():
        for url in urls:
            htype, host = parse_host(url)
            if htype == "ip" and host in geo_ips:
                source_ips_direct[src].add(host)
            elif htype == "domain" and host:
                source_domains[src].add(host)

    direct_new = 0
    for src, ips in source_ips_direct.items():
        new = sum(1 for ip in ips if ip not in ip_sources)
        direct_new += new
        for ip in ips:
            ip_sources[ip].add(src)
        print(f"  {src}: {len(ips):,} IPs from URLs ({new:,} new)")

    total_domains = sum(len(d) for d in source_domains.values())
    print(f"\n  Domains to resolve: {total_domains:,}")

    # Step 4: DNS resolution
    if args.skip_dns:
        print("\n== Step 4: DNS resolution SKIPPED (--skip-dns) ==")
    else:
        print(f"\n== Step 4: DNS resolution ({args.workers} workers) ==")

        # Collect all unique domains
        all_domains = set()
        for domains in source_domains.values():
            all_domains |= domains
        print(f"  Unique domains: {len(all_domains):,}")

        # Load/build DNS cache
        dns_cache = load_dns_cache()
        dns_cache = resolve_domains_batch(list(all_domains), dns_cache, workers=args.workers)
        save_dns_cache(dns_cache)

        # Map resolved IPs back to sources
        dns_new = 0
        for src, domains in source_domains.items():
            src_resolved = 0
            for domain in domains:
                for ip in dns_cache.get(domain, []):
                    if ip in geo_ips:
                        was_new = ip not in ip_sources
                        ip_sources[ip].add(src)
                        if was_new:
                            dns_new += 1
                        src_resolved += 1
            print(f"  {src}: {src_resolved:,} domain->IP matches")

        print(f"\n  New IPs from DNS: {dns_new:,}")

    # Final results
    filtered = {ip: sorted(srcs) for ip, srcs in ip_sources.items() if ip in geo_ips}
    unmapped = geo_ips - set(ip_sources.keys())
    mapped = len(geo_ips) - len(unmapped)

    print(f"\n== Results ==")
    print(f"  Mapped:   {mapped:,} / {len(geo_ips):,} ({mapped/len(geo_ips)*100:.1f}%)")
    if unmapped:
        print(f"  Unmapped: {len(unmapped):,} ({len(unmapped)/len(geo_ips)*100:.1f}%)")

    # Save
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(filtered, indent=2, ensure_ascii=False))

    # Source breakdown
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
