"""
collector.py — Collect all unique IP addresses from CTI data sources.

Location: backend/cti_pipeline/Geolocation/collector.py

Reads:  the raw dumps and API caches in data/raw/<source>/
Writes: data/raw/geolocation/collected_ips.txt  (input for geolocate.py)

Only IPs written literally in the data are collected. The original thesis IP
list also contained IPs resolved from domains by scripts that were later
removed, so a rebuild gives a similar but smaller set.

Usage:
    cd backend
    python -m cti_pipeline.Geolocation.collector
"""

import csv
import json
import re
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_RAW_DIR = SCRIPT_DIR.parent.parent / "data" / "raw"
OUTPUT = DATA_RAW_DIR / "geolocation" / "collected_ips.txt"

IPV4_RE = re.compile(
    r'(?<![.\d])'
    r'((?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)\.){3}'
    r'(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)'
    r'(?![.\d])'
)


def extract_ips(text: str) -> set[str]:
    return {m.group() for m in IPV4_RE.finditer(text) if not m.group().startswith(("0.", "255."))}


def parse_json_structured(path: Path, list_key: str, fields: list[str]) -> set[str]:
    """Extract IPs from specific fields in a JSON array."""
    ips = set()
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    for entry in data.get(list_key, []):
        for field in fields:
            value = entry.get(field, "")
            if isinstance(value, str):
                ips.update(extract_ips(value))
    return ips


def parse_csv_urls(path: Path) -> set[str]:
    """Extract IPs from URL/ioc_value columns in CSV/TXT files."""
    ips = set()
    lines = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                # Keep comment lines that look like CSV headers
                if "," in s and any(k in s.lower() for k in ("url", "firstseen")):
                    lines.append(s.lstrip("# "))
                continue
            lines.append(s)
    if not lines:
        return ips

    reader = csv.reader(lines)
    header = [h.strip().strip('"').strip().lower() for h in next(reader, [])]
    url_cols = [i for i, h in enumerate(header) if h in ("url", "ioc_value")]

    for row in reader:
        for idx in url_cols:
            if idx < len(row):
                ips.update(extract_ips(row[idx]))
    return ips


def parse_regex_fallback(path: Path) -> set[str]:
    """Regex scan entire file for IPs."""
    with open(path, encoding="utf-8", errors="replace") as f:
        return extract_ips(f.read())


def collect_all() -> set[str]:
    all_ips = set()

    sources = {
        "threatfox/tf_cache.json":            lambda p: parse_json_structured(p, "iocs", ["ioc"]),
        "urlhaus/uh_cache.json":              lambda p: parse_json_structured(p, "urls", ["host", "url"]),
        "threatfox/rawthreatfox.csv":         parse_csv_urls,
        "urlhaus/rawurlhaus.txt":             parse_csv_urls,
        "urlhaus/urlhauspayload.txt":         parse_csv_urls,
        "alienVault/otx_cache.json":          parse_regex_fallback,
        "malwarebazaar/mb_cache.json":        parse_regex_fallback,
        "malwarebazaar/rawmalwarebazaar.csv": parse_regex_fallback,
    }

    for rel_path, parser in sources.items():
        filepath = DATA_RAW_DIR / rel_path
        if not filepath.exists():
            print(f"  ⚠ Skipped: {rel_path}")
            continue
        ips = parser(filepath)
        print(f"  {rel_path}: {len(ips)} IPs")
        all_ips.update(ips)

    return all_ips


def main():
    print(f"Scanning: {DATA_RAW_DIR}\n")
    ips = collect_all()

    output = OUTPUT
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        for ip in sorted(ips):
            f.write(ip + "\n")

    print(f"\nTotal unique IPs: {len(ips)}")
    print(f"Saved to: {output}")


if __name__ == "__main__":
    main()
