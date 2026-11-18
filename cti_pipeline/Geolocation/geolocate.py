"""
geolocate.py — Geolocate collected IPs using ip-api.com BATCH endpoint.

Location: backend/cti_pipeline/Geolocation/geolocate.py

Batch API: POST http://ip-api.com/batch  (100 IPs per request, 15 req/min)
           = 1,500 IPs/minute vs 45/min with single endpoint

Reads:  data/raw/geolocation/collected_ips.txt   (made by collector.py)
Writes: data/geolocation/geolocated_ips.json
        data/raw/geolocation/failed_ips.txt

Safe to stop and re-run: IPs already in the output file are skipped.
Retry failures with --input data/raw/geolocation/failed_ips.txt

Usage:
    cd backend
    python -m cti_pipeline.Geolocation.geolocate
    python -m cti_pipeline.Geolocation.geolocate --input my_ips.txt --output out.json
"""

import argparse
import json
import time
import urllib.request
import urllib.error
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent.parent / "data"
DEFAULT_INPUT = DATA_DIR / "raw" / "geolocation" / "collected_ips.txt"
DEFAULT_OUTPUT = DATA_DIR / "geolocation" / "geolocated_ips.json"
DEFAULT_FAILED = DATA_DIR / "raw" / "geolocation" / "failed_ips.txt"

BATCH_URL = "http://ip-api.com/batch"
FIELDS = "status,message,query,country,countryCode,regionName,city,zip,lat,lon,timezone"
BATCH_SIZE = 100
MAX_RETRIES = 3


def geolocate_batch(ips: list[str]) -> list[dict] | None:
    """POST up to 100 IPs to the batch endpoint. Retries on 429."""
    url = f"{BATCH_URL}?fields={FIELDS}"
    payload = json.dumps(ips).encode("utf-8")

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                rl = int(resp.headers.get("X-Rl", 15))
                ttl = int(resp.headers.get("X-Ttl", 1))
                return {"data": data, "rl": rl, "ttl": ttl}

        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = max(int(e.headers.get("X-Ttl", 60)), 60)
                print(f"    ⏳ 429 rate limited, waiting {wait}s (attempt {attempt}/{MAX_RETRIES})...")
                time.sleep(wait)
                continue
            else:
                print(f"    ⚠ HTTP {e.code}")
                return None

        except Exception as e:
            print(f"    ⚠ Request failed: {e}")
            if attempt < MAX_RETRIES:
                time.sleep(5)
                continue
            return None

    return None


def load_ips(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def _save(path: Path, results: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(list(results.values()), f, indent=2, ensure_ascii=False)


def _save_failed(path: Path, failed: list[str]):
    with open(path, "w", encoding="utf-8") as f:
        for ip in sorted(failed):
            f.write(ip + "\n")


def main():
    parser = argparse.ArgumentParser(description="Geolocate IPs using ip-api.com batch endpoint")
    parser.add_argument("--input", "-i", type=Path, default=DEFAULT_INPUT, help="Input IP list")
    parser.add_argument("--output", "-o", type=Path, default=DEFAULT_OUTPUT, help="Output JSON file")
    parser.add_argument("--failed", "-f", type=Path, default=DEFAULT_FAILED, help="Failed IPs output")
    args = parser.parse_args()

    if not args.input.exists():
        print(f"Error: {args.input} not found. Run collector.py first.")
        return

    ips = load_ips(args.input)
    print(f"Loaded {len(ips):,} IPs from {args.input.name}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.failed.parent.mkdir(parents=True, exist_ok=True)

    # Load existing results — skip already geolocated IPs
    results = {}
    if args.output.exists():
        with open(args.output, encoding="utf-8") as f:
            existing = json.load(f)
        results = {entry["query"]: entry for entry in existing if "query" in entry}

    skipped = [ip for ip in ips if ip in results]
    remaining = [ip for ip in ips if ip not in results]

    if skipped:
        print(f"  ⏭ Skipping {len(skipped):,} IPs already in {args.output.name}")
    print(f"  🆕 New IPs to geolocate: {len(remaining):,}\n")

    if not remaining:
        print("All IPs already geolocated. Nothing to do.")
        return

    # Split into batches of 100
    batches = [remaining[i:i + BATCH_SIZE] for i in range(0, len(remaining), BATCH_SIZE)]
    total_batches = len(batches)
    total_ips = len(remaining)
    done = 0
    failed = []

    est_minutes = total_batches / 15
    print(f"  📦 {total_batches:,} batches of {BATCH_SIZE} (est. {est_minutes:.0f} min at 15 req/min)\n")

    for batch_idx, batch in enumerate(batches, 1):
        result = geolocate_batch(batch)

        if result is None:
            failed.extend(batch)
            done += len(batch)
            continue

        data = result["data"]
        rl = result["rl"]
        ttl = result["ttl"]

        batch_ok = 0
        batch_fail = 0
        for entry in data:
            ip = entry.get("query", "")
            if entry.get("status") == "success":
                results[ip] = entry
                batch_ok += 1
            else:
                failed.append(ip)
                batch_fail += 1

        done += len(batch)
        print(f"  [{batch_idx}/{total_batches}] {done:,}/{total_ips:,} IPs — batch: {batch_ok} ok, {batch_fail} failed")

        # Pace requests: 15 req/min = 1 every 4s
        time.sleep(4)

        # Save progress every 50 batches (5,000 IPs)
        if batch_idx % 50 == 0:
            _save(args.output, results)
            _save_failed(args.failed, failed)
            print(f"    💾 Progress saved ({len(results):,} done, {len(failed):,} failed)\n")

    # Final save
    _save(args.output, results)
    _save_failed(args.failed, failed)

    # Clean up: remove geolocated IPs from input file if it's failed_ips.txt
    if args.input == args.failed or args.input.name == "failed_ips.txt":
        still_failed = [ip for ip in load_ips(args.input) if ip not in results]
        _save_failed(args.input, still_failed)
        print(f"  🧹 Updated {args.input.name}: {len(still_failed)} IPs remaining")

    print(f"\nDone!")
    print(f"  ✅ Geolocated: {len(results):,}")
    print(f"  ❌ Failed:     {len(failed):,}")
    print(f"  📄 Results:    {args.output}")
    print(f"  📄 Failed IPs: {args.failed}")


if __name__ == "__main__":
    main()