# Unified CTI Graph

Last Updated: 20260315_204308

## Output Files
- `unified.sqlite` - Unified SQLite database (complete data + provenance)
- `nodes.csv` - Canonical nodes
- `edges.csv` - Canonical edges
- `node_kv.csv` - Key-value attributes
- `summary.json` - Summary statistics

## Sources
- alienvault
- urlhaus
- threatfox
- malwarebazaar

## Statistics
- Input nodes: 2,438,486
- Canonical nodes: 2,606,518
- New nodes this run: 390
- Input edges: 6,627,212
- Canonical edges: 1,921
- New edges this run: 1,921
- KV entries: 2,385
- DUMP files processed: 4
- API files processed: 0

## Data Collection Logic

### DUMP Sources (One-time)
- Checked against state file before processing
- If already collected (by file hash) → skip
- If file changed → reprocess
- State tracked in `.canonicalizer_state.json`

### API Sources (Continuous)
- Checked by timestamp against last processed
- Only new records (timestamp > last) are ingested
- Duplicates avoided via canonical ID matching

## Schema

### nodes (nodes.csv)
| Column | Type | Description |
|--------|------|-------------|
| node_id | TEXT | Canonical node ID |
| node_type | TEXT | Node type (filehash, url, domain, etc.) |
| value | TEXT | Normalized value |

### edges (edges.csv)
| Column | Type | Description |
|--------|------|-------------|
| src_id | TEXT | Source node ID |
| relation | TEXT | Relation type |
| dst_id | TEXT | Destination node ID |
| first_seen | TEXT | First seen timestamp |
| last_seen | TEXT | Last seen timestamp |
| context | TEXT | Additional context |
| source | TEXT | Data source |

### kv (node_kv.csv)
| Column | Type | Description |
|--------|------|-------------|
| node_id | TEXT | Node ID |
| key | TEXT | Attribute key |
| value | TEXT | Attribute value |
| source | TEXT | Data source |

Note: Full provenance data (node_sources, edge_sources) is available in the SQLite database.
