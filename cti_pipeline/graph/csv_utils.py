"""
CSV Streaming Utilities

Memory-efficient CSV reading with:
- Comment line skipping
- Auto delimiter detection
- Auto header detection
- Chunked iteration for large files
"""

from __future__ import annotations

import csv
import itertools
import logging
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Union


logger = logging.getLogger(__name__)


def _iter_clean_lines(
    path: Path,
    *,
    comment_prefixes: Sequence[str] = ("#",),
    encoding: str = "utf-8",
    errors: str = "replace",
) -> Iterator[str]:
    """
    Yield non-empty, non-comment lines from a file.

    Comment test is done after lstrip() so '   # comment' is also skipped.
    """
    with path.open("r", encoding=encoding, errors=errors, newline="") as f:
        for line in f:
            if not line.strip():
                continue
            stripped = line.lstrip()
            if any(stripped.startswith(p) for p in comment_prefixes):
                continue
            yield line


def detect_delimiter_from_lines(
    lines: List[str],
    candidates: Sequence[str] = (";", ",", "\t", "|")
) -> str:
    """
    Detect the most likely delimiter from sample lines.

    Uses the delimiter that appears most frequently in the first line.
    """
    if not lines:
        return ","
    probe = lines[0]
    best = ","
    best_count = -1
    for d in candidates:
        c = probe.count(d)
        if c > best_count:
            best_count = c
            best = d
    return best


def _split_row(line: str, delimiter: str) -> List[str]:
    """Split a line respecting CSV quoting rules."""
    return next(csv.reader([line], delimiter=delimiter))


def _looks_like_header(
    line: str,
    delimiter: str,
    required_cols: Optional[Sequence[str]]
) -> bool:
    """Check if a line looks like a header row."""
    if not required_cols:
        return False
    cols = [c.strip().strip('"').lower() for c in _split_row(line, delimiter)]
    colset = set(cols)
    return all(rc.lower() in colset for rc in required_cols)


def iter_dict_rows(
    file_path: Union[str, Path],
    *,
    delimiter: Optional[str] = None,
    has_header: Optional[bool] = None,
    fieldnames: Optional[List[str]] = None,
    required_header_cols: Optional[Sequence[str]] = None,
    comment_prefixes: Sequence[str] = ("#",),
    encoding: str = "utf-8",
    errors: str = "replace",
    peek_lines: int = 10,
) -> Iterator[Dict[str, str]]:
    """
    Streaming DictReader with smart defaults.

    Features:
    - Skips comment lines (e.g., '# ...')
    - Auto-detects delimiter if not provided
    - Auto-detects header using required_header_cols

    Args:
        file_path: Path to CSV file
        delimiter: CSV delimiter (auto-detected if None)
        has_header: Whether file has header (auto-detected if None)
        fieldnames: Column names to use if no header
        required_header_cols: Columns that must be present for header detection
        comment_prefixes: Line prefixes to treat as comments
        encoding: File encoding
        errors: Encoding error handling
        peek_lines: Number of lines to peek for auto-detection

    Yields:
        Dictionary for each row
    """
    path = Path(file_path)
    clean_iter = _iter_clean_lines(
        path,
        comment_prefixes=comment_prefixes,
        encoding=encoding,
        errors=errors
    )

    buf = list(itertools.islice(clean_iter, peek_lines))
    if not buf:
        return

    delim = delimiter or detect_delimiter_from_lines(buf)

    if has_header is None:
        # Auto: if required columns present in first non-comment line -> header
        if _looks_like_header(buf[0], delim, required_header_cols):
            has_header = True
        else:
            # If caller supplied fieldnames, assume no header; otherwise assume header
            has_header = False if fieldnames else True

    # Re-chain the consumed buffer + remaining iterator
    it = itertools.chain(buf, clean_iter)

    if has_header:
        reader = csv.DictReader(it, delimiter=delim)
    else:
        if not fieldnames:
            raise ValueError(f"{path.name}: has_header=False requires fieldnames")
        reader = csv.DictReader(it, fieldnames=fieldnames, delimiter=delim)

    for row in reader:
        yield row


def iter_dict_rows_chunked(
    file_path: Union[str, Path],
    *,
    chunk_size: int = 50_000,
    delimiter: Optional[str] = None,
    has_header: Optional[bool] = None,
    fieldnames: Optional[List[str]] = None,
    required_header_cols: Optional[Sequence[str]] = None,
    comment_prefixes: Sequence[str] = ("#",),
    encoding: str = "utf-8",
    errors: str = "replace",
) -> Iterator[List[Dict[str, str]]]:
    """
    Iterate over CSV rows in chunks.

    Same as iter_dict_rows but yields lists of chunk_size rows at a time.
    Useful for batch processing large files.

    Args:
        file_path: Path to CSV file
        chunk_size: Number of rows per chunk
        (other args same as iter_dict_rows)

    Yields:
        List of row dictionaries (up to chunk_size per list)
    """
    it = iter_dict_rows(
        file_path,
        delimiter=delimiter,
        has_header=has_header,
        fieldnames=fieldnames,
        required_header_cols=required_header_cols,
        comment_prefixes=comment_prefixes,
        encoding=encoding,
        errors=errors,
    )

    while True:
        chunk = list(itertools.islice(it, chunk_size))
        if not chunk:
            break
        yield chunk


def count_rows(
    file_path: Union[str, Path],
    *,
    comment_prefixes: Sequence[str] = ("#",),
    skip_header: bool = True,
) -> int:
    """
    Count non-comment rows in a file.

    Args:
        file_path: Path to file
        comment_prefixes: Line prefixes to treat as comments
        skip_header: Whether to skip the first data line (header)

    Returns:
        Number of data rows
    """
    path = Path(file_path)
    count = 0
    first = True

    for _ in _iter_clean_lines(path, comment_prefixes=comment_prefixes):
        if first and skip_header:
            first = False
            continue
        count += 1

    return count

