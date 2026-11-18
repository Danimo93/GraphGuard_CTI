"""
CTI Graph Relation Vocabulary

A minimal, CTI-meaningful vocabulary aligned with STIX/OpenCTI concepts.
All relations are normalized to UPPER_SNAKE_CASE.
"""

from __future__ import annotations

import re
from typing import Dict, Set

# =============================================================================
# Core Relation Types (STIX-aligned vocabulary)
# =============================================================================

REPORTS = "REPORTS"               # reporter -> indicator/url/file
HOSTED_ON = "HOSTED_ON"           # url -> domain/ip
DELIVERS = "DELIVERS"             # url -> filehash/sha256
CLASSIFIED_AS = "CLASSIFIED_AS"   # filehash -> malware family/signature
HAS_THREAT = "HAS_THREAT"         # url/ioc -> threat_type
HAS_TAG = "HAS_TAG"               # url/ioc -> tag
HAS_FILE_TYPE = "HAS_FILE_TYPE"   # filehash -> file_type
HAS_IOC_TYPE = "HAS_IOC_TYPE"     # ioc -> ioc_type

# AlienVault-specific relations (richer threat intelligence model)
LOCATED_IN = "LOCATED_IN"                   # ip -> country (GeoIP)
IN_ASN = "IN_ASN"                           # ip -> asn (ASN enrichment)
ATTRIBUTED_TO = "ATTRIBUTED_TO"             # pulse -> threat_actor
MENTIONS = "MENTIONS"                       # pulse -> malware
ASSOCIATED_WITH_URL = "ASSOCIATED_WITH_URL" # ioc -> url
ASSOCIATED_WITH_FILE = "ASSOCIATED_WITH_FILE"  # ioc -> filehash
RESOLVES_TO = "RESOLVES_TO"                 # hostname -> ip (DNS)

# The canonical relation vocabulary
REL_VOCAB: Set[str] = {
    REPORTS,
    HOSTED_ON,
    DELIVERS,
    CLASSIFIED_AS,
    HAS_THREAT,
    HAS_TAG,
    HAS_FILE_TYPE,
    HAS_IOC_TYPE,
    LOCATED_IN,
    IN_ASN,
    ATTRIBUTED_TO,
    MENTIONS,
    ASSOCIATED_WITH_URL,
    ASSOCIATED_WITH_FILE,
    RESOLVES_TO,
}

# =============================================================================
# Synonym Mapping
# =============================================================================

# Map legacy/variant relation labels to canonical vocabulary
REL_SYNONYMS: Dict[str, str] = {
    # Reporter relations
    "REPORTED_URL": REPORTS,
    "REPORTED_IOC": REPORTS,
    "REPORTED_SAMPLE": REPORTS,

    # Host relations
    "HAS_HOST": HOSTED_ON,
    "HAS_DOMAIN": HOSTED_ON,

    # Payload delivery relations
    "DELIVERS_PAYLOAD": DELIVERS,
    "DELIVERS_FILE": DELIVERS,

    # Threat relations
    "HAS_THREAT_TYPE": HAS_THREAT,

    # Tag relations
    "TAGGED_AS": HAS_TAG,

    # Malware classification relations
    "HAS_SIGNATURE": CLASSIFIED_AS,
    "ASSOCIATED_WITH_MALWARE": CLASSIFIED_AS,
    "INDICATES_MALWARE": CLASSIFIED_AS,
}

# =============================================================================
# Normalization
# =============================================================================

_SANITIZE_RE = re.compile(r"[^A-Z0-9]+")


def normalize_relation(rel: str) -> str:
    """
    Normalize a relation string to UPPER_SNAKE_CASE and map to canonical vocabulary.

    Args:
        rel: Raw relation string

    Returns:
        Normalized relation string (from REL_VOCAB if a synonym exists)

    Examples:
        >>> normalize_relation("reported_url")
        'REPORTS'
        >>> normalize_relation("has-threat-type")
        'HAS_THREAT'
        >>> normalize_relation("CUSTOM_RELATION")
        'CUSTOM_RELATION'
    """
    r = (rel or "").strip().upper()
    r = _SANITIZE_RE.sub("_", r).strip("_")

    # Check if it's a synonym
    if r in REL_SYNONYMS:
        return REL_SYNONYMS[r]

    # Check if already in vocabulary
    if r in REL_VOCAB:
        return r

    # Return as-is (custom relation)
    return r


def is_valid_relation(rel: str) -> bool:
    """Check if a relation is in the canonical vocabulary."""
    return normalize_relation(rel) in REL_VOCAB

