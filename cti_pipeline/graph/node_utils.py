"""
Node ID generation and normalization utilities.

Provides deterministic node ID generation and value normalization
to ensure consistent graph construction across different data sources.
"""

from __future__ import annotations

import hashlib
import ipaddress
import re
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
from urllib.parse import urlsplit, urlunsplit


# =============================================================================
# Constants
# =============================================================================

IPV4_PORT_RE = re.compile(r"^(\d{1,3}(?:\.\d{1,3}){3})(?::(\d{1,5}))?$")

# Node types that represent IOCs
IOC_NODE_TYPES = {"url", "domain", "ipv4", "ipv6", "filehash", "email"}

# Hash length patterns for detection
HASH_LENGTHS = {
    32: "md5",
    40: "sha1",
    64: "sha256",
    128: "sha512",
}


# =============================================================================
# Hashing
# =============================================================================

def sha1_hex(s: str) -> str:
    """Generate SHA1 hex digest of a string."""
    return hashlib.sha1(s.encode("utf-8", errors="ignore")).hexdigest()


# =============================================================================
# Entity Normalization
# =============================================================================

def normalize_entity(node_type: str, value: str) -> str:
    """
    Normalize entity values before ID creation.

    This ensures the same entity becomes the same node across different files
    and data sources. Keep this conservative; deeper canonicalization can be
    done by unify_canonicalize later.

    Args:
        node_type: The type of the node (e.g., "domain", "url", "filehash")
        value: The raw value to normalize

    Returns:
        Normalized value string
    """
    t = (node_type or "").strip().lower()
    v = (value or "").strip()

    if not v:
        return ""

    # Domain normalization
    if t in {"domain", "hostname", "host"}:
        # De-obfuscate [.] and normalize case / trailing dot
        v = v.replace("[.]", ".").strip().strip(".").lower()
        return v

    # IP address normalization
    if t in {"ipv4", "ipv6"}:
        try:
            ip = ipaddress.ip_address(v)
            return ip.compressed
        except Exception:
            return v

    # URL normalization
    if t == "url":
        try:
            raw = v
            if "://" not in raw:
                raw = "http://" + raw
            parts = urlsplit(raw)
            scheme = (parts.scheme or "http").lower()
            netloc = (parts.netloc or "").lower()

            # Remove default ports
            if netloc.endswith(":80") and scheme == "http":
                netloc = netloc[:-3]
            if netloc.endswith(":443") and scheme == "https":
                netloc = netloc[:-4]

            path = parts.path or ""
            query = parts.query or ""
            fragment = ""  # Drop fragments for stability

            return urlunsplit((scheme, netloc, path, query, fragment)).strip()
        except Exception:
            return v

    # File hash normalization (lowercase)
    if t == "filehash":
        return v.lower()

    # Category-type nodes (lowercase for consistency)
    if t in {"ioc_type", "threat_type", "tag", "file_type", "malware"}:
        return v.strip().lower()

    # Default: trim only
    return v


def make_node_id(node_type: str, value: str) -> str:
    """
    Generate deterministic node ID.

    Format: {type}:{sha1(normalized_value)}

    Args:
        node_type: The type of the node
        value: The raw value

    Returns:
        Deterministic node ID string

    Example:
        >>> make_node_id("domain", "example.com")
        'domain:2e0390eb024a52963db7b95e84a9c2b12c004054'
    """
    ntype = (node_type or "").strip().lower() or "unknown"
    norm = normalize_entity(ntype, value)
    return f"{ntype}:{sha1_hex(norm)}"


# =============================================================================
# URL Parsing
# =============================================================================

def parse_host_from_url(url: str) -> Tuple[Optional[str], Optional[str], str]:
    """
    Extract host information from a URL.

    Args:
        url: The URL to parse

    Returns:
        Tuple of (host_node_type, host_value, port_str)
        - host_node_type: "ipv4", "ipv6", "domain", or None
        - host_value: The normalized host value
        - port_str: Port as string (empty if default/missing)
    """
    u = (url or "").strip()
    if not u:
        return None, None, ""

    try:
        raw = u if "://" in u else "http://" + u
        parts = urlsplit(raw)
        host = parts.hostname
        port = parts.port

        if not host:
            return None, None, ""

        # Check if it's an IP address
        try:
            ip = ipaddress.ip_address(host)
            if isinstance(ip, ipaddress.IPv4Address):
                return "ipv4", ip.compressed, str(port) if port else ""
            else:
                return "ipv6", ip.compressed, str(port) if port else ""
        except ValueError:
            pass

        # It's a domain
        normalized_host = host.lower().strip(".")
        return "domain", normalized_host, str(port) if port else ""

    except Exception:
        return None, None, ""


# =============================================================================
# IOC Type Inference
# =============================================================================

@dataclass
class InferredNode:
    """Result of IOC type inference."""
    node_type: str
    value: str
    extras: Optional[Dict[str, str]] = None


def infer_ioc_node(ioc_type: str, ioc_value: str) -> Optional[InferredNode]:
    """
    Infer the node type and normalized value from IOC type and value.

    This handles the various IOC type strings from different CTI sources
    and maps them to our canonical node types.

    Args:
        ioc_type: The IOC type string (e.g., "ip:port", "domain", "sha256_hash")
        ioc_value: The IOC value

    Returns:
        InferredNode with normalized type and value, or None if unrecognized
    """
    t = (ioc_type or "").strip().lower()
    v = (ioc_value or "").strip()

    if not v:
        return None

    extras: Dict[str, str] = {}

    # URL types
    if t in {"url", "uri"}:
        return InferredNode("url", normalize_entity("url", v))

    # Domain types
    if t in {"domain", "hostname", "fqdn"}:
        return InferredNode("domain", normalize_entity("domain", v))

    # IP with port (e.g., "ip:port")
    if t == "ip:port" or t == "ip_port":
        match = IPV4_PORT_RE.match(v)
        if match:
            ip_str, port_str = match.groups()
            if port_str:
                extras["port"] = port_str
            return InferredNode("ipv4", ip_str, extras if extras else None)
        # Try to split on last colon
        if ":" in v:
            parts = v.rsplit(":", 1)
            if len(parts) == 2 and parts[1].isdigit():
                extras["port"] = parts[1]
                return InferredNode("ipv4", parts[0], extras)

    # IP types
    if t in {"ip", "ipv4", "ip-dst", "ip-src"}:
        try:
            ip = ipaddress.ip_address(v)
            if isinstance(ip, ipaddress.IPv4Address):
                return InferredNode("ipv4", ip.compressed)
            else:
                return InferredNode("ipv6", ip.compressed)
        except ValueError:
            # Might have port attached
            if ":" in v and not v.startswith("["):
                parts = v.rsplit(":", 1)
                if len(parts) == 2 and parts[1].isdigit():
                    extras["port"] = parts[1]
                    return InferredNode("ipv4", parts[0], extras)
            return InferredNode("ipv4", v)

    if t == "ipv6":
        try:
            ip = ipaddress.ip_address(v)
            return InferredNode("ipv6", ip.compressed)
        except ValueError:
            return InferredNode("ipv6", v)

    # Hash types
    if t in {"md5", "md5_hash"}:
        return InferredNode("filehash", v.lower(), {"hash_type": "md5"})

    if t in {"sha1", "sha1_hash"}:
        return InferredNode("filehash", v.lower(), {"hash_type": "sha1"})

    if t in {"sha256", "sha256_hash", "sha256_hexdigest"}:
        return InferredNode("filehash", v.lower(), {"hash_type": "sha256"})

    if t in {"sha512", "sha512_hash"}:
        return InferredNode("filehash", v.lower(), {"hash_type": "sha512"})

    # Generic hash detection by length
    if t in {"hash", "filehash", "file_hash"}:
        v_clean = v.lower().strip()
        if len(v_clean) in HASH_LENGTHS:
            extras["hash_type"] = HASH_LENGTHS[len(v_clean)]
        return InferredNode("filehash", v_clean, extras if extras else None)

    # Email
    if t in {"email", "email-src", "email-dst", "email-addr"}:
        return InferredNode("email", v.lower())

    # If we can't infer, return None
    return None


def detect_hash_type(hash_value: str) -> Optional[str]:
    """Detect hash type based on length."""
    v = (hash_value or "").strip()
    if not v:
        return None

    # Check if it's hex
    try:
        int(v, 16)
    except ValueError:
        return None

    return HASH_LENGTHS.get(len(v))
"""
CTI Pipeline Module

This module handles the complete CTI (Cyber Threat Intelligence) data pipeline:
- Fetching data from CTI sources (APIs and dumps)
- Converting raw data to graph format (nodes, edges, key-values)
- Unifying/canonicalizing data from multiple sources
- Loading data into Neo4j

Data Flow:
    Raw CTI Data → Converters → Unified Graph → Neo4j/Storage → ML Training
"""

__version__ = "0.1.0"

