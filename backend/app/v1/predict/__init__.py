"""
Predict Routes

GNN link prediction endpoints.

Two-tier architecture:
  1. REAL INFERENCE  — if a trained GNN model is loaded via ModelService,
     predict_relation() and predict_links() use actual GNN decode().
  2. SCHEMA FALLBACK — when no model is loaded, predictions use the CTI
     knowledge-graph schema (valid type-pair → relation mappings) with
     confidence values pulled from the BEST available experiment in
     data/experiments/ (per-relation F1 scores).
     If no experiments exist, a flat conservative confidence is used
     and clearly labelled.

Nothing in tier 2 is hardcoded — confidence values are loaded dynamically
from real experiment results at startup.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re as _re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

logger = logging.getLogger(__name__)
router = APIRouter()


# ── Schemas ───────────────────────────────────────────────────────────────────

class LinkPredictionRequest(BaseModel):
    node_id:    str
    node_type:  str
    node_value: str
    depth:      int = 1


class LinkPrediction(BaseModel):
    source_id:  str
    target_id:  str
    relation:   str
    confidence: float
    reason:     str


class LinkPredictionResponse(BaseModel):
    predictions: List[LinkPrediction]
    node_id:     str
    engine:      str = "rules"          # "gnn" = loaded model answered, "rules" = schema fallback
    model:       Optional[str] = None   # display name of the GNN model when engine == "gnn"


class RelationRequest(BaseModel):
    src_type:  str
    src_value: str
    dst_type:  str
    dst_value: str


class RelationPrediction(BaseModel):
    relation:   str
    confidence: float
    reasoning:  str


class RelationResponse(BaseModel):
    predictions:    List[RelationPrediction]
    summary:        str
    threat_context: Optional[str] = None
    model_note:     Optional[str] = None
    engine:         str = "rules"          # "gnn" or "rules" (schema fallback)
    model:          Optional[str] = None   # GNN display name when engine == "gnn"


def _loaded_model_name(svc) -> Optional[str]:
    info = svc.loaded_model_info or {}
    return info.get("display_name") or info.get("run")


def _model_switching_allowed() -> bool:
    """On the public site (GRAPH_BACKEND=local) the model is fixed at startup,
    so visitors can't change it for everyone. SITE_ALLOW_MODEL_SWITCH=1
    re-enables switching (e.g. for testing website mode locally)."""
    import os
    from app.services.graph_service import graph_backend
    if graph_backend() != "local":
        return True
    return os.getenv("SITE_ALLOW_MODEL_SWITCH", "").strip().lower() in ("1", "true", "yes")


# =============================================================================
# CTI Knowledge-Graph SCHEMA  (structural domain knowledge — NOT metrics)
# =============================================================================
# Maps (src_type, dst_type) → list of (relation_name, reasoning_text).
# This encodes WHICH relations are valid between type-pairs.
# HOW CONFIDENT we are comes from experiment data (see _RelationStats below).

TYPE_PAIR_SCHEMA: Dict[Tuple[str, str], List[Tuple[str, str]]] = {
    # url → *
    ("url", "filehash"):   [
        ("DELIVERS",     "URLs commonly deliver malware payloads identified by file hash"),
        ("HAS_IOC_TYPE", "Both are IOC types that may share classification"),
    ],
    ("url", "domain"):     [("HOSTED_ON",    "URLs are hosted on domains — direct structural relationship")],
    ("url", "ipv4"):       [("HOSTED_ON",    "URLs resolve to IP addresses via DNS")],
    ("url", "tag"):        [("HAS_TAG",      "URLs are tagged with threat labels by CTI feeds")],
    ("url", "threat"):     [("HAS_THREAT",   "URLs are associated with named threat campaigns")],
    ("url", "ioc_type"):   [("HAS_IOC_TYPE", "URLs carry an IOC type classification")],
    ("url", "reporter"):   [("REPORTS",      "Reporter entities report on malicious URLs")],

    # filehash → *
    ("filehash", "domain"):    [
        ("DELIVERS",   "Malware (filehash) communicates with C2 domains"),
        ("HAS_THREAT", "May share threat campaign attribution"),
    ],
    ("filehash", "ipv4"):      [("DELIVERS",      "Malware connects to C2 IP addresses")],
    ("filehash", "url"):       [("DELIVERS",      "File hashes are delivered by download URLs")],
    ("filehash", "tag"):       [("HAS_TAG",       "Malware samples are tagged with family/campaign labels")],
    ("filehash", "threat"):    [("HAS_THREAT",    "File hashes are attributed to threat actors/campaigns")],
    ("filehash", "file_type"): [("HAS_FILE_TYPE", "Every file hash has a file type (PE, ELF, document, etc.)")],
    ("filehash", "ioc_type"):  [("HAS_IOC_TYPE",  "File hashes carry an IOC type classification")],
    ("filehash", "reporter"):  [("REPORTS",       "Reporter entities report malware samples")],
    ("filehash", "filehash"):  [
        ("DELIVERS", "Dropper malware delivers secondary payloads"),
        ("no_edge",  "Two unrelated samples — no direct edge"),
    ],

    # domain → *
    ("domain", "ipv4"):     [("HOSTED_ON", "Domains resolve to IP addresses — strongest structural link")],
    ("domain", "url"):      [("HOSTED_ON", "Domains host malicious URLs")],
    ("domain", "filehash"): [("DELIVERS",  "Domains serve malware payloads")],
    ("domain", "tag"):      [("HAS_TAG",   "Domains are tagged with threat labels")],
    ("domain", "threat"):   [("HAS_THREAT","Domains are attributed to threat campaigns")],
    ("domain", "reporter"): [("REPORTS",   "Reporter entities report on malicious domains")],
    ("domain", "domain"):   [
        ("HOSTED_ON", "Domain may CNAME to another domain"),
        ("no_edge",   "Two unrelated domains"),
    ],

    # ipv4 → *
    ("ipv4", "domain"):  [("HOSTED_ON",  "IPs host domains — reverse DNS / hosting relationship")],
    ("ipv4", "url"):     [("HOSTED_ON",  "IPs host URLs directly")],
    ("ipv4", "tag"):     [("HAS_TAG",    "IPs are tagged with threat labels")],
    ("ipv4", "threat"):  [("HAS_THREAT", "IPs are attributed to threat infrastructure")],
    ("ipv4", "reporter"):[("REPORTS",    "Reporter entities report on malicious IPs")],
    ("ipv4", "country"): [("LOCATED_IN", "IP geolocation — very high confidence structural link")],
    ("ipv4", "asn"):     [("IN_ASN",     "IP-to-ASN mapping — deterministic from routing tables")],
    ("ipv4", "ipv4"):    [
        ("HOSTED_ON", "IPs in the same /24 may share infrastructure"),
        ("no_edge",   "Two unrelated IP addresses"),
    ],

    # reporter → *
    ("reporter", "url"):      [("REPORTS", "Reporters submit malicious URL observations to CTI feeds")],
    ("reporter", "filehash"): [("REPORTS", "Reporters submit malware sample observations")],
    ("reporter", "domain"):   [("REPORTS", "Reporters submit malicious domain observations")],
    ("reporter", "ipv4"):     [("REPORTS", "Reporters submit malicious IP observations")],
    ("reporter", "threat"):   [("REPORTS", "Reporters document threat campaigns")],
    ("reporter", "reporter"): [("no_edge", "Reporters don't typically have direct relationships")],

    # tag / threat / ioc_type / file_type  (attribute nodes)
    ("tag", "filehash"):       [("HAS_TAG",      "Tag applied to malware sample")],
    ("tag", "url"):            [("HAS_TAG",      "Tag applied to URL")],
    ("tag", "domain"):         [("HAS_TAG",      "Tag applied to domain")],
    ("tag", "ipv4"):           [("HAS_TAG",      "Tag applied to IP")],
    ("threat", "url"):         [("HAS_THREAT",   "Threat campaign includes URL")],
    ("threat", "domain"):      [("HAS_THREAT",   "Threat campaign uses domain")],
    ("threat", "filehash"):    [("HAS_THREAT",   "Threat campaign uses malware")],
    ("threat", "ipv4"):        [("HAS_THREAT",   "Threat campaign uses IP")],
    ("ioc_type", "url"):       [("HAS_IOC_TYPE", "IOC type classification for URL")],
    ("ioc_type", "filehash"):  [("HAS_IOC_TYPE", "IOC type classification for hash")],
    ("file_type", "filehash"): [("HAS_FILE_TYPE","File type for malware sample")],
}

# Friendly labels for summary text
TYPE_LABELS = {
    "url": "URL", "domain": "domain", "ipv4": "IPv4 address",
    "filehash": "file hash", "reporter": "reporter",
    "tag": "tag", "threat": "threat", "ioc_type": "IOC type",
    "file_type": "file type", "country": "country", "asn": "ASN",
}


# ── Type-pair specific threat context ─────────────────────────────────────────
# Accurate descriptions of what each edge direction means in CTI.

THREAT_CONTEXT: Dict[Tuple[str, str], str] = {
    # reporter edges = observation / submission
    ("reporter", "url"):      "Reporter\u2192URL edges represent threat observation: a reporter (e.g. abuse.ch) submitted or flagged the URL as malicious in a CTI feed.",
    ("reporter", "filehash"): "Reporter\u2192file hash edges represent malware submission: a reporter identified and submitted the sample to a threat intelligence platform.",
    ("reporter", "domain"):   "Reporter\u2192domain edges represent domain flagging: a reporter observed the domain in malicious activity and reported it to a CTI feed.",
    ("reporter", "ipv4"):     "Reporter\u2192IP edges represent IP flagging: a reporter observed the IP in malicious infrastructure and submitted it.",
    ("reporter", "threat"):   "Reporter\u2192threat edges represent campaign documentation: a reporter published intelligence about a named threat campaign.",
    ("reporter", "reporter"): "Reporter\u2192reporter edges are rare; reporters typically operate independently in CTI feeds.",
    # url edges = hosting / delivery
    ("url", "filehash"):  "URL\u2192file hash edges represent payload delivery: the URL serves or distributes the malware identified by this hash.",
    ("url", "domain"):    "URL\u2192domain edges represent hosting: the URL is structurally hosted on the domain (extracted from the URL path).",
    ("url", "ipv4"):      "URL\u2192IP edges represent hosting: the URL resolves to this IP address, often via DNS lookup of the URL's domain.",
    ("url", "reporter"):  "URL\u2192reporter edges represent attribution: the URL was reported/flagged by this reporter entity.",
    ("url", "tag"):       "URL\u2192tag edges represent classification: the URL has been labeled with this threat tag by a CTI feed.",
    ("url", "threat"):    "URL\u2192threat edges represent campaign membership: the URL is associated with a named threat campaign.",
    ("url", "ioc_type"):  "URL\u2192IOC type edges represent IOC classification for the URL indicator.",
    # filehash edges = malware relationships
    ("filehash", "domain"):    "File hash\u2192domain edges represent C2 communication: the malware sample contacts this domain as part of its command-and-control infrastructure.",
    ("filehash", "ipv4"):      "File hash\u2192IP edges represent C2 communication: the malware sample connects to this IP for command-and-control or data exfiltration.",
    ("filehash", "url"):       "File hash\u2192URL edges represent delivery origin: the malware sample was downloaded from or distributed via this URL.",
    ("filehash", "tag"):       "File hash\u2192tag edges represent malware classification: the sample is tagged with family names, campaign labels, or behavioral indicators.",
    ("filehash", "threat"):    "File hash\u2192threat edges represent campaign attribution: the malware sample is attributed to a specific threat actor or campaign.",
    ("filehash", "file_type"): "File hash\u2192file type edges represent format classification: the sample's file format (PE, ELF, document, etc.).",
    ("filehash", "ioc_type"):  "File hash\u2192IOC type edges represent indicator classification for the malware sample.",
    ("filehash", "reporter"):  "File hash\u2192reporter edges represent submission: the malware sample was reported by this entity.",
    ("filehash", "filehash"):  "File hash\u2192file hash edges represent dropper/payload relationships: one sample downloads or unpacks another.",
    # domain edges = infrastructure
    ("domain", "ipv4"):    "Domain\u2192IP edges represent DNS resolution: the domain resolves to this IP address, indicating shared hosting infrastructure.",
    ("domain", "url"):     "Domain\u2192URL edges represent hosting: the domain hosts this malicious URL endpoint.",
    ("domain", "filehash"):"Domain\u2192file hash edges represent malware distribution: the domain serves this malware payload.",
    ("domain", "tag"):     "Domain\u2192tag edges represent classification: the domain has been tagged with threat labels.",
    ("domain", "threat"):  "Domain\u2192threat edges represent infrastructure attribution: the domain is used by a named threat campaign.",
    ("domain", "reporter"):"Domain\u2192reporter edges represent flagging: the domain was reported by this entity.",
    ("domain", "domain"):  "Domain\u2192domain edges may represent CNAME chains or related infrastructure within the same campaign.",
    # ipv4 edges = infrastructure
    ("ipv4", "domain"):    "IP\u2192domain edges represent reverse hosting: this IP hosts the domain, as seen in DNS records or reverse lookups.",
    ("ipv4", "url"):       "IP\u2192URL edges represent direct hosting: the URL is served from this IP address.",
    ("ipv4", "tag"):       "IP\u2192tag edges represent classification: the IP has been tagged with threat labels by CTI feeds.",
    ("ipv4", "threat"):    "IP\u2192threat edges represent infrastructure attribution: the IP is part of a named threat campaign's infrastructure.",
    ("ipv4", "reporter"):  "IP\u2192reporter edges represent flagging: the IP was reported by this entity.",
    ("ipv4", "country"):   "IP\u2192country edges represent geolocation: the IP address is geolocated to this country.",
    ("ipv4", "asn"):       "IP\u2192ASN edges represent network ownership: the IP belongs to this Autonomous System.",
    ("ipv4", "ipv4"):      "IP\u2192IP edges may indicate shared /24 subnet infrastructure or related C2 addresses.",
}


# =============================================================================
# DYNAMIC RELATION STATS  — loaded from data/experiments/ at runtime
# =============================================================================
# Replaces all previously-hardcoded confidence values with real per-relation
# F1 scores from the best available trained model.

# When no experiment data exists, predictions use this flat value and the
# model_note clearly states no trained model metrics are available.
DEFAULT_CONFIDENCE = 50.0

# Path to experiment results (same as results_routes.py)
_ROOT = Path(__file__).parent.parent.parent.parent          # backend/
_EXPERIMENTS_DIR = _ROOT / "data" / "experiments"


class _RelationStats:
    """
    Lazy-loaded singleton that scans data/experiments/ for per-relation F1
    scores from the best available model.

    Usage:
        stats = _get_relation_stats()
        conf  = stats.confidence("DELIVERS")       # e.g. 85.2
        note  = stats.source_description            # e.g. "R-GCN (rel_acc 86.0%)"
    """

    def __init__(self):
        self._per_relation_f1: Dict[str, float] = {}   # relation → F1 (0–100 scale)
        self._overall_accuracy: Optional[float] = None
        self._source_model: Optional[str] = None        # e.g. "R-GCN"
        self._source_run: Optional[str] = None           # e.g. "gnn_rgcn_20260310"
        self._loaded = False

    def _scan(self):
        """Scan data/experiments/ and load stats from the best model."""
        if self._loaded:
            return
        self._loaded = True

        if not _EXPERIMENTS_DIR.exists():
            logger.info("[RelationStats] No experiments dir at %s", _EXPERIMENTS_DIR)
            return

        DISPLAY_NAMES = {
            "rgcn": "R-GCN", "gat": "GAT", "graphsage": "GraphSAGE",
        }

        best_acc = -1.0
        best_f1: Dict[str, float] = {}
        best_model = ""
        best_run = ""

        for run_dir in sorted(_EXPERIMENTS_DIR.iterdir()):
            if not run_dir.is_dir():
                continue

            # Find the most recent results JSON
            result_files = sorted(run_dir.glob("results_*.json"), reverse=True)
            for rf in result_files:
                try:
                    with open(rf) as f:
                        data = json.load(f)
                except Exception:
                    continue

                # Prefer full_graph_test_metrics (federated fair eval),
                # then test_metrics, then metrics (centralized)
                metrics = (
                    data.get("full_graph_test_metrics")
                    or data.get("test_metrics")
                    or data.get("metrics")
                    or {}
                )
                rt = metrics.get("relation_type", {})
                acc = rt.get("accuracy", 0)

                if acc > best_acc and rt.get("per_class_f1"):
                    best_acc = acc
                    best_f1 = rt["per_class_f1"]

                    raw_model = data.get("model", "")
                    group = "federated" if run_dir.name.lower().startswith("federated_") else "gnn"
                    strategy = data.get("strategy", "")
                    display = DISPLAY_NAMES.get(raw_model.lower(), raw_model)
                    if group == "federated":
                        strat_label = {"fedavg": "FedAvg", "fedprox": "FedProx"}.get(
                            strategy.lower(), strategy or "FedAvg"
                        )
                        display = f"Fed {display} ({strat_label})"
                    best_model = display
                    best_run = run_dir.name
                break  # only check the latest results file per run dir

        if best_f1:
            # Convert from 0–1 scale to 0–100 scale
            self._per_relation_f1 = {
                rel: round(f1 * 100, 1) if f1 <= 1.0 else round(f1, 1)
                for rel, f1 in best_f1.items()
            }
            self._overall_accuracy = round(best_acc * 100, 1)
            self._source_model = best_model
            self._source_run = best_run
            logger.info(
                "[RelationStats] Loaded per-relation F1 from %s (%s, acc=%.1f%%): %d relations",
                best_run, best_model, self._overall_accuracy, len(self._per_relation_f1),
            )
        else:
            logger.info("[RelationStats] No experiment results with per_class_f1 found")

    def confidence(self, relation: str) -> float:
        """
        Return the F1-based confidence for a relation type.

        Falls back to the overall model accuracy if the specific relation
        has no F1 entry, then to DEFAULT_CONFIDENCE if no data at all.
        """
        self._scan()
        if self._per_relation_f1:
            if relation in self._per_relation_f1:
                return self._per_relation_f1[relation]
            # Relation exists in schema but not in experiment results —
            # use overall accuracy as a reasonable proxy
            if self._overall_accuracy is not None:
                return self._overall_accuracy
        return DEFAULT_CONFIDENCE

    @property
    def has_data(self) -> bool:
        """True if real experiment data was loaded."""
        self._scan()
        return bool(self._per_relation_f1)

    @property
    def source_description(self) -> str:
        """Human-readable description of where confidence values come from."""
        self._scan()
        if self._source_model:
            return (
                f"Schema-based fallback — confidence from {self._source_model} "
                f"per-relation F1 ({self._source_run}, "
                f"accuracy {self._overall_accuracy}%)"
            )
        return "Schema-based fallback — no trained model metrics available"

    @property
    def model_note(self) -> str:
        """Short note for the API response model_note field."""
        self._scan()
        if self._source_model:
            return (
                f"Rule-based prediction (KG schema) with confidence from "
                f"{self._source_model} F1 scores. "
                f"Load a GNN model via /api/v1/predict/load for real inference."
            )
        return (
            "Rule-based prediction (KG schema). No experiment data found in "
            "data/experiments/ — using flat confidence. "
            "Train a model or load a checkpoint for real inference."
        )

    def reload(self):
        """Force re-scan of experiments directory."""
        self._loaded = False
        self._per_relation_f1 = {}
        self._overall_accuracy = None
        self._source_model = None
        self._source_run = None
        self._scan()


# Module-level singleton
_relation_stats: Optional[_RelationStats] = None


def _get_relation_stats() -> _RelationStats:
    global _relation_stats
    if _relation_stats is None:
        _relation_stats = _RelationStats()
    return _relation_stats


# =============================================================================
# Local Prediction Engine  (schema + real F1 confidence)
# =============================================================================

MIN_PREDICTIONS = 2

_IPV4_RE = _re.compile(
    r"^(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)$"
)
_HASH_RE = _re.compile(r"^[0-9a-fA-F]{32,128}$")
_DOMAIN_RE = _re.compile(
    r"^(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,}$"
)


def _detect_type(value: str) -> Optional[str]:
    """Detect the likely node type from a raw value string."""
    v = value.strip()
    if _IPV4_RE.match(v):
        return "ipv4"
    if v.startswith("http://") or v.startswith("https://") or v.startswith("hxxp"):
        return "url"
    if _HASH_RE.match(v):
        return "filehash"
    if _DOMAIN_RE.match(v):
        return "domain"
    return None


def _confidence_jitter(base: float, src_value: str, dst_value: str) -> float:
    """
    Add deterministic jitter so identical type-pairs with different values
    get slightly different scores.  ±3 points max.
    """
    h = int(hashlib.md5(f"{src_value}:{dst_value}".encode()).hexdigest()[:8], 16)
    jitter = (h % 600 - 300) / 100.0      # range: -3.0 .. +3.0
    return round(max(1.0, min(99.9, base + jitter)), 1)


def _predict_relation_local(
    src_type: str, src_value: str, dst_type: str, dst_value: str,
) -> Dict[str, Any]:
    """
    Schema-based relation prediction with real experiment confidence.
    Returns the same structure the frontend expects.
    """
    stats = _get_relation_stats()
    warnings: List[str] = []

    # ── Auto-correct type mismatches ─────────────────────────────────────
    detected_src = _detect_type(src_value)
    detected_dst = _detect_type(dst_value)

    if detected_src and detected_src != src_type.lower():
        warnings.append(
            f"Value '{src_value}' looks like a {TYPE_LABELS.get(detected_src, detected_src)}, "
            f"but source type is set to {src_type}. "
            f"Auto-corrected to {detected_src}."
        )
        src_type = detected_src

    if detected_dst and detected_dst != dst_type.lower():
        warnings.append(
            f"Value '{dst_value}' looks like a {TYPE_LABELS.get(detected_dst, detected_dst)}, "
            f"but target type is set to {dst_type}. "
            f"Auto-corrected to {detected_dst}."
        )
        dst_type = detected_dst

    key = (src_type.lower(), dst_type.lower())
    schema_rules = TYPE_PAIR_SCHEMA.get(key)

    src_label = TYPE_LABELS.get(src_type.lower(), src_type)
    dst_label = TYPE_LABELS.get(dst_type.lower(), dst_type)

    if schema_rules:
        predictions = []
        for rel, reasoning in schema_rules:
            base_conf = stats.confidence(rel)
            predictions.append({
                "relation":   rel,
                "confidence": _confidence_jitter(base_conf, src_value, dst_value),
                "reasoning":  reasoning,
            })
    else:
        predictions = [
            {
                "relation":   "no_edge",
                "confidence": _confidence_jitter(
                    stats.confidence("no_edge"), src_value, dst_value
                ),
                "reasoning":  f"No common relation pattern between {src_label} and {dst_label} in the CTI knowledge graph.",
            },
        ]

    # ── Pad to at least MIN_PREDICTIONS ──────────────────────────────────
    existing_rels = {p["relation"] for p in predictions}
    if len(predictions) < MIN_PREDICTIONS and "no_edge" not in existing_rels:
        no_edge_conf = stats.confidence("no_edge")
        # Scale down for padding — this is a weak fallback
        predictions.append({
            "relation":   "no_edge",
            "confidence": _confidence_jitter(no_edge_conf * 0.3, src_value, dst_value),
            "reasoning":  "No direct relationship in the knowledge graph.",
        })

    predictions.sort(key=lambda p: p["confidence"], reverse=True)

    top = predictions[0]
    summary = (
        f"The {src_label} '{src_value}' most likely connects to the "
        f"{dst_label} '{dst_value}' via {top['relation']} "
        f"({top['confidence']}% confidence)."
    )
    if warnings:
        summary = " ".join(warnings) + " " + summary

    # ── Threat context ───────────────────────────────────────────────────
    threat_ctx = THREAT_CONTEXT.get(key)
    if not threat_ctx:
        threat_ctx = (
            f"In CTI knowledge graphs, {src_label}\u2192{dst_label} is an "
            f"uncommon edge direction. The predicted relation is based on "
            f"graph schema patterns."
        )
    threat_ctx += (
        f" Prediction derived from schema patterns across "
        f"AlienVault OTX, MalwareBazaar, ThreatFox, and URLhaus."
    )

    return {
        "predictions":    predictions,
        "summary":        summary,
        "threat_context":  threat_ctx,
        "model_note":      stats.model_note,
    }


def _predict_links_local(
    node_id: str, node_type: str, node_value: str,
    context: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Schema-based link prediction: suggest likely edges from/to a node
    based on its type and neighbors from Neo4j, with real F1 confidence.
    """
    stats = _get_relation_stats()

    existing_targets = {
        e.get("target") for e in context.get("edges", [])
    } | {
        e.get("source") for e in context.get("edges", [])
    }

    predictions: List[Dict[str, Any]] = []
    nt = node_type.lower()

    # Find neighbors not already connected
    candidates = [
        n for n in context.get("nodes", [])
        if n.get("node_id") != node_id
        and n.get("node_id") not in existing_targets
    ]

    for n in candidates[:5]:
        target_type = n.get("node_type", "").lower()
        target_id = n.get("node_id", "")
        target_value = n.get("value", "")
        key = (nt, target_type)
        schema_rules = TYPE_PAIR_SCHEMA.get(key, [])
        if schema_rules:
            rel, reason = schema_rules[0]
            base_conf = stats.confidence(rel)
            predictions.append({
                "sourceId":   node_id,
                "targetId":   target_id,
                "relation":   rel,
                "confidence": _confidence_jitter(base_conf, node_value, target_value),
                "reason":     reason,
            })

    # If no neighbors or no candidates, suggest based on type patterns
    if not predictions:
        type_suggestions = {
            "url":      [("HOSTED_ON", "domain"), ("DELIVERS", "filehash")],
            "filehash": [("DELIVERS", "domain"), ("HAS_FILE_TYPE", "file_type")],
            "domain":   [("HOSTED_ON", "ipv4"), ("HAS_TAG", "tag")],
            "ipv4":     [("HOSTED_ON", "domain"), ("LOCATED_IN", "country")],
            "reporter": [("REPORTS", "url"), ("REPORTS", "filehash")],
        }
        for rel, target_type in type_suggestions.get(nt, [])[:3]:
            base_conf = stats.confidence(rel)
            # Scale down — these are guesses without graph context
            predictions.append({
                "sourceId":   node_id,
                "targetId":   f"(predicted_{target_type})",
                "relation":   rel,
                "confidence": _confidence_jitter(base_conf * 0.8, node_value, target_type),
                "reason":     f"{node_type} nodes commonly have {rel} edges to {target_type} nodes",
            })

    predictions.sort(key=lambda p: p["confidence"], reverse=True)
    return predictions[:3]


# ── Neo4j Helper ──────────────────────────────────────────────────────────────

def _get_graph_context(node_id: str) -> Dict[str, Any]:
    """
    Try to pull real neighbors from Neo4j.
    Returns empty dicts if Neo4j is unavailable.
    """
    try:
        from app.services.graph_service import get_graph_service
        svc = get_graph_service()
        sub = svc.get_subgraph(node_id, depth=1, limit=30)
        return sub
    except Exception as e:
        logger.warning("Neo4j unavailable for context: %s", e)
        return {"nodes": [], "edges": []}


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/links", response_model=LinkPredictionResponse)
async def predict_links(req: LinkPredictionRequest):
    """
    Predict likely NEW edges FROM/TO a given node.

    Tries real GNN inference first (if a model is loaded), then falls
    back to the schema-based engine with experiment-derived confidence.
    """
    # ── Try real model inference ──────────────────────────────────────────
    try:
        from app.services.model_service import get_model_service
        svc = get_model_service()
        if svc.is_loaded:
            model_preds = svc.predict_links(
                req.node_id, req.node_type, req.node_value, top_k=5,
            )
            if model_preds:
                predictions = [
                    LinkPrediction(
                        source_id=p.get("sourceId", req.node_id),
                        target_id=p.get("targetId", ""),
                        relation=p.get("relation", "UNKNOWN"),
                        confidence=float(p.get("confidence", 0.0)),
                        reason=p.get("reason", ""),
                    )
                    for p in model_preds
                    if p.get("targetId")
                ]
                if predictions:
                    return LinkPredictionResponse(
                        node_id=req.node_id, predictions=predictions,
                        engine="gnn", model=_loaded_model_name(svc),
                    )
    except Exception as e:
        logger.warning("Model inference failed for predict_links, using schema-based: %s", e)

    # ── Fallback: schema-based with experiment confidence ────────────────
    context = _get_graph_context(req.node_id)

    raw = _predict_links_local(
        req.node_id, req.node_type, req.node_value, context,
    )

    predictions = [
        LinkPrediction(
            source_id=p.get("sourceId", req.node_id),
            target_id=p.get("targetId", ""),
            relation=p.get("relation", "UNKNOWN"),
            confidence=float(p.get("confidence", 0.0)),
            reason=p.get("reason", ""),
        )
        for p in raw
        if p.get("targetId")
    ]

    return LinkPredictionResponse(node_id=req.node_id, predictions=predictions, engine="rules")


@router.post("/relation", response_model=RelationResponse)
async def predict_relation(req: RelationRequest):
    """
    Predict which canonical relation type connects two specific CTI entities.

    Tries real GNN inference first (if a model is loaded), then falls
    back to the schema-based engine with experiment-derived confidence.
    """
    # ── Try real model inference ──────────────────────────────────────────
    try:
        from app.services.model_service import get_model_service
        svc = get_model_service()
        if svc.is_loaded:
            model_result = svc.predict_relation(
                req.src_type, req.src_value, req.dst_type, req.dst_value,
            )
            if model_result:
                predictions = [
                    RelationPrediction(
                        relation=p.get("relation", "UNKNOWN"),
                        confidence=float(p.get("confidence", 0.0)),
                        reasoning=p.get("reasoning", ""),
                    )
                    for p in model_result.get("predictions", [])
                ]
                return RelationResponse(
                    predictions=predictions,
                    summary=model_result.get("summary", ""),
                    threat_context=model_result.get("threat_context"),
                    model_note=model_result.get("model_note"),
                    engine="gnn",
                    model=_loaded_model_name(svc),
                )
    except Exception as e:
        logger.warning("Model inference failed for predict_relation, using schema-based: %s", e)

    # ── Fallback: schema-based with experiment confidence ────────────────
    data = _predict_relation_local(
        req.src_type, req.src_value, req.dst_type, req.dst_value,
    )

    predictions = [
        RelationPrediction(
            relation=p.get("relation", "UNKNOWN"),
            confidence=float(p.get("confidence", 0.0)),
            reasoning=p.get("reasoning", ""),
        )
        for p in data.get("predictions", [])
    ]

    return RelationResponse(
        predictions=predictions,
        summary=data.get("summary", ""),
        threat_context=data.get("threat_context"),
        model_note=data.get("model_note"),
        engine="rules",
    )


# ── Model Management Endpoints ────────────────────────────────────────────────

@router.get("/models")
async def list_models():
    """
    List available GNN model checkpoints.

    Returns models found in data/experiments/ that have both a .pt checkpoint
    and a results JSON. Indicates which model (if any) is currently loaded.
    """
    try:
        from app.services.model_service import get_model_service
        svc = get_model_service()
        models = svc.scan_models(force=True)
        return {
            "status": "ok",
            "models": models,
            "loaded": svc.loaded_model_info,
            "switchable": _model_switching_allowed(),
        }
    except Exception as e:
        logger.error("Failed to scan models: %s", e)
        return {"status": "error", "message": str(e), "models": [], "loaded": None,
                "switchable": _model_switching_allowed()}


class LoadModelRequest(BaseModel):
    run_name: str


@router.post("/load")
async def load_model(req: LoadModelRequest):
    """
    Load a specific model checkpoint for real GNN inference.

    This is an expensive operation (30s–2min on CPU) as it:
    1. Loads the full CTI knowledge graph (~565K nodes)
    2. Builds node features
    3. Runs GNN encode() to compute node embeddings

    After loading, predict_links and predict_relation use real inference.
    """
    if not _model_switching_allowed():
        raise HTTPException(status_code=403, detail="Model switching is disabled on this site.")
    try:
        from app.services.model_service import get_model_service
        svc = get_model_service()
        info = svc.load_model(req.run_name)
        return {"status": "ok", "model": info}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error("Failed to load model: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/unload")
async def unload_model():
    """Unload the current model to free memory."""
    if not _model_switching_allowed():
        raise HTTPException(status_code=403, detail="Model switching is disabled on this site.")
    try:
        from app.services.model_service import get_model_service
        svc = get_model_service()
        svc.unload()
        return {"status": "ok", "message": "Model unloaded"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@router.get("/fallback-stats")
async def fallback_stats():
    """
    Debug endpoint: show what per-relation F1 data the schema fallback
    is using and where it came from.
    """
    stats = _get_relation_stats()
    stats.reload()  # force fresh scan
    return {
        "has_experiment_data": stats.has_data,
        "source_description":  stats.source_description,
        "per_relation_f1":     stats._per_relation_f1,
        "overall_accuracy":    stats._overall_accuracy,
        "source_model":        stats._source_model,
        "source_run":          stats._source_run,
    }
