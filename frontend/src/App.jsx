import React, { useState, useRef, useEffect, useCallback, useMemo } from "react";
import { useMLResults } from "./useMLResults.js";
import { useFederatedClients } from "./useFederatedClients.js";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import "leaflet.markercluster";
import "leaflet.markercluster/dist/MarkerCluster.css";
import "leaflet.markercluster/dist/MarkerCluster.Default.css";

// Fix Leaflet default icon paths broken by Vite bundling
delete L.Icon.Default.prototype._getIconUrl;
L.Icon.Default.mergeOptions({
  iconRetinaUrl: new URL("leaflet/dist/images/marker-icon-2x.png", import.meta.url).href,
  iconUrl:       new URL("leaflet/dist/images/marker-icon.png",    import.meta.url).href,
  shadowUrl:     new URL("leaflet/dist/images/marker-shadow.png",  import.meta.url).href,
});
import * as d3 from "d3";
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis,
  LineChart, Line,
  ScatterChart, Scatter, ZAxis,
  ResponsiveContainer, Cell, Legend, LabelList,
  PieChart, Pie, ComposedChart,
} from "recharts";
import {
  fetchHealth, fetchStats, fetchGraph, fetchGeo,
  fetchSubgraph, searchNodes, predictLinks, predictRelation, fetchResults,
  fetchEda, fetchPipelineStats,
  fetchModels, loadModel, unloadModel,
  fetchResultsAnova,
  fetchEdaAnova,
} from "./api.js";

// ─────────────────────────────────────────────────────────────────────────────
// THEME
// ─────────────────────────────────────────────────────────────────────────────
const C = {
  bg: "#080c10", panel: "#0d1117", border: "#1e2d3d",
  cyan: "#00f5ff", green: "#06d6a0", pink: "#ff6b9d",
  purple: "#c77dff", orange: "#ff9f1c", red: "#ff4d6d",
  yellow: "#f4d03f", muted: "#8b949e", text: "#e6edf3",
  // Column-group header colors (distinct from GROUP_COLOR model tiers)
  // Column-group header colors (distinct from GROUP_COLOR model tiers)
  colRel: "#22d3ee",   // vivid cyan    — Relation Type
  colTP: "#fb923c",    // vivid orange  — Type Pair
  colJoint: "#a855f7", // vivid violet  — Joint & Link Det.
};

// Confidence color tiers: ≥80% purple, ≥70% green, ≥65% yellow, ≥50% orange, <50% red
const CONF_TIERS = [
  { id: "HIGH",  min: 80, color: "#c77dff" }, // purple
  { id: "GOOD",  min: 70, color: "#06d6a0" }, // green
  { id: "MID",   min: 65, color: "#f4d03f" }, // yellow
  { id: "LOW",   min: 50, color: "#ff9f1c" }, // orange
  { id: "VLOW",  min: 0,  color: "#ff4d6d" }, // red
];
const confColor = (conf) => {
  for (const t of CONF_TIERS) if (conf >= t.min) return t.color;
  return CONF_TIERS[CONF_TIERS.length - 1].color;
};
const confTierId = (conf) => {
  for (const t of CONF_TIERS) if (conf >= t.min) return t.id;
  return "VLOW";
};

const NODE_STYLE = {
  // PascalCase (from Neo4j labels)
  Domain:     { color: "#ff4d6d", icon: "⊙" },
  IP:         { color: "#00f5ff", icon: "⬡" },
  URL:        { color: "#3a86ff", icon: "⇗" },
  FileHash:   { color: "#ff9f1c", icon: "⌗" },
  Reporter:   { color: "#06d6a0", icon: "◆" },
  Malware:    { color: "#c77dff", icon: "☠" },
  Tag:        { color: "#f4d03f", icon: "◇" },
  ThreatType: { color: "#ff6b9d", icon: "▲" },
  FileType:   { color: "#ffd6a5", icon: "▤" },
  IOCType:    { color: "#caffbf", icon: "⊚" },
  // lowercase aliases (from pipeline node_type field)
  domain:      { color: "#ff4d6d", icon: "⊙" },
  ipv4:        { color: "#00f5ff", icon: "⬡" },
  ipv6:        { color: "#00d4ff", icon: "⬡" },
  url:         { color: "#3a86ff", icon: "⇗" },
  filehash:    { color: "#ff9f1c", icon: "⌗" },
  reporter:    { color: "#06d6a0", icon: "◆" },
  malware:     { color: "#c77dff", icon: "☠" },
  tag:         { color: "#f4d03f", icon: "◇" },
  threat_type: { color: "#ff6b9d", icon: "▲" },
  file_type:   { color: "#ffd6a5", icon: "▤" },
  ioc_type:    { color: "#caffbf", icon: "⊚" },
};

const REL_COLOR = {
  // 8 core GNN training relations
  HOSTED_ON:     "#00f5ff",
  HAS_IOC_TYPE:  "#06d6a0",
  HAS_TAG:       "#f4d03f",
  HAS_THREAT:    "#ff6b9d",
  REPORTS:       "#c77dff",
  DELIVERS:      "#ff9f1c",
  CLASSIFIED_AS: "#3a86ff",
  HAS_FILE_TYPE: "#ff4d6d",
  // AlienVault enrichment relations
  LOCATED_IN:         "#a0c4ff",
  IN_ASN:             "#bde0fe",
  ATTRIBUTED_TO:      "#caffbf",
  MENTIONS:           "#ffd6a5",
  ASSOCIATED_WITH_URL:"#ffc6ff",
};

// ─────────────────────────────────────────────────────────────────────────────
// SEED DATA — used when Neo4j is not connected
// ─────────────────────────────────────────────────────────────────────────────
const SEED_NODES = [
  { id: "dom1",  type: "domain",   label: "kraiserhrconectinf.website" },
  { id: "ip1",   type: "ipv4",     label: "188.114.97.2" },
  { id: "ip2",   type: "ipv4",     label: "188.114.96.2" },
  { id: "asn1",  type: "reporter", label: "CLOUDFLARENET, US" },
  { id: "ns1",   type: "url",      label: "zara.ns.cloudflare.c…" },
  { id: "ns2",   type: "url",      label: "beau.ns.cloudflare.c…" },
  { id: "fav1",  type: "filehash", label: "favicon_mmh3:…" },
  { id: "tag1",  type: "tag",      label: "payroll themed" },
  { id: "tag2",  type: "tag",      label: "corporate phishing" },
  { id: "tag3",  type: "tag",      label: "vendor-silent-push" },
  { id: "mal1",  type: "malware",  label: "feed-threat-campaign…" },
  { id: "org1",  type: "reporter", label: "Silent Push" },
  { id: "dom2",  type: "domain",   label: "phishing-kit-host.ru" },
  { id: "tag4",  type: "tag",      label: "seo poisoning" },
  { id: "tag5",  type: "tag",      label: "phishing" },
];
const SEED_EDGES = [
  { source: "dom1", target: "ip1",  relation: "HOSTED_ON",     conf: 94 },
  { source: "dom1", target: "ip2",  relation: "HOSTED_ON",     conf: 91 },
  { source: "asn1", target: "ip1",  relation: "REPORTS",       conf: 88 },
  { source: "dom1", target: "ns1",  relation: "DELIVERS",      conf: 83 },
  { source: "dom1", target: "ns2",  relation: "DELIVERS",      conf: 80 },
  { source: "ip1",  target: "fav1", relation: "CLASSIFIED_AS", conf: 77 },
  { source: "ns1",  target: "tag1", relation: "HAS_TAG",       conf: 89 },
  { source: "ns1",  target: "tag2", relation: "HAS_TAG",       conf: 85 },
  { source: "ns1",  target: "tag3", relation: "HAS_TAG",       conf: 82 },
  { source: "dom2", target: "tag4", relation: "HAS_TAG",       conf: 84 },
  { source: "dom2", target: "tag5", relation: "HAS_TAG",       conf: 87 },
  { source: "dom2", target: "mal1", relation: "HAS_THREAT",    conf: 91 },
  { source: "org1", target: "dom2", relation: "REPORTS",       conf: 90 },
];

// ─────────────────────────────────────────────────────────────────────────────
// STATIC ML BENCHMARK DATA
// ─────────────────────────────────────────────────────────────────────────────
// ML BENCHMARK DATA — now loaded from /api/v1/results/ via useMLResults hook.
// Fallback placeholders for GNN/Federated "pending" slots:
const PENDING_MODELS = [
  { model: "R-GCN",         accuracy: null, macroF1: null, precision: null, recall: null, weightedF1: null, kappa: null, mcc: null, jointAcc: null, valJoint: null, typePairAcc: null, typePairMacroF1: null, typePairPrecision: null, typePairRecall: null, typePairWeightedF1: null, typePairKappa: null, typePairMcc: null, tpr: null, tnr: null, group: "gnn"       },
  { model: "GraphSAGE",     accuracy: null, macroF1: null, precision: null, recall: null, weightedF1: null, kappa: null, mcc: null, jointAcc: null, valJoint: null, typePairAcc: null, typePairMacroF1: null, typePairPrecision: null, typePairRecall: null, typePairWeightedF1: null, typePairKappa: null, typePairMcc: null, tpr: null, tnr: null, group: "gnn"       },
  { model: "GAT",           accuracy: null, macroF1: null, precision: null, recall: null, weightedF1: null, kappa: null, mcc: null, jointAcc: null, valJoint: null, typePairAcc: null, typePairMacroF1: null, typePairPrecision: null, typePairRecall: null, typePairWeightedF1: null, typePairKappa: null, typePairMcc: null, tpr: null, tnr: null, group: "gnn"       },
  { model: "Fed R-GCN",     accuracy: null, macroF1: null, precision: null, recall: null, weightedF1: null, kappa: null, mcc: null, jointAcc: null, valJoint: null, typePairAcc: null, typePairMacroF1: null, typePairPrecision: null, typePairRecall: null, typePairWeightedF1: null, typePairKappa: null, typePairMcc: null, tpr: null, tnr: null, group: "federated" },
  { model: "Fed GraphSAGE", accuracy: null, macroF1: null, precision: null, recall: null, weightedF1: null, kappa: null, mcc: null, jointAcc: null, valJoint: null, typePairAcc: null, typePairMacroF1: null, typePairPrecision: null, typePairRecall: null, typePairWeightedF1: null, typePairKappa: null, typePairMcc: null, tpr: null, tnr: null, group: "federated" },
  { model: "Fed GAT",       accuracy: null, macroF1: null, precision: null, recall: null, weightedF1: null, kappa: null, mcc: null, jointAcc: null, valJoint: null, typePairAcc: null, typePairMacroF1: null, typePairPrecision: null, typePairRecall: null, typePairWeightedF1: null, typePairKappa: null, typePairMcc: null, tpr: null, tnr: null, group: "federated" },
];
const GROUP_COLOR = {
  baseline:  "#00f5ff",
  deep:      "#ff6b9d",
  gnn:       "#06d6a0",
  federated: "#c77dff",
};
// Article-mode (light) tier colors — darker 700-level shades, readable as text on white
const GROUP_COLOR_LIGHT = {
  baseline:  "#0e7490",  // cyan-700
  deep:      "#be185d",  // pink-700
  gnn:       "#047857",  // emerald-700
  federated: "#7e22ce",  // purple-700
};

// Per-tier palette — [mild, medium, strong] shades map to the three metric
// groups: Relation Type (mild), Type Pair (medium), Joint & Link Det. (strong).
// Each row is coloured by its model tier; shade within that tier distinguishes
// which metric column you're reading.
const TIER_PALETTES = {
  baseline:  ["#a5f3fc", "#22d3ee", "#0891b2"],  // cyan / teal
  deep:      ["#f9a8d4", "#ec4899", "#be185d"],  // pink / magenta
  gnn:       ["#86efac", "#22c55e", "#15803d"],  // green / emerald
  federated: ["#d8b4fe", "#a855f7", "#6d28d9"],  // purple / violet
};
// Alpha per shade level — darker shades need more alpha to stay visible on the dark bg.
const SHADE_ALPHAS = [0.22, 0.28, 0.52];

// ─────────────────────────────────────────────────────────────────────────────
// PRIMITIVES
// ─────────────────────────────────────────────────────────────────────────────
function GlowText({ children, color = C.cyan, size = "1rem" }) {
  return <span style={{ color, fontFamily: "'JetBrains Mono',monospace", fontSize: size, textShadow: `0 0 10px ${color}88` }}>{children}</span>;
}
function Panel({ children, style = {}, glow, className }) {
  return <div className={className} style={{ background: C.panel, border: `1px solid ${glow ? glow + "66" : C.border}`, borderRadius: 8, padding: "16px 20px", boxShadow: glow ? `0 0 24px ${glow}20, 0 0 8px ${glow}10` : "none", ...style }}>{children}</div>;
}
function SL({ children }) {
  return <div style={{ fontFamily: "'JetBrains Mono',monospace", fontSize: "0.69rem", color: C.cyan, letterSpacing: "0.18em", textTransform: "uppercase", marginBottom: 8, opacity: 0.7 }}>// {children}</div>;
}
function Badge({ children, color, className }) {
  return <span className={className} style={{ background: color + "18", border: `1px solid ${color}44`, color, fontSize: "0.69rem", padding: "2px 9px", borderRadius: 4, fontFamily: "monospace", display: "inline-block" }}>{children}</span>;
}
function Spinner() {
  return <span style={{ display: "inline-block", animation: "spin 1s linear infinite", fontFamily: "monospace" }}>⟳</span>;
}

// ─────────────────────────────────────────────────────────────────────────────
// HEALTH BANNER
// ─────────────────────────────────────────────────────────────────────────────
function useHealth() {
  const [status, setStatus] = useState({ api: "checking", neo4j: "checking", ml: "checking", backend: "neo4j" });
  useEffect(() => {
    const check = () =>
      fetchHealth()
        .then(d => setStatus({
          api:   "ok",
          neo4j: d.components?.neo4j === "connected" ? "connected" : "offline",
          ml:    d.components?.ml_model === "loaded" ? "loaded" : "not_loaded",
          // "local" = public-site mode (graph from site_graph.sqlite, no Neo4j)
          backend: d.components?.graph_backend || "neo4j",
        }))
        .catch(() => setStatus(s => ({ ...s, api: "offline" })));
    check();
    const id = setInterval(check, 15000);
    return () => clearInterval(id);
  }, []);
  return status;
}

// ─────────────────────────────────────────────────────────────────────────────
// GRAPH EXPLORER
// ─────────────────────────────────────────────────────────────────────────────

/** Ray-casting point-in-polygon for lasso selection */
function pointInPolygon(px, py, polygon) {
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const xi = polygon[i].x, yi = polygon[i].y;
    const xj = polygon[j].x, yj = polygon[j].y;
    if ((yi > py) !== (yj > py) && px < (xj - xi) * (py - yi) / (yj - yi) + xi) {
      inside = !inside;
    }
  }
  return inside;
}

/** Map a raw API node (from Neo4j) into the graph node shape */
function apiNodeToGraph(n) {
  // node_type from pipeline is lowercase (ipv4, domain, url, filehash…)
  // labels from Neo4j includes both "Node" base label + specific label
  // Prefer node_type, then first non-"Node" label, then fallback
  const specificLabel = n.labels?.find(l => l !== "Node");
  const rawType = n.node_type || specificLabel || "unknown";
  return {
    id:      n.node_id,
    type:    rawType,
    label:   n.value || n.node_id,
    sources: n.sources || [],
    _raw:    n,
  };
}
/** Map a raw API edge into graph edge shape */
function apiEdgeToGraph(e) {
  return {
    source:   e.source,
    target:   e.target,
    relation: e.relation,
    conf:     e.confidence ? Math.round(e.confidence * 100) : 75,
    id:       `${e.source}-${e.target}-${e.relation}`,
  };
}

/** Check if a node ID looks fabricated (won't exist in Neo4j) */
const KNOWN_TYPE_PREFIXES = new Set(["domain","url","ipv4","ipv6","filehash","malware","reporter","cve","tag","threat_actor","file_type","asn","ioc_type","threat_type","country"]);
function isFabricatedId(id) {
  if (!id) return false;
  // Rule-based engine generates "(predicted_filehash)", "(predicted_url)", etc.
  if (id.startsWith("(predicted_") || id.startsWith("predicted_")) return true;
  // LLM predictions use "type:hash" format
  if (!id.includes(":")) return false;
  const prefix = id.split(":")[0];
  return KNOWN_TYPE_PREFIXES.has(prefix);
}

function GraphExplorer({ apiOnline, siteMode = false }) {
  const svgRef = useRef(null);
  const focusSvgRef = useRef(null);
  const simRef = useRef(null);

  // ── Session persistence ─────────────────────────────────────────────────
  // Keep the explored graph + GNN predictions alive across tab switches
  // (this component unmounts when you leave the Graph Explorer tab) and full
  // page reloads. sessionStorage survives reloads within the same tab and is
  // cleared when the tab is closed — the right scope for exploration state.
  const PERSIST_KEY = "ctiGraphExplorer.v1";
  const persistedRef = useRef(null);
  if (persistedRef.current === null) {
    try {
      const raw = sessionStorage.getItem(PERSIST_KEY);
      persistedRef.current = raw ? JSON.parse(raw) : {};
    } catch { persistedRef.current = {}; }
  }
  const persisted = persistedRef.current;
  // True when a real (non-seed) graph was restored from storage — used to skip
  // the auto Neo4j reload on mount so it doesn't wipe restored predictions.
  const restoredGraphRef = useRef(Boolean(persisted.nodes?.length));

  const exportPNG = () => {
    const svg = svgRef.current;
    if (!svg) return;
    const serializer = new XMLSerializer();
    const svgStr = serializer.serializeToString(svg);
    const canvas = document.createElement("canvas");
    const rect = svg.getBoundingClientRect();
    canvas.width = rect.width * 2;   // 2x for retina
    canvas.height = rect.height * 2;
    const ctx = canvas.getContext("2d");
    ctx.scale(2, 2);
    const img = new Image();
    const blob = new Blob([svgStr], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    img.onload = () => {
      ctx.fillStyle = "#080c10";
      ctx.fillRect(0, 0, rect.width, rect.height);
      ctx.drawImage(img, 0, 0, rect.width, rect.height);
      URL.revokeObjectURL(url);
      const a = document.createElement("a");
      a.download = `cti-graph-${Date.now()}.png`;
      a.href = canvas.toDataURL("image/png");
      a.click();
    };
    img.src = url;
  };

  const [nodes,      setNodes]      = useState(() => persisted.nodes?.length ? persisted.nodes : SEED_NODES.map(n => ({ ...n })));
  const [edges,      setEdges]      = useState(() => persisted.edges?.length ? persisted.edges : SEED_EDGES.map(e => ({ ...e, id: `${e.source}-${e.target}` })));
  const [selected,   setSelected]   = useState(null);
  const [predicting, setPredicting] = useState(false);
  const [newEdges,   setNewEdges]   = useState(() => persisted.newEdges || []);
  const [predFocusMode, setPredFocusMode] = useState(() => persisted.predFocusMode || "off"); // "off" | "full" | "semi"
  const [filterRel,  setFilterRel]  = useState(() => persisted.filterRel || "ALL");
  const [showConf,   setShowConf]   = useState(true);
  const [confThreshold, setConfThreshold] = useState(() => persisted.confThreshold ?? 0); // 0-100, filter predicted edges below this
  const [zoom,       setZoom]       = useState(1);
  const [searchQ,    setSearchQ]    = useState("");
  const [searching,  setSearching]  = useState(false);
  const [loadingGraph, setLoadingGraph] = useState(false);
  const [usingLive,  setUsingLive]  = useState(() => persisted.usingLive || false);
  const [graphLimit, setGraphLimit] = useState(200);
  const [graphError, setGraphError] = useState("");

  // ── GNN Model state ───────────────────────────────────────────────────────
  const [gnnModels, setGnnModels] = useState([]);     // available checkpoints
  const [loadedModel, setLoadedModel] = useState(null); // { run, display_name, ... }
  const [modelLoading, setModelLoading] = useState(false);
  const [activeModelUsed, setActiveModelUsed] = useState(() => persisted.activeModelUsed || ""); // last model_used from predictions
  const [showModelPanel, setShowModelPanel] = useState(false);
  // false on the public site: the model is fixed at startup, no Load/Unload
  const [modelSwitchable, setModelSwitchable] = useState(true);

  // Fetch model list on mount — ONLY list what's available, never auto-load.
  // Auto-loading triggered reading all large CSV files (nodes.csv 287 MB,
  // edges.csv 1.27 GB, node_kv.csv 666 MB) on every page open, consuming
  // 30-60 GB of RAM before a user clicked anything.
  // Model loading is now explicit: user clicks "Load Model" in the panel.
  useEffect(() => {
    if (!apiOnline) return;
    let cancelled = false;
    let retryTimer = null;
    let tries = 0;
    const refresh = async () => {
      try {
        const res = await fetchModels();
        if (cancelled) return;
        const allModels = (res.models || []).filter(m =>
          ["rgcn", "graphsage", "gat"].includes(m.model_type)
        );
        setGnnModels(allModels);
        setModelSwitchable(res.switchable !== false);
        // Reflect any model that's already loaded (e.g. user loaded it manually)
        if (res.loaded) setLoadedModel(res.loaded);
        // Public site: the model loads in the background at startup — check
        // again for a minute so the badge updates once it's ready.
        else if (res.switchable === false && tries++ < 12) retryTimer = setTimeout(refresh, 5000);
      } catch (e) { console.warn("Fetch models failed:", e); }
    };
    refresh();
    return () => { cancelled = true; clearTimeout(retryTimer); };
  }, [apiOnline]);

  const doLoadModel = async (runName) => {
    // Skip if this exact model is already loaded
    if (loadedModel?.run === runName) {
      console.log(`Model '${runName}' already loaded — skipping`);
      return;
    }
    setModelLoading(true);
    try {
      const res = await loadModel(runName);
      if (res.model) {
        setLoadedModel(res.model);
        // Clear stale predictions from previous model
        stopAutoWave();
        setNewEdges([]);
        setPredFocusMode("off");
        setBatchProgress(null);
        setEdges(prev => prev.filter(e => !e.isPredicted));
      }
      // Refresh model list
      const list = await fetchModels();
      setGnnModels((list.models || []).filter(m =>
        ["rgcn", "graphsage", "gat"].includes(m.model_type)
      ));
    } catch (e) {
      console.error("Model load failed:", e);
    } finally { setModelLoading(false); }
  };

  const doUnloadModel = async () => {
    try {
      await unloadModel();
      setLoadedModel(null);
      setActiveModelUsed("");
      const list = await fetchModels();
      setGnnModels((list.models || []).filter(m =>
        ["rgcn", "graphsage", "gat"].includes(m.model_type)
      ));
    } catch (e) { console.error("Unload failed:", e); }
  };

  // ── Context menu ──────────────────────────────────────────────────────────
  const [ctxMenu, setCtxMenu] = useState(null); // { x, y, node }

  // ── Hidden & pinned nodes ─────────────────────────────────────────────────
  const [hiddenNodes, setHiddenNodes] = useState(new Set());
  const [pinnedNodes, setPinnedNodes] = useState(new Set());

  // ── Multi-select (shift-click + lasso) ────────────────────────────────────
  const [multiSelected, setMultiSelected] = useState(new Set());
  const [lassoActive, setLassoActive] = useState(false);
  const [lassoPoints, setLassoPoints] = useState([]);
  const lassoRef = useRef(null);
  const minimapRef = useRef(null);

  // Refs so D3 can read current values without being in the useEffect dep array
  const multiSelectedRef = useRef(multiSelected);
  useEffect(() => { multiSelectedRef.current = multiSelected; }, [multiSelected]);
  const pinnedNodesRef = useRef(pinnedNodes);
  useEffect(() => { pinnedNodesRef.current = pinnedNodes; }, [pinnedNodes]);
  const visibleNodesRef = useRef([]);

  // Refs so async functions (runAutoWave) can read latest state across awaits
  const nodesRef = useRef(nodes);
  useEffect(() => { nodesRef.current = nodes; }, [nodes]);
  const edgesRef = useRef(edges);
  useEffect(() => { edgesRef.current = edges; }, [edges]);
  const newEdgesRef = useRef(newEdges);
  useEffect(() => { newEdgesRef.current = newEdges; }, [newEdges]);

  // ── GNN prediction focus: set of node IDs involved in ALL accumulated predictions
  const predFocusNodes = useMemo(() => {
    if (!newEdges.length) return new Set();
    const ids = new Set();
    newEdges.forEach(e => {
      ids.add(e.source?.id || e.source);
      ids.add(e.target?.id || e.target);
    });
    return ids;
  }, [newEdges]);

  // Refs so the D3 useEffect can read GNN focus state without depending on it
  const predFocusModeRef = useRef("off");
  const predFocusNodesRef = useRef(new Set());
  const confThresholdRef = useRef(0);
  useEffect(() => { predFocusModeRef.current = predFocusMode; }, [predFocusMode]);
  useEffect(() => { predFocusNodesRef.current = predFocusNodes; }, [predFocusNodes]);
  useEffect(() => { confThresholdRef.current = confThreshold; }, [confThreshold]);

  // ── Load connected seed graph from Neo4j ────────────────────────────────
  const [liveRelTypes, setLiveRelTypes] = useState(() => persisted.liveRelTypes || []);

  const loadGraph = useCallback(async (limit) => {
    if (!apiOnline) return;
    setLoadingGraph(true);
    setGraphError("");
    setSelected(null);
    setNewEdges([]);
    setPredFocusMode("off");
    try {
      const res = await fetchGraph({ limit });
      if (!res.nodes?.length) return;
      setNodes(res.nodes.map(apiNodeToGraph));
      setEdges(res.edges.map(apiEdgeToGraph));
      setUsingLive(true);
      if (res.rel_types_found?.length) setLiveRelTypes(res.rel_types_found);
    } catch (e) {
      console.warn("Graph load failed:", e);
      setGraphError(`Load failed (limit=${limit}) — restart backend?`);
    } finally {
      setLoadingGraph(false);
    }
  }, [apiOnline]);

  useEffect(() => {
    if (!apiOnline) return;
    // A graph (with its predictions) was restored from sessionStorage — don't
    // re-fetch the base graph, which would reset newEdges and the focus mode.
    if (restoredGraphRef.current) { restoredGraphRef.current = false; return; }
    loadGraph(graphLimit);
  }, [apiOnline]);

  // Persist the explored graph + predictions whenever they change. Payload is
  // bounded by graphLimit (+ prediction waves), well under the storage quota.
  // Wrapped in try/catch so a quota/serialization error never breaks the UI.
  useEffect(() => {
    try {
      const normEdge = (e) => ({ ...e, source: e.source?.id ?? e.source, target: e.target?.id ?? e.target });
      const snapshot = {
        nodes: nodes.map(n => { const { vx, vy, fx, fy, index, ...rest } = n; return rest; }), // drop transient d3 sim fields
        edges: edges.map(normEdge),
        newEdges: newEdges.map(normEdge),
        predFocusMode, activeModelUsed, usingLive, liveRelTypes, filterRel, confThreshold,
      };
      sessionStorage.setItem(PERSIST_KEY, JSON.stringify(snapshot));
    } catch (err) {
      console.warn("Graph state persist skipped:", err?.message || err);
    }
  }, [nodes, edges, newEdges, predFocusMode, activeModelUsed, usingLive, liveRelTypes, filterRel, confThreshold]);

  const zoomRef  = useRef(null);
  const focusZoomRef = useRef(null);
  const [searchHits, setSearchHits] = useState(new Set());
  const [searchMsg,  setSearchMsg]  = useState("");
  const [focusMode,  setFocusMode]  = useState(false);

  // ── Search nodes ─────────────────────────────────────────────────────────
  const doSearch = useCallback(async () => {
    if (!searchQ.trim() || !apiOnline) return;
    setSearching(true);
    setSearchHits(new Set());
    setSearchMsg("");
    try {
      const results = await searchNodes(searchQ, { limit: 30 });
      if (!results.length) {
        setSearchMsg(`No nodes found for "${searchQ}"`);
        return;
      }

      const newNodes = results.map(apiNodeToGraph);

      // Add any nodes not already in the graph
      setNodes(prev => {
        const existing = new Set(prev.map(n => n.id));
        return [...prev, ...newNodes.filter(n => !existing.has(n.id))];
      });

      // Highlight all found nodes
      setSearchHits(new Set(newNodes.map(n => n.id)));
      setSearchMsg(`${results.length} node${results.length > 1 ? "s" : ""} found`);

      // Auto-select and expand the first result
      const first = newNodes[0];
      setSelected(first);
      expandNode(first);

      // (No auto-zoom on search — user controls viewport manually)
    } catch (e) {
      setSearchMsg("Search failed — check backend");
      console.warn(e);
    }
    finally { setSearching(false); }
  }, [searchQ, apiOnline]);

  // ── Expand node (fetch its subgraph) ─────────────────────────────────────
  const expandNode = useCallback(async (node) => {
    if (!apiOnline || !node?.id) return;
    try {
      const sub = await fetchSubgraph(node.id, { depth: 1, limit: 200 });
      if (sub.nodes?.length) {
        const newN = sub.nodes.map(apiNodeToGraph);
        const newE = sub.edges.map(apiEdgeToGraph);
        setNodes(prev => {
          const ex = new Set(prev.map(n => n.id));
          return [...prev, ...newN.filter(n => !ex.has(n.id))];
        });
        setEdges(prev => {
          const ex = new Set(prev.map(e => e.id));
          return [...prev, ...newE.filter(e => !ex.has(e.id))];
        });
      }
    } catch (e) { console.warn("subgraph expand failed", e); }
  }, [apiOnline]);

  // ── Expand + Predict in one go ───────────────────────────────────────────
  const expandAndPredict = useCallback(async (node) => {
    if (!node) return;
    // First expand
    await expandNode(node);
    // Then predict — need to set selected so runPrediction picks it up
    setSelected(node);
    // Small delay to let state settle, then trigger prediction
    setTimeout(async () => {
      setPredicting(true);
      setPredError(null);
      try {
        let preds, predMeta = {};
        if (apiOnline) {
          const res = await predictLinks({
            node_id: node.id, node_type: node.type, node_value: node.label, depth: 1,
          });
          preds = res.predictions;
          predMeta = { engine: res.engine, model: res.model }; // which engine answered: "gnn" or "rules"
        } else {
          throw new Error("Backend offline — start the FastAPI server to use predictions.");
        }
        const raw = (preds || []).map(p => ({
          source: p.source_id || p.sourceId || node.id,
          target: p.target_id || p.targetId,
          relation: p.relation,
          conf: Math.round(p.confidence),
          isPredicted: true,
          reason: p.reason || p.reasoning || "",
          ...predMeta,
          id: `pred-${p.source_id || node.id}-${p.target_id || p.targetId}`,
        })).filter(p => p.target);

        if (raw.length) {
          // Fetch missing target nodes — collect all, then ONE setState
          const currentIds = new Set(nodesRef.current.map(n => n.id));
          const missingIds = [...new Set(raw.map(p => p.target))].filter(id => !currentIds.has(id));
          const fetchedNodes = [];
          const fetchedIds = new Set();
          const fetchableIds = missingIds.filter(id => !isFabricatedId(id));
          if (fetchableIds.length && apiOnline) {
            const results = await Promise.allSettled(fetchableIds.map(async (id) => {
              try {
                const sub = await fetchSubgraph(id, { depth: 1, limit: 1 });
                if (sub.nodes?.length) { fetchedIds.add(id); return sub.nodes.map(n => apiNodeToGraph(n)); }
              } catch { /* skip */ }
              return [];
            }));
            results.forEach(r => { if (r.status === "fulfilled") fetchedNodes.push(...r.value); });
          }
          const stillMissing = missingIds.filter(id => !fetchedIds.has(id));
          const nx = node?.x ?? 450, ny = node?.y ?? 400;
          const placeholders = stillMissing.map((id, i) => {
            const prefix = id.split(":")[0];
            const knownTypes = ["domain","url","ipv4","ipv6","filehash","malware","reporter","cve","tag","threat_actor","file_type","asn","ioc_type","threat_type","country"];
            const type = knownTypes.includes(prefix) ? prefix : "unknown";
            const label = id.includes(":") ? id.split(":").slice(1).join(":").slice(0, 30) : id.slice(0, 30);
            const angle = (i / Math.max(stillMissing.length, 1)) * Math.PI * 2;
            return { id, type, label, isPredictedPlaceholder: true, x: nx + Math.cos(angle) * 200, y: ny + Math.sin(angle) * 200 };
          });
          const allNew = [...fetchedNodes, ...placeholders];
          if (allNew.length) {
            setNodes(prev => { const ex = new Set(prev.map(n => n.id)); return [...prev, ...allNew.filter(n => !ex.has(n.id))]; });
          }
          setNewEdges(prev => {
            const existingIds = new Set(prev.map(e => e.id));
            return [...prev, ...raw.filter(p => !existingIds.has(p.id))];
          });
          setEdges(prev => {
            const ex = new Set(prev.map(e => `${e.source?.id || e.source}-${e.target?.id || e.target}`));
            return [...prev, ...raw.filter(p => !ex.has(`${p.source}-${p.target}`))];
          });
        }
      } catch (e) {
        console.error("Expand+Predict error", e);
        setPredError(e?.message || "Prediction failed.");
      } finally { setPredicting(false); }
    }, 300);
  }, [apiOnline, expandNode]);

  // ── Context menu actions ──────────────────────────────────────────────────
  const hideNode = useCallback((nodeId) => {
    setHiddenNodes(prev => new Set([...prev, nodeId]));
    setCtxMenu(null);
    if (selected?.id === nodeId) setSelected(null);
    setMultiSelected(prev => { const n = new Set(prev); n.delete(nodeId); return n; });
  }, [selected]);

  const togglePin = useCallback((nodeId) => {
    setPinnedNodes(prev => {
      const n = new Set(prev);
      if (n.has(nodeId)) {
        n.delete(nodeId);
        // Unpin in simulation
        const nd = nodes.find(x => x.id === nodeId);
        if (nd) { nd.fx = null; nd.fy = null; }
      } else {
        n.add(nodeId);
        const nd = nodes.find(x => x.id === nodeId);
        if (nd) { nd.fx = nd.x; nd.fy = nd.y; }
      }
      return n;
    });
    setCtxMenu(null);
  }, [nodes]);

  const copyIOC = useCallback((node) => {
    navigator.clipboard?.writeText(node.label || node.id).catch(() => {});
    setCtxMenu(null);
  }, []);

  const unhideAll = useCallback(() => {
    setHiddenNodes(new Set());
  }, []);

  const [predError, setPredError] = useState(null);
  const [batchProgress, setBatchProgress] = useState(null); // { done, total, running, wave, maxWaves }
  const autoWaveRef = useRef(false); // flag to stop auto-wave

  // ── Core: predict links for a list of nodes, returns predicted edges ───────
  const predictNodesCore = async (targetNodes, progressPrefix = "") => {
    const CONCURRENCY = 3;
    let allPredicted = [];
    let doneCount = 0;

    for (let i = 0; i < targetNodes.length; i += CONCURRENCY) {
      if (!autoWaveRef.current && progressPrefix) break; // stopped
      const chunk = targetNodes.slice(i, i + CONCURRENCY);
      const results = await Promise.allSettled(chunk.map(async (node) => {
        try {
          let preds, predMeta = {};
          if (apiOnline) {
            const res = await predictLinks({
              node_id: node.id, node_type: node.type, node_value: node.label, depth: 1,
            });
            preds = res.predictions;
          predMeta = { engine: res.engine, model: res.model }; // which engine answered: "gnn" or "rules"
          } else {
            throw new Error("Backend offline");
          }
          return (preds || []).map(p => ({
            source: p.source_id || p.sourceId || node.id,
            target: p.target_id || p.targetId,
            relation: p.relation,
            conf: Math.round(p.confidence),
            isPredicted: true,
            reason: p.reason || p.reasoning || "",
          ...predMeta,
            id: `pred-${p.source_id || node.id}-${p.target_id || p.targetId}`,
          })).filter(p => p.target);
        } catch (e) {
          console.warn(`Predict failed for ${node.id}:`, e);
          return [];
        }
      }));

      const chunkPreds = results.flatMap(r => r.status === "fulfilled" ? r.value : []);
      allPredicted = [...allPredicted, ...chunkPreds];
      doneCount += chunk.length;
      setBatchProgress(prev => ({ ...prev, done: doneCount, total: targetNodes.length }));
    }

    // Deduplicate
    const seen = new Set();
    return allPredicted.filter(p => {
      const key = `${p.source}-${p.target}-${p.relation}`;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });
  };

  // ── Commit predicted edges + create missing nodes ─────────────────────────
  // BATCHED: collects all new nodes first, then does ONE setNodes + ONE setEdges
  // to avoid N re-renders (each rebuilds the D3 force simulation).
  const commitPredictions = async (unique) => {
    if (!unique.length) return [];

    const currentIds = new Set(nodesRef.current.map(n => n.id));
    const missingIds = [...new Set(unique.map(p => p.target))].filter(id => !currentIds.has(id));
    const fetchableIds = missingIds.filter(id => !isFabricatedId(id));

    // Fetch all missing nodes in parallel — collect into array, don't setState yet
    const fetchedNodes = [];
    const fetchedIds = new Set();
    if (fetchableIds.length && apiOnline) {
      const results = await Promise.allSettled(fetchableIds.map(async (id) => {
        try {
          const sub = await fetchSubgraph(id, { depth: 1, limit: 1 });
          if (sub.nodes?.length) {
            fetchedIds.add(id);
            return sub.nodes.map(n => apiNodeToGraph(n));
          }
        } catch { /* skip */ }
        return [];
      }));
      results.forEach(r => {
        if (r.status === "fulfilled") fetchedNodes.push(...r.value);
      });
    }

    // Build placeholders for unfetchable targets
    const stillMissing = missingIds.filter(id => !fetchedIds.has(id));
    const placeholders = stillMissing.map(id => {
      const prefix = id.split(":")[0];
      const knownTypes = ["domain","url","ipv4","ipv6","filehash","malware","reporter","cve","tag","threat_actor","file_type","asn","ioc_type","threat_type","country"];
      const type = knownTypes.includes(prefix) ? prefix : "unknown";
      const label = id.includes(":") ? id.split(":").slice(1).join(":").slice(0, 30) : id.slice(0, 30);
      return { id, type, label, isPredictedPlaceholder: true };
    });

    // ONE state update for nodes (fetched + placeholders)
    const allNewNodes = [...fetchedNodes, ...placeholders];
    if (allNewNodes.length) {
      setNodes(prev => {
        const ex = new Set(prev.map(n => n.id));
        return [...prev, ...allNewNodes.filter(n => !ex.has(n.id))];
      });
    }

    // ONE state update for predicted edges + ONE for newEdges tracking
    setNewEdges(prev => {
      const existingIds = new Set(prev.map(e => e.id));
      return [...prev, ...unique.filter(p => !existingIds.has(p.id))];
    });
    setEdges(prev => {
      const ex = new Set(prev.map(e => `${e.source?.id || e.source}-${e.target?.id || e.target}`));
      return [...prev, ...unique.filter(p => !ex.has(`${p.source}-${p.target}`))];
    });

    // Return new non-fabricated target IDs for potential next wave
    return [...new Set(unique.map(p => p.target))].filter(id => !isFabricatedId(id));
  };

  // ── Single batch (no wave) ────────────────────────────────────────────────
  const runBatchPrediction = async (batchSize = 15) => {
    if (!nodes.length) return;
    setPredError(null);

    let targetNodes;
    if (multiSelected.size > 0) {
      targetNodes = nodes.filter(n => multiSelected.has(n.id));
    } else {
      const degreeMap = {};
      edges.forEach(e => {
        const s = e.source?.id || e.source;
        const t = e.target?.id || e.target;
        degreeMap[s] = (degreeMap[s] || 0) + 1;
        degreeMap[t] = (degreeMap[t] || 0) + 1;
      });
      targetNodes = [...nodes]
        .filter(n => !hiddenNodes.has(n.id))
        .sort((a, b) => (degreeMap[b.id] || 0) - (degreeMap[a.id] || 0))
        .slice(0, batchSize);
    }

    setBatchProgress({ done: 0, total: targetNodes.length, running: true, wave: 1, maxWaves: 1 });
    const unique = await predictNodesCore(targetNodes);
    if (!unique.length) {
      setPredError("Batch prediction returned no results.");
      setBatchProgress(null);
      return;
    }
    await commitPredictions(unique);
    setBatchProgress({ done: targetNodes.length, total: targetNodes.length, running: false, wave: 1, maxWaves: 1 });
  };

  // ── Auto-wave: predict → expand targets → predict those → repeat ──────────
  // Type-aware round-robin for heterogeneous GNNs (R-GCN, GraphSAGE, GAT):
  // cycles across node types so every type (filehash, url, domain, malware,
  // reporter, tag, cve, …) gets coverage each wave rather than high-degree
  // types dominating — ensuring diverse type-pair relation predictions.
  // Pause between waves: higher = new predicted connections appear more slowly
  // and the force layout has longer to settle.
  const AUTO_WAVE_PAUSE_MS = 1200;
  const runAutoWave = async (batchSize = 20) => {
    if (!nodesRef.current.length) return;
    autoWaveRef.current = true;
    setPredError(null);
    // Seed with nodes that already have predictions (for resume after stop)
    const predictedNodeIds = new Set(predFocusNodesRef.current);

    // Snapshot: only predict nodes that exist right now (loaded graph at current scale)
    const originalNodeIds = new Set(
      nodesRef.current
        .filter(n => !hiddenNodes.has(n.id) && !n.isPredictedPlaceholder)
        .map(n => n.id)
    );
    const totalEligible = originalNodeIds.size;

    let wave = 0;
    while (autoWaveRef.current) {
      wave++;

      const currentNodes = nodesRef.current;
      const currentEdges = edgesRef.current;

      // Degree map for within-type prioritization
      const degreeMap = {};
      currentEdges.forEach(e => {
        const s = e.source?.id || e.source;
        const t = e.target?.id || e.target;
        degreeMap[s] = (degreeMap[s] || 0) + 1;
        degreeMap[t] = (degreeMap[t] || 0) + 1;
      });

      // Remaining unpredicted original nodes
      const candidates = currentNodes.filter(n =>
        originalNodeIds.has(n.id) && !predictedNodeIds.has(n.id)
      );

      if (!candidates.length) break; // all original nodes covered

      let targetNodes;
      if (wave === 1 && multiSelected.size > 0) {
        // First wave with multi-select: honour the explicit selection
        targetNodes = candidates.filter(n => multiSelected.has(n.id));
        if (!targetNodes.length) targetNodes = candidates.slice(0, batchSize);
      } else {
        // ── Type-aware round-robin ──────────────────────────────────
        // Group remaining candidates by node type
        const byType = {};
        candidates.forEach(n => {
          (byType[n.type] = byType[n.type] || []).push(n);
        });
        // Sort each type bucket by degree (highest first)
        Object.values(byType).forEach(bucket =>
          bucket.sort((a, b) => (degreeMap[b.id] || 0) - (degreeMap[a.id] || 0))
        );

        // Round-robin pick: cycle through types, take one from each until batch full
        const types = Object.keys(byType);
        const picked = [];
        const cursors = {}; // per-type index
        types.forEach(t => { cursors[t] = 0; });

        while (picked.length < batchSize) {
          let added = false;
          for (const t of types) {
            if (cursors[t] < byType[t].length) {
              picked.push(byType[t][cursors[t]]);
              cursors[t]++;
              added = true;
              if (picked.length >= batchSize) break;
            }
          }
          if (!added) break; // all type buckets exhausted
        }
        targetNodes = picked;
      }

      if (!targetNodes.length) break;
      targetNodes.forEach(n => predictedNodeIds.add(n.id));

      setBatchProgress({ done: predictedNodeIds.size, total: totalEligible, running: true, wave });

      const unique = await predictNodesCore(targetNodes, `wave${wave}`);
      if (unique.length) {
        await commitPredictions(unique);
      }

      // Pause between waves for simulation to settle
      await new Promise(r => setTimeout(r, AUTO_WAVE_PAUSE_MS));
    }

    autoWaveRef.current = false;
    setBatchProgress(prev => prev ? { ...prev, running: false } : null);
  };

  const stopAutoWave = () => { autoWaveRef.current = false; };

  // ── GNN link prediction ───────────────────────────────────────────────────
  const runPrediction = async () => {
    if (!selected) return;
    setPredicting(true);
    setPredError(null);
    try {
      let preds, predMeta = {};
      if (apiOnline) {
        const res = await predictLinks({
          node_id:    selected.id,
          node_type:  selected.type,
          node_value: selected.label,
          depth:      1,
        });
        preds = res.predictions;
          predMeta = { engine: res.engine, model: res.model }; // which engine answered: "gnn" or "rules"
      } else {
        throw new Error("Backend offline — start the FastAPI server to use predictions.");
      }

      const raw = (preds || []).map(p => ({
        source:      p.source_id || p.sourceId || selected.id,
        target:      p.target_id || p.targetId,
        relation:    p.relation,
        conf:        Math.round(p.confidence),
        isPredicted: true,
        reason:      p.reason || p.reasoning || "",
        ...predMeta,
        id:          `pred-${p.source_id || selected.id}-${p.target_id || p.targetId}`,
      })).filter(p => p.target);

      if (!raw.length) {
        setPredError("No valid predictions returned — try a node with more connections.");
        return;
      }

      // For predicted targets not yet in the visible graph, fetch them from Neo4j
      // and add them so the dashed edges have somewhere to land
      const currentIds = new Set(nodes.map(n => n.id));
      const missingIds = [...new Set(raw.map(p => p.target))].filter(id => !currentIds.has(id));

      // Get selected node position so new nodes spawn nearby
      const selX = selected?.x ?? 450;
      const selY = selected?.y ?? 400;

      if (missingIds.length && apiOnline) {
        const fetchedNodes = [];
        const fetchedIds = new Set();
        const fetchableIds = missingIds.filter(id => !isFabricatedId(id));
        const results = await Promise.allSettled(fetchableIds.map(async (id, i) => {
          try {
            const sub = await fetchSubgraph(id, { depth: 1, limit: 1 });
            if (sub.nodes?.length) {
              fetchedIds.add(id);
              return sub.nodes.map(n => {
                const gn = apiNodeToGraph(n);
                const angle = (i / Math.max(missingIds.length, 1)) * Math.PI * 2;
                gn.x = selX + Math.cos(angle) * 200;
                gn.y = selY + Math.sin(angle) * 200;
                return gn;
              });
            }
          } catch { /* skip */ }
          return [];
        }));
        results.forEach(r => { if (r.status === "fulfilled") fetchedNodes.push(...r.value); });

        // Build placeholders for unfetchable targets
        const stillMissing = missingIds.filter(id => !fetchedIds.has(id));
        const placeholders = stillMissing.map((id, i) => {
          const prefix = id.split(":")[0];
          const knownTypes = ["domain","url","ipv4","ipv6","filehash","malware","reporter","cve","tag","threat_actor","file_type","asn","ioc_type","threat_type","country"];
          const type = knownTypes.includes(prefix) ? prefix : "unknown";
          const label = id.includes(":") ? id.split(":").slice(1).join(":").slice(0, 30) : id.slice(0, 30);
          const angle = (i / Math.max(stillMissing.length, 1)) * Math.PI * 2;
          return { id, type, label, isPredictedPlaceholder: true, x: selX + Math.cos(angle) * 200, y: selY + Math.sin(angle) * 200 };
        });

        // ONE state update for all new nodes
        const allNew = [...fetchedNodes, ...placeholders];
        if (allNew.length) {
          setNodes(prev => {
            const ex = new Set(prev.map(n => n.id));
            return [...prev, ...allNew.filter(n => !ex.has(n.id))];
          });
        }
      } else if (missingIds.length) {
        // No API — just create placeholders
        const placeholders = missingIds.map((id, i) => {
          const prefix = id.split(":")[0];
          const knownTypes = ["domain","url","ipv4","ipv6","filehash","malware","reporter","cve","tag","threat_actor","file_type","asn","ioc_type","threat_type","country"];
          const type = knownTypes.includes(prefix) ? prefix : "unknown";
          const label = id.includes(":") ? id.split(":").slice(1).join(":").slice(0, 30) : id.slice(0, 30);
          const angle = (i / Math.max(missingIds.length, 1)) * Math.PI * 2;
          return { id, type, label, isPredictedPlaceholder: true, x: selX + Math.cos(angle) * 200, y: selY + Math.sin(angle) * 200 };
        });
        setNodes(prev => {
          const ex = new Set(prev.map(n => n.id));
          return [...prev, ...placeholders.filter(n => !ex.has(n.id))];
        });
      }

      const predicted = raw;
      setNewEdges(prev => {
        const existingIds = new Set(prev.map(e => e.id));
        return [...prev, ...predicted.filter(p => !existingIds.has(p.id))];
      });
      setEdges(prev => {
        const ex = new Set(prev.map(e => `${e.source?.id || e.source}-${e.target?.id || e.target}`));
        return [...prev, ...predicted.filter(p => !ex.has(`${p.source}-${p.target}`))];
      });
    } catch (e) {
      console.error("Prediction error", e);
      setPredError(e?.message || "Prediction failed. Check that the FastAPI server is running.");
    }
    finally { setPredicting(false); }
  };

  // ── Minimap drawer (called from zoom & tick) ───────────────────────────
  const drawMinimap = useCallback((svgEl) => {
    const canvas = minimapRef.current;
    const visNodes = visibleNodesRef.current;
    if (!canvas || !visNodes.length) return;
    const ctx = canvas.getContext("2d");
    const mW = canvas.width, mH = canvas.height;
    ctx.clearRect(0, 0, mW, mH);

    const xs = visNodes.map(n => n.x).filter(v => v != null);
    const ys = visNodes.map(n => n.y).filter(v => v != null);
    if (!xs.length) return;
    const pad = 40;
    const x0 = Math.min(...xs) - pad, x1 = Math.max(...xs) + pad;
    const y0 = Math.min(...ys) - pad, y1 = Math.max(...ys) + pad;
    const sx = mW / (x1 - x0), sy = mH / (y1 - y0);
    const s = Math.min(sx, sy);

    visNodes.forEach(n => {
      if (n.x == null) return;
      const mx = (n.x - x0) * s, my = (n.y - y0) * s;
      ctx.fillStyle = NODE_STYLE[n.type]?.color || C.muted;
      ctx.globalAlpha = 0.7;
      ctx.beginPath();
      ctx.arc(mx, my, 1.5, 0, Math.PI * 2);
      ctx.fill();
    });

    try {
      const svgNode = svgEl?.node ? svgEl.node() : (svgEl || svgRef.current);
      if (!svgNode) return;
      const rect = svgNode.getBoundingClientRect();
      const transform = d3.zoomTransform(svgNode);
      const vx0 = (-transform.x) / transform.k;
      const vy0 = (-transform.y) / transform.k;
      const vx1 = (rect.width - transform.x) / transform.k;
      const vy1 = (rect.height - transform.y) / transform.k;
      ctx.strokeStyle = C.cyan;
      ctx.lineWidth = 1;
      ctx.globalAlpha = 0.6;
      ctx.strokeRect((vx0 - x0) * s, (vy0 - y0) * s, (vx1 - vx0) * s, (vy1 - vy0) * s);
    } catch { /* ignore */ }
    ctx.globalAlpha = 1;
  }, []);

  // ── D3 force simulation ───────────────────────────────────────────────────
  useEffect(() => {
    const W = 900, H = 800;
    const svg = d3.select(svgRef.current);
    // Preserve current zoom transform so it survives re-render
    const prevTransform = d3.zoomTransform(svg.node());
    svg.selectAll("*").remove();

    const defs = svg.append("defs");
    const gf = defs.append("filter").attr("id", "gnode");
    gf.append("feGaussianBlur").attr("stdDeviation", "3").attr("result", "b");
    const gm = gf.append("feMerge");
    gm.append("feMergeNode").attr("in", "b");
    gm.append("feMergeNode").attr("in", "SourceGraphic");

    Object.entries(REL_COLOR).forEach(([rel, col]) => {
      defs.append("marker").attr("id", `arr-${rel}`)
        .attr("viewBox", "0 -5 10 10").attr("refX", 22).attr("refY", 0)
        .attr("markerWidth", 6).attr("markerHeight", 6).attr("orient", "auto")
        .append("path").attr("d", "M0,-5L10,0L0,5").attr("fill", col).attr("opacity", 0.8);
    });
    // Arrows for predicted edges — one per confidence tier
    CONF_TIERS.forEach(t => {
      defs.append("marker").attr("id", `arr-PREDICTED-${t.id}`)
        .attr("viewBox", "0 -5 10 10").attr("refX", 22).attr("refY", 0)
        .attr("markerWidth", 6).attr("markerHeight", 6).attr("orient", "auto")
        .append("path").attr("d", "M0,-5L10,0L0,5").attr("fill", t.color).attr("opacity", 0.9);
    });

    // Edge glow filter for predicted edges
    const egf = defs.append("filter").attr("id", "main-edge-glow").attr("x", "-20%").attr("y", "-20%").attr("width", "140%").attr("height", "140%");
    egf.append("feGaussianBlur").attr("in", "SourceGraphic").attr("stdDeviation", "3").attr("result", "blur");
    const egm = egf.append("feMerge");
    egm.append("feMergeNode").attr("in", "blur");
    egm.append("feMergeNode").attr("in", "SourceGraphic");

    // Animated dash CSS
    svg.append("style").text(`
      @keyframes main-dash-flow { to { stroke-dashoffset: -24; } }
      .main-predicted-line-active { animation: main-dash-flow 1.2s linear infinite; }
    `);

    const g = svg.append("g");
    let zoomTimeout = null;
    let minimapRaf = null;
    const zoomBeh = d3.zoom().scaleExtent([0.15, 5])
      .on("zoom", ev => {
        g.attr("transform", ev.transform);
        clearTimeout(zoomTimeout);
        zoomTimeout = setTimeout(() => setZoom(ev.transform.k), 100);
        // Throttle minimap to animation frames
        if (!minimapRaf) {
          minimapRaf = requestAnimationFrame(() => { drawMinimap(svg); minimapRaf = null; });
        }
      });
    svg.call(zoomBeh);
    // Restore previous zoom/pan transform so viewport doesn't jump on re-render
    if (prevTransform && (prevTransform.k !== 1 || prevTransform.x !== 0 || prevTransform.y !== 0)) {
      svg.call(zoomBeh.transform, prevTransform);
    }
    zoomRef.current = { zoom: zoomBeh, svg };

    const nodeIds = new Set(nodes.map(n => n.id));
    const visibleNodes = nodes.filter(n => !hiddenNodes.has(n.id));
    visibleNodesRef.current = visibleNodes;
    const visNodeIds = new Set(visibleNodes.map(n => n.id));
    const safeEdges = edges.filter(e => {
      const s = e.source?.id || e.source;
      const t = e.target?.id || e.target;
      return visNodeIds.has(s) && visNodeIds.has(t);
    });
    const visEdges = (filterRel === "ALL" ? safeEdges : safeEdges.filter(e => e.relation === filterRel))
      .filter(e => !e.isPredicted || (e.conf || 0) >= confThresholdRef.current);

    // Per-edge gradients for predicted edges (source→target node color)
    const predEdges = visEdges.filter(e => e.isPredicted);
    const nodeMap = {};
    visibleNodes.forEach(n => { nodeMap[n.id] = n; });
    predEdges.forEach((d, i) => {
      const grad = defs.append("linearGradient").attr("id", `main-edge-grad-${i}`).attr("gradientUnits", "userSpaceOnUse");
      const srcId = d.source?.id || d.source;
      const tgtId = d.target?.id || d.target;
      const srcType = nodeMap[srcId]?.type;
      const tgtType = nodeMap[tgtId]?.type;
      const c1 = NODE_STYLE[srcType]?.color || C.green;
      const c2 = NODE_STYLE[tgtType]?.color || C.cyan;
      grad.append("stop").attr("offset", "0%").attr("stop-color", c1).attr("stop-opacity", 0.9);
      grad.append("stop").attr("offset", "100%").attr("stop-color", c2).attr("stop-opacity", 0.9);
    });

    const n = visibleNodes.length;
    const linkDist   = n > 500 ? 160 : n > 200 ? 140 : 90;
    const chargeStr  = n > 500 ? -1800 : n > 200 ? -1400 : -800;
    const chargeDist = n > 500 ? 1200 : n > 200 ? 1000 : 600;
    const collideR   = n > 500 ? 38 : n > 200 ? 34 : 28;

    const sim = d3.forceSimulation(visibleNodes)
      .force("link",      d3.forceLink(visEdges).id(d => d.id).distance(d => d.isPredicted ? linkDist * 2.5 : linkDist).strength(0.6))
      .force("charge",    d3.forceManyBody().strength(chargeStr).distanceMax(chargeDist))
      .force("collision", d3.forceCollide(collideR))
      .alphaDecay(0.06)
      .velocityDecay(0.4);
    // Only apply centering forces on first render (no positions yet).
    // On re-renders (predictions adding nodes), skip centering so the viewport stays put.
    const hasPositions = visibleNodes.some(n => n.x !== undefined && n.y !== undefined);
    if (!hasPositions) {
      sim.force("center", d3.forceCenter(W / 2, H / 2).strength(0.03));
      sim.force("x",      d3.forceX(W / 2).strength(0.012));
      sim.force("y",      d3.forceY(H / 2).strength(0.012));
    } else {
      sim.alpha(0.1); // gentle settle for new predicted edges only
    }
    simRef.current = sim;

    // Edges
    const linkG = g.append("g");
    const link = linkG.selectAll("g").data(visEdges).join("g").attr("class", "edge-group")
      .attr("visibility", d => {
        if (d.isPredicted) return "visible";
        // In semi mode, non-predicted edges are visible but dimmed
        const pf = predFocusModeRef.current === "semi" && predFocusNodesRef.current.size > 0;
        return pf ? "visible" : "hidden";
      });

    // In focus mode, dim edges that don't connect to a search hit or aren't predicted
    const edgeInFocus = d => {
      const pf = predFocusModeRef.current === "semi" && predFocusNodesRef.current.size > 0;
      if (pf) return !!d.isPredicted;
      if (!focusMode || !searchHits.size) return true;
      const s = d.source?.id || d.source;
      const t = d.target?.id || d.target;
      return searchHits.has(s) || searchHits.has(t);
    };

    // Glow line behind predicted edges
    let predIdx = 0;
    link.filter(d => d.isPredicted).each(function(d) {
      d._gradIdx = predIdx++;
    });
    link.filter(d => d.isPredicted).append("line")
      .attr("class", "edge-glow-line")
      .attr("stroke", d => confColor(d.conf))
      .attr("stroke-width", 6)
      .attr("stroke-opacity", 0.08)
      .attr("filter", "url(#main-edge-glow)");

    // Main edge line
    link.append("line").attr("class", d => d.isPredicted ? "edge-main-line main-predicted-line-active" : "edge-main-line")
      .attr("stroke", d => {
        if (!d.isPredicted) return (REL_COLOR[d.relation] || C.muted);
        if (d._gradIdx != null) return `url(#main-edge-grad-${d._gradIdx})`;
        return confColor(d.conf);
      })
      .attr("stroke-width",   d => {
        const pf = predFocusModeRef.current === "semi" && predFocusNodesRef.current.size > 0;
        if (pf) return d.isPredicted ? 2 : 1.2;
        return d.isPredicted ? 1.5 : 1.2;
      })
      .attr("stroke-opacity", d => {
        const pf = predFocusModeRef.current === "semi" && predFocusNodesRef.current.size > 0;
        if (!d.isPredicted) return pf ? 0.15 : 0;
        if (pf) return 0.85;
        return 0.5;
      })
      .attr("stroke-dasharray", d => d.isPredicted ? "8 4" : null)
      .attr("marker-end",     d => d.isPredicted ? `url(#arr-PREDICTED-${confTierId(d.conf)})` : `url(#arr-${d.relation})`);

    link.append("text").attr("class", "edge-label")
      .attr("font-size", 9).attr("font-family", "monospace")
      .attr("fill",      d => d.isPredicted ? confColor(d.conf) : (REL_COLOR[d.relation] || C.muted))
      .attr("opacity",   d => {
        return d.isPredicted ? 0.85 : 0;
      })
      .attr("text-anchor", "middle")
      .attr("pointer-events", "none")
      .text(d => showConf ? `${d.relation} ${d.conf}%` : d.relation);

    // Show edge label on hover (predicted edges only)
    link
      .on("mouseover", function() {
        const d = d3.select(this).datum();
        if (!d || !d.isPredicted) return;
        d3.select(this).select(".edge-main-line").attr("stroke-width", 3).attr("stroke-opacity", 1);
        d3.select(this).select(".edge-glow-line").attr("stroke-opacity", 0.25);
        d3.select(this).select("text.edge-label").attr("opacity", 1);
      })
      .on("mouseout", function() {
        const d = d3.select(this).datum();
        if (!d || !d.isPredicted) return;
        const pf = predFocusModeRef.current === "semi" && predFocusNodesRef.current.size > 0;
        d3.select(this).select(".edge-main-line").attr("stroke-width", pf ? 2 : 1.5).attr("stroke-opacity", pf ? 0.85 : 0.5);
        d3.select(this).select(".edge-glow-line").attr("stroke-opacity", pf ? 0.12 : 0.08);
        d3.select(this).select("text.edge-label").attr("opacity", pf ? 1 : 0.85);
      });

    // Nodes
    const nodeG = g.append("g");
    const nodeInFocus = d => {
      const pf = predFocusModeRef.current === "semi" && predFocusNodesRef.current.size > 0;
      if (pf) return predFocusNodesRef.current.has(d.id);
      return !focusMode || !searchHits.size || searchHits.has(d.id);
    };
    const node = nodeG.selectAll("g").data(visibleNodes).join("g")
      .attr("class", "node-group")
      .attr("cursor", "pointer")
      .attr("opacity", d => {
        const pf = predFocusModeRef.current === "semi" && predFocusNodesRef.current.size > 0;
        if (pf) return predFocusNodesRef.current.has(d.id) ? 1 : 0.25;
        return nodeInFocus(d) ? 1 : 0.06;
      })
      .call(d3.drag()
        .on("start", (ev, d) => { if (!ev.active) sim.alphaTarget(0.3).restart(); d.fx = d.x; d.fy = d.y; })
        .on("drag",  (ev, d) => { d.fx = ev.x; d.fy = ev.y; })
        .on("end",   (ev, d) => {
          if (!ev.active) sim.alphaTarget(0);
          if (pinnedNodesRef.current.has(d.id)) { d.fx = d.x; d.fy = d.y; } else { d.fx = null; d.fy = null; }
        })
      )
      .on("click", (ev, d) => {
        ev.stopPropagation();
        setCtxMenu(null);
        if (ev.shiftKey) {
          // Shift-click: toggle multi-select
          setMultiSelected(prev => {
            const n = new Set(prev);
            if (n.has(d.id)) n.delete(d.id); else n.add(d.id);
            return n;
          });
        } else {
          setMultiSelected(prev => prev.size > 0 ? new Set() : prev);
          setSelected(d);
        }
      })
      .on("contextmenu", (ev, d) => {
        ev.preventDefault();
        ev.stopPropagation();
        const svgRect = svgRef.current.getBoundingClientRect();
        setCtxMenu({ x: ev.clientX - svgRect.left, y: ev.clientY - svgRect.top, node: d });
      })
      .on("mouseover", (_, d) => d3.select(_.currentTarget).select("circle.main").attr("stroke-width", 3))
      .on("mouseout",  (_)    => d3.select(_.currentTarget).select("circle.main").attr("stroke-width", 2));

    // Multi-select glow ring
    node.append("circle").attr("class", "multi-ring")
      .attr("r", 30).attr("fill", "none")
      .attr("stroke", C.cyan).attr("stroke-width", 2)
      .attr("stroke-dasharray", "4 3")
      .attr("opacity", d => multiSelectedRef.current.has(d.id) ? 0.8 : 0);

    // Pin indicator
    node.append("text").attr("class", "pin-icon")
      .attr("text-anchor", "middle").attr("dy", "-1.8em")
      .attr("font-size", 10).attr("fill", C.yellow)
      .attr("opacity", d => pinnedNodesRef.current.has(d.id) ? 0.9 : 0)
      .text("📌");

    node.append("circle")
      .attr("r", d => searchHits.has(d.id) ? 34 : 28).attr("fill", "none")
      .attr("stroke",       d => (NODE_STYLE[d.type]?.color || C.muted))
      .attr("stroke-width", d => searchHits.has(d.id) ? 2 : 1)
      .attr("opacity",      d => searchHits.has(d.id) ? 0.6 : 0.15);

    node.append("circle").attr("class", "main")
      .attr("r",            d => searchHits.has(d.id) ? 24 : 20)
      .attr("fill",         d => (NODE_STYLE[d.type]?.color || C.muted) + (searchHits.has(d.id) ? "44" : "22"))
      .attr("stroke",       d => (NODE_STYLE[d.type]?.color || C.muted))
      .attr("stroke-width", d => searchHits.has(d.id) ? 3 : 2);

    node.append("text")
      .attr("text-anchor", "middle").attr("dy", "0.35em")
      .attr("font-size", d => searchHits.has(d.id) ? 17 : 15)
      .attr("fill", d => NODE_STYLE[d.type]?.color || C.muted)
      .text(d => NODE_STYLE[d.type]?.icon || "○");

    node.append("text")
      .attr("text-anchor", "middle").attr("dy", "2.6em")
      .attr("font-size",   d => searchHits.has(d.id) ? 11 : 10)
      .attr("font-family", "monospace")
      .attr("fill",    d => searchHits.has(d.id) ? C.text : C.text)
      .attr("opacity", d => searchHits.has(d.id) ? 1.0 : 0.9)
      .text(d => d.label.length > 10 ? d.label.slice(0, 8) + "…" : d.label);

    const PAD = 30;
    let tickCount = 0;
    sim.on("tick", () => {
      tickCount++;
      link.selectAll("line")
        .attr("x1", d => d.source.x).attr("y1", d => d.source.y)
        .attr("x2", d => d.target.x).attr("y2", d => d.target.y);
      // Update edge labels infrequently (they're hidden by default)
      if (tickCount % 20 === 0) {
        link.select("text")
          .attr("x", d => (d.source.x + d.target.x) / 2)
          .attr("y", d => (d.source.y + d.target.y) / 2 - 5);
        // Update gradient directions
        predEdges.forEach((d, i) => {
          const grad = svg.select(`#main-edge-grad-${i}`);
          if (grad.node()) {
            const sx = d.source?.x ?? d.source; const sy = d.source?.y ?? 0;
            const tx = d.target?.x ?? d.target; const ty = d.target?.y ?? 0;
            grad.attr("x1", sx).attr("y1", sy).attr("x2", tx).attr("y2", ty);
          }
        });
      }
      node.attr("transform", d => `translate(${d.x},${d.y})`);

      // ── Update minimap ─────────────────────────────────────────────
      if (tickCount % 30 === 0) drawMinimap(svg);
    });

    // Finalize when simulation cools
    sim.on("end", () => {
      sim.stop();
      drawMinimap(svg);
    });

    // ── Lasso selection (Alt+drag on background) ──────────────────────
    const lassoLayer = g.append("path").attr("class", "lasso")
      .attr("fill", C.cyan + "08").attr("stroke", C.cyan)
      .attr("stroke-width", 1).attr("stroke-dasharray", "5 3").attr("opacity", 0);

    let _lassoPoints = [];
    let _lassoActive = false;

    svg.on("mousedown", (ev) => {
      if (ev.altKey && ev.button === 0) {
        ev.preventDefault();
        _lassoActive = true;
        const [mx, my] = d3.pointer(ev, g.node());
        _lassoPoints = [{ x: mx, y: my }];
        lassoLayer.attr("opacity", 1);
        // Temporarily disable zoom when lassoing
        svg.on(".zoom", null);
      }
    });

    svg.on("mousemove", (ev) => {
      if (!_lassoActive) return;
      const [mx, my] = d3.pointer(ev, g.node());
      _lassoPoints.push({ x: mx, y: my });
      const pathD = "M" + _lassoPoints.map(p => `${p.x},${p.y}`).join("L") + "Z";
      lassoLayer.attr("d", pathD);
    });

    svg.on("mouseup", (ev) => {
      if (!_lassoActive) return;
      _lassoActive = false;
      lassoLayer.attr("opacity", 0);
      // Re-enable zoom
      svg.call(zoomBeh);

      if (_lassoPoints.length > 3) {
        // Point-in-polygon test for each visible node
        const inside = new Set();
        visibleNodes.forEach(d => {
          if (d.x != null && d.y != null && pointInPolygon(d.x, d.y, _lassoPoints)) {
            inside.add(d.id);
          }
        });
        if (inside.size > 0) {
          setMultiSelected(inside);
          setSelected(null);
        }
      }
      _lassoPoints = [];
    });

    svg.on("click.bg", (ev) => {
      if (ev.target === svgRef.current) {
        setSelected(null); setCtxMenu(null); setMultiSelected(new Set());
      }
    });
    svg.on("contextmenu", (ev) => {
      if (ev.target === svgRef.current) { ev.preventDefault(); setCtxMenu(null); }
    });

    return () => sim.stop();
  }, [nodes, edges, filterRel, showConf, confThreshold, searchHits, focusMode, hiddenNodes, drawMinimap]);

  // ── Lightweight visual update for multi-select ring & pin icons ──────────
  // This does NOT restart the simulation — just updates D3 attributes in-place
  useEffect(() => {
    const svg = d3.select(svgRef.current);
    svg.selectAll("circle.multi-ring")
      .attr("opacity", function() {
        const d = d3.select(this.parentNode).datum();
        return d && multiSelected.has(d.id) ? 0.8 : 0;
      });
    svg.selectAll("text.pin-icon")
      .attr("opacity", function() {
        const d = d3.select(this.parentNode).datum();
        return d && pinnedNodes.has(d.id) ? 0.9 : 0;
      });
  }, [multiSelected, pinnedNodes]);

  // ── GNN Focus subgraph view — isolated mini-graph of predicted nodes/edges ──
  useEffect(() => {
    const el = focusSvgRef.current;
    if (!el) return;
    const svg = d3.select(el);
    svg.selectAll("*").remove();

    const active = predFocusMode === "full" && predFocusNodes.size > 0;
    if (!active) return;

    const W = 900, H = 800;

    // Collect subgraph nodes (deep copy so force sim doesn't mutate main graph)
    const subNodes = nodes
      .filter(n => predFocusNodes.has(n.id))
      .map(n => ({ ...n, fx: undefined, fy: undefined }));
    const subNodeIds = new Set(subNodes.map(n => n.id));

    // Collect edges: only predicted edges above confidence threshold
    const subEdges = edges
      .filter(e => {
        if (!e.isPredicted) return false;
        if ((e.conf || 0) < confThreshold) return false;
        const s = e.source?.id || e.source;
        const t = e.target?.id || e.target;
        return subNodeIds.has(s) && subNodeIds.has(t);
      })
      .map(e => ({
        ...e,
        source: e.source?.id || e.source,
        target: e.target?.id || e.target,
      }));

    if (!subNodes.length) return;

    // ── Defs: filters, gradients, markers ──
    const defs = svg.append("defs");

    // Glow filter — softer, layered
    const glow = defs.append("filter").attr("id", "fglow").attr("x", "-50%").attr("y", "-50%").attr("width", "200%").attr("height", "200%");
    glow.append("feGaussianBlur").attr("stdDeviation", "6").attr("result", "blur");
    const gm = glow.append("feMerge");
    gm.append("feMergeNode").attr("in", "blur");
    gm.append("feMergeNode").attr("in", "SourceGraphic");

    // Edge glow filter — subtle bloom on predicted edges
    const edgeGlow = defs.append("filter").attr("id", "edge-glow").attr("x", "-20%").attr("y", "-20%").attr("width", "140%").attr("height", "140%");
    edgeGlow.append("feGaussianBlur").attr("in", "SourceGraphic").attr("stdDeviation", "3").attr("result", "blur");
    const egm = edgeGlow.append("feMerge");
    egm.append("feMergeNode").attr("in", "blur");
    egm.append("feMergeNode").attr("in", "SourceGraphic");

    // Node pulse filter
    const pulseGlow = defs.append("filter").attr("id", "pulse-glow").attr("x", "-80%").attr("y", "-80%").attr("width", "260%").attr("height", "260%");
    pulseGlow.append("feGaussianBlur").attr("stdDeviation", "10").attr("result", "blur");
    const pgm = pulseGlow.append("feMerge");
    pgm.append("feMergeNode").attr("in", "blur");
    pgm.append("feMergeNode").attr("in", "SourceGraphic");

    // Animated dash keyframes
    const style = svg.append("style");
    style.text(`
      @keyframes dash-flow { to { stroke-dashoffset: -24; } }
      @keyframes pulse-ring { 0%,100% { opacity:0.15; transform:scale(1); } 50% { opacity:0.4; transform:scale(1.15); } }
      .focus-predicted-line { animation: dash-flow 1.2s linear infinite; }
      .focus-pulse-ring { animation: pulse-ring 2.5s ease-in-out infinite; transform-origin: center; transform-box: fill-box; }
    `);

    // Gradient for predicted edges (per-edge, source→target colored)
    subEdges.forEach((d, i) => {
      const grad = defs.append("linearGradient").attr("id", `edge-grad-${i}`).attr("gradientUnits", "userSpaceOnUse");
      const srcType = subNodes.find(n => n.id === d.source)?.type;
      const tgtType = subNodes.find(n => n.id === d.target)?.type;
      const c1 = NODE_STYLE[srcType]?.color || C.green;
      const c2 = NODE_STYLE[tgtType]?.color || C.cyan;
      grad.append("stop").attr("offset", "0%").attr("stop-color", c1).attr("stop-opacity", 0.9);
      grad.append("stop").attr("offset", "100%").attr("stop-color", c2).attr("stop-opacity", 0.9);
    });

    // Predicted-edge arrows in focus view — one per confidence tier
    CONF_TIERS.forEach(t => {
      defs.append("marker").attr("id", `focus-arr-pred-${t.id}`)
        .attr("viewBox", "0 -5 10 10").attr("refX", 28).attr("refY", 0)
        .attr("markerWidth", 7).attr("markerHeight", 7).attr("orient", "auto")
        .append("path").attr("d", "M0,-5L10,0L0,5").attr("fill", t.color).attr("opacity", 0.9);
    });
    Object.entries(REL_COLOR).forEach(([rel, col]) => {
      defs.append("marker").attr("id", `focus-arr-${rel}`)
        .attr("viewBox", "0 -5 10 10").attr("refX", 28).attr("refY", 0)
        .attr("markerWidth", 6).attr("markerHeight", 6).attr("orient", "auto")
        .append("path").attr("d", "M0,-5L10,0L0,5").attr("fill", col).attr("opacity", 0.7);
    });

    // ── Background grid ──
    const gridG = svg.append("g").attr("class", "focus-bg");
    const gridSpacing = 60;
    for (let x = 0; x <= W; x += gridSpacing) {
      gridG.append("line").attr("x1", x).attr("y1", 0).attr("x2", x).attr("y2", H)
        .attr("stroke", C.border).attr("stroke-opacity", 0.12).attr("stroke-width", 0.5);
    }
    for (let y = 0; y <= H; y += gridSpacing) {
      gridG.append("line").attr("x1", 0).attr("y1", y).attr("x2", W).attr("y2", y)
        .attr("stroke", C.border).attr("stroke-opacity", 0.12).attr("stroke-width", 0.5);
    }

    const g = svg.append("g");

    // Zoom
    const zoomBeh = d3.zoom().scaleExtent([0.05, 5])
      .on("zoom", ev => g.attr("transform", ev.transform));
    svg.call(zoomBeh);
    focusZoomRef.current = { zoom: zoomBeh, svg };

    // Scale force params based on node count — more nodes = more spacing
    const n = subNodes.length;
    const collideR    = n > 80 ? 70 : n > 40 ? 60 : 50;
    const linkDist    = n > 80 ? 300 : n > 40 ? 250 : 200;
    const chargeStr   = n > 80 ? -600 : n > 40 ? -500 : -400;

    const sim = d3.forceSimulation(subNodes)
      .force("link", d3.forceLink(subEdges).id(d => d.id).distance(linkDist).strength(0.08))
      .force("charge", d3.forceManyBody().strength(chargeStr).distanceMax(600))
      .force("collision", d3.forceCollide(collideR))
      .force("center", d3.forceCenter(W / 2, H / 2).strength(0.02))
      .alphaDecay(0.04)
      .velocityDecay(0.35);

    // ── Edges ──
    const linkG = g.append("g");
    const link = linkG.selectAll("g").data(subEdges).join("g").attr("class", "focus-edge");

    // Shadow/glow line behind edges
    link.append("line")
      .attr("class", "focus-edge-glow")
      .attr("stroke", d => confColor(d.conf))
      .attr("stroke-width", 5)
      .attr("stroke-opacity", 0.08)
      .attr("filter", "url(#edge-glow)");

    // Main edge line
    link.append("line")
      .attr("class", "focus-predicted-line")
      .attr("stroke", d => {
        const idx = subEdges.indexOf(d);
        return `url(#edge-grad-${idx})`;
      })
      .attr("stroke-width", 1.5)
      .attr("stroke-dasharray", "8 4")
      .attr("stroke-opacity", 0.7)
      .attr("marker-end", d => `url(#focus-arr-pred-${confTierId(d.conf)})`);

    // Edge relation label — always visible in full focus
    link.append("text")
      .attr("class", "focus-edge-label")
      .attr("text-anchor", "middle")
      .attr("font-size", 9)
      .attr("font-family", "'JetBrains Mono', monospace")
      .attr("fill", d => confColor(d.conf))
      .attr("opacity", 0.85)
      .attr("dy", -8)
      .text(d => `${d.relation} ${d.conf}%`);

    // Edge hover interaction
    link.on("mouseover", function() {
      d3.select(this).select("line:not(.focus-edge-glow)").attr("stroke-width", 3).attr("stroke-opacity", 1);
      d3.select(this).select(".focus-edge-glow").attr("stroke-opacity", 0.25);
      d3.select(this).select(".focus-edge-label").transition().duration(150).attr("opacity", 1).attr("font-size", 11);
    }).on("mouseout", function() {
      d3.select(this).select("line:not(.focus-edge-glow)").attr("stroke-width", 1.5).attr("stroke-opacity", 0.7);
      d3.select(this).select(".focus-edge-glow").attr("stroke-opacity", 0.08);
      d3.select(this).select(".focus-edge-label").transition().duration(200).attr("opacity", 0.85).attr("font-size", 9);
    });

    // ── Nodes ──
    const nodeG = g.append("g");
    const node = nodeG.selectAll("g").data(subNodes).join("g").attr("class", "focus-node")
      .attr("cursor", "pointer")
      .call(d3.drag()
        .on("start", (ev, d) => { if (!ev.active) sim.alphaTarget(0.3).restart(); d.fx = d.x; d.fy = d.y; })
        .on("drag", (ev, d) => { d.fx = ev.x; d.fy = ev.y; })
        .on("end", (ev, d) => { if (!ev.active) sim.alphaTarget(0); d.fx = null; d.fy = null; })
      )
      .on("click", (ev, d) => { ev.stopPropagation(); setSelected(d); });

    // Animated pulse ring (predicted-connected nodes only)
    node.append("circle")
      .attr("class", "focus-pulse-ring")
      .attr("r", 30)
      .attr("fill", "none")
      .attr("stroke", d => NODE_STYLE[d.type]?.color || C.muted)
      .attr("stroke-width", 1.5)
      .attr("stroke-opacity", 0);

    // Outer glow ring
    node.append("circle")
      .attr("r", 26).attr("fill", "none")
      .attr("stroke", d => NODE_STYLE[d.type]?.color || C.muted)
      .attr("stroke-width", 1.5)
      .attr("stroke-opacity", 0.2)
      .attr("filter", "url(#fglow)");

    // Main circle with gradient fill
    node.append("circle")
      .attr("r", 20)
      .attr("fill", d => (NODE_STYLE[d.type]?.color || C.muted) + "18")
      .attr("stroke", d => NODE_STYLE[d.type]?.color || C.muted)
      .attr("stroke-width", 1.8)
      .attr("stroke-opacity", 0.8);

    // Inner highlight dot
    node.append("circle")
      .attr("r", 3)
      .attr("cx", -6).attr("cy", -6)
      .attr("fill", "white")
      .attr("opacity", 0.08);

    // Icon
    node.append("text")
      .attr("text-anchor", "middle").attr("dy", "0.35em")
      .attr("font-size", 13)
      .attr("opacity", 0.9)
      .text(d => NODE_STYLE[d.type]?.icon || "○");

    // Label (below node)
    node.append("text")
      .attr("text-anchor", "middle").attr("dy", "2.8em")
      .attr("font-size", 9)
      .attr("font-family", "'JetBrains Mono', monospace")
      .attr("fill", C.text)
      .attr("opacity", 0.85)
      .text(d => d.label.length > 20 ? d.label.slice(0, 18) + "…" : d.label);

    // Type badge (above node)
    node.append("text")
      .attr("text-anchor", "middle").attr("dy", "-2.4em")
      .attr("font-size", 7)
      .attr("font-family", "'JetBrains Mono', monospace")
      .attr("font-weight", 600)
      .attr("fill", d => NODE_STYLE[d.type]?.color || C.muted)
      .attr("opacity", 0.55)
      .attr("text-transform", "uppercase")
      .text(d => d.type);

    // Node hover
    node.on("mouseover", function() {
      d3.select(this).select("circle:nth-child(3)").transition().duration(200)
        .attr("r", 24).attr("stroke-opacity", 1).attr("fill", d => (NODE_STYLE[d.type]?.color || C.muted) + "30");
      d3.select(this).selectAll("text").transition().duration(200).attr("opacity", 1);
    }).on("mouseout", function() {
      d3.select(this).select("circle:nth-child(3)").transition().duration(300)
        .attr("r", 20).attr("stroke-opacity", 0.8).attr("fill", d => (NODE_STYLE[d.type]?.color || C.muted) + "18");
      d3.select(this).select("text:last-of-type").transition().duration(300).attr("opacity", 0.55);
    });

    // Light pre-run — nodes already have positions from main graph,
    // just settle any new predicted edges gently
    // Stronger pre-run to spread nodes out properly
    sim.alpha(0.4).stop();
    for (let i = 0; i < 150; i++) sim.tick();

    // Update gradient directions based on settled positions
    subEdges.forEach((d, i) => {
      const grad = svg.select(`#edge-grad-${i}`);
      if (grad.node()) {
        grad.attr("x1", d.source.x).attr("y1", d.source.y)
            .attr("x2", d.target.x).attr("y2", d.target.y);
      }
    });

    // Apply settled positions immediately
    link.selectAll("line")
      .attr("x1", d => d.source.x).attr("y1", d => d.source.y)
      .attr("x2", d => d.target.x).attr("y2", d => d.target.y);
    link.selectAll("text")
      .attr("x", d => (d.source.x + d.target.x) / 2)
      .attr("y", d => (d.source.y + d.target.y) / 2 - 6);
    node.attr("transform", d => `translate(${d.x},${d.y})`);

    // Auto-fit: zoom to fit all nodes with padding
    const pad = 80;
    const xs = subNodes.map(d => d.x);
    const ys = subNodes.map(d => d.y);
    const x0 = Math.min(...xs) - pad, x1 = Math.max(...xs) + pad;
    const y0 = Math.min(...ys) - pad, y1 = Math.max(...ys) + pad;
    const bw = x1 - x0, bh = y1 - y0;
    if (bw > 0 && bh > 0) {
      const scale = Math.min(W / bw, H / bh, 1.5);
      const tx = (W - bw * scale) / 2 - x0 * scale;
      const ty = (H - bh * scale) / 2 - y0 * scale;
      svg.transition().duration(500).call(zoomBeh.transform, d3.zoomIdentity.translate(tx, ty).scale(scale));
    };

    // Restart with very low alpha for drag interactions only
    sim.alpha(0.01).restart();

    // Tick (for drag updates)
    sim.on("tick", () => {
      link.selectAll("line")
        .attr("x1", d => d.source.x).attr("y1", d => d.source.y)
        .attr("x2", d => d.target.x).attr("y2", d => d.target.y);
      link.selectAll("text")
        .attr("x", d => (d.source.x + d.target.x) / 2)
        .attr("y", d => (d.source.y + d.target.y) / 2 - 6);
      node.attr("transform", d => `translate(${d.x},${d.y})`);
      // Update gradient directions
      subEdges.forEach((d, i) => {
        const grad = svg.select(`#edge-grad-${i}`);
        if (grad.node()) {
          grad.attr("x1", d.source.x).attr("y1", d.source.y)
              .attr("x2", d.target.x).attr("y2", d.target.y);
        }
      });
    });

    return () => sim.stop();
  }, [predFocusMode, predFocusNodes, nodes, edges, confThreshold]);

  // ── Semi Focus mode — dim non-predicted nodes/edges on main graph ──────────
  useEffect(() => {
    const svg = d3.select(svgRef.current);
    if (!svg.node()) return;
    const semi = predFocusMode === "semi" && predFocusNodes.size > 0;

    // Update node opacity
    svg.selectAll("g.node-group").each(function() {
      const d = d3.select(this).datum();
      if (!d) return;
      if (semi) {
        d3.select(this).transition().duration(300).attr("opacity", predFocusNodes.has(d.id) ? 1 : 0.25);
      } else if (predFocusMode === "off") {
        const searchActive = focusMode && searchHits.size > 0;
        d3.select(this).transition().duration(300).attr("opacity",
          searchActive ? (searchHits.has(d.id) ? 1 : 0.06) : 1
        );
      }
    });

    // Update edge opacity — non-predicted hidden except in semi mode
    svg.selectAll("g.edge-group").each(function() {
      const d = d3.select(this).datum();
      if (!d) return;
      const mainLine = d3.select(this).select(".edge-main-line");
      const glowLine = d3.select(this).select(".edge-glow-line");
      const label = d3.select(this).select("text.edge-label");
      if (semi) {
        // Semi mode: full focus styling on predicted, dim non-predicted
        d3.select(this).attr("visibility", "visible");
        if (d.isPredicted) {
          mainLine.classed("main-predicted-line-active", true);
          if (d._gradIdx != null) mainLine.attr("stroke", `url(#main-edge-grad-${d._gradIdx})`);
          mainLine.transition().duration(300).attr("stroke-opacity", 0.85).attr("stroke-width", 2);
          glowLine.transition().duration(300).attr("stroke-opacity", 0.12);
          label.transition().duration(300).attr("opacity", 1);
        } else {
          mainLine.transition().duration(300).attr("stroke-opacity", 0.15).attr("stroke-width", 1.2);
          label.transition().duration(300).attr("opacity", 0);
        }
      } else if (predFocusMode === "off") {
        // Off mode: same styling as semi, just subtler
        if (d.isPredicted) {
          mainLine.classed("main-predicted-line-active", true);
          if (d._gradIdx != null) mainLine.attr("stroke", `url(#main-edge-grad-${d._gradIdx})`);
          mainLine.transition().duration(300).attr("stroke-opacity", 0.5).attr("stroke-width", 1.5);
          glowLine.transition().duration(300).attr("stroke-opacity", 0.08);
          label.transition().duration(300).attr("opacity", 0.85);
        } else {
          d3.select(this).attr("visibility", "hidden");
          mainLine.attr("stroke-opacity", 0);
          label.attr("opacity", 0);
        }
      }
    });
  }, [predFocusMode, predFocusNodes, focusMode, searchHits]);

  const selectedNode = selected ? nodes.find(n => n.id === selected.id) : null;
  const nodeEdges = selectedNode ? edges.filter(e => {
    const s = e.source?.id || e.source;
    const t = e.target?.id || e.target;
    return s === selectedNode.id || t === selectedNode.id;
  }) : [];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      {/* Toolbar */}
      <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
        <div>
          <SL>GNN Knowledge Graph Explorer</SL>
          <h2 style={{ margin: 0, fontSize: "1.25rem" }}>
            CTI Threat Graph
            <span style={{ color: C.muted, fontSize: "0.85rem", fontWeight: 400 }}> — GNN Link Prediction</span>
          </h2>
        </div>
        <div style={{ marginLeft: "auto", display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
          {/* Live search */}
          {apiOnline && (
            <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
              <div style={{ display: "flex", gap: 0 }}>
                <input value={searchQ} onChange={e => { setSearchQ(e.target.value); setSearchMsg(""); }}
                  onKeyDown={e => e.key === "Enter" && doSearch()}
                  placeholder="Search nodes…"
                  style={{ background: "#0a0f14", border: `1px solid ${C.border}`, borderRight: "none", borderRadius: "4px 0 0 4px", color: C.text, fontFamily: "monospace", fontSize: "0.69rem", padding: "5px 10px", outline: "none", width: 160 }} />
                <button onClick={doSearch} disabled={searching} className="tb-btn" style={{ background: C.cyan + "18", border: `1px solid ${C.cyan}44`, color: C.cyan, fontFamily: "monospace", fontSize: "0.69rem", padding: "5px 10px", borderRadius: "0 4px 4px 0", cursor: "pointer" }}>
                  {searching ? <Spinner /> : "⌕"}
                </button>
                {searchHits.size > 0 && (
                  <>
                    <button onClick={() => setFocusMode(f => !f)} className="tb-btn"
                      style={{ marginLeft: 4, background: focusMode ? C.cyan + "30" : C.cyan + "10", border: `1px solid ${C.cyan}${focusMode ? "99" : "44"}`, color: C.cyan, fontFamily: "monospace", fontSize: "0.69rem", padding: "5px 8px", borderRadius: 4, cursor: "pointer" }}>
                      {focusMode ? "◎ Focus" : "◎"}
                    </button>
                    <button onClick={() => { setSearchHits(new Set()); setSearchMsg(""); setSearchQ(""); setFocusMode(false); }} className="tb-btn"
                      style={{ marginLeft: 2, background: C.red + "18", border: `1px solid ${C.red}44`, color: C.red, fontFamily: "monospace", fontSize: "0.69rem", padding: "5px 8px", borderRadius: 4, cursor: "pointer" }}>
                      ✕
                    </button>
                  </>
                )}
              </div>
              {searchMsg && (
                <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: searchHits.size > 0 ? C.green : C.red, paddingLeft: 2 }}>
                  {searchHits.size > 0 ? "✓ " : "✗ "}{searchMsg}
                </div>
              )}
            </div>
          )}
          <select value={filterRel} onChange={e => setFilterRel(e.target.value)}
            style={{ background: "#0a0f14", border: `1px solid ${C.border}`, color: C.text, fontFamily: "monospace", fontSize: "0.69rem", padding: "5px 10px", borderRadius: 4, outline: "none" }}>
            <option value="ALL">All Relations</option>
            {Object.keys(REL_COLOR).map(r => <option key={r} value={r}>{r}</option>)}
          </select>
          <label style={{ display: "flex", alignItems: "center", gap: 5, color: C.muted, fontFamily: "monospace", fontSize: "0.69rem", cursor: "pointer" }}>
            <input type="checkbox" checked={showConf} onChange={e => setShowConf(e.target.checked)} style={{ accentColor: C.cyan }} />
            Confidence
          </label>
          {newEdges.length > 0 && (
            <div style={{ display: "flex", alignItems: "center", gap: 6, fontFamily: "monospace", fontSize: "0.69rem", color: confThreshold > 0 ? confColor(confThreshold) : C.muted }}>
              <input type="range" min={0} max={95} step={5} value={confThreshold}
                onChange={e => setConfThreshold(Number(e.target.value))}
                style={{ width: 70, height: 4, accentColor: confThreshold > 0 ? confColor(confThreshold) : C.muted, cursor: "pointer" }} />
              <span style={{ minWidth: 28 }}>≥{confThreshold}%</span>
            </div>
          )}
          {newEdges.length > 0 ? (
            <>
              <button onClick={() => {
                // Sync zoom transform from current view to next view
                const nextMode = predFocusMode === "off" ? "full" : predFocusMode === "full" ? "semi" : "off";
                const mainSvg = svgRef.current ? d3.select(svgRef.current) : null;
                const focusSvg = focusSvgRef.current ? d3.select(focusSvgRef.current) : null;

                if (predFocusMode !== "full" && nextMode === "full" && mainSvg && focusZoomRef.current) {
                  // Going TO full: copy main → focus
                  const t = d3.zoomTransform(mainSvg.node());
                  focusZoomRef.current.svg.call(focusZoomRef.current.zoom.transform, t);
                } else if (predFocusMode === "full" && nextMode !== "full" && focusSvg && zoomRef.current) {
                  // Going FROM full: copy focus → main
                  const t = d3.zoomTransform(focusSvg.node());
                  zoomRef.current.svg.call(zoomRef.current.zoom.transform, t);
                }
                setPredFocusMode(nextMode);
              }} className="tb-btn"
                style={{ background: predFocusMode !== "off" ? C.green + "30" : C.green + "10", border: `1px solid ${C.green}${predFocusMode !== "off" ? "99" : "44"}`, color: C.green, fontFamily: "monospace", fontSize: "0.69rem", padding: "5px 11px", borderRadius: 4, cursor: "pointer", fontWeight: predFocusMode !== "off" ? 700 : 400 }}>
                {predFocusMode === "full" ? "⬡ Full Focus" : predFocusMode === "semi" ? "◐ Semi Focus" : "⬡ GNN Focus"}
              </button>
              <button onClick={() => { stopAutoWave(); setNewEdges([]); setPredFocusMode("off"); setBatchProgress(null); setEdges(prev => prev.filter(e => !e.isPredicted)); }} className="tb-btn"
                style={{ background: C.pink + "18", border: `1px solid ${C.pink}44`, color: C.pink, fontFamily: "monospace", fontSize: "0.69rem", padding: "5px 11px", borderRadius: 4, cursor: "pointer" }}>
                ✕ Clear predictions
              </button>
            </>
          ) : (
            <button onClick={() => runAutoWave()} disabled={batchProgress?.running} className="tb-btn"
              style={{ background: batchProgress?.running ? C.green + "20" : C.green + "10", border: `1px solid ${C.green}44`, color: C.green, fontFamily: "monospace", fontSize: "0.69rem", padding: "5px 11px", borderRadius: 4, cursor: batchProgress?.running ? "default" : "pointer" }}>
              {batchProgress?.running
                ? `⟳ Wave ${batchProgress.wave || 1} · ${batchProgress.done}/${batchProgress.total} nodes`
                : multiSelected.size > 0
                  ? `⬡ Predict ${multiSelected.size} selected`
                  : "⬡ GNN Focus"}
            </button>
          )}
          {batchProgress?.running && (
            <button onClick={stopAutoWave} className="tb-btn"
              style={{ background: C.red + "18", border: `1px solid ${C.red}44`, color: C.red, fontFamily: "monospace", fontSize: "0.69rem", padding: "5px 11px", borderRadius: 4, cursor: "pointer" }}>
              ■ Stop
            </button>
          )}
          {batchProgress && !batchProgress.running && batchProgress.done < batchProgress.total && (
            <button onClick={() => runAutoWave()} className="tb-btn"
              style={{ background: C.green + "18", border: `1px solid ${C.green}44`, color: C.green, fontFamily: "monospace", fontSize: "0.69rem", padding: "5px 11px", borderRadius: 4, cursor: "pointer" }}>
              ▶ Resume
            </button>
          )}
          {predFocusMode !== "off" && predFocusNodes.size > 0 && (
            <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.green, background: C.green + "15", border: `1px solid ${C.green}33`, padding: "4px 9px", borderRadius: 4 }}>
              ⬡ {predFocusNodes.size}/{nodes.length} nodes · {newEdges.length} predicted
            </span>
          )}
          {batchProgress?.running && (
            <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.yellow, background: C.yellow + "15", border: `1px solid ${C.yellow}33`, padding: "4px 9px", borderRadius: 4 }}>
              ⟳ Wave {batchProgress.wave || 1} · {batchProgress.done}/{batchProgress.total} nodes
            </span>
          )}
          {batchProgress && !batchProgress.running && batchProgress.done < batchProgress.total && (
            <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, background: C.muted + "15", border: `1px solid ${C.muted}33`, padding: "4px 9px", borderRadius: 4 }}>
              ⏸ Paused · {batchProgress.done}/{batchProgress.total} nodes
            </span>
          )}
          {focusMode && searchHits.size > 0 && (
            <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.cyan, background: C.cyan + "15", border: `1px solid ${C.cyan}33`, padding: "4px 9px", borderRadius: 4 }}>
              {searchHits.size}/{nodes.length} nodes
            </span>
          )}
          <button onClick={exportPNG} className="tb-btn"
            style={{ background: C.purple + "18", border: `1px solid ${C.purple}44`, color: C.purple, fontFamily: "monospace", fontSize: "0.69rem", padding: "5px 11px", borderRadius: 4, cursor: "pointer" }}>
            ↓ PNG
          </button>
          <button onClick={() => {
              const svgEl = svgRef.current;
              if (!svgEl || !zoomRef.current || !nodes.length) return;
              const xs = nodes.map(n => n.x).filter(v => v != null);
              const ys = nodes.map(n => n.y).filter(v => v != null);
              if (!xs.length) return;
              const x0 = Math.min(...xs) - 40, x1 = Math.max(...xs) + 40;
              const y0 = Math.min(...ys) - 40, y1 = Math.max(...ys) + 40;
              const bw = x1 - x0, bh = y1 - y0;
              const { width: sw, height: sh } = svgEl.getBoundingClientRect();
              const scale = Math.min(sw / bw, sh / bh, 1);
              const tx = (sw - scale * bw) / 2 - scale * x0;
              const ty = (sh - scale * bh) / 2 - scale * y0;
              const { zoom, svg } = zoomRef.current;
              svg.transition().duration(600).call(zoom.transform, d3.zoomIdentity.translate(tx, ty).scale(scale));
            }}
            title="Fit to graph" className="tb-btn"
            style={{ background: C.border + "44", border: `1px solid ${C.border}`, color: C.muted, fontFamily: "monospace", fontSize: "0.69rem", padding: "5px 11px", borderRadius: 4, cursor: "pointer" }}>
            ⊡
          </button>
          {loadingGraph && <span style={{ color: C.muted, fontFamily: "monospace", fontSize: "0.69rem" }}><Spinner /> loading…</span>}
          {usingLive && <Badge color={C.green}>● Live {siteMode ? "graph" : "Neo4j"}</Badge>}
          {!usingLive && !loadingGraph && <Badge color={C.orange}>Seed data</Badge>}
          {graphError && <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.red, background: C.red + "15", border: `1px solid ${C.red}33`, padding: "3px 8px", borderRadius: 4 }}>{graphError}</span>}
          {/* GNN Model status */}
          <div style={{ position: "relative" }}>
            <button onClick={() => setShowModelPanel(p => !p)} className="tb-btn"
              style={{ background: loadedModel ? C.purple + "18" : C.orange + "18", border: `1px solid ${loadedModel ? C.purple : C.orange}44`, color: loadedModel ? C.purple : C.orange, fontFamily: "monospace", fontSize: "0.69rem", padding: "4px 10px", borderRadius: 4, cursor: "pointer", display: "flex", alignItems: "center", gap: 5 }}>
              {modelLoading ? <><Spinner /> Loading…</> : loadedModel ? <>◈ {loadedModel.display_name}</> : "◇ No GNN Model"}
            </button>
            {showModelPanel && (
              <div style={{ position: "absolute", top: "100%", left: 0, marginTop: 6, zIndex: 50, background: C.panel, border: `1px solid ${C.border}`, borderRadius: 8, boxShadow: "0 8px 32px #000a", width: 340, maxHeight: 400, overflow: "auto" }}
                onClick={e => e.stopPropagation()}>
                <div style={{ padding: "10px 14px", borderBottom: `1px solid ${C.border}`, display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span style={{ fontFamily: "'JetBrains Mono',monospace", fontSize: "0.69rem", fontWeight: 700, color: C.purple }}>GNN Models</span>
                  <button onClick={() => setShowModelPanel(false)} style={{ background: "none", border: "none", color: C.muted, cursor: "pointer", fontSize: "0.8rem" }}>✕</button>
                </div>
                {loadedModel && (
                  <div style={{ padding: "8px 14px", background: C.purple + "0a", borderBottom: `1px solid ${C.border}` }}>
                    <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.purple, fontWeight: 700 }}>● Active: {loadedModel.display_name}</div>
                    <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, marginTop: 3 }}>
                      {loadedModel.num_nodes?.toLocaleString()} nodes · {loadedModel.num_edges?.toLocaleString()} edges · {loadedModel.num_parameters?.toLocaleString()} params · Encode: {loadedModel.encode_time_seconds}s
                    </div>
                    {modelSwitchable && <button onClick={doUnloadModel} style={{ marginTop: 6, background: C.red + "18", border: `1px solid ${C.red}44`, color: C.red, fontFamily: "monospace", fontSize: "0.69rem", padding: "3px 8px", borderRadius: 3, cursor: "pointer" }}>Unload</button>}
                  </div>
                )}
                {(() => {
                  // Public site: one model is fixed at startup — no switching
                  if (!modelSwitchable) return (
                    <div style={{ padding: "10px 14px", fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, lineHeight: 1.6 }}>
                      {loadedModel
                        ? "The model is fixed on this site."
                        : "No GNN model is active yet (it may still be loading). Predictions are rule-based until then."}
                    </div>
                  );
                  // Keep only the latest run per architecture + strategy within each
                  // group. The strategy is part of the key so FedAvg and FedProx
                  // runs of the same architecture both stay selectable.
                  const latestPerArch = (models) => {
                    const best = {};
                    for (const m of models) {
                      const key = `${m.model_type}|${m.strategy || ""}`;
                      if (!best[key] || m.run > best[key].run) best[key] = m;
                    }
                    return Object.values(best).sort((a, b) => b.run.localeCompare(a.run));
                  };
                  const centralized = latestPerArch(gnnModels.filter(m => m.group === "gnn"));
                  const federated = latestPerArch(gnnModels.filter(m => m.group === "federated"));
                  return (<>
                {centralized.length > 0 && (
                  <div style={{ padding: "6px 14px" }}>
                    <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, letterSpacing: "0.1em", marginBottom: 4 }}>CENTRALIZED</div>
                    {centralized.map(m => (
                      <div key={m.run} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "5px 0", borderBottom: `1px solid ${C.border}22` }}>
                        <div>
                          <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: m.is_loaded ? C.purple : C.text }}>{m.display_name}</span>
                          {m.metrics?.rel_acc && <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, marginLeft: 6 }}>{m.metrics.rel_acc}%</span>}
                        </div>
                        {m.is_loaded
                          ? <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.green }}>● loaded</span>
                          : <button onClick={() => { doLoadModel(m.run); }} disabled={modelLoading}
                              style={{ background: C.cyan + "18", border: `1px solid ${C.cyan}44`, color: C.cyan, fontFamily: "monospace", fontSize: "0.69rem", padding: "2px 7px", borderRadius: 3, cursor: modelLoading ? "default" : "pointer", opacity: modelLoading ? 0.5 : 1 }}>Load</button>
                        }
                      </div>
                    ))}
                  </div>
                )}
                {federated.length > 0 && (
                  <div style={{ padding: "6px 14px" }}>
                    <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, letterSpacing: "0.1em", marginBottom: 4 }}>FEDERATED</div>
                    {federated.map(m => (
                      <div key={m.run} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "5px 0", borderBottom: `1px solid ${C.border}22` }}>
                        <div>
                          <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: m.is_loaded ? C.purple : C.text }}>{m.display_name}</span>
                          {m.metrics?.rel_acc && <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, marginLeft: 6 }}>{m.metrics.rel_acc}%</span>}
                        </div>
                        {m.is_loaded
                          ? <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.green }}>● loaded</span>
                          : <button onClick={() => { doLoadModel(m.run); }} disabled={modelLoading}
                              style={{ background: C.cyan + "18", border: `1px solid ${C.cyan}44`, color: C.cyan, fontFamily: "monospace", fontSize: "0.69rem", padding: "2px 7px", borderRadius: 3, cursor: modelLoading ? "default" : "pointer", opacity: modelLoading ? 0.5 : 1 }}>Load</button>
                        }
                      </div>
                    ))}
                  </div>
                )}
                  </>);
                })()}
                {gnnModels.length === 0 && !modelLoading && (
                  <div style={{ padding: "14px", fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, textAlign: "center" }}>
                    No model checkpoints found in data/experiments/
                  </div>
                )}
              </div>
            )}
          </div>
          {/* Graph scale control */}
          <div style={{ marginLeft: "auto", display: "flex", alignItems: "center", gap: 10, background: C.panel, border: `1px solid ${C.border}`, borderRadius: 5, padding: "4px 12px" }}>
            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.cyan, whiteSpace: "nowrap" }}>Scale</span>
              <input type="range" min={50} max={5000} step={50} value={graphLimit}
                onChange={e => setGraphLimit(+e.target.value)}
                onMouseUp={e => loadGraph(+e.target.value)}
                onTouchEnd={e => loadGraph(+e.target.value)}
                style={{ width: 140, accentColor: C.cyan, cursor: "pointer" }} />
              <span style={{ fontFamily: "'JetBrains Mono',monospace", fontSize: "0.69rem", color: C.cyan, minWidth: 36 }}>{graphLimit}</span>
            </div>
            <button onClick={() => loadGraph(graphLimit)} disabled={loadingGraph} className="tb-btn"
              style={{ background: C.cyan + "18", border: `1px solid ${C.cyan}44`, color: C.cyan, fontFamily: "monospace", fontSize: "0.69rem", padding: "3px 9px", borderRadius: 4, cursor: loadingGraph ? "default" : "pointer", opacity: loadingGraph ? 0.5 : 1 }}>
              {loadingGraph ? <Spinner /> : "↺"}
            </button>
          </div>
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 300px", gap: 8, alignItems: "stretch", height: "calc(100vh - 258px)", minHeight: 500 }}>
        {/* Canvas */}
        <Panel style={{ padding: 0, overflow: "hidden", position: "relative", height: "100%" }}>
          {zoom !== 1 && Math.round(zoom * 100) !== 100 && (
            <div style={{ position: "absolute", top: 10, right: 12, fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, zIndex: 10, background: C.panel + "cc", padding: "2px 8px", borderRadius: 3 }}>
              {Math.round(zoom * 100)}%
            </div>
          )}
          {focusMode && searchHits.size > 0 && (
            <div style={{ position: "absolute", top: 10, right: 60, fontFamily: "monospace", fontSize: "0.69rem", color: C.cyan, zIndex: 10, background: C.cyan + "18", border: `1px solid ${C.cyan}44`, padding: "2px 10px", borderRadius: 3 }}>
              ◎ {searchHits.size} / {nodes.length}
            </div>
          )}
          {predFocusMode !== "off" && predFocusNodes.size > 0 && (
            <div style={{ position: "absolute", top: 60, left: 12, fontFamily: "monospace", fontSize: "0.69rem", color: C.green, zIndex: 10, background: C.green + "18", border: `1px solid ${C.green}44`, padding: "3px 12px", borderRadius: 4, display: "flex", alignItems: "center", gap: 8 }}>
              <span>{predFocusMode === "full" ? "⬡ Full Focus" : "◐ Semi Focus"} — {predFocusNodes.size} nodes · {newEdges.length} predicted links</span>
              <button onClick={() => {
                  if (predFocusMode === "full" && focusSvgRef.current && zoomRef.current) {
                    const t = d3.zoomTransform(d3.select(focusSvgRef.current).node());
                    zoomRef.current.svg.call(zoomRef.current.zoom.transform, t);
                  }
                  setPredFocusMode("off");
                }}
                style={{ background: "none", border: "none", color: C.green, cursor: "pointer", fontFamily: "monospace", fontSize: "0.69rem", padding: "0 2px", opacity: 0.7 }}>✕</button>
            </div>
          )}
          {batchProgress?.running && (
            <div style={{ position: "absolute", top: predFocusMode !== "off" ? 90 : 60, left: 12, fontFamily: "monospace", fontSize: "0.69rem", color: C.yellow, zIndex: 10, background: C.yellow + "18", border: `1px solid ${C.yellow}44`, padding: "5px 14px", borderRadius: 4, display: "flex", alignItems: "center", gap: 10 }}>
              <span style={{ display: "inline-block", animation: "spin 1s linear infinite" }}>⟳</span>
              <span>Wave {batchProgress.wave || 1} · {batchProgress.done}/{batchProgress.total} nodes</span>
              <div style={{ width: 80, height: 4, background: C.border, borderRadius: 2, overflow: "hidden" }}>
                <div style={{ width: `${(batchProgress.done / batchProgress.total) * 100}%`, height: "100%", background: C.green, borderRadius: 2, transition: "width 0.3s" }} />
              </div>
            </div>
          )}
          <svg ref={svgRef} width="100%" height="100%" viewBox="0 0 900 800"
            preserveAspectRatio="xMidYMid slice"
            style={{ display: predFocusMode === "full" && predFocusNodes.size > 0 ? "none" : "block", background: "radial-gradient(ellipse at 40% 40%, #0f1a24 0%, #080c10 70%)", width: "100%", height: "100%" }} />

          {/* ── GNN Focus subgraph overlay (always mounted to preserve zoom) ── */}
          <svg ref={focusSvgRef} width="100%" height="100%" viewBox="0 0 900 800"
            preserveAspectRatio="xMidYMid slice"
            style={{ display: predFocusMode === "full" && predFocusNodes.size > 0 ? "block" : "none", background: "radial-gradient(ellipse at 50% 45%, #0c1520 0%, #060a0e 60%, #040608 100%)", width: "100%", height: "100%" }} />

          {/* ── Minimap ──────────────────────────────────────── */}
          <canvas ref={minimapRef} width={160} height={120}
            style={{ position: "absolute", bottom: 40, right: 12, width: 160, height: 120,
              background: C.panel + "dd", border: `1px solid ${C.border}`, borderRadius: 5,
              zIndex: 12, pointerEvents: "none" }} />

          {/* ── Context menu ─────────────────────────────────── */}
          {ctxMenu && (
            <div style={{ position: "absolute", left: ctxMenu.x, top: ctxMenu.y, zIndex: 30,
              background: C.panel, border: `1px solid ${C.border}`, borderRadius: 6,
              boxShadow: `0 4px 20px rgba(0,0,0,0.6)`, minWidth: 180, overflow: "hidden" }}
              onMouseLeave={() => setCtxMenu(null)}>
              <div style={{ padding: "7px 12px", borderBottom: `1px solid ${C.border}`, display: "flex", alignItems: "center", gap: 6 }}>
                <div style={{ width: 8, height: 8, borderRadius: "50%", background: NODE_STYLE[ctxMenu.node?.type]?.color || C.muted }} />
                <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.text, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                  {ctxMenu.node?.label?.slice(0, 22)}
                </span>
              </div>
              {[
                { label: "Expand neighbors", icon: "⊕", action: () => { expandNode(ctxMenu.node); setCtxMenu(null); } },
                { label: pinnedNodes.has(ctxMenu.node?.id) ? "Unpin node" : "Pin node", icon: "📌", action: () => togglePin(ctxMenu.node?.id) },
                { label: "Hide node", icon: "👁", action: () => hideNode(ctxMenu.node?.id) },
                { label: "Copy IOC value", icon: "📋", action: () => copyIOC(ctxMenu.node) },
                { label: "Select + neighbors", icon: "◎", action: () => {
                  const neighborIds = new Set([ctxMenu.node.id]);
                  edges.forEach(e => {
                    const s = e.source?.id || e.source;
                    const t = e.target?.id || e.target;
                    if (s === ctxMenu.node.id) neighborIds.add(t);
                    if (t === ctxMenu.node.id) neighborIds.add(s);
                  });
                  setMultiSelected(neighborIds);
                  setCtxMenu(null);
                }},
              ].map(item => (
                <div key={item.label} onClick={item.action}
                  style={{ padding: "7px 12px", cursor: "pointer", fontFamily: "monospace", fontSize: "0.69rem",
                    color: C.text, display: "flex", alignItems: "center", gap: 8, transition: "background 0.15s" }}
                  onMouseEnter={e => e.currentTarget.style.background = C.cyan + "15"}
                  onMouseLeave={e => e.currentTarget.style.background = "transparent"}>
                  <span style={{ fontSize: "0.69rem", width: 18, textAlign: "center" }}>{item.icon}</span>
                  {item.label}
                </div>
              ))}
            </div>
          )}

          {/* ── Hidden nodes banner ─────────────────────────── */}
          {hiddenNodes.size > 0 && (
            <div style={{ position: "absolute", bottom: 40, left: 12, zIndex: 12,
              background: C.panel + "ee", border: `1px solid ${C.orange}44`, borderRadius: 4,
              padding: "4px 10px", display: "flex", alignItems: "center", gap: 8 }}>
              <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.orange }}>
                {hiddenNodes.size} hidden
              </span>
              <button onClick={unhideAll}
                style={{ background: "none", border: `1px solid ${C.orange}44`, color: C.orange,
                  fontFamily: "monospace", fontSize: "0.69rem", padding: "2px 6px", borderRadius: 3,
                  cursor: "pointer" }}>
                Show all
              </button>
            </div>
          )}

          {/* ── Multi-select banner ─────────────────────────── */}
          {multiSelected.size > 0 && (
            <div style={{ position: "absolute", top: 40, left: 12, zIndex: 12,
              background: C.cyan + "18", border: `1px solid ${C.cyan}44`, borderRadius: 4,
              padding: "4px 10px", display: "flex", alignItems: "center", gap: 8 }}>
              <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.cyan }}>
                {multiSelected.size} selected
              </span>
              <button onClick={() => setMultiSelected(new Set())}
                style={{ background: "none", border: `1px solid ${C.cyan}44`, color: C.cyan,
                  fontFamily: "monospace", fontSize: "0.69rem", padding: "2px 6px", borderRadius: 3,
                  cursor: "pointer" }}>
                Clear
              </button>
              <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted }}>
                Shift+click · Alt+drag lasso
              </span>
            </div>
          )}

          {/* Node type legend */}
          <div style={{ position: "absolute", bottom: 10, left: 12, display: "flex", flexWrap: "wrap", gap: 5 }}>
            {Object.entries(NODE_STYLE).filter(([k]) => k === k.toLowerCase()).slice(0, 7).map(([type, s]) => (
              <div key={type} style={{ display: "flex", alignItems: "center", gap: 4, background: C.panel + "cc", padding: "2px 8px", borderRadius: 10, border: `1px solid ${s.color}33` }}>
                <div style={{ width: 6, height: 6, borderRadius: "50%", background: s.color }} />
                <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted }}>{type}</span>
              </div>
            ))}
          </div>
          {/* Relation colour legend — leave space for zoom badge top-right */}
          <div style={{ position: "absolute", top: 10, left: 12, right: 56, display: "flex", flexWrap: "wrap", gap: 5 }}>
            {[
              ...Object.entries(REL_COLOR),
              ...liveRelTypes
                .filter(r => !REL_COLOR[r])
                .map((r, i) => [r, ["#a0c4ff","#bde0fe","#caffbf","#ffd6a5","#ffc6ff"][i % 5]]),
            ].map(([rel, col]) => (
              <div key={rel} style={{ display: "flex", alignItems: "center", gap: 4, background: C.panel + "dd", padding: "3px 8px", borderRadius: 3, border: `1px solid ${col}33` }}>
                <div style={{ width: 16, height: 2, background: col, borderRadius: 1 }} />
                <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: col }}>{rel}</span>
              </div>
            ))}
          </div>
        </Panel>

        {/* Side panel */}
        <div style={{ display: "flex", flexDirection: "column", gap: 10, height: "100%", overflowY: "auto" }}>
          {selectedNode ? (
            <Panel glow={NODE_STYLE[selectedNode.type]?.color || C.cyan} style={{ padding: "14px 16px" }}>
              <SL>Selected Node</SL>
              <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 10 }}>
                <div style={{ width: 34, height: 34, borderRadius: "50%", background: (NODE_STYLE[selectedNode.type]?.color || C.muted) + "20", border: `2px solid ${NODE_STYLE[selectedNode.type]?.color || C.muted}`, display: "flex", alignItems: "center", justifyContent: "center", fontSize: "1rem", flexShrink: 0 }}>
                  {NODE_STYLE[selectedNode.type]?.icon || "○"}
                </div>
                <div style={{ overflow: "hidden" }}>
                  <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: NODE_STYLE[selectedNode.type]?.color || C.muted }}>{selectedNode.type}</div>
                  <div style={{ fontFamily: "'JetBrains Mono',monospace", fontSize: "0.69rem", color: C.text, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{selectedNode.label}</div>
                  {selectedNode.sources?.length > 0 && (
                    <div style={{ display: "flex", gap: 4, flexWrap: "wrap", marginTop: 4 }}>
                      {selectedNode.sources.map(s => (
                        <span key={s} style={{ fontFamily: "monospace", fontSize: "0.69rem", padding: "1px 6px", borderRadius: 3,
                          background: (SOURCE_COLORS[s] || C.cyan) + "18",
                          border: `1px solid ${(SOURCE_COLORS[s] || C.cyan)}44`,
                          color: SOURCE_COLORS[s] || C.cyan }}>{s}</span>
                      ))}
                    </div>
                  )}
                </div>
              </div>

              {/* KV Properties */}
              {(() => {
                const SKIP = new Set(["node_id","value","node_type","labels","sources","source"]);
                const kvs = Object.entries(selectedNode._raw || {})
                  .filter(([k, v]) => !SKIP.has(k) && v !== null && v !== undefined && v !== "" && v !== "None");
                if (!kvs.length) return null;
                return (
                  <div style={{ marginBottom: 10 }}>
                    <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, letterSpacing: "0.1em", marginBottom: 5 }}>PROPERTIES ({kvs.length})</div>
                    <div style={{ display: "flex", flexDirection: "column", gap: 2, maxHeight: 160, overflowY: "auto" }}>
                      {kvs.map(([k, v]) => (
                        <div key={k} style={{ display: "flex", gap: 6, padding: "3px 7px", borderRadius: 3, background: C.border + "18" }}>
                          <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.cyan, flexShrink: 0, minWidth: 90 }}>{k}</span>
                          <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.text, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{String(v)}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                );
              })()}

              <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, letterSpacing: "0.1em", marginBottom: 5 }}>EDGES ({nodeEdges.length})</div>
              <div style={{ display: "flex", flexDirection: "column", gap: 3, maxHeight: 150, overflowY: "auto" }}>
                {nodeEdges.map((e, i) => {
                  const s = e.source?.id || e.source;
                  const t = e.target?.id || e.target;
                  const isOut = s === selectedNode.id;
                  const otherId = isOut ? t : s;
                  const other = nodes.find(n => n.id === otherId);
                  return (
                    <div key={i} style={{ display: "flex", alignItems: "center", gap: 5, padding: "4px 7px", borderRadius: 4, background: e.isPredicted ? confColor(e.conf) + "0c" : C.border + "1a", border: e.isPredicted ? `1px solid ${confColor(e.conf)}28` : "none" }}>
                      <span style={{ color: isOut ? C.cyan : C.muted, fontSize: "0.69rem", flexShrink: 0 }}>{isOut ? "→" : "←"}</span>
                      <div style={{ width: 5, height: 5, borderRadius: "50%", background: NODE_STYLE[other?.type]?.color || C.muted, flexShrink: 0 }} />
                      <div style={{ flex: 1, overflow: "hidden" }}>
                        <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: REL_COLOR[e.relation] || C.muted }}>{e.relation}</div>
                        <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{other?.label || otherId}</div>
                      </div>
                      <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: confColor(e.conf), flexShrink: 0 }}>{e.conf}%</span>
                      {e.isPredicted && <span style={{ fontSize: "0.69rem", color: confColor(e.conf), flexShrink: 0 }}>GNN</span>}
                    </div>
                  );
                })}
              </div>

              <div style={{ display: "flex", gap: 6, marginTop: 10 }}>
                {apiOnline && (
                  <button onClick={() => expandNode(selectedNode)} className="tb-btn"
                    style={{ flex: 1, padding: "8px", background: C.cyan + "10", border: `1px solid ${C.cyan + "44"}`, color: C.cyan, fontFamily: "'JetBrains Mono',monospace", fontSize: "0.69rem", fontWeight: 600, letterSpacing: "0.05em", borderRadius: 5, cursor: "pointer", transition: "all 0.2s" }}>
                    ⊕ Expand
                  </button>
                )}
                <button onClick={runPrediction} disabled={predicting} className="predict-btn" style={{ flex: 2, padding: "8px", background: predicting ? "transparent" : C.green + "10", border: `1px solid ${predicting ? C.border : C.green + "55"}`, color: predicting ? C.muted : C.green, fontFamily: "'JetBrains Mono',monospace", fontSize: "0.69rem", fontWeight: 700, letterSpacing: "0.05em", borderRadius: 5, cursor: predicting ? "default" : "pointer", transition: "all 0.2s" }}>
                  {predicting ? "⟳  Running GNN inference…" : "⬡  Predict Links"}
                </button>
              </div>
              {predError && (
                <div style={{ marginTop: 8, padding: "6px 10px", borderRadius: 4, background: C.red + "12", border: `1px solid ${C.red}44`, fontFamily: "monospace", fontSize: "0.69rem", color: C.red, lineHeight: 1.5 }}>
                  ⚠ {predError}
                </div>
              )}
            </Panel>
          ) : multiSelected.size > 0 ? (
            /* ── Multi-select batch panel ───────────────────── */
            <Panel glow={C.cyan} style={{ padding: "14px 16px" }}>
              <SL>Batch Selection</SL>
              <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.cyan, marginBottom: 8 }}>
                {multiSelected.size} nodes selected
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 2, maxHeight: 200, overflowY: "auto", marginBottom: 10 }}>
                {[...multiSelected].map(id => {
                  const nd = nodes.find(n => n.id === id);
                  if (!nd) return null;
                  return (
                    <div key={id} style={{ display: "flex", alignItems: "center", gap: 6, padding: "3px 7px", borderRadius: 3, background: C.border + "18" }}>
                      <div style={{ width: 6, height: 6, borderRadius: "50%", background: NODE_STYLE[nd.type]?.color || C.muted, flexShrink: 0 }} />
                      <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: NODE_STYLE[nd.type]?.color || C.muted, flexShrink: 0, minWidth: 50 }}>{nd.type}</span>
                      <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.text, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{nd.label}</span>
                      <button onClick={() => setMultiSelected(prev => { const n = new Set(prev); n.delete(id); return n; })}
                        style={{ marginLeft: "auto", background: "none", border: "none", color: C.muted, cursor: "pointer", fontSize: "0.69rem", padding: "0 4px" }}>✕</button>
                    </div>
                  );
                })}
              </div>
              {/* Batch type summary */}
              <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, letterSpacing: "0.1em", marginBottom: 5 }}>TYPE BREAKDOWN</div>
              <div style={{ display: "flex", flexDirection: "column", gap: 3, marginBottom: 10 }}>
                {(() => {
                  const counts = {};
                  [...multiSelected].forEach(id => {
                    const nd = nodes.find(n => n.id === id);
                    if (nd) counts[nd.type] = (counts[nd.type] || 0) + 1;
                  });
                  return Object.entries(counts).sort((a, b) => b[1] - a[1]).map(([type, count]) => (
                    <div key={type} style={{ display: "flex", alignItems: "center", gap: 6 }}>
                      <div style={{ width: 6, height: 6, borderRadius: "50%", background: NODE_STYLE[type]?.color || C.muted }} />
                      <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: NODE_STYLE[type]?.color || C.muted, minWidth: 60 }}>{type}</span>
                      <div style={{ flex: 1, height: 4, background: C.border, borderRadius: 2, overflow: "hidden" }}>
                        <div style={{ width: `${(count / multiSelected.size) * 100}%`, height: "100%", background: NODE_STYLE[type]?.color || C.muted, borderRadius: 2 }} />
                      </div>
                      <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.text, minWidth: 20, textAlign: "right" }}>{count}</span>
                    </div>
                  ));
                })()}
              </div>
              {/* Batch edges between selected */}
              {(() => {
                const selSet = multiSelected;
                const internalEdges = edges.filter(e => {
                  const s = e.source?.id || e.source;
                  const t = e.target?.id || e.target;
                  return selSet.has(s) && selSet.has(t);
                });
                if (!internalEdges.length) return null;
                return (
                  <div>
                    <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, letterSpacing: "0.1em", marginBottom: 5 }}>INTERNAL EDGES ({internalEdges.length})</div>
                    <div style={{ display: "flex", flexDirection: "column", gap: 2, maxHeight: 120, overflowY: "auto" }}>
                      {internalEdges.slice(0, 20).map((e, i) => (
                        <div key={i} style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, padding: "2px 6px" }}>
                          <span style={{ color: REL_COLOR[e.relation] || C.muted }}>{e.relation}</span>
                          {" "}{e.conf}%
                        </div>
                      ))}
                    </div>
                  </div>
                );
              })()}
              <button onClick={() => runAutoWave()} disabled={batchProgress?.running}
                style={{ marginTop: 10, width: "100%", padding: "8px", background: batchProgress?.running ? C.green + "20" : C.green + "10", border: `1px solid ${C.green}55`, color: C.green,
                  fontFamily: "'JetBrains Mono',monospace", fontSize: "0.69rem", fontWeight: 700, letterSpacing: "0.05em", borderRadius: 5, cursor: batchProgress?.running ? "default" : "pointer" }}>
                {batchProgress?.running ? `⟳ Wave ${batchProgress.wave || 1} · ${batchProgress.done}/${batchProgress.total} nodes` : `⬡ Predict ${multiSelected.size} nodes`}
              </button>
              <button onClick={() => setMultiSelected(new Set())}
                style={{ marginTop: 6, width: "100%", padding: "7px", background: C.red + "10", border: `1px solid ${C.red}55`, color: C.red,
                  fontFamily: "monospace", fontSize: "0.69rem", borderRadius: 5, cursor: "pointer" }}>
                Clear Selection
              </button>
            </Panel>
          ) : (
            <Panel style={{ padding: "12px 14px", textAlign: "center" }}>
              <div style={{ color: C.muted, fontSize: "0.69rem", lineHeight: 1.5 }}>
                <div style={{ fontSize: "1.1rem", marginBottom: 4, opacity: 0.3 }}>⬡</div>
                Click any node to inspect connections<br />and run GNN link prediction
                {apiOnline && <div style={{ marginTop: 5, fontSize: "0.69rem", color: C.green }}>Right-click or use ⊕ Expand to load neighbors from {siteMode ? "the graph" : "Neo4j"}</div>}
                <div style={{ marginTop: 5, fontSize: "0.69rem", color: C.muted, opacity: 0.6 }}>
                  Shift+click to multi-select · Alt+drag to lasso<br />Right-click for context menu
                </div>
              </div>
            </Panel>
          )}

          {/* GNN predictions */}
          {newEdges.length > 0 && (
            <Panel glow={C.green} style={{ padding: "12px 14px" }}>
              <SL>Predicted Links</SL>
              <div style={{ maxHeight: 230, overflowY: "auto", paddingRight: 4 }}>
              {newEdges.map((e, i) => {
                const src = nodes.find(n => n.id === (e.source?.id || e.source));
                const tgt = nodes.find(n => n.id === (e.target?.id || e.target));
                return (
                  <div key={i} style={{ padding: "7px 9px", background: confColor(e.conf) + "0a", border: `1px solid ${confColor(e.conf)}22`, borderRadius: 5, marginBottom: 5 }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 5, flexWrap: "wrap", marginBottom: 3 }}>
                      <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted }}>{src?.label?.slice(0, 12) || e.source}</span>
                      <span style={{ color: REL_COLOR[e.relation] || C.green, fontFamily: "monospace", fontSize: "0.69rem", fontWeight: 700 }}>→ {e.relation}</span>
                      <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted }}>{tgt?.label?.slice(0, 12) || e.target}</span>
                      {e.engine && (
                        <span title={e.engine === "gnn" ? "Predicted by the GNN model" : "The model had no prediction; rule-based (schema + per-relation F1)"}
                          style={{ fontFamily: "monospace", fontSize: "0.6rem", padding: "0 5px", borderRadius: 3, border: `1px solid ${(e.engine === "gnn" ? C.purple : C.orange)}55`, color: e.engine === "gnn" ? C.purple : C.orange }}>
                          {e.engine === "gnn" ? `GNN${e.model ? " · " + e.model : ""}` : "rule-based"}
                        </span>
                      )}
                      <span style={{ marginLeft: "auto", fontFamily: "monospace", fontSize: "0.69rem", color: confColor(e.conf), fontWeight: 700 }}>{e.conf}%</span>
                    </div>
                    {e.reason && <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted }}>{e.reason}</div>}
                  </div>
                );
              })}
              </div>
            </Panel>
          )}

          {/* Live stats */}
          <Panel style={{ padding: "12px 14px" }}>
            <SL>Graph Stats</SL>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 7, marginBottom: 10 }}>
              {[
                { l: "Nodes",     v: nodes.length,                              c: C.cyan   },
                { l: "Edges",     v: edges.length,                              c: C.orange },
                { l: "GNN Links", v: newEdges.length,                           c: C.green  },
                { l: "Rel Types", v: new Set(edges.map(e => e.relation)).size,  c: C.purple },
              ].map(s => (
                <div key={s.l} style={{ background: s.c + "0a", border: `1px solid ${s.c}22`, borderRadius: 5, padding: "7px 9px", textAlign: "center" }}>
                  <div style={{ color: s.c, fontFamily: "monospace", fontSize: s.l === "GNN Links" && s.v === 0 ? "0.69rem" : "1rem", fontWeight: 700, opacity: s.l === "GNN Links" && s.v === 0 ? 0.5 : 1 }}>
                    {s.l === "GNN Links" && s.v === 0 ? "click node →" : s.v}
                  </div>
                  <div style={{ color: C.muted, fontSize: "0.69rem", fontFamily: "monospace" }}>{s.l}</div>
                </div>
              ))}
            </div>

            {/* ── Node type breakdown ──────────────────────────── */}
            <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, letterSpacing: "0.1em", marginBottom: 6 }}>NODE TYPES</div>
            {(() => {
              const counts = {};
              const visibleNodes = nodes.filter(n => !hiddenNodes.has(n.id));
              visibleNodes.forEach(n => { counts[n.type] = (counts[n.type] || 0) + 1; });
              const sorted = Object.entries(counts).sort((a, b) => b[1] - a[1]);
              const max = sorted[0]?.[1] || 1;
              return (
                <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                  {sorted.map(([type, count]) => {
                    const color = NODE_STYLE[type]?.color || C.muted;
                    return (
                      <div key={type} style={{ display: "flex", alignItems: "center", gap: 6 }}>
                        <div style={{ display: "flex", alignItems: "center", gap: 4, minWidth: 72 }}>
                          <span style={{ fontSize: "0.69rem" }}>{NODE_STYLE[type]?.icon || "○"}</span>
                          <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color }}>{type}</span>
                        </div>
                        <div style={{ flex: 1, height: 6, background: C.border + "44", borderRadius: 3, overflow: "hidden" }}>
                          <div style={{ width: `${(count / max) * 100}%`, height: "100%", background: `linear-gradient(90deg, ${color}66, ${color})`, borderRadius: 3, transition: "width 0.5s" }} />
                        </div>
                        <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.text, minWidth: 28, textAlign: "right" }}>{count}</span>
                      </div>
                    );
                  })}
                </div>
              );
            })()}

            {/* ── Relation type breakdown ──────────────────────── */}
            <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, letterSpacing: "0.1em", marginTop: 10, marginBottom: 6 }}>RELATION TYPES</div>
            {(() => {
              const counts = {};
              edges.forEach(e => { counts[e.relation] = (counts[e.relation] || 0) + 1; });
              const sorted = Object.entries(counts).sort((a, b) => b[1] - a[1]);
              const max = sorted[0]?.[1] || 1;
              return (
                <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                  {sorted.map(([rel, count]) => {
                    const color = REL_COLOR[rel] || C.muted;
                    return (
                      <div key={rel} style={{ display: "flex", alignItems: "center", gap: 6 }}>
                        <div style={{ width: 10, height: 2, background: color, borderRadius: 1, flexShrink: 0 }} />
                        <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color, minWidth: 74, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{rel}</span>
                        <div style={{ flex: 1, height: 4, background: C.border + "44", borderRadius: 2, overflow: "hidden" }}>
                          <div style={{ width: `${(count / max) * 100}%`, height: "100%", background: color + "88", borderRadius: 2, transition: "width 0.5s" }} />
                        </div>
                        <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.text, minWidth: 24, textAlign: "right" }}>{count}</span>
                      </div>
                    );
                  })}
                </div>
              );
            })()}
          </Panel>
        </div>
      </div>

    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// RELATION FINDER
// ─────────────────────────────────────────────────────────────────────────────
const NODE_TYPES = ["ipv4", "domain", "url", "filehash", "reporter"];
const NC = t => ({ ipv4: C.cyan, domain: "#ff4d6d", url: "#3a86ff", filehash: C.orange, reporter: C.green })[t] || C.muted;
const EX = [
  { st: "url",      sv: "hxxp://185.215.113.66/downld/remcos.bin", dt: "filehash", dv: "e99a18c428cb38d5f260853678922e03" },
  { st: "filehash", sv: "7c2b9f684e03f22b78e6ba985c3b2cb0",       dt: "domain",   dv: "emotet-c2.ru" },
  { st: "domain",   sv: "phishing-bank.net",                       dt: "ipv4",     dv: "45.33.32.156" },
  { st: "reporter", sv: "abuse.ch",                                dt: "url",      dv: "hxxps://trojan-dropper.tk/stage2" },
];

function ConfBar({ value, color, label, rank }) {
  const pct = Math.min(100, Math.max(0, value));
  return (
    <div style={{ marginBottom: 8 }}>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 3 }}>
        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          {rank === 0 && <span style={{ color: C.green, fontSize: "0.69rem" }}>★</span>}
          <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.text }}>{label}</span>
        </div>
        <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color, fontWeight: 700 }}>{pct.toFixed(1)}%</span>
      </div>
      <div style={{ height: 5, background: C.border, borderRadius: 3, overflow: "hidden" }}>
        <div style={{ width: pct + "%", height: "100%", borderRadius: 3, background: `linear-gradient(90deg,${color}99,${color})`, transition: "width 0.8s cubic-bezier(0.16,1,0.3,1)" }} />
      </div>
    </div>
  );
}

function RelationFinder({ apiOnline, siteMode = false }) {
  const [st, setSt] = useState("url"); const [sv, setSv] = useState("");
  const [dt, setDt] = useState("filehash"); const [dv, setDv] = useState("");
  const [loading, setLoading] = useState(false);
  const [result,  setResult]  = useState(null);
  const [error,   setError]   = useState("");
  const [history, setHistory] = useState([]);
  const [engineInfo, setEngineInfo] = useState(null); // { engine, display_name }

  // Check what inference engine is active
  useEffect(() => {
    if (!apiOnline) return;
    fetchModels().then(res => {
      if (res.loaded) {
        setEngineInfo({ engine: "gnn", display_name: res.loaded.display_name });
      } else {
        setEngineInfo({ engine: "schema", display_name: "Schema-based" });
      }
    }).catch(() => {});
  }, [apiOnline]);

  const iS = { width: "100%", background: "#0a0f14", border: `1px solid ${C.border}`, borderRadius: 5, color: C.text, fontFamily: "'JetBrains Mono',monospace", fontSize: "0.69rem", padding: "9px 11px", outline: "none" };
  const sS = c => ({ ...iS, border: `1px solid ${c}55`, color: c, cursor: "pointer" });

  const predict = async () => {
    if (!sv.trim() || !dv.trim()) { setError("Fill in both values."); return; }
    setLoading(true); setResult(null); setError("");
    try {
      if (!apiOnline) { setError("Backend offline — start the FastAPI server to use predictions."); setLoading(false); return; }
      const parsed = await predictRelation({ src_type: st, src_value: sv, dst_type: dt, dst_value: dv });
      setResult(parsed);
      setHistory(p => {
        const entry = { st, sv, dt, dv, top: parsed.predictions[0]?.relation, conf: parsed.predictions[0]?.confidence, ts: new Date().toLocaleTimeString() };
        const deduped = p.filter(h => !(h.st === st && h.sv === sv && h.dt === dt && h.dv === dv));
        return [entry, ...deduped].slice(0, 7);
      });
    } catch (e) { setError("Prediction failed — " + (e.message || "check connection")); }
    finally { setLoading(false); }
  };

  const top = result?.predictions?.[0];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      <div>
        <SL>AI Relation Finder</SL>
        <h2 style={{ margin: 0, fontSize: "1.25rem" }}>Predict CTI Relationships</h2>
        <p style={{ color: C.muted, fontSize: "0.8rem", marginTop: 5 }}>
          Enter two threat entities — the model predicts which canonical relation type connects them.
          {apiOnline ? ((result ? result.engine : engineInfo?.engine) === "gnn"
            ? <span style={{ color: C.purple }}> Using {result?.model || engineInfo?.display_name} (real GNN inference).</span>
            : engineInfo?.engine === "gnn"
              ? <span style={{ color: C.orange }}> {engineInfo.display_name} couldn't score this pair (an entity isn't in its graph), so this is the rule-based prediction.</span>
              : <span style={{ color: C.orange }}>{siteMode
                  ? " Using rule-based predictions (schema + per-relation F1)."
                  : " Using schema-based fallback — load a GNN model in Graph Explorer for real inference."}</span>
          ) : <span style={{ color: C.orange }}> Backend offline — start FastAPI server.</span>}
        </p>
      </div>
      <div style={{ display: "flex", gap: 7, flexWrap: "wrap", alignItems: "center" }}>
        <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, letterSpacing: "0.1em" }}>EXAMPLES:</span>
        {EX.map((ex, i) => (
          <button key={i} onClick={() => { setSt(ex.st); setSv(ex.sv); setDt(ex.dt); setDv(ex.dv); setResult(null); setError(""); }}
            style={{ background: C.border + "33", border: `1px solid ${C.border}`, color: C.muted, fontFamily: "monospace", fontSize: "0.69rem", padding: "4px 9px", borderRadius: 4, cursor: "pointer" }}
            onMouseEnter={e => { e.currentTarget.style.borderColor = C.cyan + "55"; e.currentTarget.style.color = C.text; }}
            onMouseLeave={e => { e.currentTarget.style.borderColor = C.border; e.currentTarget.style.color = C.muted; }}>
            <span style={{ color: NC(ex.st), fontWeight: 700 }}>{ex.st}</span> → <span style={{ color: NC(ex.dt), fontWeight: 700 }}>{ex.dt}</span>
          </button>
        ))}
      </div>
      <Panel glow={C.cyan}>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 24px 1fr", gap: 12, alignItems: "end" }}>
          <div>
            <div style={{ fontSize: "0.69rem", fontFamily: "monospace", color: C.cyan, marginBottom: 5, letterSpacing: "0.12em" }}>SOURCE ENTITY</div>
            <select value={st} onChange={e => setSt(e.target.value)} style={sS(NC(st))}>{NODE_TYPES.map(t => <option key={t} value={t}>{t}</option>)}</select>
            <input value={sv} onChange={e => setSv(e.target.value)} placeholder={`${st} value…`} className="rf-input" style={{ ...iS, marginTop: 7, borderColor: NC(st) + "44" }} onKeyDown={e => e.key === "Enter" && predict()} />
          </div>
          <div style={{ textAlign: "center", paddingBottom: 8, color: C.muted, fontSize: "1.1rem" }}>→</div>
          <div>
            <div style={{ fontSize: "0.69rem", fontFamily: "monospace", color: NC(dt), marginBottom: 5, letterSpacing: "0.12em" }}>TARGET ENTITY</div>
            <select value={dt} onChange={e => setDt(e.target.value)} style={sS(NC(dt))}>{NODE_TYPES.map(t => <option key={t} value={t}>{t}</option>)}</select>
            <input value={dv} onChange={e => setDv(e.target.value)} placeholder={`${dt} value…`} className="rf-input" style={{ ...iS, marginTop: 7, borderColor: NC(dt) + "44" }} onKeyDown={e => e.key === "Enter" && predict()} />
          </div>
        </div>
        {error && <div style={{ marginTop: 9, color: C.pink, fontFamily: "monospace", fontSize: "0.69rem" }}>⚠ {error}</div>}
        <button onClick={predict} disabled={loading} className="predict-btn" style={{ marginTop: 12, width: "100%", padding: "11px", background: loading ? "transparent" : C.cyan + "10", border: `1px solid ${loading ? C.border : C.cyan + "66"}`, color: loading ? C.muted : C.cyan, fontFamily: "'JetBrains Mono',monospace", fontSize: "0.8rem", fontWeight: 700, letterSpacing: "0.1em", borderRadius: 5, cursor: loading ? "default" : "pointer", transition: "all 0.2s" }}>
          {loading ? "⟳  ANALYZING…" : "◈  PREDICT RELATION"}
        </button>
      </Panel>

      {result && (
        <div>
          {top && (
            <div style={{ padding: "12px 18px", borderRadius: 6, background: (top.confidence > 80 ? C.green : C.cyan) + "0b", border: `1px solid ${(top.confidence > 80 ? C.green : C.cyan)}30`, display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 12 }}>
              <div>
                <div style={{ fontSize: "0.69rem", fontFamily: "monospace", color: C.muted, marginBottom: 2 }}>
                  PREDICTED RELATION
                  {result.engine && (
                    <span style={{ marginLeft: 8, padding: "0 5px", borderRadius: 3, border: `1px solid ${(result.engine === "gnn" ? C.purple : C.orange)}55`, color: result.engine === "gnn" ? C.purple : C.orange }}>
                      {result.engine === "gnn" ? `GNN${result.model ? " · " + result.model : ""}` : "RULE-BASED"}
                    </span>
                  )}
                </div>
                <div style={{ fontFamily: "'JetBrains Mono',monospace", fontSize: "1.4rem", fontWeight: 700, color: top.confidence > 80 ? C.green : C.cyan }}>{top.relation}</div>
              </div>
              <div style={{ textAlign: "right" }}>
                <div style={{ fontSize: "0.69rem", fontFamily: "monospace", color: C.muted, marginBottom: 2 }}>CONFIDENCE</div>
                <div style={{ fontFamily: "monospace", fontSize: "1.7rem", fontWeight: 700, color: top.confidence > 80 ? C.green : C.cyan }}>{top.confidence.toFixed(1)}%</div>
              </div>
            </div>
          )}
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <Panel><SL>Summary</SL><div style={{ color: C.text, fontSize: "0.8rem", lineHeight: 1.65 }}>{result.summary}</div></Panel>
              {result.threat_context && <Panel style={{ borderColor: C.pink + "30", background: C.pink + "04" }}><SL>Threat Context</SL><div style={{ color: C.text, fontSize: "0.69rem", lineHeight: 1.65 }}>{result.threat_context}</div></Panel>}
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <Panel><SL>Relation Scores</SL>{result.predictions.map((p, i) => <ConfBar key={p.relation} rank={i} label={p.relation} value={p.confidence} color={i === 0 ? (top.confidence > 80 ? C.green : C.cyan) : i === 1 ? C.orange : C.muted} />)}</Panel>
              <Panel><SL>Reasoning</SL>{result.predictions.slice(0, 3).map((p, i) => <div key={i} className="reasoning-card" style={{ padding: "6px 9px", background: C.border + "1a", borderRadius: 4, marginBottom: 4, fontSize: "0.69rem" }}><span style={{ color: i === 0 ? C.cyan : C.orange, fontFamily: "monospace", fontWeight: 700, marginRight: 6 }}>{p.relation}</span><span style={{ color: C.muted }}>{p.reasoning}</span></div>)}{result.model_note && <div style={{ marginTop: 8, padding: "7px 9px", background: C.purple + "0a", border: `1px solid ${C.purple}28`, borderRadius: 4 }}><span style={{ color: C.purple, fontFamily: "monospace", fontSize: "0.69rem", letterSpacing: "0.1em" }}>ML NOTE  </span><span style={{ color: C.muted, fontSize: "0.69rem" }}>{result.model_note}</span></div>}</Panel>
            </div>
          </div>
        </div>
      )}

      {history.length > 0 && (
        <Panel>
          <SL>History</SL>
          <table style={{ width: "100%", borderCollapse: "collapse", fontFamily: "monospace", fontSize: "0.69rem" }}>
            <thead><tr style={{ borderBottom: `1px solid ${C.border}` }}>{["Source", "Target", "Relation", "Conf", "Time"].map(h => <th key={h} style={{ color: C.muted, fontWeight: 400, padding: "5px 8px", textAlign: "left", fontSize: "0.69rem" }}>{h}</th>)}</tr></thead>
            <tbody>{history.map((h, i) => (
              <tr key={i} className="hist-row" style={{ borderBottom: `1px solid ${C.border}14`, cursor: "pointer" }} onClick={() => { setSt(h.st); setSv(h.sv); setDt(h.dt); setDv(h.dv); setResult(null); }}>
                <td style={{ padding: "6px 8px" }}><span style={{ color: NC(h.st), fontWeight: 700 }}>{h.st}</span> <span style={{ color: C.muted }}>{h.sv.slice(0, 14)}{h.sv.length > 14 ? "…" : ""}</span></td>
                <td style={{ padding: "6px 8px" }}><span style={{ color: NC(h.dt), fontWeight: 700 }}>{h.dt}</span> <span style={{ color: C.muted }}>{h.dv.slice(0, 14)}{h.dv.length > 14 ? "…" : ""}</span></td>
                <td style={{ padding: "6px 8px", color: C.cyan, fontWeight: 700 }}>{h.top}</td>
                <td style={{ padding: "6px 8px", color: h.conf > 80 ? C.green : C.cyan }}>{h.conf?.toFixed(1)}%</td>
                <td style={{ padding: "6px 8px", color: C.muted, fontSize: "0.69rem" }}>{h.ts}</td>
              </tr>
            ))}</tbody>
          </table>
        </Panel>
      )}
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// ML RESULTS
// ─────────────────────────────────────────────────────────────────────────────
function CustomTT({ active, payload, label }) {
  if (!active || !payload) return null;
  return (
    <div style={{ background: "#0d1117", border: `1px solid #1e2d3d`, padding: "8px 12px", borderRadius: 5 }}>
      <div style={{ color: C.cyan, fontFamily: "monospace", fontSize: "0.69rem", marginBottom: 4 }}>{label}</div>
      {payload.map((p, i) => <div key={i} style={{ color: p.color, fontFamily: "monospace", fontSize: "0.69rem" }}>{p.name}: <b>{Number(p.value).toFixed(1)}%</b></div>)}
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// SIGNIFICANCE SECTION (ANOVA tests for the ML Results page) — verdict edition
// ─────────────────────────────────────────────────────────────────────────────

// SVG violin chart with KDE built from raw values.
// groups: [{label, f1_values, mean_f1?, median_f1?, ...}]
function ViolinChart({ groups, valueRange = [0, 1], height = 200, getColor }) {
  const padL = 32, padR = 32, padT = 6;
  const groupCount = groups.length;
  if (groupCount === 0) return null;

  // Per-column viewBox width. For ≤4 groups we keep the original 70 (used by
  // Tier ANOVA & Client Fairness charts — unchanged). For >4 groups (the
  // 2-Way ANOVA chart with 6 violins) we use a wider 80 so multi-line labels
  // like "Cen / GraphSAGE" have breathing room between adjacent columns.
  const perCol = groupCount <= 4 ? 70 : 80;
  const W = Math.max(280, groupCount * perCol + padL + padR);

  // Font-size scaling: capped so widening perCol translates into real label
  // spacing instead of being absorbed by proportionally-bigger fonts. Without
  // the cap, fScale would grow with W and labels would re-fill the new width.
  const fScale = Math.min(1.25, W / 320);
  const fsAxis = 9 * fScale;
  const fsLabel = 10 * fScale;
  const fsN = 8 * fScale;

  // Wrap multi-word labels onto separate lines so adjacent violins don't collide.
  // The character budget per column depends on perCol AND label font size — both
  // change with groupCount, so the limit is computed rather than hardcoded.
  // Split delimiters are whitespace OR "·" (used by 2-Way ANOVA labels like
  // "C·GraphSAGE" which would otherwise stay on one line and overflow).
  const colCharLimit = Math.floor(perCol / (fsLabel * 0.6));
  const groupLabels = groups.map(g => {
    const text = String(g.label ?? "");
    // Explicit newlines always split — lets callers force a consistent
    // multi-line layout (e.g. "Cen\nR-GCN") even when individual lines are
    // short enough to fit on one row.
    if (text.includes("\n")) return text.split("\n").map(s => s.trim()).filter(Boolean);
    if (text.length <= colCharLimit) return [text];
    const words = text.split(/[\s·]+/).filter(Boolean);
    return words.length > 1 ? words : [text];
  });
  const maxLabelLines = Math.max(1, ...groupLabels.map(w => w.length));

  // Bottom padding scales with label size so larger fonts don't get clipped.
  const padB = 20 * fScale + maxLabelLines * fsLabel + fsN;
  const plotW = W - padL - padR;
  const plotH = height - padT - padB;
  const colW = plotW / groupCount;
  const halfMaxW = colW * 0.42;

  const [yMin, yMax] = valueRange;
  const yPx = (v) => padT + plotH * (1 - (v - yMin) / (yMax - yMin || 1));

  // KDE evaluation grid (40 points)
  const NPOINTS = 40;
  const evalPoints = Array.from({ length: NPOINTS }, (_, i) => yMin + (yMax - yMin) * i / (NPOINTS - 1));

  const silverman = (vals) => {
    const n = vals.length;
    if (n < 2) return (yMax - yMin) * 0.08;
    const mean = vals.reduce((a, b) => a + b, 0) / n;
    const variance = vals.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1);
    const std = Math.sqrt(Math.max(variance, 0));
    const sorted = [...vals].sort((a, b) => a - b);
    const iqr = sorted[Math.floor(0.75 * (n - 1))] - sorted[Math.floor(0.25 * (n - 1))];
    const sigma = std === 0 ? Math.max(iqr / 1.34, 0.01) : Math.min(std, iqr / 1.34 || std);
    return Math.max((yMax - yMin) * 0.025, 0.9 * sigma * Math.pow(n, -1 / 5));
  };

  const kde = (vals, h) => {
    const factor = 1 / (vals.length * h * Math.sqrt(2 * Math.PI));
    return evalPoints.map((x) => {
      let sum = 0;
      for (const v of vals) {
        const z = (x - v) / h;
        sum += Math.exp(-0.5 * z * z);
      }
      return sum * factor;
    });
  };

  // Compute densities + summary
  const groupData = groups.map((g) => {
    const vals = g.f1_values || [];
    if (vals.length < 1) return { ...g, density: [], maxDensity: 0, vals: [] };
    const h = silverman(vals);
    const density = kde(vals, h);
    const sorted = [...vals].sort((a, b) => a - b);
    return {
      ...g,
      vals,
      sorted,
      density,
      maxDensity: Math.max(...density),
      mean: vals.reduce((a, b) => a + b, 0) / vals.length,
      median: sorted[Math.floor(sorted.length / 2)],
      min: sorted[0],
      max: sorted[sorted.length - 1],
      q25: sorted[Math.floor(0.25 * (sorted.length - 1))],
      q75: sorted[Math.floor(0.75 * (sorted.length - 1))],
    };
  });

  const globalMaxDensity = Math.max(1e-9, ...groupData.map((g) => g.maxDensity));

  // Y-axis ticks
  const tickCount = 4;
  const ticks = Array.from({ length: tickCount + 1 }, (_, i) => yMin + (yMax - yMin) * i / tickCount);

  return (
    <svg viewBox={`0 0 ${W} ${height}`} style={{ width: "100%", height: "auto", display: "block", maxWidth: W, margin: "0 auto" }}>
      {/* Y-axis grid */}
      {ticks.map((t, i) => (
        <g key={i}>
          <line x1={padL} y1={yPx(t)} x2={W - padR} y2={yPx(t)} stroke={C.border} strokeDasharray="2 3" strokeWidth={0.5} />
          <text x={padL - 4} y={yPx(t) + 3} textAnchor="end" fill={C.muted} fontSize={fsAxis} fontFamily="JetBrains Mono,monospace">
            {t.toFixed(2)}
          </text>
        </g>
      ))}
      <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke={C.border} strokeWidth={0.8} />

      {/* Violins */}
      {groupData.map((g, i) => {
        if (!g.vals || g.vals.length === 0) return null;
        const cx = padL + colW * (i + 0.5);
        const color = getColor ? getColor(g, i) : C.cyan;
        const halfWidths = g.density.map((d) => (d / globalMaxDensity) * halfMaxW);

        let path = `M ${cx - halfWidths[0]} ${yPx(evalPoints[0])}`;
        for (let j = 1; j < evalPoints.length; j++) {
          path += ` L ${cx - halfWidths[j]} ${yPx(evalPoints[j])}`;
        }
        for (let j = evalPoints.length - 1; j >= 0; j--) {
          path += ` L ${cx + halfWidths[j]} ${yPx(evalPoints[j])}`;
        }
        path += " Z";

        return (
          <g key={i}>
            {/* Whisker line */}
            <line x1={cx} y1={yPx(g.min)} x2={cx} y2={yPx(g.max)} stroke={color} strokeWidth={0.8} opacity={0.6} />
            {/* Whisker caps */}
            <line x1={cx - 5} y1={yPx(g.min)} x2={cx + 5} y2={yPx(g.min)} stroke={color} strokeWidth={1} />
            <line x1={cx - 5} y1={yPx(g.max)} x2={cx + 5} y2={yPx(g.max)} stroke={color} strokeWidth={1} />
            {/* Violin shape */}
            <path d={path} fill={color + "40"} stroke={color} strokeWidth={1.2} />
            {/* Median line (white, prominent) */}
            <line x1={cx - 8} y1={yPx(g.median)} x2={cx + 8} y2={yPx(g.median)} stroke="#fff" strokeWidth={1.8} />
            {/* Mean dot */}
            <circle cx={cx} cy={yPx(g.mean)} r={2} fill={color} stroke="#fff" strokeWidth={0.8} />
            {/* Group label — one word per line so long names don't overlap */}
            {groupLabels[i].map((word, k) => (
              <text key={`lbl-${k}`} x={cx} y={padT + plotH + 13 * fScale + k * fsLabel} textAnchor="middle" fill={color} fontSize={fsLabel} fontFamily="JetBrains Mono,monospace" fontWeight={500}>
                {word}
              </text>
            ))}
            <text x={cx} y={padT + plotH + 13 * fScale + maxLabelLines * fsLabel} textAnchor="middle" fill={C.muted} fontSize={fsN} fontFamily="JetBrains Mono,monospace">
              n={g.vals.length}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function VerdictRow({ label, verdict, color, sub }) {
  return (
    <div style={{
      display: "flex", justifyContent: "space-between", alignItems: "baseline",
      padding: "10px 0", borderBottom: `1px solid ${C.border}33`,
      fontFamily: "'JetBrains Mono', monospace",
    }}>
      <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
        <span style={{ color: C.muted, fontSize: "0.85rem" }}>{label}</span>
        {sub && <span style={{ color: C.muted, fontSize: "0.65rem", opacity: 0.7 }}>{sub}</span>}
      </div>
      <span style={{ color, fontSize: "0.85rem", fontWeight: 600 }}>{verdict}</span>
    </div>
  );
}

function VerdictCard({ index, title, subtitle, children, footnote }) {
  return (
    <Panel style={{ display: "flex", flexDirection: "column", padding: "12px 14px" }}>
      <div style={{ fontSize: "0.65rem", color: C.muted, fontFamily: "'JetBrains Mono', monospace", letterSpacing: "0.18em", textTransform: "uppercase", marginBottom: 2 }}>
        {index} · {title}
      </div>
      <div style={{ fontSize: "0.85rem", color: C.text, fontFamily: "'JetBrains Mono', monospace", marginBottom: 8 }}>
        {subtitle}
      </div>
      <div>{children}</div>
      {footnote && (
        <div style={{ marginTop: 10, fontSize: "0.68rem", color: C.muted, fontFamily: "'JetBrains Mono', monospace", fontStyle: "italic", lineHeight: 1.5 }}>
          {footnote}
        </div>
      )}
    </Panel>
  );
}

// ── Significance helpers ────────────────────────────────────────────────────

const _fmtP = p => p == null ? "—" : p === 0 ? "<1e-300" : p < 0.001 ? p.toExponential(1) : p.toFixed(4);
const _signifColor = s => s === "ns" ? C.muted : s === "*" ? C.yellow : s === "**" ? C.orange : C.green;

// Compact F / p / η² / signif strip with optional interpretation footnote.
function StatsLine({ label, F, p, eta, etaLabel = "η²", effect, signif, df_between, df_residual, interpretation, compact }) {
  return (
    <div style={{
      fontFamily: "'JetBrains Mono',monospace",
      fontSize: compact ? "0.65rem" : "0.7rem",
      color: C.text,
      padding: compact ? "2px 0" : "8px 0",
      borderTop: compact ? "none" : `1px solid ${C.border}33`,
      marginTop: compact ? 0 : 8,
    }}>
      <div style={{ display: "flex", flexWrap: "wrap", gap: compact ? 10 : 14, alignItems: "baseline" }}>
        {label && <span style={{ color: C.muted, fontWeight: 600 }}>{label}</span>}
        <span><span style={{ color: C.muted }}>F=</span>{F == null ? "—" : Number(F).toFixed(2)}{df_between != null && df_residual != null ? <span style={{ color: C.muted }}> ({df_between},{df_residual})</span> : null}</span>
        <span><span style={{ color: C.muted }}>p=</span>{_fmtP(p)} <span style={{ color: _signifColor(signif), fontWeight: 700 }}>{signif}</span></span>
        <span><span style={{ color: C.muted }}>{etaLabel}=</span>{eta == null ? "—" : Number(eta).toFixed(3)}{effect ? <span style={{ color: C.muted }}> ({effect})</span> : null}</span>
      </div>
      {interpretation && (
        <div style={{ color: C.muted, fontStyle: "italic", marginTop: 4, fontSize: "0.65rem" }}>{interpretation}</div>
      )}
    </div>
  );
}

// Tukey HSD pairwise table.
function TukeyTable({ rows, labelMap = {} }) {
  if (!rows || rows.length === 0) return null;
  return (
    <div style={{ marginTop: 10 }}>
      <div style={{ fontSize: "0.58rem", color: C.muted, fontFamily: "'JetBrains Mono',monospace", letterSpacing: "0.08em", textTransform: "uppercase", marginBottom: 4 }}>
        Tukey HSD pairwise
      </div>
      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.65rem", fontFamily: "'JetBrains Mono',monospace" }}>
        <thead>
          <tr style={{ borderBottom: `1px solid ${C.border}`, color: C.muted }}>
            <th style={{ textAlign: "left",  padding: "4px 6px" }}>pair</th>
            <th style={{ textAlign: "right", padding: "4px 6px" }}>Δ mean</th>
            <th style={{ textAlign: "right", padding: "4px 6px" }}>p-adj</th>
            <th style={{ textAlign: "right", padding: "4px 6px" }}>signif</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} style={{ borderBottom: `1px solid ${C.border}33`, color: C.text }}>
              <td style={{ padding: "4px 6px" }}>{(labelMap[r.group_a] || r.group_a)} ↔ {(labelMap[r.group_b] || r.group_b)}</td>
              <td style={{ padding: "4px 6px", textAlign: "right" }}>{r.mean_diff >= 0 ? "+" : ""}{Number(r.mean_diff).toFixed(3)}</td>
              <td style={{ padding: "4px 6px", textAlign: "right" }}>{_fmtP(r.p_adj)}</td>
              <td style={{ padding: "4px 6px", textAlign: "right", color: _signifColor(r.signif), fontWeight: 700 }}>{r.signif}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// Interaction plot: x = architecture, y = mean F1, two lines (paradigm).
// Parallel lines = no interaction; diverging/crossing = interaction effect.
// Error bars = ±1 SE (std / √n) — shows uncertainty of the mean, which is
// what two-way ANOVA actually tests. SD would show within-group spread, a
// different question, and would balloon the y-axis.
function InteractionPlot({ cellMeans, height = 170 }) {
  if (!cellMeans || cellMeans.length === 0) return null;
  const padL = 40, padR = 14, padT = 18, padB = 26;
  // viewBox W = 700 gives a more horizontal aspect (~4.1:1) than the old 480
  // (~2.8:1). Combined with the full-width SVG below (no maxWidth cap), the
  // plot spreads across the wide Card 2 without ballooning vertically — at a
  // typical ~792px content area the rendered height stays around 192px,
  // close to the original 170 instead of jumping to ~290.
  const W = 700;

  // Architecture order — stable across paradigms for clean visual comparison.
  const archOrder = ["R-GCN", "GraphSAGE", "GAT"];
  const archs = archOrder.filter(a => cellMeans.some(c => c.architecture === a));
  const paradigms = [
    { name: "Centralized", color: C.green },
    { name: "Federated",   color: C.purple },
  ].filter(p => cellMeans.some(c => c.paradigm === p.name));

  // SE per cell — tighter than SD, scales the plot to the meaningful range.
  const cellByPA = {};
  cellMeans.forEach(c => {
    const se = c.std_f1 && c.n ? c.std_f1 / Math.sqrt(c.n) : 0;
    cellByPA[`${c.paradigm}|${c.architecture}`] = { ...c, se };
  });

  const allVals = Object.values(cellByPA).flatMap(c => [c.mean_f1 - c.se, c.mean_f1 + c.se]);
  const dataMin = Math.min(...allVals);
  const dataMax = Math.max(...allVals);
  const pad = Math.max(0.02, (dataMax - dataMin) * 0.2);
  const yMin = Math.max(0, dataMin - pad);
  const yMax = Math.min(1, dataMax + pad);

  const plotW = W - padL - padR;
  const plotH = height - padT - padB;
  const xPos = i => padL + plotW * (i + 0.5) / archs.length;
  const yPos = v => padT + plotH * (1 - (v - yMin) / (yMax - yMin || 1));
  const ticks = Array.from({ length: 5 }, (_, i) => yMin + (yMax - yMin) * i / 4);

  return (
    <svg viewBox={`0 0 ${W} ${height}`} style={{ width: "100%", height: "auto", display: "block" }}>
      {/* Y grid + ticks */}
      {ticks.map((t, i) => (
        <g key={i}>
          <line x1={padL} y1={yPos(t)} x2={W - padR} y2={yPos(t)} stroke={C.border} strokeDasharray="2 3" strokeWidth={0.5} />
          <text x={padL - 4} y={yPos(t) + 3} textAnchor="end" fill={C.muted} fontSize={9} fontFamily="'JetBrains Mono',monospace">{t.toFixed(2)}</text>
        </g>
      ))}
      <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke={C.border} strokeWidth={0.8} />

      {/* Lines + dots + SE bars per paradigm */}
      {paradigms.map(({ name, color }) => {
        const pts = archs.map((arch, i) => {
          const c = cellByPA[`${name}|${arch}`];
          if (!c) return null;
          return { x: xPos(i), y: yPos(c.mean_f1), mean: c.mean_f1, se: c.se };
        }).filter(Boolean);
        const path = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${p.x} ${p.y}`).join(" ");
        return (
          <g key={name}>
            <path d={path} fill="none" stroke={color} strokeWidth={2} />
            {pts.map((p, i) => (
              <g key={i}>
                <line x1={p.x} y1={yPos(p.mean - p.se)} x2={p.x} y2={yPos(p.mean + p.se)} stroke={color} strokeWidth={1} opacity={0.55} />
                <line x1={p.x - 4} y1={yPos(p.mean - p.se)} x2={p.x + 4} y2={yPos(p.mean - p.se)} stroke={color} strokeWidth={1} opacity={0.55} />
                <line x1={p.x - 4} y1={yPos(p.mean + p.se)} x2={p.x + 4} y2={yPos(p.mean + p.se)} stroke={color} strokeWidth={1} opacity={0.55} />
                <circle cx={p.x} cy={p.y} r={3} fill={color} stroke="#fff" strokeWidth={0.8} />
              </g>
            ))}
          </g>
        );
      })}

      {/* X-axis labels */}
      {archs.map((arch, i) => (
        <text key={i} x={xPos(i)} y={padT + plotH + 14} textAnchor="middle" fill={C.text} fontSize={10} fontFamily="'JetBrains Mono',monospace">{arch}</text>
      ))}

      {/* Y-axis label */}
      <text x={10} y={padT + plotH / 2} textAnchor="middle" fill={C.muted} fontSize={9} fontFamily="'JetBrains Mono',monospace" transform={`rotate(-90 10 ${padT + plotH / 2})`}>F1 (±1 SE)</text>

      {/* Legend */}
      <g transform={`translate(${padL}, 8)`}>
        {paradigms.map(({ name, color }, i) => (
          <g key={name} transform={`translate(${i * 90}, 0)`}>
            <line x1={0} y1={0} x2={12} y2={0} stroke={color} strokeWidth={1.5} />
            <circle cx={6} cy={0} r={2.5} fill={color} />
            <text x={17} y={3} fill={color} fontSize={9} fontFamily="'JetBrains Mono',monospace" fontWeight={600}>{name}</text>
          </g>
        ))}
      </g>
    </svg>
  );
}


function SignificanceSection({ MULTICLASS_RESULTS }) {
  const [anova, setAnova] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetchResultsAnova()
      .then(setAnova)
      .catch(e => setError(String(e)));
  }, []);

  if (error) return (
    <Panel style={{ marginTop: 12 }}>
      <SL>Significance</SL>
      <div style={{ color: C.red, fontFamily: "monospace", fontSize: "0.8rem", padding: "12px 0" }}>ANOVA endpoint error: {error}</div>
    </Panel>
  );
  if (!anova) return (
    <Panel style={{ marginTop: 12 }}>
      <SL>Significance</SL>
      <div style={{ color: C.muted, fontFamily: "monospace", fontSize: "0.8rem", padding: "20px 0", textAlign: "center" }}>
        <Spinner /> Computing ANOVA…
      </div>
    </Panel>
  );

  const tier = anova.tier_anova || {};
  const two  = anova.two_way_anova || {};
  const fair = anova.client_fairness_anova || {};

  // Color palettes used for the violin charts
  const tierColor = { "Baseline": C.cyan, "Deep Learning": C.pink, "Centralized GNN": C.green, "Federated GNN": C.purple };
  const archColor = { "R-GCN": C.cyan, "GraphSAGE": C.green, "GAT": C.orange };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10, marginTop: 10, maxWidth: 820, marginLeft: "auto", marginRight: "auto", width: "100%" }}>

      {/* ── Three verdict cards. Layout (wide → narrow):
            • ≥760px: row 1 = [Test 1] [Test 3], row 2 = [Test 2 full-width].
              Test 2 spans full width because the interaction plot needs the
              horizontal room to be readable; on row 1 cards 1 and 3 split
              the row 50/50.
            • <760px: all three stack into a single column.
            Cap is 2 cols max — the calc(50% - gap/2) lower bound prevents
            auto-fit from spawning a 3rd empty column on very wide screens
            and keeps Test 2's full-width span clean. ── */}
      <div style={{
        display: "grid",
        gridTemplateColumns: "repeat(auto-fit, minmax(max(360px, calc(50% - 5px)), 1fr))",
        gap: 10,
      }}>

        {/* Test 1: Tier ANOVA (pairwise) */}
        <VerdictCard
          index="1"
          title="Tier ANOVA"
          subtitle="Per Tier Pair"
        >
          {/* Violin: per-tier F1 distribution */}
          {(tier.groups || []).some(g => Array.isArray(g.f1_values) && g.f1_values.length > 0) && (
            <div>
              <div style={{ fontSize: "0.58rem", color: C.muted, fontFamily: "'JetBrains Mono',monospace", letterSpacing: "0.08em", textTransform: "uppercase", marginBottom: 2 }}>
                F1 distribution per tier
              </div>
              <ViolinChart
                groups={tier.groups}
                valueRange={[0, 1]}
                height={170}
                getColor={(g) => tierColor[g.label] || C.cyan}
              />
            </div>
          )}
          {tier.status === "ok" && (
            <StatsLine
              F={tier.F} p={tier.p_value} eta={tier.eta_squared}
              effect={tier.effect_size} signif={tier.signif}
              df_between={tier.df_between} df_residual={tier.df_residual}
              interpretation={tier.interpretation}
            />
          )}
          {tier.status === "ok" && <TukeyTable rows={tier.tukey_hsd} />}
        </VerdictCard>

        {/* Test 3: Client Fairness — rendered before Test 2 in DOM so the
            grid auto-flow places Tests 1 and 3 side-by-side on row 1, leaving
            Test 2 (which spans both columns) on its own row 2. The visible
            "index" labels still read 1 / 2 / 3 in numerical order. */}
        <VerdictCard
          index="3"
          title="Client Fairness"
          subtitle="Per Federated Run"
        >
          {/* Violin: per-client F1 aggregated across all federated runs */}
          {(fair.aggregate_per_client || []).some(c => Array.isArray(c.f1_values) && c.f1_values.length > 0) && (
            <div>
              <div style={{ fontSize: "0.58rem", color: C.muted, fontFamily: "'JetBrains Mono',monospace", letterSpacing: "0.08em", textTransform: "uppercase", marginBottom: 2 }}>
                F1 distribution per client (aggregated across all federated runs)
              </div>
              <ViolinChart
                groups={fair.aggregate_per_client || []}
                valueRange={[0, 1]}
                height={170}
                getColor={(_, i) => [C.cyan, C.green, C.purple, C.orange][i % 4]}
              />
            </div>
          )}
          {fair.interpretation && (
            <div style={{ fontFamily: "'JetBrains Mono',monospace", fontSize: "0.7rem", color: C.text, padding: "8px 0", borderTop: `1px solid ${C.border}33`, marginTop: 8, fontStyle: "italic" }}>
              {fair.interpretation}
            </div>
          )}
          {fair.runs && fair.runs.length > 0 && (
            <div style={{ marginTop: 6 }}>
              <div style={{ fontSize: "0.58rem", color: C.muted, fontFamily: "'JetBrains Mono',monospace", letterSpacing: "0.08em", textTransform: "uppercase", marginBottom: 4 }}>
                Per-run one-way ANOVA (factor = client_id)
              </div>
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.65rem", fontFamily: "'JetBrains Mono',monospace" }}>
                <thead>
                  <tr style={{ borderBottom: `1px solid ${C.border}`, color: C.muted }}>
                    <th style={{ textAlign: "left",  padding: "4px 6px" }}>run</th>
                    <th style={{ textAlign: "right", padding: "4px 6px" }}>F</th>
                    <th style={{ textAlign: "right", padding: "4px 6px" }}>p</th>
                    <th style={{ textAlign: "right", padding: "4px 6px" }}>η²</th>
                  </tr>
                </thead>
                <tbody>
                  {fair.runs.map((r, i) => (
                    <tr key={i} style={{ borderBottom: `1px solid ${C.border}33`, color: C.text }}>
                      <td style={{ padding: "4px 6px" }}>{r.architecture} <span style={{ color: C.muted }}>{r.strategy}</span></td>
                      <td style={{ padding: "4px 6px", textAlign: "right" }}>{r.F == null ? "—" : Number(r.F).toFixed(2)}</td>
                      <td style={{ padding: "4px 6px", textAlign: "right" }}>{_fmtP(r.p_value)} <span style={{ color: _signifColor(r.signif), fontWeight: 700 }}>{r.signif}</span></td>
                      <td style={{ padding: "4px 6px", textAlign: "right" }}>{Number(r.eta_squared).toFixed(3)} <span style={{ color: C.muted }}>({r.effect_size})</span></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </VerdictCard>

        {/* Test 2: Two-way ANOVA — full-width row with an interaction plot
            (the canonical chart for two-way ANOVA: parallel lines = no
            interaction, diverging lines = interaction effect). The three
            effect rows below report each F / p / partial η². */}
        <div style={{ gridColumn: "1 / -1" }}>
          <VerdictCard
            index="2"
            title="Two-Way ANOVA"
            subtitle="Paradigm × Architecture"
            footnote="Parallel lines = no interaction. Error bars = ±1 SE."
          >
            {two.status === "ok" && (
              <>
                <div style={{ fontSize: "0.58rem", color: C.muted, fontFamily: "'JetBrains Mono',monospace", letterSpacing: "0.08em", textTransform: "uppercase", marginBottom: 2 }}>
                  Interaction plot · paradigm × architecture
                </div>
                <InteractionPlot cellMeans={two.cell_means || []} />

                {/* Three effect rows in a tight group under a single border */}
                <div style={{ borderTop: `1px solid ${C.border}33`, marginTop: 8, paddingTop: 6 }}>
                  {["C(paradigm)", "C(architecture)", "C(paradigm):C(architecture)"].map(term => {
                    const eff = (two.effects || {})[term];
                    if (!eff) return null;
                    return (
                      <StatsLine
                        key={term}
                        label={eff.label}
                        F={eff.F} p={eff.p_value} eta={eff.partial_eta_squared}
                        etaLabel="partial η²" effect={eff.effect_size} signif={eff.signif}
                        df_between={eff.df} df_residual={eff.df_residual}
                        compact
                      />
                    );
                  })}
                </div>

                {two.interpretation && (
                  <div style={{ fontFamily: "'JetBrains Mono',monospace", fontSize: "0.65rem", color: C.muted, fontStyle: "italic", marginTop: 6 }}>
                    {two.interpretation}
                  </div>
                )}
              </>
            )}
          </VerdictCard>
        </div>

      </div>

    </div>
  );
}

function MLResults({ liveStats, pipelineStats }) {
  const { allModels, relationF1, relationF1Models, kappaLookup, confusionMatrices, summaryStats, pendingModels } = useMLResults();
  // Article-mode (light) variants of Panel and SL — active when EDA_LIGHT is true.
  // Only used inside the Training tab. Fall back to original <Panel>/<SL> when EDA_LIGHT is false.
  const LPanel = ({ children, style = {}, glow, className }) => EDA_LIGHT
    ? <div className={className} style={{ background: EC.panel, border: `1px solid ${glow ? glow + "55" : EC.border}`, borderRadius: 8, padding: "16px 20px", ...style }}>{children}</div>
    : <Panel className={className} style={style} glow={glow}>{children}</Panel>;
  const LSL = ({ children }) => EDA_LIGHT
    ? <div style={{ fontFamily: "'JetBrains Mono',monospace", fontSize: "0.69rem", color: EC.muted, letterSpacing: "0.18em", textTransform: "uppercase", marginBottom: 8, fontWeight: 700 }}>// {children}</div>
    : <SL>{children}</SL>;
  const [tab, setTab] = useState("all");
  const [groupFilter, setGroupFilter] = useState("ALL");
  const [radarMode, setRadarMode] = useState("top3");
  const [activeRadarModel, setActiveRadarModel] = useState(null); // null = show all
  const [excludeLR, setExcludeLR] = useState(false);
  const [cmModel, setCmModel] = useState(null);
  const [cmGroupFilter, setCmGroupFilter] = useState("all");
  const [mlSubSection, setMlSubSection] = useState("overview");
  const [cmpView, setCmpView] = useState("compact"); // "compact" | "full" — comparison table density
  const tabs = [["all", "All"], ["accuracy", "Accuracy"], ["macroF1", "Macro F1"], ["precision", "Macro P"], ["recall", "Macro R"], ["weightedF1", "W-F1"], ["kappa", "Kappa"], ["mcc", "MCC"]];
  const mlSubSections = [
    ["overview",    "Overview"],
    ["per_relation","Per-Relation F1"],
    ["confusion",   "Confusion Matrices"],
    ["comparison",  "Comparison Table"],
    ["significance","Significance"],
    ["training",    "Training"],
  ];
  const bColor = d => d.accuracy === null ? C.border : (GROUP_COLOR[d.group] || C.muted);

  // Merge live API data + pending placeholder slots for GNN/Federated
  const MULTICLASS_RESULTS = useMemo(() => {
    const liveNames = allModels.map(m => m.model);
    // Use prefix matching: "Fed R-GCN" matches "Fed R-GCN (FedAvg)"
    const pendingSlots = PENDING_MODELS.filter(p =>
      !liveNames.some(n => n === p.model || n.startsWith(p.model + " "))
    );
    return [...allModels, ...pendingSlots];
  }, [allModels]);

  const filteredResults = groupFilter === "ALL" ? MULTICLASS_RESULTS : MULTICLASS_RESULTS.filter(d => d.group === groupFilter);
  const chartResults = filteredResults.filter(d => d.accuracy !== null && (!excludeLR || d.model !== "Logistic Regression"));

  // Dynamic radar: multiple modes.
  // In "group" mode we keep group colors (one model per group, group semantics matter).
  // In "top3" and "all" modes, use a per-model palette so same-group models are distinguishable.
  const radarEntries = useMemo(() => {
    const groupColorMap = { baseline: C.cyan, deep: C.pink, gnn: C.green, federated: C.purple };
    const perModelPalette = [
      C.cyan, C.pink, C.green, C.purple, C.orange, C.yellow,
      "#3a86ff", "#ff4d6d", "#06d6a0", "#c77dff", "#ffd6a5", "#caffbf",
    ];
    // Stable per-model color map keyed by model name (order = order in MULTICLASS_RESULTS).
    const stableNames = MULTICLASS_RESULTS.filter(d => d.accuracy !== null).map(d => d.model);
    const modelColor = {};
    stableNames.forEach((name, i) => { modelColor[name] = perModelPalette[i % perModelPalette.length]; });

    const withData = MULTICLASS_RESULTS.filter(d => d.accuracy !== null && (groupFilter === "ALL" || d.group === groupFilter) && (!excludeLR || d.model !== "Logistic Regression"));

    if (radarMode === "group") {
      const groups = ["baseline", "deep", "gnn", "federated"];
      const entries = [];
      const sortKey = tab === "macroF1" ? "macroF1" : tab === "precision" ? "precision" : tab === "recall" ? "recall" : tab === "weightedF1" ? "weightedF1" : tab === "kappa" ? "kappa" : tab === "mcc" ? "mcc" : "accuracy";
      for (const g of groups) {
        const candidates = withData.filter(d => d.group === g);
        if (!candidates.length) continue;
        const best = candidates.reduce((a, b) => (a[sortKey] || 0) >= (b[sortKey] || 0) ? a : b);
        entries.push({ key: best.model, group: g, color: groupColorMap[g], data: best });
      }
      return entries;
    } else if (radarMode === "all") {
      return withData.map(d => ({
        key: d.model, group: d.group, color: modelColor[d.model] || C.muted, data: d,
      }));
    } else {
      const sortKey = tab === "macroF1" ? "macroF1" : tab === "precision" ? "precision" : tab === "recall" ? "recall" : tab === "weightedF1" ? "weightedF1" : tab === "kappa" ? "kappa" : tab === "mcc" ? "mcc" : "accuracy";
      return withData
        .sort((a, b) => (b[sortKey] || 0) - (a[sortKey] || 0))
        .slice(0, 3)
        .map(d => ({
          key: d.model, group: d.group, color: modelColor[d.model] || C.muted, data: d,
        }));
    }
  }, [radarMode, tab, groupFilter, excludeLR, MULTICLASS_RESULTS]);

  // Reset active-model selection if it's no longer in the visible entries (mode/tab/filter changed).
  useEffect(() => {
    if (activeRadarModel && !radarEntries.some(e => e.key === activeRadarModel)) {
      setActiveRadarModel(null);
    }
  }, [radarEntries, activeRadarModel]);

  // ── Radar: Relation Type vs Type Pair (dual polygon per model) ──
  const radarMetrics = useMemo(() => [
    ["Accuracy",  d => d.accuracy,    d => d.typePairAcc],
    ["Macro F1",  d => d.macroF1,     d => d.typePairMacroF1],
    ["Macro P",   d => d.precision,   d => d.typePairPrecision],
    ["Macro R",   d => d.recall,      d => d.typePairRecall],
    ["W-F1",      d => d.weightedF1,  d => d.typePairWeightedF1],
    ["Kappa",     d => d.kappa,       d => d.typePairKappa],
    ["MCC",       d => d.mcc,         d => d.typePairMcc],
  ], []);

  // Build radar data rows: each metric row has {model}_rt and {model}_tp keys
  const radarData = useMemo(() => {
    return radarMetrics.map(([name, rtFn, tpFn]) => {
      const row = { metric: name };
      radarEntries.forEach(e => {
        row[e.key + "_rt"] = rtFn(e.data);
        row[e.key + "_tp"] = tpFn(e.data);
      });
      return row;
    });
  }, [radarEntries, radarMetrics]);

  // Flat series list for rendering: [{dataKey, label, color, task, dashed}, ...]
  const radarSeries = useMemo(() => {
    const out = [];
    radarEntries.forEach(e => {
      out.push({ dataKey: e.key + "_rt", label: e.key + " (RT)", color: e.color, task: "rt", model: e.key });
      out.push({ dataKey: e.key + "_tp", label: e.key + " (TP)", color: e.color, task: "tp", model: e.key });
    });
    return out;
  }, [radarEntries]);

  const radarMin = useMemo(() => {
    const vals = radarData.flatMap(r => radarSeries.map(s => r[s.dataKey]).filter(v => v != null));
    return vals.length ? Math.max(0, Math.floor((Math.min(...vals) - 10) / 10) * 10) : 0;
  }, [radarData, radarSeries]);

  const metricLabel = { all: "All Metrics", accuracy: "Accuracy", macroF1: "Macro F1", precision: "Macro Precision", recall: "Macro Recall", weightedF1: "W-F1", kappa: "Kappa", mcc: "MCC" }[tab] || "All Metrics";

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      <div>
        <SL>ML Pipeline Results</SL>
        <h2 style={{ margin: 0, fontSize: "1.25rem" }}>Benchmark Performance</h2>
        <p style={{ color: C.muted, fontSize: "0.8rem", marginTop: 5 }}>{pipelineStats?.total_samples?.toLocaleString() ?? "—"} samples · {relationF1.length || pipelineStats?.num_relation_classes || "—"} relation types + no_edge · {pipelineStats?.num_features ?? "—"} features</p>
      </div>

      {/* ── Sub-section navigation ─────────────────────────────────── */}
      <div style={{ display: "flex", gap: 0, borderBottom: `1px solid ${C.border}`, marginBottom: -8 }}>
        {mlSubSections.map(([k, label]) => (
          <button key={k} className="tab-btn" onClick={() => setMlSubSection(k)} style={{
            background: mlSubSection === k ? C.cyan + "14" : "transparent",
            border: "none", borderBottom: mlSubSection === k ? `2px solid ${C.cyan}` : "2px solid transparent",
            color: mlSubSection === k ? C.cyan : C.muted,
            fontFamily: "'JetBrains Mono',monospace", fontSize: "0.69rem", padding: "8px 16px", cursor: "pointer",
            transition: "all 0.15s ease",
          }}>{label}</button>
        ))}
      </div>

      {/* ══════════════ OVERVIEW ══════════════ */}
      {mlSubSection === "overview" && (<>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 10 }}>
        {(() => {
          const tiers = [
            { group: "baseline", label: "Baseline", color: C.cyan },
            { group: "deep",     label: "Deep Learning", color: C.pink },
            { group: "gnn",      label: "GNN", color: C.green },
            { group: "federated",label: "Federated", color: C.purple },
          ];
          const TP_KEY = { accuracy: "typePairAcc", macroF1: "typePairMacroF1", precision: "typePairPrecision", recall: "typePairRecall", weightedF1: "typePairWeightedF1", kappa: "typePairKappa", mcc: "typePairMcc" };
          return tiers.map(({ group, label, color }) => {
            const metricKey = tab === "all" ? "accuracy" : tab;
            const tpKey = TP_KEY[metricKey] || "typePairAcc";
            const candidates = MULTICLASS_RESULTS.filter(d => d.group === group && d[metricKey] != null);
            const best = candidates.length ? candidates.reduce((a, b) => (a[metricKey] ?? 0) >= (b[metricKey] ?? 0) ? a : b) : null;
            const relVal = best && best[metricKey] != null ? best[metricKey].toFixed(1) + "%" : "—";
            const tpVal  = best && best[tpKey]    != null ? best[tpKey].toFixed(1)    + "%" : "—";
            return (
              <Panel key={group} className="stat-card" glow={color} style={{ padding: "10px 14px", background: color + "08" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginBottom: 4 }}>
                  <div style={{ color: C.muted, fontSize: "0.69rem", fontFamily: "monospace" }}>{label}</div>
                  <div style={{ color: C.muted, fontSize: "0.6rem", fontFamily: "monospace", opacity: 0.7 }}>{best ? best.model : "pending"}</div>
                </div>
                <div style={{ display: "flex", gap: 14, alignItems: "baseline" }}>
                  <div style={{ flex: 1 }}>
                    <div style={{ color: C.muted, fontSize: "0.58rem", fontFamily: "monospace", textTransform: "uppercase", letterSpacing: "0.1em", opacity: 0.65 }}>Relation</div>
                    <div style={{ color: color, fontSize: "1.1rem", fontFamily: "monospace", fontWeight: 700, lineHeight: 1.2 }}>{relVal}</div>
                  </div>
                  <div style={{ flex: 1, borderLeft: `1px solid ${color}22`, paddingLeft: 12 }}>
                    <div style={{ color: C.muted, fontSize: "0.58rem", fontFamily: "monospace", textTransform: "uppercase", letterSpacing: "0.1em", opacity: 0.65 }}>Type Pair</div>
                    <div style={{ color: color, fontSize: "1.1rem", fontFamily: "monospace", fontWeight: 700, lineHeight: 1.2, opacity: best && best[tpKey] != null ? 1 : 0.4 }}>{tpVal}</div>
                  </div>
                </div>
              </Panel>
            );
          });
        })()}
      </div>

      {/* Metric tabs + group filter */}
      <div style={{ display: "flex", alignItems: "center", gap: 0, borderBottom: `1px solid ${C.border}`, marginBottom: 4 }}>
        {tabs.map(([k, label]) => (
          <button key={k} className="tab-btn" onClick={() => setTab(k)} style={{ background: tab === k ? C.cyan + "18" : "transparent", border: "none", borderBottom: tab === k ? `2px solid ${C.cyan}` : "2px solid transparent", color: tab === k ? C.cyan : C.muted, fontFamily: "monospace", fontSize: "0.69rem", padding: "6px 13px", cursor: "pointer" }}>{label}</button>
        ))}
        <div style={{ marginLeft: "auto", display: "flex", gap: 5, paddingBottom: 4, alignItems: "center" }}>
          {["ALL", "baseline", "deep", "gnn", "federated"].map(g => {
            const label = { baseline: "Baseline", deep: "Deep Learning", gnn: "GNN", federated: "Federated" }[g] || g;
            return (
            <button key={g} className="filter-btn" onClick={() => setGroupFilter(g)} style={{ background: groupFilter === g ? (GROUP_COLOR[g] || C.cyan) + "22" : "transparent", border: `1px solid ${groupFilter === g ? (GROUP_COLOR[g] || C.cyan) + "66" : C.border}`, color: groupFilter === g ? (GROUP_COLOR[g] || C.cyan) : C.muted, fontFamily: "monospace", fontSize: "0.69rem", padding: "3px 10px", borderRadius: 4, cursor: "pointer" }}>{label}</button>
            );
          })}
          <label style={{ display: "flex", alignItems: "center", gap: 4, fontFamily: "monospace", fontSize: "0.69rem", color: excludeLR ? C.orange : C.muted, cursor: "pointer", marginLeft: 8 }}>
            <input type="checkbox" checked={excludeLR} onChange={e => setExcludeLR(e.target.checked)} style={{ accentColor: C.orange }} />
            Excl. LogReg
          </label>
        </div>
      </div>

      {/* GNN pending notice — only show if models are actually missing */}
      {pendingModels.length > 0 && (groupFilter === "ALL" || groupFilter === "gnn" || groupFilter === "federated") && (
        <div style={{ padding: "9px 14px", background: C.green + "0a", border: `1px solid ${C.green}22`, borderRadius: 5, display: "flex", alignItems: "center", gap: 10 }}>
          <span style={{ color: C.green, fontSize: "0.8rem" }}>⬡</span>
          <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted }}>
            <span style={{ color: C.green }}>{pendingModels.join(" · ")}</span> — results pending. Run <code style={{ color: C.cyan }}>ml/models/GNN/train.py</code> and <code style={{ color: C.purple }}>ml/models/federated/train_federated.py</code> to populate.
          </span>
        </div>
      )}

      <Panel style={{ display: "flex", flexDirection: "column" }}>
        {(() => {
          // ── Merged model-comparison chart: RT (bright) + TP (darker shade) side-by-side per metric ──
          const groupLabel = ({ ALL: "All Groups", baseline: "Baseline", deep: "Deep Learning", gnn: "GNN", federated: "Federated" })[groupFilter] || groupFilter;

          // Base (Relation Type) metric colors — image-parity palette
          const METRIC_COLOR = {
            "Accuracy":  C.cyan,           // #00f5ff
            "Macro F1":  "#4cd4b0",        // mint
            "Macro P":   "#26cfd4",        // teal
            "Macro R":   "#b4a4ff",        // lavender
            "W-F1":      C.yellow,         // #f4d03f
            "Kappa":     C.orange,         // #ff9f1c
            "MCC":       C.pink,           // #ff6b9d
            "Joint Acc": C.purple,         // #c77dff
            "Val Joint": "#3a86ff",        // blue
          };
          // Darker shade for Type Pair — multiply RGB by ~0.45 to pull toward panel bg
          const darken = (hex, factor = 0.45) => {
            const h = hex.replace("#", "");
            const r = Math.round(parseInt(h.slice(0, 2), 16) * factor);
            const g = Math.round(parseInt(h.slice(2, 4), 16) * factor);
            const b = Math.round(parseInt(h.slice(4, 6), 16) * factor);
            return "#" + [r, g, b].map(x => x.toString(16).padStart(2, "0")).join("");
          };

          // Metric definitions: label, RT key, TP key
          // Joint Acc & Val Joint are joint metrics (both tasks combined) — we still show them
          // in both RT/TP columns for structural parity; values will be identical.
          const METRICS = [
            ["Accuracy",  "accuracy",   "typePairAcc"],
            ["Macro F1",  "macroF1",    "typePairMacroF1"],
            ["Macro P",   "precision",  "typePairPrecision"],
            ["Macro R",   "recall",     "typePairRecall"],
            ["W-F1",      "weightedF1", "typePairWeightedF1"],
            ["Kappa",     "kappa",      "typePairKappa"],
            ["MCC",       "mcc",        "typePairMcc"],
            ["Joint Acc", "jointAcc",   "jointAcc"],
            ["Val Joint", "valJoint",   "valJoint"],
          ];

          // Build data rows: {model, group, "Accuracy": rtVal, "Accuracy ▪": tpVal, ...}
          // The " ▪" suffix is a space + unicode square — used as a distinct key while still
          // legible in the tooltip.
          // Sort order: (1) group rank — Baseline → Deep Learning → GNN → Federated,
          // (2) within GNN: R-GCN → GraphSAGE → GAT (mirrors the Federated block),
          // (3) within Federated: FedAvg before FedProx, R-GCN → SAGE → GAT,
          // (4) everything else falls back to original input index for stability.
          const GROUP_RANK = { baseline: 0, deep: 1, gnn: 2, federated: 3 };
          const MODEL_ORDER = {
            // GNN block
            "R-GCN":      0,
            "GraphSAGE":  1,
            "GAT":        2,
            // Federated block (FedAvg before FedProx within each architecture)
            "Fed R-GCN (FedAvg)":      0,
            "Fed R-GCN (FedProx)":     1,
            "Fed GraphSAGE (FedAvg)":  2,
            "Fed GraphSAGE (FedProx)": 3,
            "Fed GAT (FedAvg)":        4,
            "Fed GAT (FedProx)":       5,
          };
          const barData = chartResults
            .map((d, i) => {
              const row = { model: d.model, group: d.group, _idx: i };
              METRICS.forEach(([label, rtK, tpK]) => {
                row[label] = d[rtK] ?? null;
                row[label + " ▪"] = d[tpK] ?? null;
              });
              return row;
            })
            .sort((a, b) => {
              const ga = GROUP_RANK[a.group] ?? 99;
              const gb = GROUP_RANK[b.group] ?? 99;
              if (ga !== gb) return ga - gb;
              const ma = MODEL_ORDER[a.model], mb = MODEL_ORDER[b.model];
              if (ma != null && mb != null) return ma - mb;
              if (ma != null) return -1;
              if (mb != null) return 1;
              return a._idx - b._idx;
            });

          const hasAny = barData.some(d =>
            METRICS.some(([l]) => d[l] != null || d[l + " ▪"] != null)
          );
          const allVals = barData.flatMap(d =>
            METRICS.flatMap(([l]) => [d[l], d[l + " ▪"]])
          ).filter(v => v != null);
          const yMin = allVals.length ? Math.max(0, Math.floor((Math.min(...allVals) - 10) / 10) * 10) : 0;

          // Label renderer: vertical rotated % above every bar (both RT and TP)
          const makeLabel = (color) => ({ x, y, width, value }) => {
            if (value == null || width == null) return null;
            const cx = x + width / 2;
            const cy = y - 4;
            return (
              <text x={cx} y={cy} fill={color} fontSize={9} fontFamily="monospace" fontWeight={700}
                textAnchor="start" dominantBaseline="central"
                stroke="#0a0e17" strokeWidth={0.35}
                paintOrder="stroke"
                transform={`rotate(-90, ${cx}, ${cy})`}>
                {value.toFixed(1)}%
              </text>
            );
          };

          // Custom tooltip that groups RT + TP values by metric
          const MergedTT = ({ active, payload, label }) => {
            if (!active || !payload?.length) return null;
            const byMetric = {};
            payload.forEach(p => {
              const isTP = p.dataKey.endsWith(" ▪");
              const metric = isTP ? p.dataKey.slice(0, -2) : p.dataKey;
              if (!byMetric[metric]) byMetric[metric] = { color: METRIC_COLOR[metric] || C.muted, rt: null, tp: null };
              byMetric[metric][isTP ? "tp" : "rt"] = p.value;
            });
            return (
              <div style={{ background: C.panel, border: `1px solid ${C.border}`, padding: "8px 10px", borderRadius: 5 }}>
                <div style={{ color: C.cyan, fontFamily: "monospace", fontSize: "0.69rem", marginBottom: 4 }}>{label}</div>
                <div style={{ display: "grid", gridTemplateColumns: "auto auto auto", gap: "2px 10px", fontFamily: "monospace", fontSize: "0.65rem" }}>
                  <div style={{ color: C.muted, fontSize: "0.58rem", opacity: 0.7 }}>Metric</div>
                  <div style={{ color: C.muted, fontSize: "0.58rem", opacity: 0.7 }}>RT</div>
                  <div style={{ color: C.muted, fontSize: "0.58rem", opacity: 0.7 }}>TP</div>
                  {Object.entries(byMetric).map(([m, d]) => (
                    <React.Fragment key={m}>
                      <span style={{ color: d.color }}>{m}</span>
                      <span style={{ color: d.color, fontWeight: 700 }}>{d.rt != null ? d.rt.toFixed(1) + "%" : "—"}</span>
                      <span style={{ color: darken(d.color, 0.75), fontWeight: 700 }}>{d.tp != null ? d.tp.toFixed(1) + "%" : "—"}</span>
                    </React.Fragment>
                  ))}
                </div>
              </div>
            );
          };

          return (<>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
              <SL>Model Comparison — {groupLabel}</SL>
              <span style={{ fontFamily: "monospace", fontSize: "0.6rem", color: C.muted, letterSpacing: "0.1em", textTransform: "uppercase" }}>
                <span style={{ color: C.cyan }}>■</span> bright = Relation Type &nbsp;&nbsp; <span style={{ color: darken(C.cyan, 0.45) }}>■</span> darker = Type Pair
              </span>
            </div>
            {!hasAny ? (
              <p style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, margin: "20px 0" }}>
                No comparison data yet.
              </p>
            ) : (
              <div style={{ minHeight: 380 }}>
                <ResponsiveContainer width="100%" height={380}>
                  <BarChart data={barData} margin={{ top: 62, right: 8, left: -14, bottom: 5 }} barGap={1} barCategoryGap="6%">
                    <CartesianGrid strokeDasharray="3 3" stroke={C.border} />
                    <XAxis
                      dataKey="model"
                      tick={{ fill: C.muted, fontSize: 10, fontFamily: "monospace" }}
                      interval={0}
                      angle={-30}
                      textAnchor="end"
                      height={80}
                      dy={4}
                      tickFormatter={v => v
                        .replace('Fed GraphSAGE', 'FedSAGE')
                        .replace('Fed R-GCN', 'FedRGCN')
                        .replace('Fed GAT', 'FedGAT')
                        .replace('(FedProx)', '(Prox)')
                        .replace('(FedAvg)', '(Avg)')
                        .replace('Logistic Regression', 'Logistic Reg.')}
                    />
                    <YAxis domain={[yMin, 100]} tick={{ fill: C.muted, fontSize: 11 }} tickFormatter={v => Math.round(v) + "%"} tickCount={6} />
                    <Tooltip content={<MergedTT />} cursor={{ fill: "#ffffff08" }} />
                    {METRICS.flatMap(([label]) => {
                      const color = METRIC_COLOR[label] || C.muted;
                      const tpColor = darken(color, 0.45);
                      const tpLabelColor = darken(color, 0.9);
                      return [
                        <Bar
                          key={label}
                          dataKey={label}
                          fill={color}
                          fillOpacity={0.95}
                          radius={[2, 2, 0, 0]}
                          label={makeLabel(color)}
                          isAnimationActive={false}
                        />,
                        <Bar
                          key={label + "_tp"}
                          dataKey={label + " ▪"}
                          fill={tpColor}
                          fillOpacity={0.95}
                          radius={[2, 2, 0, 0]}
                          label={makeLabel(tpLabelColor)}
                          isAnimationActive={false}
                        />,
                      ];
                    })}
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
            {/* Metric legend — one row, 9 metrics, each showing bright + dark swatch pair */}
            {hasAny && (
              <div style={{ display: "flex", gap: 10, flexWrap: "wrap", justifyContent: "center", marginTop: 6, fontFamily: "monospace", fontSize: "0.63rem" }}>
                {METRICS.map(([label]) => {
                  const color = METRIC_COLOR[label] || C.muted;
                  const tpColor = darken(color, 0.45);
                  return (
                    <span key={label} style={{ display: "inline-flex", alignItems: "center", gap: 3 }}>
                      <span style={{ width: 9, height: 10, background: color, display: "inline-block", borderRadius: 1 }} />
                      <span style={{ width: 9, height: 10, background: tpColor, display: "inline-block", borderRadius: 1, marginRight: 3 }} />
                      <span style={{ color }}>{label}</span>
                    </span>
                  );
                })}
              </div>
            )}
          </>);
        })()}
        </Panel>

      <div style={{ display: "grid", gridTemplateColumns: "3fr 2fr", gap: 8, alignItems: "stretch" }}>
      {/* ── Joint Accuracy & Link Detection ── */}
      <Panel>
        <SL>Joint Accuracy & Link Detection</SL>
        {(() => {
          const withJ = chartResults.filter(d => d.jointAcc != null || d.tpr != null || d.tnr != null);
          if (!withJ.length) return <p style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted }}>No joint data yet.</p>;
          const cols = [["Joint","jointAcc"],["Val J.","valJoint"],["TPR","tpr"],["TNR","tnr"]];
          const hc = v => { if(v==null) return {bg:"transparent",fg:C.muted}; return v>=90?{bg:C.green+"30",fg:C.green}:v>=80?{bg:C.cyan+"1a",fg:C.cyan}:v>=60?{bg:C.yellow+"1a",fg:C.yellow}:v>=40?{bg:C.orange+"1a",fg:C.orange}:{bg:C.red+"1a",fg:C.red}; };
          const groupOrder = {baseline:0,deep:1,gnn:2,federated:3};
          const modelOrder = {
            "R-GCN":0, "GraphSAGE":1, "GAT":2,
            "Fed R-GCN (FedAvg)":0, "Fed R-GCN (FedProx)":1,
            "Fed GraphSAGE (FedAvg)":2, "Fed GraphSAGE (FedProx)":3,
            "Fed GAT (FedAvg)":4, "Fed GAT (FedProx)":5,
          };
          const sorted = [...withJ]
            .map((d,i)=>({...d,_idx:i}))
            .sort((a,b)=>{
              const ga=groupOrder[a.group]??9, gb=groupOrder[b.group]??9;
              if(ga!==gb) return ga-gb;
              const ma=modelOrder[a.model], mb=modelOrder[b.model];
              if(ma!=null && mb!=null) return ma-mb;
              if(ma!=null) return -1;
              if(mb!=null) return 1;
              return a._idx-b._idx;
            });
          const groupLabels = {baseline:"Baseline",deep:"Deep Learning",gnn:"GNN (Centralized)",federated:"GNN (Federated)"};
          let lastG = null;
          return (
            <div style={{ overflowX: "auto" }}>
              <table style={{ width:"100%", borderCollapse:"collapse", fontFamily:"monospace", fontSize:"0.63rem" }}>
                <thead><tr style={{ borderBottom:`1px solid ${C.border}` }}>
                  <th style={{ padding:"4px 8px", textAlign:"left", color:C.muted, fontWeight:400 }}>Model</th>
                  {cols.map(([h])=><th key={h} style={{ padding:"4px 6px", textAlign:"right", color:C.colJoint+"aa", fontWeight:400 }}>{h}</th>)}
                </tr></thead>
                <tbody>{sorted.map((d,i)=>{
                  const showHdr = d.group !== lastG; lastG = d.group;
                  const gc = GROUP_COLOR[d.group]||C.muted;
                  return (<React.Fragment key={i}>
                    {showHdr && <tr><td colSpan={1+cols.length} style={{ padding:"6px 8px 2px", color:gc, fontSize:"0.58rem", letterSpacing:"0.08em", borderTop:i>0?`1px solid ${C.border}33`:"none" }}>{groupLabels[d.group]||d.group}</td></tr>}
                    <tr className="tbl-row" style={{ borderBottom:`1px solid ${C.border}14` }}>
                      <td style={{ padding:"3px 8px", color:C.text, fontWeight:600, whiteSpace:"nowrap", maxWidth:140, overflow:"hidden", textOverflow:"ellipsis" }}>{d.model}</td>
                      {cols.map(([,k])=>{ const v=d[k]; const c=hc(v); return <td key={k} style={{ padding:"3px 6px", textAlign:"right", color:c.fg, background:c.bg, fontWeight:600 }}>{v!=null?v.toFixed(1)+"%":"—"}</td>; })}
                    </tr>
                  </React.Fragment>);
                })}</tbody>
              </table>
            </div>
          );
        })()}
      </Panel>
        <Panel>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4, flexWrap: "wrap", gap: 4 }}>
            <SL style={{ margin: 0 }}>Relation Type vs Type Pair Radar</SL>
            <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
              {[["top3", "Top 3"], ["group", "Per Group"], ["all", "All"]].map(([m, l]) => (
                <button key={m} className="tb-btn" onClick={() => setRadarMode(m)} style={{
                  background: radarMode === m ? C.cyan + "22" : "transparent",
                  border: `1px solid ${radarMode === m ? C.cyan : C.border}`,
                  color: radarMode === m ? C.cyan : C.muted,
                  fontFamily: "monospace", fontSize: "0.69rem", padding: "2px 7px", borderRadius: 3, cursor: "pointer",
                }}>{l}</button>
              ))}
            </div>
          </div>
          <ResponsiveContainer width="100%" height={radarMode === "all" ? 340 : 300}>
            <RadarChart data={radarData} cx="50%" cy="45%">
              <PolarGrid stroke={C.border} />
              <PolarAngleAxis dataKey="metric" tick={{ fill: C.muted, fontSize: 12, fontFamily: "monospace" }} />
              <PolarRadiusAxis domain={[radarMin, 100]} tick={{ fill: C.muted, fontSize: 11 }} tickCount={5} axisLine={false} />
              <Tooltip cursor={{ fill: "#ffffff08" }} content={({ active, payload, label }) => {
                if (!active || !payload?.length) return null;
                // Group tooltip entries by model
                const byModel = {};
                payload.forEach(p => {
                  const s = radarSeries.find(x => x.dataKey === p.dataKey);
                  if (!s) return;
                  if (!byModel[s.model]) byModel[s.model] = { color: s.color, rt: null, tp: null };
                  byModel[s.model][s.task] = p.value;
                });
                return (
                  <div style={{ background: "#0d1117", border: `1px solid #1e2d3d`, padding: "8px 12px", borderRadius: 5 }}>
                    <div style={{ color: C.cyan, fontFamily: "monospace", fontSize: "0.69rem", marginBottom: 4 }}>{label}</div>
                    {Object.entries(byModel).map(([model, d]) => (
                      <div key={model} style={{ fontFamily: "monospace", fontSize: "0.69rem", marginBottom: 2 }}>
                        <span style={{ color: d.color, fontWeight: 600 }}>{model}</span>
                        <span style={{ color: d.color }}> RT: <b>{d.rt != null ? d.rt.toFixed(1) : "—"}%</b></span>
                        <span style={{ color: d.color, opacity: 0.5 }}> · TP: <b>{d.tp != null ? d.tp.toFixed(1) : "—"}%</b></span>
                      </div>
                    ))}
                  </div>
                );
              }} />
              {radarSeries.map(s => {
                const isActive = activeRadarModel === null || activeRadarModel === s.model;
                const baseFill = s.task === "tp" ? 0.04 : (radarEntries.length > 4 ? 0.08 : 0.18);
                const baseStroke = s.task === "tp" ? 1 : (radarEntries.length > 4 ? 1.5 : 2);
                return (
                  <Radar key={s.dataKey} name={s.label} dataKey={s.dataKey}
                    stroke={s.color} fill={s.color}
                    fillOpacity={isActive ? baseFill : 0.005}
                    strokeOpacity={isActive ? 1 : 0.12}
                    strokeWidth={isActive ? baseStroke : 0.8}
                    strokeDasharray={s.task === "tp" ? "4 3" : undefined}
                    dot={isActive && s.task === "rt" && radarEntries.length <= 4 ? { r: 3, fill: s.color, stroke: s.color, strokeWidth: 1, fillOpacity: 0.9 } : false}
                    activeDot={s.task === "rt" ? { r: 5, strokeWidth: 2, fill: s.color } : false}
                    legendType="none"
                    isAnimationActive={false}
                  />
                );
              })}
            </RadarChart>
          </ResponsiveContainer>
          {/* Custom legend: click a model to isolate it, click again to reset */}
          <div style={{ display: "flex", gap: 8, justifyContent: "center", flexWrap: "wrap", marginTop: 2, fontFamily: "monospace", fontSize: "0.63rem", alignItems: "center" }}>
            {radarEntries.map(e => {
              const isActive = activeRadarModel === null || activeRadarModel === e.key;
              const isSelected = activeRadarModel === e.key;
              return (
                <button
                  key={e.key}
                  onClick={() => setActiveRadarModel(isSelected ? null : e.key)}
                  title={isSelected ? "Click to show all" : `Isolate ${e.key}`}
                  style={{
                    display: "flex", alignItems: "center", gap: 4,
                    background: isSelected ? e.color + "18" : "transparent",
                    border: `1px solid ${isSelected ? e.color : "transparent"}`,
                    borderRadius: 3, padding: "2px 6px",
                    cursor: "pointer",
                    opacity: isActive ? 1 : 0.35,
                    transition: "opacity 150ms, background 150ms, border-color 150ms",
                    fontFamily: "monospace", fontSize: "0.63rem",
                  }}
                >
                  <span style={{ width: 10, height: 10, borderRadius: "50%", background: e.color, display: "inline-block" }} />
                  <span style={{ color: e.color }}>{e.key}</span>
                </button>
              );
            })}
            <span style={{ color: C.muted, marginLeft: 6 }}>— solid = Relation Type &nbsp; ┄ dashed = Type Pair</span>
          </div>
          <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, marginTop: 6, lineHeight: 1.6 }}>
            {radarMode === "top3" && `Top 3 models ranked by ${metricLabel}. `}
            {radarMode === "group" && `Best model from each group (by ${metricLabel}). `}
            {radarMode === "all" && `All ${radarEntries.length} models with results. `}
            Solid polygons show relation-type classification (the real bottleneck); dashed polygons show type-pair (near-trivial with one-hot node-type features). The gap between them quantifies how much classification difficulty comes from predicting the specific relation.
            {!MULTICLASS_RESULTS.some(d => d.group === "gnn" && d.accuracy !== null) && <span style={{ color: C.orange }}> GNN + Federated results pending.</span>}
          </div>
        </Panel>
      </div>

      </>)}

      {/* ══════════════ PER-RELATION F1 ══════════════ */}
      {mlSubSection === "per_relation" && (<>

      <Panel>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap", marginBottom: 4 }}>
          <SL>Per-Relation F1 — {groupFilter === "ALL" ? "All Models" : groupFilter}{excludeLR ? " (excl. LogReg)" : ""}</SL>
          <div style={{ display: "flex", gap: 5, alignItems: "center", marginBottom: 8 }}>
            {["ALL", "baseline", "deep", "gnn", "federated"].map(g => {
              const label = { baseline: "Baseline", deep: "Deep Learning", gnn: "GNN", federated: "Federated" }[g] || g;
              return (
                <button key={g} className="filter-btn" onClick={() => setGroupFilter(g)} style={{ background: groupFilter === g ? (GROUP_COLOR[g] || C.cyan) + "22" : "transparent", border: `1px solid ${groupFilter === g ? (GROUP_COLOR[g] || C.cyan) + "66" : C.border}`, color: groupFilter === g ? (GROUP_COLOR[g] || C.cyan) : C.muted, fontFamily: "monospace", fontSize: "0.69rem", padding: "3px 10px", borderRadius: 4, cursor: "pointer" }}>{label}</button>
              );
            })}
            <label style={{ display: "flex", alignItems: "center", gap: 4, fontFamily: "monospace", fontSize: "0.69rem", color: excludeLR ? C.orange : C.muted, cursor: "pointer", marginLeft: 6 }}>
              <input type="checkbox" checked={excludeLR} onChange={e => setExcludeLR(e.target.checked)} style={{ accentColor: C.orange }} />
              Excl. LogReg
            </label>
          </div>
        </div>
        {relationF1.length > 0 ? (() => {
        const visModels = relationF1Models.filter(m => !excludeLR || m !== "Logistic Regression").filter(m => groupFilter === "ALL" || MULTICLASS_RESULTS.find(d => d.model === m && d.group === groupFilter));
        if (visModels.length === 0) {
          const grpLabel = { baseline: "Baseline", deep: "Deep Learning", gnn: "GNN", federated: "Federated" }[groupFilter] || groupFilter;
          return (
            <div style={{ padding: 20, textAlign: "center", color: C.muted, fontFamily: "monospace", fontSize: "0.69rem" }}>
              No per-relation F1 data for <span style={{ color: GROUP_COLOR[groupFilter] || C.cyan }}>{grpLabel}</span> models yet — pick another group or wait for results.
            </div>
          );
        }
        return (
        <><div style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse", fontFamily: "monospace", fontSize: "0.69rem" }}>
            <thead>
              <tr>
                <th style={{ padding: "6px 10px", textAlign: "left", color: C.muted, fontSize: "0.69rem", letterSpacing: "0.1em", borderBottom: `1px solid ${C.border}` }}>Relation</th>
                {visModels.map(m => {
                  const mc = /XGBoost|Random Forest|Logistic/.test(m) ? C.cyan : /Fed/.test(m) ? C.purple : /R-GCN|GraphSAGE|GAT/.test(m) ? C.green : C.pink;
                  return <th key={m} style={{ padding: "6px 8px", textAlign: "center", color: C.muted, fontSize: "0.69rem", letterSpacing: "0.05em", borderBottom: `1px solid ${C.border}`, borderTop: `2px solid ${mc}55`, whiteSpace: "nowrap" }}>{m}</th>;
                })}
              </tr>
            </thead>
            <tbody>
              {relationF1.map((row, i) => (
                <tr key={i} className="tbl-row" style={{ borderBottom: `1px solid ${C.border}10`, cursor: "default" }}>
                  <td style={{ padding: "5px 10px", color: REL_COLOR[row.relation] || C.text, fontWeight: 600, fontSize: "0.69rem", whiteSpace: "nowrap" }}>{row.relation}</td>
                  {visModels.map(m => {
                    const val = row[m];
                    if (val == null) return <td key={m} style={{ padding: "5px 8px", textAlign: "center", color: C.muted, opacity: 0.3 }}>—</td>;
                    const pct = val;
                    const hue = pct >= 90 ? C.green : pct >= 75 ? C.cyan : pct >= 60 ? C.orange : C.red;
                    const bg = hue + (pct >= 90 ? "25" : pct >= 75 ? "18" : pct >= 60 ? "15" : "12");
                    // Find best value for this relation to highlight it
                    const allVals = visModels.map(mod => row[mod]).filter(v => v != null);
                    const best = Math.max(...allVals);
                    const isBest = Math.abs(val - best) < 0.1;
                    // Find worst value per model (column) across all relations
                    const colVals = relationF1.map(r => r[m]).filter(v => v != null);
                    const worst = Math.min(...colVals);
                    const isWorst = Math.abs(val - worst) < 0.1 && colVals.length > 1;
                    return (
                      <td key={m} style={{ padding: "5px 8px", textAlign: "center", background: bg, color: hue, fontWeight: isBest ? 700 : 400, borderLeft: isBest ? `2px solid ${C.green}` : "none", borderBottom: isWorst ? `2px solid ${C.red}` : "none" }}>
                        {val.toFixed(1)}%
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div style={{ display: "flex", gap: 8, marginTop: 6, fontFamily: "monospace", fontSize: "0.69rem", color: C.muted }}>
          <span><span style={{ display: "inline-block", width: 10, height: 10, borderLeft: `2px solid ${C.green}`, marginRight: 4 }}></span>Best in row</span>
          <span><span style={{ display: "inline-block", width: 10, height: 10, borderBottom: `2px solid ${C.red}`, marginRight: 4 }}></span>Worst for model</span>
        </div>
        </>);
        })() : (
          <div style={{ padding: 20, textAlign: "center", color: C.muted, fontFamily: "monospace", fontSize: "0.69rem" }}>Per-relation F1 data will appear once results are loaded from HPC.</div>
        )}
      </Panel>

      </>)}

      {/* ══════════════ CONFUSION MATRICES ══════════════ */}
      {mlSubSection === "confusion" && (<>

      {/* Confusion Matrices — Redesigned */}
      {Object.keys(confusionMatrices).length > 0 && (() => {
        const cmKeys = Object.keys(confusionMatrices).filter(k => k.includes("relation_type"));
        if (!cmKeys.length) return null;
        const cmOrder = { xgboost: 0, random_forest: 1, logistic_regression: 2, mlp: 3, lstm: 4, cnn: 5, r_gcn: 6, rgcn: 6, graphsage: 7, gat: 8, fed_r_gcn: 9, fed_rgcn: 9, fed_r_gcn_fedavg: 9, fed_rgcn_fedavg: 9, fed_graphsage: 10, fed_graphsage_fedavg: 10, fed_gat: 11, fed_gat_fedavg: 11, fed_r_gcn_fedprox: 12, fed_rgcn_fedprox: 12, fed_graphsage_fedprox: 13, fed_gat_fedprox: 14 };
        cmKeys.sort((a, b) => (cmOrder[a.replace("_relation_type_confusion_matrix", "")] ?? 99) - (cmOrder[b.replace("_relation_type_confusion_matrix", "")] ?? 99));
        const cmGroupOf = k => /xgboost|random_forest|logistic_regression/.test(k) ? "baseline" : /^fed_/.test(k) ? "federated" : /r_gcn|rgcn|graphsage|gat/.test(k) ? "gnn" : "deep";
        const groupColors = { baseline: C.cyan, deep: C.pink, gnn: C.green, federated: C.purple };
        const properNames = { xgboost: "XGBoost", random_forest: "Random Forest", logistic_regression: "Logistic Regression", mlp: "MLP", lstm: "LSTM", cnn: "CNN", r_gcn: "R-GCN", rgcn: "R-GCN", graphsage: "GraphSAGE", gat: "GAT", fed_r_gcn: "Fed R-GCN", fed_rgcn: "Fed R-GCN", fed_graphsage: "Fed GraphSAGE", fed_gat: "Fed GAT", fed_r_gcn_fedavg: "Fed R-GCN (Avg)", fed_rgcn_fedavg: "Fed R-GCN (Avg)", fed_graphsage_fedavg: "Fed GraphSAGE (Avg)", fed_gat_fedavg: "Fed GAT (Avg)", fed_r_gcn_fedprox: "Fed R-GCN (Prox)", fed_rgcn_fedprox: "Fed R-GCN (Prox)", fed_graphsage_fedprox: "Fed GraphSAGE (Prox)", fed_gat_fedprox: "Fed GAT (Prox)" };

        // Per-class recall (diagonal %) for each model
        const allClasses = (() => {
          const s = new Set();
          cmKeys.forEach(k => (confusionMatrices[k]?.classes || []).forEach(c => s.add(c)));
          const order = ["HAS_TAG","HAS_THREAT","HAS_IOC_TYPE","MENTIONS","DELIVERS","HAS_FILE_TYPE","REPORTS","CLASSIFIED_AS","ATTRIBUTED_TO","HOSTED_ON","LOCATED_IN","ASSOCIATED_WITH_URL","no_edge"];
          return [...s].sort((a, b) => (order.indexOf(a) === -1 ? 99 : order.indexOf(a)) - (order.indexOf(b) === -1 ? 99 : order.indexOf(b)));
        })();

        const recallMap = {};
        cmKeys.forEach(k => {
          const cm = confusionMatrices[k];
          if (!cm?.matrix?.length) return;
          const name = properNames[k.replace("_relation_type_confusion_matrix", "")] || k;
          recallMap[name] = {};
          cm.classes.forEach((cls, i) => {
            const rowSum = cm.matrix[i].reduce((a, b) => a + b, 0);
            recallMap[name][cls] = rowSum > 0 ? (cm.matrix[i][i] / rowSum * 100) : null;
          });
        });
        const modelNames = cmKeys.map(k => properNames[k.replace("_relation_type_confusion_matrix", "")] || k);
        const modelGroups = cmKeys.map(k => cmGroupOf(k.replace("_relation_type_confusion_matrix", "")));

        // Selected model state — respect cmGroupFilter so the bottom picker + selection
        // stay consistent with the top Per-Class Recall filter.
        const visibleCmKeys = cmKeys.filter(k => cmGroupFilter === "all" || cmGroupOf(k.replace("_relation_type_confusion_matrix", "")) === cmGroupFilter);
        const pickedCmKey = cmModel && visibleCmKeys.includes(cmModel) ? cmModel : (visibleCmKeys[0] || cmKeys[0]);
        const selectedCmKey = pickedCmKey;
        const selectedCm = confusionMatrices[selectedCmKey];
        const selectedName = properNames[selectedCmKey?.replace("_relation_type_confusion_matrix", "")] || selectedCmKey;
        const selectedColor = groupColors[cmGroupOf(selectedCmKey?.replace("_relation_type_confusion_matrix", ""))] || C.muted;

        return (
          <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>

            {/* ── Per-class recall heatmap (all models) ──────────── */}
            <Panel>
              <div style={{ display: "flex", alignItems: "baseline", gap: 16, marginBottom: 6 }}>
                <SL style={{ marginBottom: 0 }}>Per-Class Recall</SL>
                <div style={{ display: "flex", gap: 2 }}>
                  {[["all", "All", C.muted], ["baseline", "Baseline", C.cyan], ["deep", "Deep", C.pink], ["gnn", "GNN", C.green], ["federated", "Federated", C.purple]].map(([key, label, clr]) => (
                    <button key={key} onClick={() => setCmGroupFilter(key)} style={{
                      background: cmGroupFilter === key ? clr + "22" : "transparent",
                      color: cmGroupFilter === key ? clr : C.muted,
                      border: `1px solid ${cmGroupFilter === key ? clr + "55" : C.border + "33"}`,
                      padding: "2px 10px", borderRadius: 3, fontSize: "0.66rem", fontFamily: "monospace",
                      cursor: "pointer", fontWeight: cmGroupFilter === key ? 600 : 400,
                    }}>{label}</button>
                  ))}
                </div>
              </div>
              <div style={{ fontFamily: "monospace", fontSize: "0.70rem", color: C.muted, marginBottom: 10 }}>Diagonal accuracy (%) for each class. Click a model column to inspect its full confusion matrix below.</div>
              {(() => {
                // Filter columns by group
                const visibleIndices = modelNames.map((_, i) => i).filter(i => cmGroupFilter === "all" || modelGroups[i] === cmGroupFilter);
                const vModelNames = visibleIndices.map(i => modelNames[i]);
                const vModelGroups = visibleIndices.map(i => modelGroups[i]);
                const vCmKeys = visibleIndices.map(i => cmKeys[i]);
                return (
              <div style={{ overflowX: "auto" }}>
                <table style={{ borderCollapse: "separate", borderSpacing: "1px 0", fontFamily: "monospace", fontSize: "0.72rem", width: "100%" }}>
                  <thead>
                    <tr>
                      <th style={{ padding: "6px 10px", textAlign: "left", color: C.muted, fontSize: "0.72rem", position: "sticky", left: 0, background: C.panel, zIndex: 1, fontWeight: 600 }}>Class</th>
                      {vModelNames.map((m, mi) => {
                        const isGroupStart = mi === 0 || vModelGroups[mi] !== vModelGroups[mi - 1];
                        return (
                        <th key={m} onClick={() => setCmModel(vCmKeys[mi])} style={{
                          padding: "6px 6px", textAlign: "center", color: groupColors[vModelGroups[mi]] || C.muted,
                          fontSize: "0.66rem", whiteSpace: "nowrap", cursor: "pointer", fontWeight: 600,
                          borderBottom: vCmKeys[mi] === selectedCmKey ? `2px solid ${groupColors[vModelGroups[mi]]}` : "2px solid transparent",
                          background: vCmKeys[mi] === selectedCmKey ? (groupColors[vModelGroups[mi]] + "12") : "transparent",
                          borderLeft: isGroupStart && mi > 0 ? `2px solid ${C.border}55` : "none",
                          transition: "background 0.15s ease",
                        }}>{m}</th>
                        );
                      })}
                      <th style={{ padding: "6px 8px", textAlign: "center", color: C.muted, fontSize: "0.72rem", fontWeight: 600, borderLeft: `1px solid ${C.border}33` }}>Avg</th>
                    </tr>
                  </thead>
                  <tbody>
                    {allClasses.map(cls => {
                      const vVals = vModelNames.map(m => recallMap[m]?.[cls]);
                      const validVals = vVals.filter(v => v != null);
                      const avg = validVals.length ? validVals.reduce((a, b) => a + b, 0) / validVals.length : null;
                      const best = validVals.length ? Math.max(...validVals) : null;
                      const worst = validVals.length ? Math.min(...validVals) : null;
                      return (
                        <tr key={cls} style={{ borderBottom: cls === "no_edge" ? `2px solid ${C.muted}33` : `1px solid ${C.border}0a` }}>
                          <td style={{ padding: "5px 10px", color: REL_COLOR[cls] || C.text, fontWeight: 600, fontSize: "0.72rem", whiteSpace: "nowrap", position: "sticky", left: 0, background: C.panel, zIndex: 1, letterSpacing: "0.02em" }}>{cls}</td>
                          {vVals.map((v, vi) => {
                            const isGroupStart = vi > 0 && vModelGroups[vi] !== vModelGroups[vi - 1];
                            const groupBorder = isGroupStart ? `2px solid ${C.border}55` : "none";
                            if (v == null) return <td key={vi} style={{ padding: "5px 6px", textAlign: "center", color: C.muted + "44", borderLeft: groupBorder }}>—</td>;
                            const isBest = best != null && Math.abs(v - best) < 0.1;
                            const isWorst = worst != null && Math.abs(v - worst) < 0.1 && validVals.length > 1;
                            const bg = v >= 90 ? C.green + "30" : v >= 80 ? C.green + "22" : v >= 60 ? C.cyan + "14" : v >= 30 ? C.orange + "14" : v > 0 ? C.red + "1c" : C.red + "30";
                            return (
                              <td key={vi} onClick={() => setCmModel(vCmKeys[vi])} style={{
                                padding: "5px 6px", textAlign: "center", cursor: "pointer",
                                background: bg, color: isBest ? C.green : isWorst && v < 10 ? C.red : C.text,
                                fontWeight: isBest ? 700 : 400, fontSize: "0.72rem",
                                borderLeft: isGroupStart ? groupBorder : isBest ? `2px solid ${C.green}44` : "none",
                                borderRadius: 2, transition: "background 0.15s ease",
                              }}>{v.toFixed(0)}%</td>
                            );
                          })}
                          <td style={{ padding: "5px 8px", textAlign: "center", color: avg != null && avg >= 60 ? C.cyan : C.muted, fontWeight: 500, fontSize: "0.72rem", borderLeft: `1px solid ${C.border}33` }}>
                            {avg != null ? avg.toFixed(0) + "%" : "—"}
                          </td>
                        </tr>
                      );
                    })}
                    {/* Model-level overall accuracy row */}
                    <tr style={{ borderTop: `2px solid ${C.border}44` }}>
                      <td style={{ padding: "6px 10px", color: C.cyan, fontWeight: 700, fontSize: "0.72rem", position: "sticky", left: 0, background: C.panel, zIndex: 1 }}>Overall</td>
                      {vCmKeys.map((k, ki) => {
                        const cm = confusionMatrices[k];
                        if (!cm?.matrix?.length) return <td key={ki}>—</td>;
                        const total = cm.matrix.reduce((s, row) => s + row.reduce((a, b) => a + b, 0), 0);
                        const correct = cm.matrix.reduce((s, row, i) => s + (row[i] || 0), 0);
                        const acc = total > 0 ? (correct / total * 100) : 0;
                        const isGroupStart = ki > 0 && vModelGroups[ki] !== vModelGroups[ki - 1];
                        return (
                          <td key={ki} onClick={() => setCmModel(k)} style={{
                            padding: "4px 4px", textAlign: "center", cursor: "pointer",
                            color: acc >= 70 ? C.green : acc >= 50 ? C.cyan : C.orange,
                            fontWeight: 700, fontSize: "0.69rem",
                            borderLeft: isGroupStart ? `2px solid ${C.border}55` : "none",
                          }}>{acc.toFixed(1)}%</td>
                        );
                      })}
                      <td style={{ padding: "4px 6px", textAlign: "center", borderLeft: `1px solid ${C.border}33` }}></td>
                    </tr>
                  </tbody>
                </table>
              </div>
              );
              })()}
            </Panel>

            {/* ── Detail: selected model ──────────────────────── */}
            {selectedCm?.matrix?.length > 0 && (
              <Panel glow={selectedColor}>
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 10 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
                    <SL style={{ margin: 0 }}>Confusion Matrix</SL>
                    <span style={{ fontFamily: "'JetBrains Mono',monospace", fontWeight: 700, color: selectedColor, fontSize: "0.9rem" }}>{selectedName}</span>
                  </div>
                  <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                    {visibleCmKeys.map((k, ki) => {
                      const n = properNames[k.replace("_relation_type_confusion_matrix", "")] || k;
                      const g = cmGroupOf(k.replace("_relation_type_confusion_matrix", ""));
                      const gc = groupColors[g] || C.muted;
                      const active = k === selectedCmKey;
                      return (
                        <button key={k} onClick={() => setCmModel(k)} style={{
                          background: active ? gc + "20" : "transparent",
                          border: `1px solid ${active ? gc + "55" : C.border + "66"}`,
                          color: active ? gc : C.muted,
                          fontFamily: "monospace", fontSize: "0.72rem", padding: "4px 10px",
                          borderRadius: 4, cursor: "pointer", transition: "all 0.15s ease",
                          fontWeight: active ? 600 : 400,
                        }}>{n.replace("Fed ", "F-").replace(" (FedAvg)", "")}</button>
                      );
                    })}
                  </div>
                </div>

                <div style={{ display: "grid", gridTemplateColumns: "1fr 260px", gap: 24 }}>
                  {/* Main matrix */}
                  <div style={{ overflowX: "auto" }}>
                    <table style={{ borderCollapse: "separate", borderSpacing: 1, fontFamily: "monospace", fontSize: "0.72rem" }}>
                      <thead><tr>
                        <th style={{ padding: "4px 8px" }}></th>
                        {selectedCm.classes.map(c => (
                          <th key={c} style={{ padding: "3px 4px", color: REL_COLOR[c] || C.muted, fontSize: "0.66rem", writingMode: "vertical-rl", textOrientation: "mixed", maxWidth: 28, height: 90, fontWeight: 500 }}>{c}</th>
                        ))}
                        <th style={{ padding: "3px 8px", color: C.muted, fontSize: "0.72rem", fontWeight: 600 }}>Recall</th>
                      </tr></thead>
                      <tbody>{selectedCm.matrix.map((row, i) => {
                        const rowSum = row.reduce((a, b) => a + b, 0);
                        const recall = rowSum > 0 ? (row[i] / rowSum * 100) : 0;
                        return (
                          <tr key={i} style={selectedCm.classes[i] === "no_edge" ? { borderTop: `2px solid ${C.muted}44` } : undefined}>
                            <td style={{ padding: "4px 8px", color: REL_COLOR[selectedCm.classes[i]] || C.text, fontWeight: 600, fontSize: "0.72rem", whiteSpace: "nowrap" }}>{selectedCm.classes[i]}</td>
                            {row.map((val, j) => {
                              const isDiag = i === j;
                              const maxOff = Math.max(1, ...selectedCm.matrix.flatMap((r, ri) => r.filter((_, ci) => ri !== ci)));
                              const pct = rowSum > 0 ? (val / rowSum * 100) : 0;
                              const bg = isDiag
                                ? (pct >= 80 ? C.green + "35" : pct >= 60 ? C.cyan + "28" : pct >= 30 ? C.orange + "25" : C.red + "25")
                                : (val > 0 ? C.red + Math.min(Math.round(val / maxOff * 45) + 10, 55).toString(16) : "transparent");
                              return (
                                <td key={j} style={{
                                  padding: "3px 4px", textAlign: "center", background: bg,
                                  color: isDiag ? (pct >= 60 ? C.green : C.orange) : (val > 0 ? C.red : C.muted + "22"),
                                  fontWeight: isDiag ? 700 : 400, minWidth: 40, fontSize: "0.72rem",
                                  borderRadius: 2,
                                }}>
                                  {val > 0 ? val.toLocaleString() : "·"}
                                </td>
                              );
                            })}
                            <td style={{ padding: "4px 8px", textAlign: "right", color: recall >= 80 ? C.green : recall >= 60 ? C.cyan : recall >= 30 ? C.orange : C.red, fontWeight: 600, fontSize: "0.72rem", borderLeft: `1px solid ${C.border}33` }}>
                              {recall.toFixed(1)}%
                            </td>
                          </tr>
                        );
                      })}</tbody>
                      {/* Precision row */}
                      <tfoot>
                        <tr style={{ borderTop: `2px solid ${C.muted}44` }}>
                          <td style={{ padding: "4px 8px", color: C.muted, fontSize: "0.72rem", fontWeight: 600 }}>Prec.</td>
                          {selectedCm.classes.map((_, j) => {
                            const colSum = selectedCm.matrix.reduce((s, row) => s + row[j], 0);
                            const prec = colSum > 0 ? (selectedCm.matrix[j]?.[j] || 0) / colSum * 100 : 0;
                            return (
                              <td key={j} style={{ padding: "4px 4px", textAlign: "center", color: prec >= 80 ? C.green : prec >= 60 ? C.cyan : prec >= 30 ? C.orange : C.red, fontSize: "0.72rem", fontWeight: 600, borderTop: `1px solid ${C.border}33` }}>
                                {colSum > 0 ? prec.toFixed(0) + "%" : "—"}
                              </td>
                            );
                          })}
                          <td></td>
                        </tr>
                      </tfoot>
                    </table>
                  </div>

                  {/* Side panel: per-class recall bars */}
                  <div>
                    <div style={{ fontFamily: "monospace", fontSize: "0.72rem", color: C.muted, marginBottom: 12, letterSpacing: "0.08em", fontWeight: 600 }}>PER-CLASS RECALL</div>
                    {selectedCm.classes.map((cls, i) => {
                      const rowSum = selectedCm.matrix[i].reduce((a, b) => a + b, 0);
                      const recall = rowSum > 0 ? (selectedCm.matrix[i][i] / rowSum * 100) : 0;
                      const barColor = recall >= 80 ? C.green : recall >= 60 ? C.cyan : recall >= 30 ? C.orange : C.red;
                      return (
                        <div key={cls} style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 6 }}>
                          <div style={{ width: 110, fontFamily: "monospace", fontSize: "0.68rem", color: REL_COLOR[cls] || C.muted, textAlign: "right", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", fontWeight: 500 }}>{cls}</div>
                          <div style={{ flex: 1, height: 14, background: C.border + "22", borderRadius: 3, overflow: "hidden" }}>
                            <div style={{ width: `${recall}%`, height: "100%", background: `linear-gradient(90deg, ${barColor}aa, ${barColor})`, borderRadius: 3, boxShadow: `0 0 6px ${barColor}33`, transition: "width 0.3s ease" }} />
                          </div>
                          <div style={{ width: 38, fontFamily: "monospace", fontSize: "0.72rem", color: barColor, fontWeight: 700, textAlign: "right" }}>{recall.toFixed(0)}%</div>
                        </div>
                      );
                    })}
                    {/* Summary stats */}
                    {(() => {
                      const total = selectedCm.matrix.reduce((s, row) => s + row.reduce((a, b) => a + b, 0), 0);
                      const correct = selectedCm.matrix.reduce((s, row, i) => s + (row[i] || 0), 0);
                      const acc = total > 0 ? (correct / total * 100) : 0;
                      const recalls = selectedCm.classes.map((_, i) => {
                        const rs = selectedCm.matrix[i].reduce((a, b) => a + b, 0);
                        return rs > 0 ? selectedCm.matrix[i][i] / rs : 0;
                      });
                      const macroRecall = recalls.length ? (recalls.reduce((a, b) => a + b, 0) / recalls.length * 100) : 0;
                      const zeroClasses = recalls.filter(r => r < 0.01).length;
                      return (
                        <div style={{ marginTop: 16, padding: "10px 12px", background: C.bg, border: `1px solid ${C.border}44`, borderRadius: 6 }}>
                          <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                            <span style={{ fontFamily: "monospace", fontSize: "0.72rem", color: C.muted }}>Overall Acc</span>
                            <span style={{ fontFamily: "monospace", fontSize: "0.72rem", color: acc >= 70 ? C.green : C.cyan, fontWeight: 700 }}>{acc.toFixed(1)}%</span>
                          </div>
                          <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                            <span style={{ fontFamily: "monospace", fontSize: "0.72rem", color: C.muted }}>Macro Recall</span>
                            <span style={{ fontFamily: "monospace", fontSize: "0.72rem", color: macroRecall >= 60 ? C.cyan : C.orange, fontWeight: 700 }}>{macroRecall.toFixed(1)}%</span>
                          </div>
                          <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                            <span style={{ fontFamily: "monospace", fontSize: "0.72rem", color: C.muted }}>Samples</span>
                            <span style={{ fontFamily: "monospace", fontSize: "0.72rem", color: C.text, fontWeight: 600 }}>{total.toLocaleString()}</span>
                          </div>
                          {zeroClasses > 0 && (
                            <div style={{ display: "flex", justifyContent: "space-between" }}>
                              <span style={{ fontFamily: "monospace", fontSize: "0.72rem", color: C.muted }}>Zero-recall</span>
                              <span style={{ fontFamily: "monospace", fontSize: "0.72rem", color: C.red, fontWeight: 600 }}>{zeroClasses} classes</span>
                            </div>
                          )}
                        </div>
                      );
                    })()}
                  </div>
                </div>
                <div style={{ fontFamily: "monospace", fontSize: "0.68rem", color: C.muted + "88", marginTop: 10 }}>
                  Rows = true class, columns = predicted. Recall = row diagonal %. Precision = column diagonal %.
                </div>
              </Panel>
            )}
          </div>
        );
      })()}

      </>)}

      {/* ══════════════ COMPARISON TABLE ══════════════ */}
      {mlSubSection === "comparison" && (<>

      {/* Full model comparison table */}
      <Panel>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10, flexWrap: "wrap", gap: 8 }}>
          <SL>All Models — Full Comparison Table</SL>
          <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
            <span style={{ color: C.muted, marginRight: 6, fontSize: "0.7rem", fontFamily: "monospace" }}>view:</span>
            {[["compact", "Compact"], ["full", "Full"]].map(([k, l]) => (
              <button
                key={k}
                onClick={() => setCmpView(k)}
                style={{
                  padding: "3px 10px",
                  background: cmpView === k ? C.cyan + "22" : "transparent",
                  border: `1px solid ${cmpView === k ? C.cyan : C.border}`,
                  color: cmpView === k ? C.cyan : C.muted,
                  fontFamily: "monospace",
                  fontSize: "0.7rem",
                  cursor: "pointer",
                  borderRadius: 3,
                }}
              >{l}</button>
            ))}
          </div>
        </div>
        {(() => {
          const withData = MULTICLASS_RESULTS.filter(d => d.accuracy !== null);
          // [key, header, tooltip] — tooltips explain the abbreviations on hover
          const allRelMetrics = [
            ["accuracy",   "Acc",  "Accuracy — overall fraction of correctly classified relations"],
            ["macroF1",    "F1",   "Macro F1 — unweighted mean of per-class F1 (sensitive to rare classes)"],
            ["precision",  "P",    "Macro Precision — unweighted mean of per-class precision"],
            ["recall",     "R",    "Macro Recall — unweighted mean of per-class recall"],
            ["weightedF1", "W-F1", "Weighted F1 — F1 weighted by class support"],
            ["kappa",      "κ",    "Cohen's Kappa — agreement corrected for chance"],
            ["mcc",        "MCC",  "Matthews Correlation Coefficient — balanced multi-class correlation (-1..1)"],
          ];
          const allTpMetrics = [
            ["typePairAcc",        "Acc",  "Type-Pair Accuracy — correctness of (source type, target type) prediction"],
            ["typePairMacroF1",    "F1",   "Type-Pair Macro F1"],
            ["typePairPrecision",  "P",    "Type-Pair Macro Precision"],
            ["typePairRecall",     "R",    "Type-Pair Macro Recall"],
            ["typePairWeightedF1", "W-F1", "Type-Pair Weighted F1"],
            ["typePairKappa",      "κ",    "Type-Pair Cohen's Kappa"],
            ["typePairMcc",        "MCC",  "Type-Pair Matthews Correlation Coefficient"],
          ];
          const allJointMetrics = [
            ["jointAcc", "Joint",  "Joint Accuracy — both relation type AND type-pair correct (test set)"],
            ["valJoint", "Val J.", "Validation Joint Accuracy — joint accuracy on held-out validation"],
            ["tpr",      "TPR",    "True Positive Rate (sensitivity) — recall on real edges"],
            ["tnr",      "TNR",    "True Negative Rate (specificity) — recall on non-edges (no_edge class)"],
          ];
          // Compact view keeps only the headline metrics: Acc, F1, Joint, TPR, TNR
          const compactKeys = new Set(["accuracy", "macroF1", "typePairAcc", "typePairMacroF1", "jointAcc", "tpr", "tnr"]);
          const filt = arr => cmpView === "compact" ? arr.filter(([k]) => compactKeys.has(k)) : arr;
          const relMetrics   = filt(allRelMetrics);
          const tpMetrics    = filt(allTpMetrics);
          const jointMetrics = filt(allJointMetrics);
          const allKeys = [...relMetrics, ...tpMetrics, ...jointMetrics].map(([k]) => k);

          // Per-column min/max for heatmap + best marker
          const colStats = {};
          allKeys.forEach(k => {
            const vals = withData.map(d => d[k]).filter(v => v != null);
            colStats[k] = vals.length ? { min: Math.min(...vals), max: Math.max(...vals) } : null;
          });

          const hexToRgb = hex => {
            const h = hex.replace("#", "");
            return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
          };

          const groupOrder = { baseline: 0, deep: 1, gnn: 2, federated: 3 };
          const modelOrder = {
            "R-GCN": 0, "GraphSAGE": 1, "GAT": 2,
            "Fed R-GCN (FedAvg)": 0, "Fed R-GCN (FedProx)": 1,
            "Fed GraphSAGE (FedAvg)": 2, "Fed GraphSAGE (FedProx)": 3,
            "Fed GAT (FedAvg)": 4, "Fed GAT (FedProx)": 5,
          };
          const sorted = [...withData]
            .map((d, i) => ({ ...d, _idx: i }))
            .sort((a, b) => {
              const ga = groupOrder[a.group] ?? 9, gb = groupOrder[b.group] ?? 9;
              if (ga !== gb) return ga - gb;
              const ma = modelOrder[a.model], mb = modelOrder[b.model];
              if (ma != null && mb != null) return ma - mb;
              if (ma != null) return -1;
              if (mb != null) return 1;
              return a._idx - b._idx;
            });
          let lastGroup = null;
          const colSpanTotal = 1 + relMetrics.length + tpMetrics.length + jointMetrics.length;

          // Cell: colour driven by (row tier × metric-group index).
          // Each metric group gets a flat shade of the tier's palette —
          // mild (Relation Type) → medium (Type Pair) → strong (Joint).
          const cellVal = (d, k, metricGroupIdx, isFirstInGroup) => {
            const val = d[k];
            if (val == null) return <td key={k} style={{ padding: "6px 8px", textAlign: "right", color: C.muted + "66", fontSize: "0.64rem", borderLeft: isFirstInGroup ? `1px solid ${C.border}30` : "none" }}>—</td>;
            const stats = colStats[k];
            const isBest = stats != null && Math.abs(val - stats.max) < 0.05;
            const isWorst = stats != null && Math.abs(val - stats.min) < 0.05;
            const palette = TIER_PALETTES[d.group] || TIER_PALETTES.baseline;
            const cellColor = palette[metricGroupIdx] || palette[0];
            const highlightColor = palette[0]; // mild shade reads best as an accent on darker tints
            const [r, g, b] = hexToRgb(cellColor);
            const bgAlpha = SHADE_ALPHAS[metricGroupIdx] ?? 0.22;
            const bg = `rgba(${r}, ${g}, ${b}, ${bgAlpha})`;
            const fgColor = isBest ? highlightColor : isWorst ? C.text + "88" : C.text;
            return (
              <td key={k} style={{
                padding: "6px 8px",
                textAlign: "right",
                color: fgColor,
                fontWeight: isBest ? 700 : 500,
                fontSize: "0.64rem",
                background: bg,
                whiteSpace: "nowrap",
                borderLeft: isFirstInGroup ? `1px solid ${C.border}30` : "none",
                borderBottom: isBest ? `2px solid ${highlightColor}88` : "none",
              }}>
                {isBest && <span style={{ color: highlightColor, marginRight: 2, textShadow: `0 0 8px ${highlightColor}66` }}>★</span>}
                {val.toFixed(1)}%
              </td>
            );
          };

          const metricTh = (color, h, tip, divider) => (
            <th key={color + h + (divider || "")} title={tip} style={{
              padding: "6px 8px",
              textAlign: "right",
              color: color + "bb",
              fontWeight: 500,
              fontSize: "0.62rem",
              cursor: "help",
              letterSpacing: "0.02em",
              borderBottom: `1px solid ${C.border}44`,
              borderLeft: divider === "left" ? `1px solid ${C.border}30` : "none",
            }}>{h}</th>
          );

          let rowIdx = 0;
          return (
            <>
              <div style={{ overflowX: "auto", borderRadius: 6, border: `1px solid ${C.border}44` }}>
                <table style={{ width: "100%", borderCollapse: "collapse", fontFamily: "monospace", fontSize: "0.64rem" }}>
                  <thead>
                    {/* Group header row */}
                    <tr style={{ background: C.bg + "cc" }}>
                      <th style={{ padding: "10px 10px", textAlign: "left", color: C.muted + "88", fontSize: "0.58rem", letterSpacing: "0.08em", fontWeight: 400, borderBottom: `1px solid ${C.border}44` }}>MODEL</th>
                      <th colSpan={relMetrics.length} style={{ padding: "10px 8px", textAlign: "center", color: C.text + "cc", background: "rgba(255,255,255,0.025)", borderBottom: `2px solid ${C.text}44`, letterSpacing: "0.14em", fontSize: "0.66rem", fontWeight: 700 }}>Relation Type</th>
                      <th colSpan={tpMetrics.length} style={{ padding: "10px 8px", textAlign: "center", color: C.text + "cc", background: "rgba(255,255,255,0.025)", borderBottom: `2px solid ${C.text}44`, letterSpacing: "0.14em", fontSize: "0.66rem", fontWeight: 700, borderLeft: `1px solid ${C.border}30` }}>Type Pair</th>
                      <th colSpan={jointMetrics.length} style={{ padding: "10px 8px", textAlign: "center", color: C.text + "cc", background: "rgba(255,255,255,0.025)", borderBottom: `2px solid ${C.text}44`, letterSpacing: "0.14em", fontSize: "0.66rem", fontWeight: 700, borderLeft: `1px solid ${C.border}30` }}>Joint & Link Det.</th>
                    </tr>
                    {/* Metric header row */}
                    <tr style={{ background: C.panel }}>
                      <th style={{ padding: "6px 10px", textAlign: "left", color: C.muted + "88", fontWeight: 400, fontSize: "0.58rem" }}></th>
                      {relMetrics.map(([, h, tip], idx) => metricTh(C.muted + "cc", h, tip, idx === 0 ? null : null))}
                      {tpMetrics.map(([, h, tip], idx) => metricTh(C.muted + "cc", h, tip, idx === 0 ? "left" : null))}
                      {jointMetrics.map(([, h, tip], idx) => metricTh(C.muted + "cc", h, tip, idx === 0 ? "left" : null))}
                    </tr>
                  </thead>
                  <tbody>
                    {sorted.map((d, i) => {
                      const gc = GROUP_COLOR[d.group] || C.muted;
                      const showGroupHeader = d.group !== lastGroup;
                      if (showGroupHeader) rowIdx = 0;
                      lastGroup = d.group;
                      const groupLabels = { baseline: "Baseline Models", deep: "Deep Learning", gnn: "GNN (Centralized)", federated: "GNN (Federated)" };
                      const isEven = rowIdx % 2 === 0;
                      rowIdx++;
                      return (
                        <React.Fragment key={i}>
                          {showGroupHeader && (
                            <tr><td colSpan={colSpanTotal} style={{
                              padding: "12px 10px 5px",
                              color: gc,
                              fontSize: "0.62rem",
                              letterSpacing: "0.16em",
                              borderTop: i > 0 ? `1px solid ${C.border}33` : "none",
                              fontWeight: 700,
                              background: `linear-gradient(90deg, ${gc}0a 0%, transparent 60%)`,
                            }}>// {groupLabels[d.group] || d.group}</td></tr>
                          )}
                          <tr className="tbl-row" style={{
                            borderBottom: `1px solid ${C.border}14`,
                            cursor: "default",
                            background: isEven ? "transparent" : C.border + "0a",
                          }}>
                            <td style={{
                              padding: "6px 10px 6px 14px",
                              color: C.text,
                              fontWeight: 600,
                              whiteSpace: "nowrap",
                              borderLeft: `3px solid ${gc}88`,
                              fontSize: "0.64rem",
                            }}>{d.model}</td>
                            {relMetrics.map(([k], idx) => cellVal(d, k, 0, false))}
                            {tpMetrics.map(([k], idx) => cellVal(d, k, 1, idx === 0))}
                            {jointMetrics.map(([k], idx) => cellVal(d, k, 2, idx === 0))}
                          </tr>
                        </React.Fragment>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {/* Reading guide */}
              <div style={{
                marginTop: 10,
                padding: "8px 12px",
                background: C.panel,
                border: `1px solid ${C.border}44`,
                borderRadius: 4,
                fontSize: "0.62rem",
                color: C.muted,
                fontFamily: "monospace",
                display: "flex",
                gap: 20,
                flexWrap: "wrap",
                alignItems: "center",
              }}>
                <span><span style={{ color: C.text, fontWeight: 700 }}>★</span> best in column</span>
                <span>hover metric headers for definitions</span>
                <span style={{ color: C.muted + "99", marginLeft: "auto" }}>colour = model tier · shade = metric group (light → dark: Relation · Type Pair · Joint)</span>
                <span style={{ display: "flex", gap: 10, flexWrap: "wrap", width: "100%", marginTop: 4 }}>
                  {[
                    { label: "Baseline",       g: "baseline"  },
                    { label: "Deep Learning",  g: "deep"      },
                    { label: "GNN Centralized",g: "gnn"       },
                    { label: "GNN Federated",  g: "federated" },
                  ].map(({ label, g }) => (
                    <span key={g} style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                      <span style={{ display: "inline-flex", gap: 2 }}>
                        {TIER_PALETTES[g].map((hex, i) => (
                          <span key={i} style={{ display: "inline-block", width: 10, height: 10, borderRadius: 2, background: hex }} />
                        ))}
                      </span>
                      <span style={{ marginLeft: 4 }}>{label}</span>
                    </span>
                  ))}
                </span>
              </div>
            </>
          );
        })()}
      </Panel>

      </>)}

      {/* ══════════════ SIGNIFICANCE ══════════════ */}
      {mlSubSection === "significance" && <SignificanceSection MULTICLASS_RESULTS={MULTICLASS_RESULTS} />}

      {/* ══════════════ TRAINING ══════════════ */}
      {mlSubSection === "training" && (<>

      {(() => {
        const modelsWithDiag = MULTICLASS_RESULTS.filter(d => d.trainingDiagnostics);
        const modelsWithHist = MULTICLASS_RESULTS.filter(d => d.trainingHistory?.length > 0);
        if (!modelsWithDiag.length) return null;

        const fmtTime = s => {
          if (s == null) return "—";
          if (s < 60) return s.toFixed(1) + "s";
          if (s < 3600) return (s / 60).toFixed(1) + "m";
          return (s / 3600).toFixed(2) + "h";
        };
        const fmtParams = n => {
          if (n == null) return "—";
          if (n >= 1e6) return (n / 1e6).toFixed(1) + "M";
          if (n >= 1e3) return (n / 1e3).toFixed(0) + "K";
          return n.toLocaleString();
        };

        const dlHist = modelsWithHist.filter(d => d.group === "deep" && d.trainingHistory?.[0]?.epoch != null);
        const gnnHist = modelsWithHist.filter(d => d.group === "gnn" && d.trainingHistory?.[0]?.epoch != null);
        const fedHist = modelsWithHist.filter(d => d.group === "federated" && d.trainingHistory?.[0]?.round != null);
        const histColorsExact = { "MLP": C.orange, "LSTM": C.yellow, "CNN": C.pink, "R-GCN": C.cyan, "GraphSAGE": C.green, "GAT": "#3a86ff" };
        const isFedProx = (m) => m.includes("FedProx");
        const getHistColor = (m) => {
          if (histColorsExact[m]) return histColorsExact[m];
          const fp = isFedProx(m);
          if (m.includes("R-GCN"))      return fp ? C.orange : C.cyan;
          if (m.includes("GraphSAGE"))  return fp ? C.pink   : C.green;
          if (m.includes("GAT"))        return fp ? C.yellow  : C.purple;
          return C.muted;
        };
        const histColors = new Proxy({}, { get: (_, k) => getHistColor(k) });

        // Aggregate stats
        const totalTime = modelsWithDiag.reduce((s, d) => s + (d.trainingDiagnostics.training_time_seconds || 0), 0);
        const totalParams = modelsWithDiag.reduce((s, d) => s + (d.trainingDiagnostics.num_parameters || d.trainingDiagnostics.trainable_parameters || 0), 0);
        const fastestInf = modelsWithDiag.filter(d => d.trainingDiagnostics.inference_time_seconds).sort((a, b) => a.trainingDiagnostics.inference_time_seconds - b.trainingDiagnostics.inference_time_seconds)[0];
        const slowestTrain = modelsWithDiag.sort((a, b) => (b.trainingDiagnostics.training_time_seconds || 0) - (a.trainingDiagnostics.training_time_seconds || 0))[0];
        const maxTrainTime = Math.max(...modelsWithDiag.map(d => d.trainingDiagnostics.training_time_seconds || 0));

        // Group models by tier
        const tiers = [
          { key: "baseline", label: "Baseline", color: C.cyan, models: modelsWithDiag.filter(d => d.group === "baseline").sort((a, b) => (b.accuracy || 0) - (a.accuracy || 0)) },
          { key: "deep", label: "Deep Learning", color: C.pink, models: modelsWithDiag.filter(d => d.group === "deep").sort((a, b) => (b.accuracy || 0) - (a.accuracy || 0)) },
          { key: "gnn", label: "GNN Centralized", color: C.green, models: modelsWithDiag.filter(d => d.group === "gnn").sort((a, b) => (b.accuracy || 0) - (a.accuracy || 0)) },
          { key: "federated", label: "Federated", color: C.purple, models: modelsWithDiag.filter(d => d.group === "federated").sort((a, b) => (b.accuracy || 0) - (a.accuracy || 0)) },
        ].filter(t => t.models.length > 0);

        return (<>
          {/* ── Summary cards ──────────────────────────────────── */}
          <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 10 }}>
            {[
              [fmtTime(totalTime), "Total Training", `${modelsWithDiag.length} models`, C.cyan],
              [fmtTime(slowestTrain?.trainingDiagnostics.training_time_seconds), "Slowest", slowestTrain?.model, C.orange],
              [fmtTime(fastestInf?.trainingDiagnostics.inference_time_seconds), "Fastest Inference", fastestInf?.model, C.green],
              [fmtParams(totalParams), "Total Parameters", `${tiers.length} tiers`, C.purple],
            ].map(([v, l, s, c]) => {
              // Dark-safe accent remap for light mode (text/border on white)
              const cAccent = EDA_LIGHT ? ({[C.cyan]:"#0e7490",[C.orange]:"#c2410c",[C.green]:"#047857",[C.purple]:"#7e22ce"}[c] || c) : c;
              return (
              <LPanel key={l} glow={cAccent} style={{ padding: "11px 16px", ...(EDA_LIGHT ? {} : { background: c + "08" }) }}>
                <div style={{ color: EC.muted, fontSize: "0.69rem", fontFamily: "monospace" }}>{l}</div>
                <div style={{ color: cAccent, fontSize: "1.1rem", fontFamily: "monospace", fontWeight: 700 }}>{v}</div>
                <div style={{ color: EC.muted, fontSize: "0.69rem" }}>{s}</div>
              </LPanel>
            );})}
          </div>

          {/* ── Training time visual ──────────────────────────── */}
          <LPanel>
            <LSL>Training Time Comparison</LSL>
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {modelsWithDiag.sort((a, b) => (b.trainingDiagnostics.training_time_seconds || 0) - (a.trainingDiagnostics.training_time_seconds || 0)).map(d => {
                const td = d.trainingDiagnostics;
                const t = td.training_time_seconds || 0;
                const gc = (EDA_LIGHT ? GROUP_COLOR_LIGHT : GROUP_COLOR)[d.group] || EC.muted;
                const pct = maxTrainTime > 0 ? (t / maxTrainTime * 100) : 0;
                return (
                  <div key={d.model} style={{ display: "grid", gridTemplateColumns: "160px 1fr 60px 60px", alignItems: "center", gap: 10 }}>
                    <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: gc, fontWeight: 600, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{d.model}</div>
                    <div style={{ height: 14, background: EC.track, borderRadius: 3, overflow: "hidden", position: "relative" }}>
                      <div style={{ width: `${pct}%`, height: "100%", background: `linear-gradient(90deg, ${gc}cc, ${gc})`, borderRadius: 3, transition: "width 0.4s ease" }} />
                    </div>
                    <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: EC.text, fontWeight: 600, textAlign: "right" }}>{fmtTime(t)}</div>
                    <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: EC.muted, textAlign: "right" }}>
                      {td.inference_time_seconds != null ? fmtTime(td.inference_time_seconds) + " inf" : ""}
                    </div>
                  </div>
                );
              })}
            </div>
          </LPanel>

          {/* ── Cross-model comparison charts ─────────────────── */}
          {modelsWithDiag.length > 2 && (() => {
            const scatterData = modelsWithDiag.filter(d => d.accuracy != null).map(d => {
              const td = d.trainingDiagnostics || {};
              return {
                model: d.model,
                group: d.group,
                color: (EDA_LIGHT ? GROUP_COLOR_LIGHT : GROUP_COLOR)[d.group] || EC.muted,
                accuracy: d.accuracy,
                macroF1: d.macroF1 || 0,
                precision: d.precision || 0,
                recall: d.recall || 0,
                trainSec: td.training_time_seconds || 0.1,
                infSec: td.inference_time_seconds || 0.01,
                params: td.num_parameters || td.trainable_parameters || 0,
                efficiency: td.training_time_seconds > 0 ? (d.accuracy / (td.training_time_seconds / 60)) : 0,
              };
            });

            // Tier averages
            const tierGroups = ["baseline", "deep", "gnn", "federated"];
            const tierLabels = { baseline: "Baseline", deep: "Deep Learning", gnn: "GNN", federated: "Federated" };
            const tierAvg = tierGroups.map(g => {
              const models = scatterData.filter(d => d.group === g);
              if (!models.length) return null;
              const avg = (key) => models.reduce((s, d) => s + (d[key] || 0), 0) / models.length;
              return { tier: tierLabels[g], color: (EDA_LIGHT ? GROUP_COLOR_LIGHT : GROUP_COLOR)[g], Accuracy: +avg("accuracy").toFixed(1), "Macro F1": +avg("macroF1").toFixed(1), "Macro P": +avg("precision").toFixed(1), "Macro R": +avg("recall").toFixed(1), "Train (min)": +(models.reduce((s,d) => s + d.trainSec, 0) / models.length / 60).toFixed(1), models: models.length };
            }).filter(Boolean);

            // Efficiency data
            const effData = scatterData.filter(d => d.efficiency > 0).sort((a, b) => b.efficiency - a.efficiency).map(d => ({
              model: d.model.replace("Fed ", "F-").replace(" (FedProx)", " FP").replace(" (FedAvg)", " FA"),
              efficiency: +d.efficiency.toFixed(1),
              color: d.color,
              group: d.group,
            }));

            const CustomScatterTT = ({ payload }) => {
              if (!payload?.length) return null;
              const d = payload[0]?.payload;
              if (!d) return null;
              return <div style={{ background: C.bg, border: `1px solid ${EC.border}`, padding: "6px 10px", borderRadius: 4, fontFamily: "monospace", fontSize: "0.69rem" }}>
                <div style={{ color: d.color, fontWeight: 700 }}>{d.model}</div>
                {d.accuracy != null && <div style={{ color: EC.muted }}>Accuracy: {d.accuracy.toFixed(1)}%</div>}
                {d.trainSec != null && <div style={{ color: EC.muted }}>Train: {d.trainSec >= 60 ? (d.trainSec/60).toFixed(1) + "m" : d.trainSec.toFixed(1) + "s"}</div>}
                {d.params != null && d.params > 0 && <div style={{ color: EC.muted }}>Params: {fmtParams(d.params)}</div>}
              </div>;
            };

            return (<>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
                {/* Accuracy vs Training Time */}
                <LPanel>
                  <LSL>Accuracy vs Training Time</LSL>
                  <p style={{ color: EC.muted, fontSize: "0.69rem", fontFamily: "monospace", margin: "0 0 4px" }}>Top-left = high accuracy, fast training</p>
                  <ResponsiveContainer width="100%" height={280}>
                    <ScatterChart margin={{ top: 8, right: 15, left: 0, bottom: 36 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={EC.border} />
                      <XAxis type="number" dataKey="trainSec" name="Train" tick={{ fill: EC.muted, fontSize: 12, fontFamily: "monospace" }} tickFormatter={v => v >= 60 ? (v/60).toFixed(0) + "m" : v.toFixed(0) + "s"} scale="log" domain={["auto", "auto"]} label={{ value: "Training Time (log)", position: "bottom", offset: 8, fill: EC.muted, fontSize: 12, fontFamily: "monospace" }} />
                      <YAxis type="number" dataKey="accuracy" name="Accuracy" tick={{ fill: EC.muted, fontSize: 11 }} tickFormatter={v => v + "%"} domain={["auto", "auto"]} />
                      <ZAxis range={[60, 60]} />
                      <Tooltip content={<CustomScatterTT />} />
                      <Legend verticalAlign="bottom" wrapperStyle={{ fontFamily: "monospace", fontSize: "0.69rem", paddingTop: 16, lineHeight: "2" }} iconSize={10} formatter={v => <span style={{ marginLeft: 2, marginRight: 14 }}>{v}</span>} />
                      {tierGroups.map(g => {
                        const pts = scatterData.filter(d => d.group === g);
                        return pts.length > 0 ? <Scatter key={g} name={tierLabels[g]} data={pts} fill={(EDA_LIGHT ? GROUP_COLOR_LIGHT : GROUP_COLOR)[g]} fillOpacity={0.9} /> : null;
                      })}
                    </ScatterChart>
                  </ResponsiveContainer>
                </LPanel>

                {/* Parameters vs Accuracy */}
                <LPanel>
                  <LSL>Parameters vs Accuracy</LSL>
                  <p style={{ color: EC.muted, fontSize: "0.69rem", fontFamily: "monospace", margin: "0 0 4px" }}>Model complexity vs performance. Top-left = efficient.</p>
                  <ResponsiveContainer width="100%" height={280}>
                    <ScatterChart margin={{ top: 8, right: 15, left: 0, bottom: 36 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={EC.border} />
                      <XAxis type="number" dataKey="params" name="Parameters" tick={{ fill: EC.muted, fontSize: 12, fontFamily: "monospace" }} tickFormatter={v => v >= 1e6 ? (v/1e6).toFixed(1) + "M" : v >= 1e3 ? (v/1e3).toFixed(0) + "K" : v} scale="log" domain={["auto", "auto"]} label={{ value: "Parameters (log)", position: "bottom", offset: 8, fill: EC.muted, fontSize: 12, fontFamily: "monospace" }} />
                      <YAxis type="number" dataKey="accuracy" name="Accuracy" tick={{ fill: EC.muted, fontSize: 11 }} tickFormatter={v => v + "%"} domain={["auto", "auto"]} />
                      <ZAxis range={[60, 60]} />
                      <Tooltip content={<CustomScatterTT />} />
                      <Legend verticalAlign="bottom" wrapperStyle={{ fontFamily: "monospace", fontSize: "0.69rem", paddingTop: 16, lineHeight: "2" }} iconSize={10} formatter={v => <span style={{ marginLeft: 2, marginRight: 14 }}>{v}</span>} />
                      {tierGroups.map(g => {
                        const pts = scatterData.filter(d => d.group === g && d.params > 0);
                        return pts.length > 0 ? <Scatter key={g} name={tierLabels[g]} data={pts} fill={(EDA_LIGHT ? GROUP_COLOR_LIGHT : GROUP_COLOR)[g]} fillOpacity={0.9} /> : null;
                      })}
                    </ScatterChart>
                  </ResponsiveContainer>
                </LPanel>
              </div>

              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
                {/* Training Efficiency */}
                <LPanel>
                  <LSL>Training Efficiency (Accuracy / Minute)</LSL>
                  <p style={{ color: EC.muted, fontSize: "0.69rem", fontFamily: "monospace", margin: "0 0 4px" }}>Higher = more accuracy per minute of training</p>
                  <ResponsiveContainer width="100%" height={Math.max(180, effData.length * 26 + 50)}>
                    <BarChart data={effData} layout="vertical" margin={{ top: 4, right: 45, left: 5, bottom: 20 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={EC.border} />
                      <XAxis type="number" scale="log" domain={[1, "auto"]} tick={{ fill: EC.muted, fontSize: 11 }} tickFormatter={v => v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(0) : v.toFixed(1)} label={{ value: "Acc% / min (log)", position: "bottom", offset: 4, fill: EC.muted, fontSize: 12, fontFamily: "monospace" }} />
                      <YAxis type="category" dataKey="model" tick={{ fill: EC.muted, fontSize: 11, fontFamily: "monospace" }} width={125} />
                      <Tooltip contentStyle={{ background: C.bg, border: `1px solid ${EC.border}`, fontFamily: "monospace", fontSize: "0.69rem" }} formatter={v => v.toFixed(1) + " acc%/min"} />
                      <Bar dataKey="efficiency" radius={[0, 3, 3, 0]} label={{ position: "right", fill: EC.text, fontSize: 12, fontFamily: "monospace", formatter: v => v.toFixed(1) }}>
                        {effData.map((d, i) => <Cell key={i} fill={d.color} fillOpacity={0.75} />)}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </LPanel>

                {/* Tier Average Summary */}
                <LPanel>
                  <LSL>Tier Average Comparison</LSL>
                  <p style={{ color: EC.muted, fontSize: "0.69rem", fontFamily: "monospace", margin: "0 0 4px" }}>Mean accuracy, F1, precision & recall per tier</p>
                  <ResponsiveContainer width="100%" height={260}>
                    <BarChart data={tierAvg} margin={{ top: 38, right: 10, left: -5, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={EC.border} />
                      <XAxis dataKey="tier" tick={{ fill: EC.muted, fontSize: 12, fontFamily: "monospace" }} />
                      <YAxis domain={[Math.max(0, Math.floor((Math.min(...tierAvg.flatMap(d => [d.Accuracy, d["Macro F1"], d["Macro P"], d["Macro R"]]).filter(Boolean)) - 10) / 10) * 10), 100]} tick={{ fill: EC.muted, fontSize: 11 }} tickFormatter={v => v + "%"} />
                      <Tooltip contentStyle={{ background: C.bg, border: `1px solid ${EC.border}`, fontFamily: "monospace", fontSize: "0.69rem" }} />
                      <Bar dataKey="Accuracy" fill={C.cyan} fillOpacity={0.85} radius={[3,3,0,0]} label={{ position: "top", fill: C.cyan, fontSize: 11, fontFamily: "monospace", formatter: v => v?.toFixed(1) + "%", angle: -90, dx: 0, dy: -14 }} />
                      <Bar dataKey="Macro F1" fill={C.green} fillOpacity={0.85} radius={[3,3,0,0]} label={{ position: "top", fill: C.green, fontSize: 11, fontFamily: "monospace", formatter: v => v?.toFixed(1) + "%", angle: -90, dx: 0, dy: -14 }} />
                      <Bar dataKey="Macro P" fill={"#22d3ee"} fillOpacity={0.85} radius={[3,3,0,0]} label={{ position: "top", fill: "#22d3ee", fontSize: 11, fontFamily: "monospace", formatter: v => v?.toFixed(1) + "%", angle: -90, dx: 0, dy: -14 }} />
                      <Bar dataKey="Macro R" fill={"#a78bfa"} fillOpacity={0.85} radius={[3,3,0,0]} label={{ position: "top", fill: "#a78bfa", fontSize: 11, fontFamily: "monospace", formatter: v => v?.toFixed(1) + "%", angle: -90, dx: 0, dy: -14 }} />
                      <Legend iconType="circle" wrapperStyle={{ fontFamily: "monospace", fontSize: "0.69rem" }} />
                    </BarChart>
                  </ResponsiveContainer>
                </LPanel>
              </div>
            </>);
          })()}

          {/* ── Per-tier detail cards ─────────────────────────── */}
          {tiers.map(tier => (
            <LPanel key={tier.key} glow={tier.color}>
              <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 12 }}>
                <LSL style={{ margin: 0 }}>{tier.label}</LSL>
                <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: EC.muted }}>{tier.models.length} model{tier.models.length > 1 ? "s" : ""} · Training Diagnostics</span>
              </div>
              <div style={{ display: "grid", gridTemplateColumns: `repeat(${Math.min(tier.models.length, 3)}, 1fr)`, gap: 12 }}>
                {tier.models.map(d => {
                  const td = d.trainingDiagnostics;
                  const cfg = d.config || {};
                  const gc = tier.color;

                  // Build key-value pairs depending on tier
                  const kvs = [];
                  const mp = cfg.model_params || {};
                  kvs.push(["Train time", fmtTime(td.training_time_seconds)]);
                  if (td.per_epoch_seconds) kvs.push(["Per epoch", fmtTime(td.per_epoch_seconds)]);
                  else if (td.training_time_seconds && td.total_epochs) kvs.push(["Per epoch", fmtTime(td.training_time_seconds / td.total_epochs)]);
                  kvs.push(["Inference", fmtTime(td.inference_time_seconds)]);
                  if (td.num_train_samples) kvs.push(["Train samples", td.num_train_samples.toLocaleString()]);
                  if (td.num_features) kvs.push(["Features", td.num_features]);
                  if (td.total_epochs) kvs.push(["Epochs", `${td.total_epochs} (best: ${td.best_epoch || "—"})`]);
                  if (td.num_rounds_completed) kvs.push(["Rounds", `${td.num_rounds_completed} (conv: ${td.convergence_round || "—"})`]);
                  if (td.local_epochs_per_round) kvs.push(["Local epochs", td.local_epochs_per_round]);
                  if (td.num_parameters || td.trainable_parameters) kvs.push(["Parameters", fmtParams(td.num_parameters || td.trainable_parameters)]);
                  if (td.peak_memory_mb) kvs.push(["Peak memory", td.peak_memory_mb.toFixed(0) + " MB"]);

                  // Config/hyperparams — check both cfg, cfg.model_params, and td
                  const nEst = cfg.n_estimators || mp.n_estimators || td.n_estimators;
                  const maxD = cfg.max_depth || mp.max_depth || td.max_depth;
                  const lr = cfg.learning_rate || mp.learning_rate || td.learning_rate;
                  if (nEst) kvs.push(["Estimators", nEst]);
                  if (maxD) kvs.push(["Max depth", maxD]);
                  if (lr) kvs.push(["Learning rate", typeof lr === "number" && lr < 0.01 ? lr.toExponential(1) : lr]);
                  if (cfg.hidden_dim) kvs.push(["Hidden dim", cfg.hidden_dim]);
                  if (cfg.num_layers) kvs.push(["Layers", cfg.num_layers]);
                  if (cfg.dropout != null) kvs.push(["Dropout", cfg.dropout]);
                  if (cfg.batch_size || mp.batch_size) kvs.push(["Batch size", cfg.batch_size || mp.batch_size]);
                  if (cfg.patience) kvs.push(["Patience", cfg.patience]);
                  if (cfg.strategy) kvs.push(["Strategy", cfg.strategy]);
                  if (cfg.num_clients) kvs.push(["Clients", cfg.num_clients]);
                  if (cfg.num_rounds) kvs.push(["Max rounds", cfg.num_rounds]);
                  if (cfg.local_epochs && !td.local_epochs_per_round) kvs.push(["Local epochs", cfg.local_epochs]);
                  if (cfg.gat_heads) kvs.push(["GAT heads", cfg.gat_heads]);
                  if (cfg.num_bases) kvs.push(["R-GCN bases", cfg.num_bases]);
                  if (cfg.seed || mp.seed) kvs.push(["Seed", cfg.seed || mp.seed]);
                  if (cfg.test_size) kvs.push(["Test/Val split", `${(cfg.test_size*100).toFixed(0)}% / ${((cfg.val_size||0)*100).toFixed(0)}%`]);
                  if (cfg.debiased_sampling != null) kvs.push(["Debiased neg.", cfg.debiased_sampling ? "✓" : "✕"]);
                  if (cfg.use_class_weights != null) kvs.push(["Class weights", cfg.use_class_weights ? "✓" : "✕"]);
                  if (cfg.loss_weight_relation != null) kvs.push(["Loss wt (rel)", cfg.loss_weight_relation]);
                  if (cfg.predictor_hidden) kvs.push(["Predictor hidden", cfg.predictor_hidden]);

                  // Communication (federated)
                  const cm = d.communicationMetrics;
                  if (cm) {
                    kvs.push(["Total comm.", (cm.total_megabytes || 0).toFixed(0) + " MB"]);
                    kvs.push(["Per round", (cm.bytes_per_round / 1024 / 1024).toFixed(1) + " MB"]);
                  }

                  return (
                    <div key={d.model} style={{ padding: "12px 14px", background: gc + "08", border: `1px solid ${gc}22`, borderRadius: 6 }}>
                      <div style={{ fontFamily: "'JetBrains Mono',monospace", fontWeight: 700, color: gc, fontSize: "0.8rem", marginBottom: 10 }}>{d.model}</div>
                      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "3px 12px" }}>
                        {kvs.map(([k, v]) => (
                          <React.Fragment key={k}>
                            <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: EC.muted }}>{k}</div>
                            <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: EC.text, fontWeight: 500, textAlign: "right" }}>{String(v)}</div>
                          </React.Fragment>
                        ))}
                      </div>
                      {/* Accuracy bar */}
                      {d.accuracy != null && (
                        <div style={{ marginTop: 8 }}>
                          <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 2 }}>
                            <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: EC.muted }}>Rel. accuracy</span>
                            <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: gc, fontWeight: 700 }}>{d.accuracy.toFixed(1)}%</span>
                          </div>
                          <div style={{ height: 4, background: EC.border + "33", borderRadius: 2 }}>
                            <div style={{ width: `${d.accuracy}%`, height: "100%", background: gc, borderRadius: 2 }} />
                          </div>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
              {/* Mini comparison chart for this tier */}
              {tier.models.length > 1 && (() => {
                const compareData = tier.models.filter(d => d.accuracy != null).map(d => {
                  const td = d.trainingDiagnostics || {};
                  return {
                    model: d.model.replace("Fed ", "F-").replace(" (FedProx)", " FP").replace(" (FedAvg)", " FA"),
                    "Relation Type": d.accuracy,
                    "Type Pair": d.typePairAcc,
                    "RT F1": d.macroF1,
                    "TP F1": d.typePairMacroF1,
                    trainSec: td.training_time_seconds || 0,
                    infSec: td.inference_time_seconds || 0,
                  };
                });
                return (
                  <div style={{ marginTop: 10 }}>
                    <div>
                      <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: EC.muted, marginBottom: 4 }}>Training vs Inference Time</div>
                      <ResponsiveContainer width="100%" height={Math.max(170, compareData.length * 50 + 40)}>
                        <BarChart data={compareData} layout="vertical" margin={{ top: 5, right: 60, left: 10, bottom: 0 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke={EC.border} />
                          <XAxis type="number" tick={{ fill: EC.muted, fontSize: 11 }} tickFormatter={v => v >= 60 ? (v/60).toFixed(0) + "m" : v >= 1 ? v.toFixed(0) + "s" : (v*1000).toFixed(0) + "ms"} scale="log" domain={["auto", "auto"]} />
                          <YAxis type="category" dataKey="model" tick={{ fill: EC.muted, fontSize: 11, fontFamily: "monospace" }} width={140} interval={0} />
                          <Tooltip contentStyle={{ background: C.bg, border: `1px solid ${EC.border}`, fontFamily: "monospace", fontSize: "0.69rem" }} formatter={(v) => v >= 60 ? (v/60).toFixed(1) + "m" : v >= 1 ? v.toFixed(1) + "s" : (v*1000).toFixed(0) + "ms"} />
                          <Bar dataKey="trainSec" name="Train" fill={tier.color} fillOpacity={0.7} radius={[0,3,3,0]} label={{ position: "right", fill: tier.color, fontSize: 12, fontFamily: "monospace", formatter: v => v >= 60 ? (v/60).toFixed(1) + "m" : v.toFixed(1) + "s" }} />
                          <Bar dataKey="infSec" name="Inference" fill={C.yellow} fillOpacity={0.75} radius={[0,3,3,0]} label={{ position: "right", fill: C.yellow, fontSize: 12, fontFamily: "monospace", formatter: v => v >= 1 ? v.toFixed(1) + "s" : (v*1000).toFixed(0) + "ms" }} />
                          <Legend iconType="circle" wrapperStyle={{ fontFamily: "monospace", fontSize: "0.69rem" }} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                );
              })()}
            </LPanel>
          ))}

          {/* ── DL Training Curves ────────────────────────────── */}
          {dlHist.length > 0 && (() => {
            // Local light tokens — only this card. Doesn't affect other dark cards.
            const LC = EDA_LIGHT
              ? { panel: "#ffffff", border: "#d1d5db", text: "#0f172a", muted: "#374151" }
              : { panel: C.panel,   border: C.border,   text: C.text,     muted: C.muted    };
            // Text-safe stroke remap: same hue family, darker shade so lines read on white
            const histLightMap = {
              [C.orange]: "#c2410c", // orange-700 (MLP)
              [C.yellow]: "#15803d", // green-700  (LSTM — was amber, too close to orange)
              [C.pink]:   "#1d4ed8", // blue-700   (CNN  — was pink, too close to orange)
              [C.cyan]:   "#0e7490", // cyan-700
              [C.green]:  "#047857", // emerald-700
              [C.purple]: "#7e22ce", // purple-700
              "#3a86ff":  "#1d4ed8", // blue-700
              [C.muted]:  LC.muted,
            };
            const histLight = (m) => EDA_LIGHT
              ? (histLightMap[histColors[m]] || LC.muted)
              : (histColors[m] || LC.muted);
            const cardSL = { fontFamily: "'JetBrains Mono',monospace", fontSize: "0.69rem", color: LC.muted, letterSpacing: "0.18em", textTransform: "uppercase", marginBottom: 8, fontWeight: 700 };
            return (
            <div style={{ background: LC.panel, border: `1px solid ${LC.border}`, borderRadius: 8, padding: "16px 20px" }}>
              <div style={cardSL}>// Deep Learning — Epoch Curves</div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
                <div>
                  <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: LC.muted, marginBottom: 4 }}>Loss (train: solid, val: dashed)</div>
                  <ResponsiveContainer width="100%" height={200}>
                    <LineChart margin={{ top: 4, right: 22, left: 8, bottom: 24 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={LC.border} />
                      <XAxis dataKey="epoch" type="number" domain={["dataMin", "dataMax"]} tick={{ fill: LC.muted, fontSize: 11 }} allowDuplicatedCategory={false} label={{ value: "Epoch", position: "insideBottom", offset: -10, fontSize: 10, fill: LC.muted }} />
                      <YAxis tick={{ fill: LC.muted, fontSize: 11 }} label={{ value: "Loss", angle: -90, position: "insideLeft", offset: 18, style: { textAnchor: "middle", fontSize: 10, fill: LC.muted } }} />
                      <Tooltip contentStyle={{ background: LC.panel, border: `1px solid ${LC.border}`, fontFamily: "monospace", fontSize: "0.69rem", color: LC.text }} />
                      {dlHist.map(d => (
                        <React.Fragment key={d.model}>
                          <Line data={d.trainingHistory} dataKey="train_loss" name={d.model + " train"} stroke={histLight(d.model)} dot={false} strokeWidth={1.5} />
                          <Line data={d.trainingHistory} dataKey="val_loss" name={d.model + " val"} stroke={histLight(d.model)} dot={false} strokeWidth={1.5} strokeDasharray="4 2" />
                        </React.Fragment>
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
                <div>
                  <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: LC.muted, marginBottom: 4 }}>Relation accuracy (val)</div>
                  <ResponsiveContainer width="100%" height={200}>
                    <LineChart margin={{ top: 4, right: 22, left: 8, bottom: 24 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={LC.border} />
                      <XAxis dataKey="epoch" type="number" domain={["dataMin", "dataMax"]} tick={{ fill: LC.muted, fontSize: 11 }} allowDuplicatedCategory={false} label={{ value: "Epoch", position: "insideBottom", offset: -10, fontSize: 10, fill: LC.muted }} />
                      <YAxis tick={{ fill: LC.muted, fontSize: 11 }} tickFormatter={v => (v * 100).toFixed(0) + "%"} label={{ value: "Accuracy", angle: -90, position: "insideLeft", offset: 18, style: { textAnchor: "middle", fontSize: 10, fill: LC.muted } }} />
                      <Tooltip contentStyle={{ background: LC.panel, border: `1px solid ${LC.border}`, fontFamily: "monospace", fontSize: "0.69rem", color: LC.text }} formatter={v => (v * 100).toFixed(2) + "%"} />
                      {dlHist.map(d => (
                        <Line key={d.model} data={d.trainingHistory} dataKey="val_relation_accuracy" name={d.model} stroke={histLight(d.model)} dot={false} strokeWidth={1.5} />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, marginTop: 10 }}>
                <div>
                  <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: LC.muted, marginBottom: 4 }}>Joint accuracy (val)</div>
                  <ResponsiveContainer width="100%" height={200}>
                    <LineChart margin={{ top: 4, right: 22, left: 8, bottom: 24 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={LC.border} />
                      <XAxis dataKey="epoch" type="number" domain={["dataMin", "dataMax"]} tick={{ fill: LC.muted, fontSize: 11 }} allowDuplicatedCategory={false} label={{ value: "Epoch", position: "insideBottom", offset: -10, fontSize: 10, fill: LC.muted }} />
                      <YAxis tick={{ fill: LC.muted, fontSize: 11 }} tickFormatter={v => (v * 100).toFixed(0) + "%"} label={{ value: "Accuracy", angle: -90, position: "insideLeft", offset: 18, style: { textAnchor: "middle", fontSize: 10, fill: LC.muted } }} />
                      <Tooltip contentStyle={{ background: LC.panel, border: `1px solid ${LC.border}`, fontFamily: "monospace", fontSize: "0.69rem", color: LC.text }} formatter={v => (v * 100).toFixed(2) + "%"} />
                      {dlHist.map(d => (
                        <Line key={d.model} data={d.trainingHistory} dataKey="val_joint_accuracy" name={d.model} stroke={histLight(d.model)} dot={false} strokeWidth={1.5} />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
                <div>
                  <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: LC.muted, marginBottom: 4 }}>Type pair accuracy (val)</div>
                  <ResponsiveContainer width="100%" height={200}>
                    <LineChart margin={{ top: 4, right: 22, left: 8, bottom: 24 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={LC.border} />
                      <XAxis dataKey="epoch" type="number" domain={["dataMin", "dataMax"]} tick={{ fill: LC.muted, fontSize: 11 }} allowDuplicatedCategory={false} label={{ value: "Epoch", position: "insideBottom", offset: -10, fontSize: 10, fill: LC.muted }} />
                      <YAxis tick={{ fill: LC.muted, fontSize: 11 }} tickFormatter={v => (v * 100).toFixed(0) + "%"} domain={[0.4, 1.0]} label={{ value: "Accuracy", angle: -90, position: "insideLeft", offset: 18, style: { textAnchor: "middle", fontSize: 10, fill: LC.muted } }} />
                      <Tooltip contentStyle={{ background: LC.panel, border: `1px solid ${LC.border}`, fontFamily: "monospace", fontSize: "0.69rem", color: LC.text }} formatter={v => (v * 100).toFixed(2) + "%"} />
                      {dlHist.map(d => (
                        <Line key={d.model} data={d.trainingHistory} dataKey="val_type_pair_accuracy" name={d.model} stroke={histLight(d.model)} dot={false} strokeWidth={1.5} />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
              <div style={{ display: "flex", gap: 16, marginTop: 6, justifyContent: "center" }}>
                {dlHist.map(d => (
                  <span key={d.model} style={{ fontFamily: "monospace", fontSize: "0.69rem", display: "flex", alignItems: "center", gap: 5 }}>
                    <span style={{ width: 12, height: 2, background: histLight(d.model), display: "inline-block" }} />
                    <span style={{ color: histLight(d.model) }}>{d.model}</span>
                  </span>
                ))}
              </div>
            </div>
            );
          })()}

          {/* ── GNN Centralized Training Curves ──────────────── */}
          {gnnHist.length > 0 && (() => {
            const LC = EDA_LIGHT
              ? { panel: "#ffffff", border: "#d1d5db", text: "#0f172a", muted: "#374151" }
              : { panel: C.panel,   border: C.border,   text: C.text,     muted: C.muted    };
            // Text-safe stroke remap for GNN trio — teal / orange / purple for clear separation
            const histLightMap = {
              [C.cyan]:   "#0e7490", // teal-700  (R-GCN)
              [C.green]:  "#c2410c", // orange-700 (GraphSAGE — was green, too close to GAT blue)
              "#3a86ff":  "#7e22ce", // purple-700 (GAT)
              [C.orange]: "#c2410c",
              [C.pink]:   "#be185d",
              [C.yellow]: "#a16207",
              [C.purple]: "#7e22ce",
              [C.muted]:  LC.muted,
            };
            const histLight = (m) => EDA_LIGHT
              ? (histLightMap[histColors[m]] || LC.muted)
              : (histColors[m] || LC.muted);
            const cardSL = { fontFamily: "'JetBrains Mono',monospace", fontSize: "0.69rem", color: LC.muted, letterSpacing: "0.18em", textTransform: "uppercase", marginBottom: 8, fontWeight: 700 };
            return (
            <div style={{ background: LC.panel, border: `1px solid ${LC.border}`, borderRadius: 8, padding: "16px 20px" }}>
              <div style={cardSL}>// GNN Centralized — Epoch Curves</div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
                <div>
                  <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: LC.muted, marginBottom: 4 }}>Train loss</div>
                  <ResponsiveContainer width="100%" height={200}>
                    <LineChart margin={{ top: 4, right: 22, left: 8, bottom: 24 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={LC.border} />
                      <XAxis dataKey="epoch" type="number" domain={["dataMin", "dataMax"]} tick={{ fill: LC.muted, fontSize: 11 }} allowDuplicatedCategory={false} label={{ value: "Epoch", position: "insideBottom", offset: -10, fontSize: 10, fill: LC.muted }} />
                      <YAxis tick={{ fill: LC.muted, fontSize: 11 }} label={{ value: "Loss", angle: -90, position: "insideLeft", offset: 18, style: { textAnchor: "middle", fontSize: 10, fill: LC.muted } }} />
                      <Tooltip contentStyle={{ background: LC.panel, border: `1px solid ${LC.border}`, fontFamily: "monospace", fontSize: "0.69rem", color: LC.text }} />
                      {gnnHist.map(d => (
                        <Line key={d.model} data={d.trainingHistory} dataKey="train_loss" name={d.model} stroke={histLight(d.model)} dot={false} strokeWidth={1.5} />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
                <div>
                  <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: LC.muted, marginBottom: 4 }}>Relation accuracy (val)</div>
                  <ResponsiveContainer width="100%" height={200}>
                    <LineChart margin={{ top: 4, right: 22, left: 8, bottom: 24 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={LC.border} />
                      <XAxis dataKey="epoch" type="number" domain={["dataMin", "dataMax"]} tick={{ fill: LC.muted, fontSize: 11 }} allowDuplicatedCategory={false} label={{ value: "Epoch", position: "insideBottom", offset: -10, fontSize: 10, fill: LC.muted }} />
                      <YAxis tick={{ fill: LC.muted, fontSize: 11 }} tickFormatter={v => (v * 100).toFixed(0) + "%"} label={{ value: "Accuracy", angle: -90, position: "insideLeft", offset: 18, style: { textAnchor: "middle", fontSize: 10, fill: LC.muted } }} />
                      <Tooltip contentStyle={{ background: LC.panel, border: `1px solid ${LC.border}`, fontFamily: "monospace", fontSize: "0.69rem", color: LC.text }} formatter={v => (v * 100).toFixed(2) + "%"} />
                      {gnnHist.map(d => (
                        <Line key={d.model} data={d.trainingHistory} dataKey="val_rel_accuracy" name={d.model} stroke={histLight(d.model)} dot={false} strokeWidth={1.5} />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, marginTop: 10 }}>
                <div>
                  <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: LC.muted, marginBottom: 4 }}>Joint accuracy (val)</div>
                  <ResponsiveContainer width="100%" height={200}>
                    <LineChart margin={{ top: 4, right: 22, left: 8, bottom: 24 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={LC.border} />
                      <XAxis dataKey="epoch" type="number" domain={["dataMin", "dataMax"]} tick={{ fill: LC.muted, fontSize: 11 }} allowDuplicatedCategory={false} label={{ value: "Epoch", position: "insideBottom", offset: -10, fontSize: 10, fill: LC.muted }} />
                      <YAxis tick={{ fill: LC.muted, fontSize: 11 }} tickFormatter={v => (v * 100).toFixed(0) + "%"} label={{ value: "Accuracy", angle: -90, position: "insideLeft", offset: 18, style: { textAnchor: "middle", fontSize: 10, fill: LC.muted } }} />
                      <Tooltip contentStyle={{ background: LC.panel, border: `1px solid ${LC.border}`, fontFamily: "monospace", fontSize: "0.69rem", color: LC.text }} formatter={v => (v * 100).toFixed(2) + "%"} />
                      {gnnHist.map(d => (
                        <Line key={d.model} data={d.trainingHistory} dataKey="val_joint_accuracy" name={d.model} stroke={histLight(d.model)} dot={false} strokeWidth={1.5} />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
                <div>
                  <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: LC.muted, marginBottom: 4 }}>Type pair accuracy (val)</div>
                  <ResponsiveContainer width="100%" height={200}>
                    <LineChart margin={{ top: 4, right: 22, left: 8, bottom: 24 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={LC.border} />
                      <XAxis dataKey="epoch" type="number" domain={["dataMin", "dataMax"]} tick={{ fill: LC.muted, fontSize: 11 }} allowDuplicatedCategory={false} label={{ value: "Epoch", position: "insideBottom", offset: -10, fontSize: 10, fill: LC.muted }} />
                      <YAxis tick={{ fill: LC.muted, fontSize: 11 }} tickFormatter={v => (v * 100).toFixed(0) + "%"} domain={[0.8, 1.0]} label={{ value: "Accuracy", angle: -90, position: "insideLeft", offset: 18, style: { textAnchor: "middle", fontSize: 10, fill: LC.muted } }} />
                      <Tooltip contentStyle={{ background: LC.panel, border: `1px solid ${LC.border}`, fontFamily: "monospace", fontSize: "0.69rem", color: LC.text }} formatter={v => (v * 100).toFixed(2) + "%"} />
                      {gnnHist.map(d => (
                        <Line key={d.model} data={d.trainingHistory} dataKey="val_tp_accuracy" name={d.model} stroke={histLight(d.model)} dot={false} strokeWidth={1.5} />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
              <div style={{ display: "flex", gap: 16, marginTop: 6, justifyContent: "center" }}>
                {gnnHist.map(d => (
                  <span key={d.model} style={{ fontFamily: "monospace", fontSize: "0.69rem", display: "flex", alignItems: "center", gap: 5 }}>
                    <span style={{ width: 12, height: 2, background: histLight(d.model), display: "inline-block" }} />
                    <span style={{ color: histLight(d.model) }}>{d.model}</span>
                  </span>
                ))}
              </div>
            </div>
            );
          })()}

          {/* ── Federated Training Curves ─────────────────────── */}
          {fedHist.length > 0 && (() => {
            const LC = EDA_LIGHT
              ? { panel: "#ffffff", border: "#d1d5db", text: "#0f172a", muted: "#374151" }
              : { panel: C.panel,   border: C.border,   text: C.text,     muted: C.muted    };
            // Collapse FedAvg/FedProx pairs to one hue per architecture; dashed stroke already encodes the algorithm
            const histLight = (m) => {
              if (EDA_LIGHT) {
                if (m.includes("R-GCN"))     return "#0e7490"; // teal-700
                if (m.includes("GraphSAGE")) return "#c2410c"; // orange-700
                if (m.includes("GAT"))       return "#7e22ce"; // purple-700
                return LC.muted;
              }
              return histColors[m] || LC.muted;
            };
            const cardSL = { fontFamily: "'JetBrains Mono',monospace", fontSize: "0.69rem", color: LC.muted, letterSpacing: "0.18em", textTransform: "uppercase", marginBottom: 8, fontWeight: 700 };
            return (
            <div style={{ background: LC.panel, border: `1px solid ${LC.border}`, borderRadius: 8, padding: "16px 20px" }}>
              <div style={cardSL}>// Federated — Round Curves</div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
                <div>
                  <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: LC.muted, marginBottom: 4 }}>Avg train loss</div>
                  <ResponsiveContainer width="100%" height={180}>
                    <LineChart margin={{ top: 4, right: 22, left: 8, bottom: 24 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={LC.border} />
                      <XAxis dataKey="round" type="number" domain={["dataMin", "dataMax"]} tick={{ fill: LC.muted, fontSize: 11 }} allowDuplicatedCategory={false} label={{ value: "Round", position: "insideBottom", offset: -10, fontSize: 10, fill: LC.muted }} />
                      <YAxis tick={{ fill: LC.muted, fontSize: 11 }} label={{ value: "Loss", angle: -90, position: "insideLeft", offset: 18, style: { textAnchor: "middle", fontSize: 10, fill: LC.muted } }} />
                      <Tooltip contentStyle={{ background: LC.panel, border: `1px solid ${LC.border}`, fontFamily: "monospace", fontSize: "0.69rem", color: LC.text }} />
                      {fedHist.map(d => (<Line key={d.model} data={d.trainingHistory} dataKey="avg_train_loss" name={d.model} stroke={histLight(d.model)} dot={false} strokeWidth={1.5} strokeDasharray={isFedProx(d.model) ? "6 3" : undefined} />))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
                <div>
                  <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: LC.muted, marginBottom: 4 }}>Avg relation accuracy (val)</div>
                  <ResponsiveContainer width="100%" height={180}>
                    <LineChart margin={{ top: 4, right: 22, left: 8, bottom: 24 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={LC.border} />
                      <XAxis dataKey="round" type="number" domain={["dataMin", "dataMax"]} tick={{ fill: LC.muted, fontSize: 11 }} allowDuplicatedCategory={false} label={{ value: "Round", position: "insideBottom", offset: -10, fontSize: 10, fill: LC.muted }} />
                      <YAxis tick={{ fill: LC.muted, fontSize: 11 }} tickFormatter={v => (v * 100).toFixed(0) + "%"} label={{ value: "Accuracy", angle: -90, position: "insideLeft", offset: 18, style: { textAnchor: "middle", fontSize: 10, fill: LC.muted } }} />
                      <Tooltip contentStyle={{ background: LC.panel, border: `1px solid ${LC.border}`, fontFamily: "monospace", fontSize: "0.69rem", color: LC.text }} formatter={v => (v * 100).toFixed(2) + "%"} />
                      {fedHist.map(d => (<Line key={d.model} data={d.trainingHistory} dataKey="avg_val_relation_accuracy" name={d.model} stroke={histLight(d.model)} dot={false} strokeWidth={1.5} strokeDasharray={isFedProx(d.model) ? "6 3" : undefined} />))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, marginTop: 10 }}>
                <div>
                  <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: LC.muted, marginBottom: 4 }}>Avg joint accuracy (val)</div>
                  <ResponsiveContainer width="100%" height={180}>
                    <LineChart margin={{ top: 4, right: 22, left: 8, bottom: 24 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={LC.border} />
                      <XAxis dataKey="round" type="number" domain={["dataMin", "dataMax"]} tick={{ fill: LC.muted, fontSize: 11 }} allowDuplicatedCategory={false} label={{ value: "Round", position: "insideBottom", offset: -10, fontSize: 10, fill: LC.muted }} />
                      <YAxis tick={{ fill: LC.muted, fontSize: 11 }} tickFormatter={v => (v * 100).toFixed(0) + "%"} label={{ value: "Accuracy", angle: -90, position: "insideLeft", offset: 18, style: { textAnchor: "middle", fontSize: 10, fill: LC.muted } }} />
                      <Tooltip contentStyle={{ background: LC.panel, border: `1px solid ${LC.border}`, fontFamily: "monospace", fontSize: "0.69rem", color: LC.text }} formatter={v => (v * 100).toFixed(2) + "%"} />
                      {fedHist.map(d => (<Line key={d.model} data={d.trainingHistory} dataKey="avg_val_joint_accuracy" name={d.model} stroke={histLight(d.model)} dot={false} strokeWidth={1.5} strokeDasharray={isFedProx(d.model) ? "6 3" : undefined} />))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
                <div>
                  <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: LC.muted, marginBottom: 4 }}>Avg type pair accuracy (val)</div>
                  <ResponsiveContainer width="100%" height={180}>
                    <LineChart margin={{ top: 4, right: 22, left: 8, bottom: 24 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={LC.border} />
                      <XAxis dataKey="round" type="number" domain={["dataMin", "dataMax"]} tick={{ fill: LC.muted, fontSize: 11 }} allowDuplicatedCategory={false} label={{ value: "Round", position: "insideBottom", offset: -10, fontSize: 10, fill: LC.muted }} />
                      <YAxis tick={{ fill: LC.muted, fontSize: 11 }} tickFormatter={v => (v * 100).toFixed(0) + "%"} domain={[0.4, 1.0]} label={{ value: "Accuracy", angle: -90, position: "insideLeft", offset: 18, style: { textAnchor: "middle", fontSize: 10, fill: LC.muted } }} />
                      <Tooltip contentStyle={{ background: LC.panel, border: `1px solid ${LC.border}`, fontFamily: "monospace", fontSize: "0.69rem", color: LC.text }} formatter={v => (v * 100).toFixed(2) + "%"} />
                      {fedHist.map(d => (<Line key={d.model} data={d.trainingHistory} dataKey="avg_val_type_pair_accuracy" name={d.model} stroke={histLight(d.model)} dot={false} strokeWidth={1.5} strokeDasharray={isFedProx(d.model) ? "6 3" : undefined} />))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 16, marginTop: 8, justifyContent: "center" }}>
                {fedHist.map(d => {
                  const isProx = isFedProx(d.model);
                  return (
                    <span key={d.model} style={{ fontFamily: "monospace", fontSize: "0.69rem", display: "flex", alignItems: "center", gap: 5 }}>
                      <svg width="18" height="4" style={{ overflow: "visible" }}>
                        <line x1="0" y1="2" x2="18" y2="2" stroke={histLight(d.model)} strokeWidth="2" strokeDasharray={isProx ? "4 2" : undefined} />
                      </svg>
                      <span style={{ color: histLight(d.model) }}>{d.model}</span>
                    </span>
                  );
                })}
              </div>
            </div>
            );
          })()}
        </>);
      })()}

      </>)}

      {/* Pending panel — always visible */}
      {pendingModels.length > 0 && (
      <Panel style={{ padding: "12px 16px" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
          <SL style={{ margin: 0 }}>Pending</SL>
          {pendingModels.filter(m => !m.startsWith("Fed ")).map(m => (
            <span key={m} style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.green, background: C.green + "0a", border: `1px solid ${C.green}22`, padding: "2px 10px", borderRadius: 3 }}>{m}</span>
          ))}
          {pendingModels.filter(m => m.startsWith("Fed ")).map(m => (
            <span key={m} style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.purple, background: C.purple + "0a", border: `1px solid ${C.purple}22`, padding: "2px 10px", borderRadius: 3 }}>{m}</span>
          ))}
          <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, marginLeft: "auto" }}>
            Run <code style={{ color: C.cyan }}>hpc/job_gnn.sh</code> · <code style={{ color: C.purple }}>hpc/job_federated.sh</code>
          </span>
        </div>
      </Panel>
      )}
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// OVERVIEW
// ─────────────────────────────────────────────────────────────────────────────
const SOURCES = [
  { name: "MalwareBazaar",  color: "#ff4d6d", desc: "Malware samples & file hashes" },
  { name: "ThreatFox",      color: "#ff9f1c", desc: "IOC indicators & threat types"  },
  { name: "URLhaus",        color: "#2ec4b6", desc: "Malicious URLs & domains"        },
  { name: "AlienVault OTX", color: "#6a4c93", desc: "Community threat intelligence"  },
];
const STATS = [
  { label: "Nodes",     icon: "⬡", pipelineKey: "num_nodes" },
  { label: "Edges",     icon: "⟶", pipelineKey: "num_edges" },
  { label: "Samples",   icon: "⊕", pipelineKey: "total_samples" },
  { label: "Features",  icon: "∇", pipelineKey: "num_features" },
  { label: "Classes",   icon: "◈", pipelineKey: "num_type_pair_classes" },
  { label: "Relations", icon: "⟳", pipelineKey: "num_relation_classes" },
];

// ── D3-rendered PCA Scatter (matplotlib-quality) ──────────────────────

/* ═══════════════════════════════════════════════════════════════════════════
   EDA HELPERS (module-level to avoid remount on parent re-render)
   ═══════════════════════════════════════════════════════════════════════════ */

// ═══════════════════════════════════════════════════════════════════════════
//  ARTICLE MODE — temporary light theme for EDA cards.
//  Flip EDA_LIGHT to `false` to restore the dark cyberpunk look.
// ═══════════════════════════════════════════════════════════════════════════
const EDA_LIGHT = false;
const EC = EDA_LIGHT
  ? {
      panel:    "#ffffff",
      border:   "#d1d5db",    // stronger border
      text:     "#0f172a",    // near-black
      muted:    "#374151",    // axis labels, card labels
      subtle:   "#4b5563",    // description text
      gridline: "#e5e7eb",    // visible row separator on white
      zebra:    "#fafafa",    // subtle stripe for odd rows
      track:    "#f3f4f6",    // empty-bar / card tint (lighter than border)
    }
  : {
      panel:    C.panel,
      border:   C.border,
      text:     C.text,
      muted:    C.muted,
      subtle:   "#6e7681",
      gridline: C.border + "1a",           // ~10% alpha border (old behavior)
      zebra:    "rgba(255,255,255,0.025)", // old 2.5% white brightening
      track:    C.border,                  // old track used the border color
    };

// Editorial (Tableau-10-inspired) vs cyberpunk palettes, toggled by EDA_LIGHT
const EDA_PAL = EDA_LIGHT
  ? ["#e15759","#4e79a7","#59a14f","#ff9da7","#f28e2b","#76b7b2","#b07aa1","#edc948","#9c755f","#bab0ac"]
  : [C.red,"#3a86ff",C.green,C.pink,C.orange,C.cyan,C.purple,C.pink,C.yellow,"#bc8cff"];
const EDA_SRC_C = EDA_LIGHT
  ? { alienvault:"#0284c7", malwarebazaar:"#dc2626", threatfox:"#16a34a", urlhaus:"#9333ea" }
  : { alienvault:C.cyan,    malwarebazaar:C.red,    threatfox:C.green,    urlhaus:C.purple    };
const EDA_REL_C = EDA_LIGHT
  ? { HAS_IOC_TYPE:"#4e79a7", HAS_THREAT:"#e15759", HAS_TAG:"#59a14f", DELIVERS:"#ff9da7", CLASSIFIED_AS:"#f28e2b", REPORTS:"#76b7b2", HOSTED_ON:"#b07aa1", HAS_FILE_TYPE:"#edc948", no_edge:EC.subtle, ATTRIBUTED_TO:"#9c755f", MENTIONS:"#bab0ac" }
  : { HAS_IOC_TYPE:"#3a86ff", HAS_THREAT:"#ff4d6a", HAS_TAG:"#2ecc71", DELIVERS:"#ff69b4", CLASSIFIED_AS:"#ff9f43", REPORTS:"#00d2d3", HOSTED_ON:"#a55eea", HAS_FILE_TYPE:"#feca57", no_edge:"#6e7681",  ATTRIBUTED_TO:"#bc8cff", MENTIONS:"#a3cb38" };

// Text-safe twin palettes: darker shades for use as foreground text on white.
// In dark mode they fall through to the bar-fill palettes (same neon hex).
const EDA_PAL_TEXT = EDA_LIGHT
  ? ["#b91c1c","#1d4ed8","#15803d","#be185d","#c2410c","#0f766e","#7e22ce","#a16207","#78350f","#52525b"]
  : EDA_PAL;
const EDA_SRC_C_TEXT = EDA_LIGHT
  ? { alienvault:"#0369a1", malwarebazaar:"#b91c1c", threatfox:"#15803d", urlhaus:"#7e22ce" }
  : EDA_SRC_C;
const EDA_REL_C_TEXT = EDA_LIGHT
  ? { HAS_IOC_TYPE:"#1d4ed8", HAS_THREAT:"#b91c1c", HAS_TAG:"#15803d", DELIVERS:"#be185d", CLASSIFIED_AS:"#c2410c", REPORTS:"#0f766e", HOSTED_ON:"#7e22ce", HAS_FILE_TYPE:"#a16207", no_edge:EC.muted, ATTRIBUTED_TO:"#78350f", MENTIONS:"#52525b" }
  : EDA_REL_C;

// Split (train/test/val) colors — bar fill and text-safe text variants
const EDA_SPLIT_BAR  = EDA_LIGHT
  ? { train:"#e15759", test:"#4e79a7", val:"#59a14f" }
  : { train:C.red,     test:"#3a86ff", val:C.green   };
const EDA_SPLIT_TEXT = EDA_LIGHT
  ? { train:"#b91c1c", test:"#1d4ed8", val:"#15803d" }
  : { train:C.red,     test:"#3a86ff", val:C.green   };

// Heatmap colors for d_ (destination) vs s_ (source) flag-rate tables.
// `rgb` is used as rgba(…, alpha) cell background; `text` for header + low-intensity cell label.
const EDA_FLAG_HEAT = EDA_LIGHT
  ? { d: { rgb: "185,28,28",  text: "#b91c1c" },   // red-700 — destination
      s: { rgb: "29,78,216",  text: "#1d4ed8" } }  // blue-700 — source
  : { d: { rgb: "255,77,109", text: "#ff4d6d" },   // dark-theme neon red
      s: { rgb: "58,134,255", text: "#3a86ff" } }; // dark-theme neon blue

const edaFmt = n => n >= 1e6 ? (n/1e6).toFixed(1)+"M" : n >= 1e3 ? (n/1e3).toFixed(1)+"K" : String(n);

function EdaStat({ label, value, sub, color = C.red }) {
  return (
    <div style={{ textAlign: "center", padding: "12px 8px" }}>
      <div style={{ fontSize: 26, fontWeight: 800, fontFamily: "'JetBrains Mono',monospace", color, lineHeight: 1 }}>{value}</div>
      <div style={{ fontSize: 12, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.1em", color: EC.muted, marginTop: 6 }}>{label}</div>
      {sub && <div style={{ fontSize: 12, color: EC.subtle, marginTop: 2 }}>{sub}</div>}
    </div>
  );
}

function EdaCard({ title, children, span = 1, desc }) {
  return (
    <div style={{ background: EC.panel, border: `1px solid ${EC.border}`, borderRadius: 10, padding: "14px 16px", gridColumn: span > 1 ? `span ${span}` : undefined, display: "flex", flexDirection: "column" }}>
      {title && <div style={{ fontSize: 12, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.1em", color: EC.text, marginBottom: desc ? 4 : 12, borderBottom: desc ? undefined : `1px solid ${EC.border}`, paddingBottom: desc ? 0 : 8 }}>{title}</div>}
      {desc && <div style={{ fontSize: 12, color: EC.subtle, marginBottom: 10, paddingBottom: 6, borderBottom: `1px solid ${EC.border}` }}>{desc}</div>}
      <div style={{ flex: 1, display: "flex", flexDirection: "column", justifyContent: "center" }}>{children}</div>
    </div>
  );
}

function EdaTip({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  return (<div style={{ background: EC.panel, border: `1px solid ${EC.border}`, borderRadius: 6, padding: "8px 12px", fontSize: 12, color: EC.text, maxWidth: 260 }}>
    <div style={{ fontWeight: 700, marginBottom: 3 }}>{label}</div>
    {payload.map((p, i) => <div key={i} style={{ color: p.color || "#ef5533" }}>{p.name}: {typeof p.value === "number" ? p.value.toLocaleString() : p.value}</div>)}
  </div>);
}

function EdaTabBtn({ active, onClick, children, color = C.red }) {
  return (
    <button onClick={onClick} style={{ padding: "9px 22px", fontSize: 12, fontWeight: 700, letterSpacing: "0.06em", background: active ? color : "transparent", color: active ? "#fff" : EC.muted, border: active ? "none" : `1px solid ${EC.border}`, borderRadius: 6, cursor: "pointer", textTransform: "uppercase" }}>{children}</button>
  );
}

function EdaBarLbl({ x, y, width, height, value, position }) {
  if (!value) return null;
  const isRight = position !== "top";
  const f = value >= 1e6 ? (value/1e6).toFixed(1)+"M" : value >= 1e3 ? (value/1e3).toFixed(1)+"K" : String(value);
  return <text x={isRight ? x+width+4 : x+width/2} y={isRight ? y+height/2+4 : y-4} fill={EC.text} fontSize={11} fontFamily="JetBrains Mono,monospace" textAnchor={isRight ? "start" : "middle"}>{f}</text>;
}
const EdaLblR = p => <EdaBarLbl {...p} position="right" />;

function EdaHeatCell({ value, max, relation, colColor }) {
  if (value <= 0) return <div style={{ height: 16 }} />;
  // Log-based intensity so small values are visible
  const t = max > 1 ? Math.max(0.15, Math.log(value + 1) / Math.log(max + 1)) : 0.15;
  let bg, lum;
  if (relation && EDA_REL_C[relation]) {
    bg = EDA_REL_C[relation];
    const r = parseInt(bg.slice(1,3),16)||0, g = parseInt(bg.slice(3,5),16)||0, b = parseInt(bg.slice(5,7),16)||0;
    lum = (0.299*r + 0.587*g + 0.114*b) / 255;
  } else if (colColor) {
    const hr = parseInt(colColor.slice(1,3),16)||0, hg = parseInt(colColor.slice(3,5),16)||0, hb = parseInt(colColor.slice(5,7),16)||0;
    const r = Math.round(hr * t), g = Math.round(hg * t), b = Math.round(hb * t);
    bg = `rgb(${r},${g},${b})`;
    lum = (0.299*r + 0.587*g + 0.114*b) / 255;
  } else {
    const lo = [22, 50, 65], hi = [0, 245, 212];
    const r = Math.round(lo[0] + (hi[0]-lo[0])*t), g = Math.round(lo[1] + (hi[1]-lo[1])*t), b = Math.round(lo[2] + (hi[2]-lo[2])*t);
    bg = `rgb(${r},${g},${b})`;
    lum = (0.299*r + 0.587*g + 0.114*b) / 255;
  }
  const textColor = "#fff";
  return <div style={{ width: "100%", height: 16, display: "flex", alignItems: "center", justifyContent: "center", background: bg, borderRadius: 2, fontSize: 12, fontWeight: 700, fontFamily: "'JetBrains Mono',monospace", color: textColor, letterSpacing: "0.02em" }}>{edaFmt(value)}</div>;
}


// ─────────────────────────────────────────────────────────────────────────────
// FEATURE IMPORTANCE — ANOVA η² ranking
// ─────────────────────────────────────────────────────────────────────────────

const ANOVA_EFFECT_COLOR = { large: C.red, medium: C.orange, small: C.yellow, negligible: EC.muted };

function FeatureImportanceSection() {
  const [data, setData] = useState(null);
  const [grouping, setGrouping] = useState(null);
  useEffect(() => { fetchEdaAnova().then(setData).catch(() => setData(null)); }, []);
  if (!data) return <div style={{ padding: 40, color: EC.muted, fontFamily: "monospace", fontSize: 12 }}>Loading…</div>;

  const groupings = Object.keys(data.tests || {});
  const active = grouping || groupings[0];
  const features = (data.tests?.[active] || [])
    .filter(t => (t.status === "ok" || !t.status) && !t.perfect_separation && (t.eta_squared || 0) < 0.95)
    .map(t => ({ feature: t.feature, eta_squared: t.eta_squared || 0, effect_size: t.effect_size }))
    .sort((a, b) => b.eta_squared - a.eta_squared);

  return (
    <EdaCard title={`Feature Importance — ANOVA η² · ${active}`}
      desc="η² ranks features by the proportion of variance in the grouping each explains. Trivial label proxies (η² ≥ 0.95 or perfect separation) excluded. Color = Cohen effect-size category.">
      <div style={{ display: "flex", gap: 6, marginBottom: 10 }}>
        {groupings.map(g => (
          <button key={g} onClick={() => setGrouping(g)} style={{
            padding: "4px 12px", fontSize: 11, fontWeight: 700, fontFamily: "'JetBrains Mono',monospace",
            background: active === g ? C.cyan + "22" : "transparent",
            color: active === g ? C.cyan : EC.muted,
            border: `1px solid ${active === g ? C.cyan + "66" : EC.border}`,
            borderRadius: 4, cursor: "pointer",
          }}>{g}</button>
        ))}
      </div>
      <div style={{ width: "100%", height: features.length * 22 + 40 }}>
        <ResponsiveContainer>
          <BarChart data={features} layout="vertical" margin={{ top: 4, right: 60, left: 10, bottom: 24 }}>
            <CartesianGrid strokeDasharray="3 3" stroke={EC.gridline} horizontal={false} />
            <XAxis type="number" stroke={EC.muted} tick={{ fontSize: 11, fontFamily: "'JetBrains Mono',monospace", fill: EC.muted }} />
            <YAxis type="category" dataKey="feature" width={170} stroke={EC.muted} tick={{ fontSize: 11, fontFamily: "'JetBrains Mono',monospace", fill: EC.text }} interval={0} />
            <Tooltip cursor={{ fill: EC.zebra }} content={EdaTip} />
            <Bar dataKey="eta_squared" name="η²" minPointSize={2}>
              {features.map((r, i) => <Cell key={i} fill={ANOVA_EFFECT_COLOR[r.effect_size] || EC.muted} />)}
              <LabelList dataKey="eta_squared" position="right" formatter={v => v.toFixed(3)}
                style={{ fill: EC.text, fontSize: 11, fontFamily: "'JetBrains Mono',monospace" }} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </EdaCard>
  );
}


function EdaDashboard() {
  const [eda, setEda] = useState(null);
  const [loading, setLoading] = useState(true);
  const [tab, setTab] = useState(0);
  const [pcaHov, setPcaHov] = React.useState(null);
  const [pcaLegHov, setPcaLegHov] = React.useState(null);

  useEffect(() => {
    fetchEda().then(d => { setEda(d); setLoading(false); }).catch(() => setLoading(false));
  }, []);

  if (loading) return <div style={{ display: "flex", justifyContent: "center", alignItems: "center", height: 300, color: EC.muted, fontFamily: "monospace", fontSize: "0.8rem" }}>Loading EDA data…</div>;
  if (!eda) return <div style={{ display: "flex", justifyContent: "center", alignItems: "center", height: 300, color: C.red, fontFamily: "monospace", fontSize: "0.8rem" }}>EDA data not available. Run: python -m ml.eda.eda_precompute</div>;



  // ═══ Data extraction ═══
  const ds = eda.dataset || {};
  const relDist = eda.class_distribution?.relation_type || {};
  const splits = eda.splits || {};
  const splitsPos = eda.splits_positive_only || {};
  const splitClass = eda.split_class || {};
  const srcTypes = eda.src_types || {};
  const tpHeatmap = eda.type_pair_heatmap || [];
  const relSourceFlags = eda.rel_source_flags || [];
  const degreeStats = eda.degree_stats || [];
  const srcProvGrouped = eda.source_provenance_grouped || [];
  const corrData = eda.feature_correlation || {};
  const pcaPoints = eda.pca || [];
  const pcaVariance = eda.pca_variance || [];
  const graph = eda.graph || {};
  const crosstab = eda.src_dst_crosstab || {};

  // Derived chart data
  const relData = Object.entries(relDist).map(([n, v]) => ({ n, v })).sort((a, b) => b.v - a.v);
  const posOnly = relData.filter(d => d.n !== "no_edge");
  const splitData = Object.entries(splits).map(([n, v]) => ({ n, v }));
  const srcData = Object.entries(srcTypes).map(([n, v]) => ({ n, v })).sort((a, b) => b.v - a.v);
  const nodeTypeDist = eda.node_type_distribution || {};
  const nodeTypeData = Object.entries(nodeTypeDist)
    .map(([n, d]) => ({ n, v: d.total || 0, src: d.src || 0, dst: d.dst || 0 }))
    .sort((a, b) => b.v - a.v);
  const totalSamples = ds.total_samples || 0;
  const allRels = [...new Set(Object.values(splitClass).flatMap(d => Object.keys(d)))].filter(r => r !== "no_edge");
  const splitClassData = Object.entries(splitClass).map(([split, counts]) => {
    const total = Object.entries(counts).filter(([k]) => k !== "no_edge").reduce((s, [, v]) => s + v, 0);
    const row = { split }; allRels.forEach(r => { row[r] = counts[r] ? ((counts[r]/total)*100) : 0; }); return row;
  });
  // Sort keys so s_ (source) columns come first, d_ (destination) second
  const sortSrcDstKeys = (a, b) => {
    const order = k => k.startsWith("s_") ? 0 : k.startsWith("d_") ? 1 : 2;
    const oa = order(a), ob = order(b);
    return oa !== ob ? oa - ob : a.localeCompare(b);
  };
  const srcFlagKeys = relSourceFlags.length > 0 ? Object.keys(relSourceFlags[0]).filter(k => k !== "relation").sort(sortSrcDstKeys) : [];

  // PCA color map
  const pcaRels = [...new Set(pcaPoints.map(p => p.relation))];

  // ═══ SECTIONS ═══

  const FlatCSVSection = () => (
    <div style={{ display: "grid", gridTemplateColumns: "repeat(4,1fr)", gap: 8 }}>
      <EdaCard span={4}><div style={{ display: "grid", gridTemplateColumns: "repeat(7,1fr)", gap: 6 }}>
        <EdaStat label="Total Samples" value={edaFmt(totalSamples)} color={"#f368e0"} sub="pos + neg" />
        <EdaStat label="Nodes" value={edaFmt(ds.num_nodes || (graph.counts || {}).nodes || 0)} color={C.red} />
        <EdaStat label="Edges" value={edaFmt(ds.num_edges || 0)} color={"#3a86ff"} />
        <EdaStat label="Negative" value={edaFmt(ds.num_no_edges || 0)} color={EC.muted} sub="no_edge" />
        <EdaStat label="Node Types" value={
          (eda.node_type_asymmetry?.num_total_types) ||
          (graph.node_types || []).length ||
          Object.keys(eda.node_type_distribution || {}).length || 0
        } sub={(() => {
          const nt = eda.node_type_asymmetry;
          if (nt && nt.num_src_types && nt.num_dst_types) {
            return `${nt.num_src_types} src + ${nt.num_dst_types} dst`;
          }
          return undefined;
        })()} color={C.cyan} />
        <EdaStat label="Relation Types" value={ds.num_relation_classes || 0} sub={`${(ds.num_relation_classes || 1) - 1} + no_edge`} color={C.orange} />
        <EdaStat label="CTI Sources" value={(graph.node_source_dist || []).length || 4} color={C.purple} />
      </div></EdaCard>

      {/* Dataset Statistics Summary */}
      <EdaCard title="Dataset Statistics Summary" span={4} desc="Key metrics of the flat CSV dataset used by Baseline and Deep Learning models.">
        {(() => {
          const negPct = totalSamples > 0 ? ((ds.num_no_edges || 0) / totalSamples * 100).toFixed(1) : 0;
          const posneg = ds.num_edges && ds.num_no_edges ? `1:${(ds.num_no_edges / ds.num_edges).toFixed(2)}` : "—";
          const rows = [
            { metric: "Total Samples", value: edaFmt(totalSamples), note: "Positive edges + negative (no_edge) samples" },
            { metric: "Positive Edges", value: edaFmt(ds.num_edges || 0), note: "Real edges from the knowledge graph" },
            { metric: "Negative Samples", value: `${edaFmt(ds.num_no_edges || 0)} (${negPct}%)`, note: `Pos:Neg ratio ${posneg}` },
            { metric: "Node Types", value: (() => {
                const nt = eda.node_type_asymmetry;
                const total = nt?.num_total_types || (graph.node_types || []).length || Object.keys(eda.node_type_distribution || {}).length;
                return String(total);
              })(), note: (() => {
                const nt = eda.node_type_asymmetry;
                if (nt && nt.num_src_types && nt.num_dst_types) {
                  return `${nt.num_total_types} distinct types · ${nt.num_src_types} as src + ${nt.num_dst_types} as dst (one-hot expansion to ${nt.onehot_dims_at_training} dims occurs at training time)`;
                }
                return `${(graph.node_types || []).length || "?"} in graph · ${Object.keys(eda.node_type_distribution || {}).length} appear as edge endpoints in CSV`;
              })() },
            { metric: "Relation Types", value: `${ds.num_relation_classes || 0} (${(ds.num_relation_classes || 1) - 1} + no_edge)`, note: `${(ds.num_relation_classes || 1) - 1} edge types + no_edge` },
            { metric: "Type Pair Classes", value: String(ds.num_type_pair_classes || 0), note: "Unique src_type→dst_type combinations" },
            { metric: "Features", value: (() => {
                const csvN = ds.num_csv_numeric ?? ds.num_features ?? 0;
                return csvN ? String(csvN) : "0";
              })(), note: (() => {
                const csvN = ds.num_csv_numeric ?? ds.num_features ?? 0;
                const runtime = ds.num_runtime_input_dim ?? 0;
                const onehot = ds.num_onehot_dims ?? 0;
                const dropped = ds.near_zero_var_dropped ?? 0;
                if (runtime && onehot) {
                  const kept = csvN - dropped;
                  const breakdown = dropped > 0
                    ? `${kept} numeric (${dropped} dropped as near-zero variance) + ${onehot} one-hot of src_type/dst_type`
                    : `${kept} numeric + ${onehot} one-hot of src_type/dst_type`;
                  return `${csvN} numeric columns in CSV → training input_dim = ${runtime} (${breakdown})`;
                }
                const sample = (ds.numeric_features || []).slice(0, 5).join(", ");
                return sample + ((ds.numeric_features || []).length > 5 ? ", ..." : "");
              })() },
            { metric: "CTI Sources", value: "4", note: "alienvault, malwarebazaar, threatfox, urlhaus" },
            { metric: "Source File", value: ds.source_csv || "—", note: "" },
          ];
          return (
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12, fontFamily: "'JetBrains Mono',monospace", tableLayout: "fixed" }}>
              <colgroup>
                <col style={{ width: "180px" }} />
                <col style={{ width: "320px" }} />
                <col />
              </colgroup>
              <thead><tr>
                {["Metric", "Value", "Notes"].map(h => (
                  <th key={h} style={{ textAlign: "left", padding: "6px 10px", color: EC.muted, borderBottom: `1px solid ${EC.border}`, fontSize: 12, textTransform: "uppercase", letterSpacing: "0.08em" }}>{h}</th>
                ))}
              </tr></thead>
              <tbody>{rows.map((r, i) => (
                <tr key={i} style={{ borderBottom: `1px solid ${EC.gridline}` }}>
                  <td style={{ padding: "8px 10px", color: C.red, fontWeight: 700 }}>{r.metric}</td>
                  <td style={{ padding: "8px 10px", color: EC.text }}>{r.value}</td>
                  <td style={{ padding: "8px 10px", color: EC.subtle, fontFamily: "Inter,system-ui,sans-serif", fontSize: 11 }}>{r.note}</td>
                </tr>
              ))}</tbody>
            </table>
          );
        })()}
      </EdaCard>

      {/* Data Splits */}
      <EdaCard title="Data Splits" span={4} desc="70/15/15 stratified split by type pair — negatives redistributed proportionally at training time">
        <div style={{ display: "flex", flexDirection: "column", gap: 12, padding: "4px 0" }}>
          {splitData.map((d, i) => {
            const colors = [C.red, "#3a86ff", C.green];
            const posCount = splitsPos[d.n] || 0;
            const negCount = d.v - posCount;
            const pct = totalSamples > 0 ? (d.v / totalSamples * 100) : 0;
            const posNegPct = d.v > 0 ? (posCount / d.v * 100) : 0;
            return (
            <div key={d.n}>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                <span style={{ fontSize: 12, fontWeight: 700, color: colors[i%3] }}>{d.n}</span>
                <span style={{ fontSize: 12, color: EC.text, fontFamily: "'JetBrains Mono',monospace" }}>
                  {edaFmt(d.v)} <span style={{ color: EC.subtle }}>({pct.toFixed(1)}%)</span>
                  {posCount > 0 && <span style={{ color: EC.subtle, marginLeft: 8, fontSize: 11 }}>{edaFmt(posCount)} pos + {edaFmt(negCount)} neg</span>}
                </span>
              </div>
              <div style={{ height: 14, background: EC.track, borderRadius: 4, overflow: "hidden", display: "flex", width: `${Math.max(pct, 8)}%` }}>
                <div style={{ width: `${posNegPct}%`, height: "100%", background: colors[i%3], borderRadius: "4px 0 0 4px" }} />
                <div style={{ width: `${100 - posNegPct}%`, height: "100%", background: colors[i%3] + "55" }} />
              </div>
            </div>
          ); })}
        </div>
      </EdaCard>

      {/* Relation Type Distribution */}
      <EdaCard title="Relation Type Distribution" span={2} desc={`${relData.length} classes including no_edge (${totalSamples > 0 ? ((relDist.no_edge||0)/totalSamples*100).toFixed(1) : 0}%)`}>
        <ResponsiveContainer width="100%" height={500}>
          <BarChart data={relData} layout="vertical" margin={{ left: 10, right: 60 }}>
            <XAxis type="number" scale="log" domain={[1, 'auto']} allowDataOverflow tick={{ fill: EC.text, fontSize: 11 }} tickFormatter={edaFmt} />
            <YAxis type="category" dataKey="n" tick={{ fill: EC.text, fontSize: 12, fontFamily: "'JetBrains Mono',monospace" }} width={95} />
            <Tooltip content={<EdaTip />} />
            <Bar dataKey="v" radius={[0,4,4,0]} label={EdaLblR}>{relData.map((d, i) => <Cell key={i} fill={EDA_REL_C[d.n] || EDA_PAL[i%10]} />)}</Bar>
          </BarChart>
        </ResponsiveContainer>
      </EdaCard>

      {/* Class Imbalance */}
      <EdaCard title="Class Imbalance Ratio" span={2} desc="Positive-class edge counts relative to largest class">
        <ResponsiveContainer width="100%" height={posOnly.length * 28 + 30}>
          <BarChart data={posOnly} layout="vertical" margin={{ left: 10, right: 60 }}>
            <XAxis type="number" scale="log" domain={[1, 'auto']} allowDataOverflow tick={{ fill: EC.text, fontSize: 11 }} tickFormatter={edaFmt} />
            <YAxis type="category" dataKey="n" tick={{ fill: EC.text, fontSize: 12, fontFamily: "'JetBrains Mono',monospace" }} width={95} />
            <Tooltip content={<EdaTip />} />
            <Bar dataKey="v" radius={[0,4,4,0]} label={EdaLblR}>{posOnly.map((d, i) => <Cell key={i} fill={EDA_REL_C[d.n] || EDA_PAL[i%10]} />)}</Bar>
          </BarChart>
        </ResponsiveContainer>
      </EdaCard>

      {/* Node Type Distribution (src + dst stacked) */}
      <EdaCard title="Node Type Distribution" span={2} desc={`${nodeTypeData.length} entity types from CTI feeds — src vs dst composition`}>
        <div style={{ display: "flex", gap: 14, fontSize: 11, fontFamily: "'JetBrains Mono',monospace", color: EC.muted, marginBottom: 4 }}>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <span style={{ width: 10, height: 10, background: C.red, borderRadius: 2, display: "inline-block" }} /> src
          </span>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <span style={{ width: 10, height: 10, background: "#3a86ff", borderRadius: 2, display: "inline-block" }} /> dst
          </span>
        </div>
        <ResponsiveContainer width="100%" height={nodeTypeData.length * 28 + 30}>
          <BarChart data={nodeTypeData} layout="vertical" margin={{ left: 10, right: 60 }}>
            <XAxis type="number" tick={{ fill: EC.text, fontSize: 11 }} tickFormatter={edaFmt} />
            <YAxis type="category" dataKey="n" tick={{ fill: EC.text, fontSize: 12, fontFamily: "'JetBrains Mono',monospace" }} width={85} />
            <Tooltip content={<EdaTip />} />
            <Bar dataKey="src" stackId="a" fill={C.red} />
            <Bar dataKey="dst" stackId="a" fill="#3a86ff" radius={[0,4,4,0]}
              label={(p) => <EdaBarLbl {...p} value={nodeTypeData[p.index]?.v} position="right" />} />
          </BarChart>
        </ResponsiveContainer>
      </EdaCard>

      {/* Top Type Pairs */}
      <EdaCard title={`Top ${Math.min(tpHeatmap.length, 19)} Type Pairs`} span={2} desc="Most frequent src→dst type combinations (excl. no_edge)">
        <ResponsiveContainer width="100%" height={Math.min(tpHeatmap.length, 19) * 26 + 30}>
          <BarChart data={tpHeatmap.slice(0, 19).map(r => ({ n: r.type_pair, v: Object.entries(r).filter(([k]) => k !== "type_pair").reduce((s, [, v]) => s + v, 0) }))} layout="vertical" margin={{ left: 10, right: 60 }}>
            <XAxis type="number" tick={{ fill: EC.text, fontSize: 11 }} tickFormatter={edaFmt} />
            <YAxis type="category" dataKey="n" tick={{ fill: EC.text, fontSize: 12, fontFamily: "'JetBrains Mono',monospace" }} width={160} />
            <Tooltip content={<EdaTip />} />
            <Bar dataKey="v" radius={[0,4,4,0]} label={EdaLblR}>{tpHeatmap.slice(0, 19).map((_, i) => <Cell key={i} fill={EDA_PAL[i%10]} />)}</Bar>
          </BarChart>
        </ResponsiveContainer>
      </EdaCard>

      {/* Type Pair → Relation Heatmap */}
      <EdaCard title="Type Pair → Relation Mapping" span={4} desc="Each type pair maps to exactly one relation — confirming 1:1 deterministic mapping from node types">
        <div style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "separate", borderSpacing: 0, fontSize: 12, fontFamily: "'JetBrains Mono',monospace" }}>
            <thead><tr>
              <th style={{ textAlign: "left", padding: "8px 8px", color: EC.muted, borderBottom: `2px solid ${EC.border}`, fontSize: 12, fontWeight: 600 }}>Type Pair</th>
              {allRels.filter(r => r !== "no_edge").map(r => <th key={r} style={{ padding: "8px 4px", color: EDA_REL_C_TEXT[r] || EC.muted, borderBottom: `2px solid ${EC.border}`, fontSize: 12, fontWeight: 700, textAlign: "center" }}>{r.replace("HAS_","")}</th>)}
            </tr></thead>
            <tbody>{tpHeatmap.map((row, i) => {
              const maxV = Math.max(...Object.entries(row).filter(([k]) => k !== "type_pair").map(([, v]) => v));
              return (<tr key={i} style={{ background: i % 2 === 1 ? EC.zebra : "transparent" }}>
                <td style={{ padding: "4px 8px", color: EC.text, borderBottom: `1px solid ${EC.gridline}` }}>{row.type_pair}</td>
                {allRels.filter(r => r !== "no_edge").map(r => <td key={r} style={{ padding: "2px 3px", borderBottom: `1px solid ${EC.gridline}` }}><EdaHeatCell value={row[r] || 0} max={maxV} relation={r} /></td>)}
              </tr>);
            })}</tbody>
          </table>
        </div>
      </EdaCard>

      {/* Class Proportions per Split */}
      {splitClassData.length > 0 && <EdaCard title="Class Proportions per Split" span={2} desc="Percentage of each relation class within each split (excl. no_edge) — near-identical proportions confirm stratified splitting">
        <div style={{ fontSize: 12, fontFamily: "'JetBrains Mono',monospace" }}>
          <div style={{ display: "grid", gridTemplateColumns: "120px 1fr 1fr 1fr", gap: 6, padding: "6px 0", borderBottom: `1px solid ${EC.border}`, marginBottom: 4 }}>
            <div style={{ color: EC.muted, fontWeight: 600 }}>Relation</div>
            {["train","test","val"].map(s => <div key={s} style={{ color: EDA_SPLIT_TEXT[s], fontWeight: 700, textAlign: "left", paddingLeft: 4 }}>{s}</div>)}
          </div>
          {allRels.filter(r => r !== "no_edge").map((r, i) => {
            const color = EDA_REL_C_TEXT[r] || EDA_PAL_TEXT[i%10];
            return (
              <div key={r} style={{ display: "grid", gridTemplateColumns: "120px 1fr 1fr 1fr", gap: 6, padding: "4px 0", alignItems: "center", background: i % 2 === 1 ? EC.zebra : "transparent" }}>
                <div style={{ color, fontSize: 12, fontWeight: 600 }}>{r}</div>
                {["train","test","val"].map(s => {
                  const row = splitClassData.find(d => d.split === s);
                  const val = row ? (row[r] || 0) : 0;
                  const splitColor = EDA_SPLIT_BAR[s];
                  return <div key={s} style={{ display: "flex", alignItems: "center", gap: 6 }}>
                    <div style={{ flex: 1, height: 14, background: EC.track, borderRadius: 3, overflow: "hidden" }}>
                      <div style={{ width: `${Math.min(val * 2.5, 100)}%`, height: "100%", background: splitColor, borderRadius: 3, opacity: EDA_LIGHT ? 1 : 0.7, minWidth: val > 0.05 ? 2 : 0 }} />
                    </div>
                    <div style={{ width: 36, fontSize: 12, color: EC.text, textAlign: "right", flexShrink: 0 }}>{val.toFixed(1)}%</div>
                  </div>;
                })}
              </div>
            );
          })}
        </div>
      </EdaCard>}

      {/* Degree Statistics */}
      {degreeStats.length > 0 && <EdaCard title="Degree Statistics by Relation" span={2} desc="Median/mean in- and out-degree per relation type">
        <div style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12, fontFamily: "'JetBrains Mono',monospace" }}>
            <thead><tr>{["Relation","N","Src Med","Src Mean","Dst Med","Dst Mean"].map(h => <th key={h} style={{ textAlign: h === "Relation" ? "left" : "right", padding: "6px 8px", color: EC.muted, borderBottom: `1px solid ${EC.border}` }}>{h}</th>)}</tr></thead>
            <tbody>{degreeStats.map((r, i) => {
              return (<tr key={i} style={{ borderBottom: `1px solid ${EC.gridline}` }}>
                <td style={{ padding: "4px 8px", color: EDA_REL_C_TEXT[r.relation] || "#cbd5e1" }}>{r.relation}</td>
                <td style={{ textAlign: "right", padding: "4px 8px", color: EC.subtle }}>{edaFmt(r.count)}</td>
                <td style={{ textAlign: "right", padding: "4px 8px", color: EC.text }}>{r.src_median}</td>
                <td style={{ textAlign: "right", padding: "4px 8px", color: EC.text }}>{r.src_mean}</td>
                <td style={{ textAlign: "right", padding: "4px 8px", color: EC.text }}>{r.dst_median}</td>
                <td style={{ textAlign: "right", padding: "4px 8px", color: EC.text }}>{r.dst_mean}</td>
              </tr>);
            })}</tbody>
          </table>
        </div>
      </EdaCard>}

      {/* CTI Source Flag Rates */}
      {relSourceFlags.length > 0 && <EdaCard title="CTI Source Flag Rates by Relation" span={4} desc="Mean flag values: s_ = source node, d_ = destination node">
        <div style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "separate", borderSpacing: 0, fontSize: 12, fontFamily: "'JetBrains Mono',monospace" }}>
            <thead><tr>
              <th style={{ textAlign: "left", padding: "8px 8px", color: EC.muted, borderBottom: `2px solid ${EC.border}`, fontSize: 12, fontWeight: 600 }}>Relation</th>
              {srcFlagKeys.map(k => {
                const isD = k.startsWith("d_");
                return <th key={k} style={{ padding: "8px 4px", color: EDA_FLAG_HEAT[isD ? "d" : "s"].text, borderBottom: `2px solid ${EC.border}`, fontSize: 12, fontWeight: 700, textAlign: "center" }}>{k}</th>;
              })}
            </tr></thead>
            <tbody>{relSourceFlags.map((r, i) => (
              <tr key={i} style={{ background: i % 2 === 1 ? EC.zebra : "transparent" }}>
                <td style={{ padding: "4px 8px", color: EDA_REL_C_TEXT[r.relation] || "#cbd5e1", fontWeight: 600, borderBottom: `1px solid ${EC.gridline}` }}>{r.relation}</td>
                {srcFlagKeys.map(k => {
                  const v = r[k] || 0;
                  const isD = k.startsWith("d_");
                  const heat = EDA_FLAG_HEAT[isD ? "d" : "s"];
                  const bg = v > 0 ? `rgba(${heat.rgb},${0.1+v*0.7})` : "transparent";
                  const textColor = v > 0.5 ? "#fff" : v > 0 ? (EDA_LIGHT ? EC.text : heat.text) : (EDA_LIGHT ? EC.subtle : "#334155");
                  return <td key={k} style={{ padding: "2px 3px", borderBottom: `1px solid ${EC.gridline}` }}><div style={{ background: bg, borderRadius: 3, height: 22, display: "flex", alignItems: "center", justifyContent: "center", fontWeight: v > 0.5 ? 700 : 400, color: textColor }}>{v > 0 ? v.toFixed(2) : ""}</div></td>;
                })}
              </tr>
            ))}</tbody>
          </table>
        </div>
      </EdaCard>}

      {/* Source Provenance */}
      {srcProvGrouped.length > 0 && <EdaCard title="Source Provenance" span={4} desc="Distinct src/dst nodes per CTI feed (positive edges, post-filter)">
        <ResponsiveContainer width="100%" height={220}>
          <BarChart data={srcProvGrouped} margin={{ left: 20, right: 60, top: 25, bottom: 10 }}>
            <XAxis dataKey="source" tick={{ fill: EC.text, fontSize: 11 }} />
            <YAxis tick={{ fill: EC.text, fontSize: 11 }} tickFormatter={edaFmt} />
            <Tooltip content={<EdaTip />} />
            <Legend wrapperStyle={{ fontSize: 11 }} />
            <Bar dataKey="src_nodes_distinct" name="Src Nodes" fill={EDA_FLAG_HEAT.s.text} radius={[4,4,0,0]} label={{ position: "top", fill: EC.text, fontSize: 10, fontFamily: "JetBrains Mono,monospace", formatter: edaFmt }} />
            <Bar dataKey="dst_nodes_distinct" name="Dst Nodes" fill={EDA_FLAG_HEAT.d.text} radius={[4,4,0,0]} label={{ position: "top", fill: EC.text, fontSize: 10, fontFamily: "JetBrains Mono,monospace", formatter: edaFmt }} />
          </BarChart>
        </ResponsiveContainer>
      </EdaCard>}

      {/* Correlation Matrix */}
      {corrData.matrix && <EdaCard title="Feature Correlation Matrix" span={4} desc={`${corrData.labels?.length || corrData.features?.length || 0}×${corrData.labels?.length || corrData.features?.length || 0} Pearson correlation (50K subsample) -1 Pearson correlation filtred out near-zero-variance features, so may differ from correlation of raw CSV columns; intended to reveal feature clusters and relationships rather than absolute correlation values`}>
        <div style={{ overflowX: "auto" }}>
          {(() => {
            const labels = corrData.labels || corrData.features || [];
            const matrix = corrData.matrix || [];
            const sz = 32;
            return (
              <div style={{ display: "inline-block" }}>
                <div style={{ display: "flex", marginLeft: 70, height: 100, alignItems: "flex-end" }}>{labels.map((l, i) => (
                  <div key={i} style={{ width: sz, height: 100, position: "relative", flexShrink: 0 }}>
                    <span style={{
                      position: "absolute",
                      bottom: 4,
                      left: sz / 2,
                      transformOrigin: "left bottom",
                      transform: "rotate(-45deg)",
                      fontSize: 12,
                      color: EC.text,
                      fontFamily: "'JetBrains Mono',monospace",
                      whiteSpace: "nowrap",
                      lineHeight: 1,
                    }}>{l}</span>
                  </div>
                ))}</div>
                {matrix.map((row, ri) => (
                  <div key={ri} style={{ display: "flex", alignItems: "center" }}>
                    <div style={{ width: 70, fontSize: 12, color: EC.text, textAlign: "right", paddingRight: 4, fontFamily: "'JetBrains Mono',monospace" }}>{labels[ri]}</div>
                    {row.map((v, ci) => {
                      const raw = v != null ? v : 0;
                      const t = Math.max(-1, Math.min(1, raw));
                      const lerp = (a,b,p) => Math.round(a+(b-a)*p);
                      // Neutral endpoint (t=0): cool near-white for the article, cream for dark theme
                      const n0 = EDA_LIGHT ? [248,249,250] : [245,235,225];
                      let r0,g0,b0;
                      if (t >= 0) {
                        const p = Math.abs(t);
                        if (p < 0.5) { const q=p/0.5; r0=lerp(n0[0],146,q); g0=lerp(n0[1],197,q); b0=lerp(n0[2],222,q); }
                        else { const q=(p-0.5)/0.5; r0=lerp(146,8,q); g0=lerp(197,48,q); b0=lerp(222,107,q); }
                      } else {
                        const p = Math.abs(t);
                        if (p < 0.5) { const q=p/0.5; r0=lerp(n0[0],200,q); g0=lerp(n0[1],80,q); b0=lerp(n0[2],75,q); }
                        else { const q=(p-0.5)/0.5; r0=lerp(200,103,q); g0=lerp(80,0,q); b0=lerp(75,13,q); }
                      }
                      const abs = Math.abs(t);
                      const bg = `rgb(${r0},${g0},${b0})`;
                      return <div key={ci} style={{ width: sz, height: sz, background: bg, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 12, color: abs > 0.55 ? "#fff" : abs > 0.05 ? "#333" : "transparent", fontWeight: abs > 0.4 ? 700 : 400, fontFamily: "'JetBrains Mono',monospace" }}>{v != null ? v.toFixed(1) : ""}</div>;
                    })}
                  </div>
                ))}
              </div>
            );
          })()}
        </div>
      </EdaCard>}

    </div>
  );

  // ═══ GRAPH SECTION ═══
  const GraphSection = () => {
    if (!graph.counts) return <div style={{ color: EC.muted, fontFamily: "monospace", fontSize: "0.8rem", padding: 40, textAlign: "center" }}>Graph data not available. Ensure unified CSVs are in data/unified/</div>;

    const gc = graph.counts || {};
    const nodeTypes = graph.node_types || [];
    const edgeRels = graph.edge_relations || [];
    const nodeSrcDist = graph.node_source_dist || [];
    const edgeSrcDist = graph.edge_source_dist || [];
    const degreeDist = graph.degree_dist || [];
    const edgeRelSrc = graph.edge_rel_by_source || [];
    const topPaths = graph.top_edge_paths || [];
    const isSample = graph.is_sample;

    return (
      <div style={{ display: "grid", gridTemplateColumns: "repeat(4,1fr)", gap: 8 }}>
        <EdaCard span={4}><div style={{ display: "grid", gridTemplateColumns: "repeat(7,1fr)", gap: 6 }}>
          <EdaStat label="Total Samples" value={edaFmt(gc.total_samples || (gc.edges || 0) * 2)} color={"#f368e0"} sub="pos + neg" />
          <EdaStat label="Nodes" value={edaFmt(gc.nodes || 0)} color={C.red} sub={isSample ? "sample" : "full"} />
          <EdaStat label="Edges" value={edaFmt(gc.edges || 0)} color={"#3a86ff"} sub={isSample ? "sample" : "full"} />
          <EdaStat label="Negative" value={edaFmt(gc.negative_samples || gc.edges || 0)} color={EC.muted} sub="no_edge" />
          <EdaStat label="Node Types" value={nodeTypes.length} color={C.cyan} />
          <EdaStat label="Relation Types" value={edgeRels.length + 1} sub={`${edgeRels.length} + no_edge`} color={C.orange} />
          <EdaStat label="CTI Sources" value={nodeSrcDist.length} color={C.purple} />
        </div></EdaCard>

        {/* Graph Statistics Summary */}
        <EdaCard title="Graph Statistics Summary" span={4} desc={`Key structural metrics of the knowledge graph${isSample ? " — sample values with full-graph estimates where available" : ""}.`}>
          {(() => {
            const fc = graph.full_counts || {};
            const hasFull = isSample && Object.keys(fc).length > 0;
            const rows = [
              { metric: "Total Nodes", sample: edaFmt(gc.nodes || 0), full: fc.nodes ? "~" + edaFmt(fc.nodes) : "—", note: "Canonical deduplicated entities" },
              { metric: "Total Edges", sample: edaFmt(gc.edges || 0), full: fc.edges ? "~" + edaFmt(fc.edges) : "—", note: "Directed typed relationships" },
              { metric: "Negative Samples", sample: (() => { const gSp = graph.splits || {}; const tn = (gSp.train?.neg||0)+(gSp.val?.neg||0)+(gSp.test?.neg||0); return tn > 0 ? edaFmt(tn) : "—"; })(), full: "—", note: "Sampled during training (debiased)" },
              { metric: "Node Types", sample: String(nodeTypes.length), full: fc.node_types ? String(fc.node_types) : String(nodeTypes.length), note: `${nodeTypes.length} in node set · ${graph.splits?.node_types_on_kept_edges?.length || nodeTypes.length} appear as edge endpoints` },
              { metric: "Relation Types", sample: `${edgeRels.length + 1} (${edgeRels.length} + no_edge)`, full: fc.relation_types ? String(fc.relation_types) + (isSample ? "+" : "") : edgeRels.length + (isSample ? "+" : ""), note: `${edgeRels.length} graph relations · models predict ${edgeRels.length + 1} classes` },
              { metric: "Type Pair Classes", sample: String(graph.splits?.num_type_pairs || "—"), full: "—", note: "Unique src_type→dst_type combinations (incl. no_edge)" },
              { metric: "Features", sample: (() => {
                  const nf = gc.node_features || 0;            // cached / on-disk
                  const ef = graph.splits?.num_edge_features || 0;
                  if (!nf && !ef) return "—";
                  return ef ? `${nf} node features · ${ef} edge features (training-graph adjacency)` : String(nf);
                })(), full: "—", note: (() => {
                  const breakdown = (gc.feature_breakdown || []).length > 0
                    ? gc.feature_breakdown.map(b => `${b.dims} ${b.name}`).join(" + ")
                    : "Node feature dimensions";
                  const runtime = gc.node_features_runtime;
                  const degDims = gc.runtime_degree_features;
                  if (runtime && degDims && runtime > (gc.node_features || 0)) {
                    return `${breakdown} (model input_dim = ${runtime} after +${degDims} runtime log-degree features computed from training edges only)`;
                  }
                  return breakdown;
                })() },
              { metric: "CTI Sources", sample: String(nodeSrcDist.length), full: "—", note: nodeSrcDist.map(s => s.name).join(", ") },
              { metric: "Source File", sample: graph.source || "gnn_graph_n250000.pt", full: "—", note: "" },
            ];
            const headers = hasFull ? ["Metric", "Sample Value", "Full Graph", "Notes"] : ["Metric", "Value", "Notes"];
            return (
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12, fontFamily: "'JetBrains Mono',monospace", tableLayout: "fixed" }}>
                <colgroup>
                  <col style={{ width: "180px" }} />
                  <col style={{ width: hasFull ? "180px" : "380px" }} />
                  {hasFull && <col style={{ width: "180px" }} />}
                  <col />
                </colgroup>
                <thead><tr>
                  {headers.map(h => (
                    <th key={h} style={{ textAlign: "left", padding: "6px 10px", color: EC.muted, borderBottom: `1px solid ${EC.border}`, fontSize: 12, textTransform: "uppercase", letterSpacing: "0.08em" }}>{h}</th>
                  ))}
                </tr></thead>
                <tbody>{rows.map((r, i) => (
                  <tr key={i} style={{ borderBottom: `1px solid ${EC.gridline}` }}>
                    <td style={{ padding: "8px 10px", color: C.red, fontWeight: 700 }}>{r.metric}</td>
                    <td style={{ padding: "8px 10px", color: EC.text }}>{r.sample}</td>
                    {hasFull && <td style={{ padding: "8px 10px", color: "#3a86ff" }}>{r.full}</td>}
                    <td style={{ padding: "8px 10px", color: EC.subtle, fontFamily: "Inter,system-ui,sans-serif", fontSize: 11 }}>{r.note}</td>
                  </tr>
                ))}</tbody>
              </table>
            );
          })()}
        </EdaCard>

        {/* GNN Edge Splits */}
        {graph.splits && <EdaCard title="GNN Edge Splits" span={4} desc="70/15/15 stratified split by type pair — used by GNN and federated models">
          <div style={{ display: "flex", flexDirection: "column", gap: 12, padding: "4px 0" }}>
            {["train", "val", "test"].map((s, i) => {
              const sp = graph.splits[s] || {};
              const total = (graph.splits.train?.total||0) + (graph.splits.val?.total||0) + (graph.splits.test?.total||0);
              const pct = total > 0 ? (sp.total / total * 100) : 0;
              const posNegPct = sp.total > 0 ? (sp.pos / sp.total * 100) : 0;
              const colors = [C.red, "#3a86ff", C.green];
              return (
                <div key={s}>
                  <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                    <span style={{ fontSize: 12, fontWeight: 700, color: colors[i] }}>{s}</span>
                    <span style={{ fontSize: 12, color: EC.text, fontFamily: "'JetBrains Mono',monospace" }}>
                      {edaFmt(sp.total || 0)} <span style={{ color: EC.subtle }}>({pct.toFixed(1)}%)</span>
                      <span style={{ color: EC.subtle, marginLeft: 8, fontSize: 11 }}>{edaFmt(sp.pos || 0)} pos + {edaFmt(sp.neg || 0)} neg</span>
                    </span>
                  </div>
                  <div style={{ height: 14, background: EC.track, borderRadius: 4, overflow: "hidden", display: "flex", width: `${Math.max(pct, 8)}%` }}>
                    <div style={{ width: `${posNegPct}%`, height: "100%", background: colors[i], borderRadius: "4px 0 0 4px" }} />
                    <div style={{ width: `${100 - posNegPct}%`, height: "100%", background: colors[i] + "55" }} />
                  </div>
                </div>
              );
            })}
          </div>
        </EdaCard>}

        <EdaCard title="Node Type Distribution" span={2}>
          <ResponsiveContainer width="100%" height={Math.max(nodeTypes.length * 28, 180)}>
            <BarChart data={nodeTypes} layout="vertical" margin={{ left: 10, right: 60 }}>
              <XAxis type="number" scale="log" domain={[1, 'auto']} allowDataOverflow tick={{ fill: EC.text, fontSize: 11 }} tickFormatter={edaFmt} />
              <YAxis type="category" dataKey="name" tick={{ fill: EC.text, fontSize: 12, fontFamily: "'JetBrains Mono',monospace" }} width={85} />
              <Tooltip content={<EdaTip />} />
              <Bar dataKey="count" radius={[0,4,4,0]} label={EdaLblR}>{nodeTypes.map((_, i) => <Cell key={i} fill={EDA_PAL[i%10]} />)}</Bar>
            </BarChart>
          </ResponsiveContainer>
        </EdaCard>

        {/* Edge Relation Distribution */}
        {(() => {
          const splits = graph.splits || {};
          const totalNeg = (splits.train?.neg || 0) + (splits.val?.neg || 0) + (splits.test?.neg || 0);
          const edgeRelsWithNoEdge = [...edgeRels, ...(totalNeg > 0 ? [{ name: "no_edge", count: totalNeg }] : [])].sort((a, b) => b.count - a.count);
          return (
          <EdaCard title="Edge Relation Distribution" span={2} desc={`${edgeRels.length} graph relations + no_edge (${totalNeg > 0 ? edaFmt(totalNeg) + " neg samples" : "sampled during training"})`}>
            <ResponsiveContainer width="100%" height={Math.max(Math.max(edgeRelsWithNoEdge.length, nodeTypes.length) * 28, 180)}>
              <BarChart data={edgeRelsWithNoEdge} layout="vertical" margin={{ left: 10, right: 60 }}>
                <XAxis type="number" scale="log" domain={[1, 'auto']} allowDataOverflow tick={{ fill: EC.text, fontSize: 11 }} tickFormatter={edaFmt} />
                <YAxis type="category" dataKey="name" tick={{ fill: EC.text, fontSize: 12, fontFamily: "'JetBrains Mono',monospace" }} width={95} />
                <Tooltip content={<EdaTip />} />
                <Bar dataKey="count" radius={[0,4,4,0]} label={EdaLblR}>{edgeRelsWithNoEdge.map((d, i) => <Cell key={i} fill={d.name === "no_edge" ? EC.muted : (EDA_REL_C[d.name] || EDA_PAL[i%10])} />)}</Bar>
              </BarChart>
            </ResponsiveContainer>
          </EdaCard>);
        })()}

        {/* Degree Distribution */}
        {degreeDist.length > 0 && (() => {
          // matplotlib-style log axis: only powers of 10
          const maxCount = Math.max(...degreeDist.map(d => d.count || 0), 1);
          const decades = [1, 10, 100, 1000, 10000, 100000, 1000000].filter(t => t <= maxCount * 10);
          const fmtAxis = v => v >= 1000 ? `${v / 1000}k` : String(v);
          const fmtLabel = v =>
            v >= 1e6 ? (v / 1e6).toFixed(1).replace(/\.0$/, "") + "M" :
            v >= 1e3 ? (v / 1e3).toFixed(1).replace(/\.0$/, "") + "k" :
            String(v);
          return (
            <EdaCard title="Degree Distribution" span={4} desc="Log-scale node degree frequency — most nodes are isolated or have a single connection">
              <ResponsiveContainer width="100%" height={280}>
                <BarChart data={degreeDist} margin={{ left: 30, right: 30, top: 25, bottom: 40 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke={EC.gridline} vertical={false} />
                  <XAxis
                    dataKey="degree"
                    tick={{ fill: EC.text, fontSize: 11 }}
                    tickLine={false}
                    label={{ value: "Number of connections per node (sorted by frequency)", position: "insideBottom", offset: -12, fill: EC.muted, fontSize: 12 }}
                  />
                  <YAxis
                    scale="log"
                    domain={[1, 'auto']}
                    allowDataOverflow
                    ticks={decades}
                    tick={{ fill: EC.text, fontSize: 11 }}
                    tickLine={false}
                    tickFormatter={fmtAxis}
                    label={{ value: "Number of nodes (log scale)", angle: -90, position: "insideLeft", offset: 12, style: { textAnchor: "middle", fill: EC.muted, fontSize: 12 } }}
                  />
                  <Tooltip content={<EdaTip />} />
                  <Bar dataKey="count" fill={EDA_FLAG_HEAT.s.text} radius={[2, 2, 0, 0]} label={({ x, y, width, value, index }) => {
                    if (!value) return null;
                    const f = fmtLabel(value);
                    const show = width >= 18 || value >= 100 || index % 2 === 0;
                    if (!show) return null;
                    return <text x={x + width / 2} y={y - 4} fill={EC.text} fontSize={width < 16 ? 9 : 11} fontFamily="JetBrains Mono,monospace" textAnchor="middle">{f}</text>;
                  }} />
                </BarChart>
              </ResponsiveContainer>
            </EdaCard>
          );
        })()}

        {/* Source Bars */}
        {(() => {
          const nodeTotal = nodeSrcDist.reduce((s, d) => s + d.count, 0);
          const edgeTotal = edgeSrcDist.reduce((s, d) => s + d.count, 0);
          const nodeMax = Math.max(...nodeSrcDist.map(d => d.count), 1);
          const edgeMax = Math.max(...edgeSrcDist.map(d => d.count), 1);
          const nodeSorted = [...nodeSrcDist].sort((a, b) => b.count - a.count);
          const edgeSorted = [...edgeSrcDist].sort((a, b) => b.count - a.count);
          const topNode = nodeSorted[0];
          const nodeDesc = topNode
            ? `Node contribution by feed${isSample ? " (sample)" : ""}. ${topNode.name.charAt(0).toUpperCase()+topNode.name.slice(1)} dominates at ${nodeTotal ? (topNode.count/nodeTotal*100).toFixed(0) : 0}% — most${isSample ? " sample" : ""} nodes come from ${topNode.name.charAt(0).toUpperCase()+topNode.name.slice(1)} URL/domain submissions.`
            : "";
          const edgeSpread = edgeSorted.length > 1 && edgeTotal > 0 && Math.abs(edgeSorted[0].count/edgeTotal - edgeSorted[edgeSorted.length-1].count/edgeTotal) < 0.15;
          const edgeDesc = edgeTotal
            ? `Edge contribution by feed${isSample ? " (sample)" : ""}. ${edgeSpread ? "Near-equal split (~" + (100/edgeSorted.length).toFixed(0) + "% each) — unlike nodes, edges are balanced across sources." : edgeSorted[0] ? edgeSorted[0].name.charAt(0).toUpperCase()+edgeSorted[0].name.slice(1)+" leads at "+(edgeSorted[0].count/edgeTotal*100).toFixed(0)+"%." : ""}`
            : "";
          const barRow = (d, total, max, color) => (
            <div key={d.name} style={{ marginBottom: 12 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginBottom: 4 }}>
                <span style={{ fontSize: 13, fontWeight: 700, color, fontFamily: "'JetBrains Mono',monospace" }}>{d.name}</span>
                <span style={{ fontSize: 13, color: EC.text, fontFamily: "'JetBrains Mono',monospace" }}>
                  {d.count.toLocaleString()}{" "}
                  <span style={{ color: EC.subtle }}>({total ? (d.count/total*100).toFixed(1) : 0}%)</span>
                </span>
              </div>
              <div style={{ width: "100%", height: 8, background: EC.track, borderRadius: 4 }}>
                <div style={{ width: `${(d.count/max)*100}%`, height: "100%", background: color, borderRadius: 4 }} />
              </div>
            </div>
          );
          return (<>
            <EdaCard title="Nodes per CTI Source" span={2} desc={nodeDesc}>
              {nodeSorted.map(d => barRow(d, nodeTotal, nodeMax, EDA_SRC_C[d.name] || EDA_PAL[0]))}
            </EdaCard>
            <EdaCard title="Edges per CTI Source" span={2} desc={edgeDesc}>
              {edgeSorted.map(d => barRow(d, edgeTotal, edgeMax, EDA_SRC_C[d.name] || EDA_PAL[0]))}
            </EdaCard>
          </>);
        })()}

        {/* Source Provenance — Nodes & Edges by Feed */}
        {nodeSrcDist.length > 0 && (() => {
          const sources = [...new Set([...nodeSrcDist.map(d => d.name), ...edgeSrcDist.map(d => d.name)])];
          const nodeMap = Object.fromEntries(nodeSrcDist.map(d => [d.name, d.count]));
          const edgeMap = Object.fromEntries(edgeSrcDist.map(d => [d.name, d.count]));
          const combined = sources.map(s => ({ name: s, nodes: nodeMap[s] || 0, edges: edgeMap[s] || 0 }));
          const nodeTotal = nodeSrcDist.reduce((s, d) => s + d.count, 0);
          const edgeTotal = edgeSrcDist.reduce((s, d) => s + d.count, 0);
          const topNodeSrc = combined.reduce((a, b) => a.nodes > b.nodes ? a : b);
          const topEdgeSrc = combined.reduce((a, b) => a.edges > b.edges ? a : b);
          const topNodePct = nodeTotal > 0 ? (topNodeSrc.nodes / nodeTotal * 100).toFixed(0) : 0;
          const topEdgePct = edgeTotal > 0 ? (topEdgeSrc.edges / edgeTotal * 100).toFixed(0) : 0;
          const cap = s => s.charAt(0).toUpperCase() + s.slice(1);
          const descText = `Node and edge counts per CTI source${isSample ? " in the sample" : ""}. ${cap(topNodeSrc.name)} dominates nodes (${topNodePct}%)${topNodeSrc.name !== topEdgeSrc.name ? ` but ${cap(topEdgeSrc.name)} leads edges (${topEdgePct}%) — ${cap(topEdgeSrc.name)} nodes are relation-rich` : ` and edges (${topEdgePct}%)`}.`;
          return (
            <EdaCard title="Source Provenance — Nodes & Edges by Feed" span={4} desc={descText}>
              <ResponsiveContainer width="100%" height={Math.max(combined.length * 60, 200)}>
                <BarChart data={combined} layout="vertical" margin={{ left: 10, right: 60, top: 5, bottom: 5 }}>
                  <XAxis type="number" tick={{ fill: EC.text, fontSize: 11 }} tickFormatter={edaFmt} />
                  <YAxis type="category" dataKey="name" tick={{ fill: EC.text, fontSize: 12, fontFamily: "'JetBrains Mono',monospace" }} width={110} />
                  <Tooltip content={<EdaTip />} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="nodes" name={`Nodes${isSample ? " (sample)" : ""}`} fill={EDA_LIGHT ? "#2563eb" : "#4da6ff"} radius={[0, 4, 4, 0]} label={EdaLblR} />
                  <Bar dataKey="edges" name={`Edges${isSample ? " (sample)" : ""}`} fill={EDA_LIGHT ? "#ea580c" : "#ff8c42"} radius={[0, 4, 4, 0]} label={EdaLblR} />
                </BarChart>
              </ResponsiveContainer>
            </EdaCard>
          );
        })()}

        {/* Edge Relations by Source */}
        {edgeRelSrc.length > 0 && (() => {
          const sources = ["alienvault","malwarebazaar","threatfox","urlhaus"];
          const data = edgeRelSrc.map(r => ({ ...r, _total: sources.reduce((s, src) => s + (r[src] || 0), 0) }));
          return <EdaCard title="Edge Relations by Source" span={4}>
          <ResponsiveContainer width="100%" height={Math.max(data.length * 40, 200)}>
            <BarChart data={data} layout="vertical" margin={{ left: 10, right: 180 }}>
              <XAxis type="number" tick={{ fill: EC.text, fontSize: 11 }} tickFormatter={edaFmt} />
              <YAxis type="category" dataKey="relation" tick={{ fill: EC.text, fontSize: 12, fontFamily: "'JetBrains Mono',monospace" }} width={130} />
              <Tooltip content={<EdaTip />} />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              {sources.filter(s => data.some(r => r[s])).map((s, i, arr) => 
                <Bar key={s} dataKey={s} stackId="a" fill={EDA_SRC_C[s]}
                  label={i === arr.length - 1 ? (props => {
                    const { x, y, width, height, index } = props;
                    const row = data[index];
                    if (!row) return null;
                    const barY = y + height / 2 + 4;
                    const startX = x + width + 8;
                    const parts = sources.filter(src => row[src]).map(src => ({ val: row[src], color: EDA_SRC_C_TEXT[src] }));
                    let offset = 0;
                    return <g>{parts.map((p, j) => {
                      const label = edaFmt(p.val) + (j < parts.length - 1 ? " · " : "");
                      const el = <text key={j} x={startX + offset} y={barY} fill={p.color} fontSize={11} fontFamily="'JetBrains Mono',monospace">{label}</text>;
                      offset += label.length * 6;
                      return el;
                    })}
                    <text x={startX + offset + 4} y={barY} fill={EC.text} fontSize={11} fontFamily="'JetBrains Mono',monospace">= {edaFmt(row._total)}</text>
                    </g>;
                  }) : undefined}
                />
              )}
            </BarChart>
          </ResponsiveContainer>
        </EdaCard>;
        })()}

        {/* Node Type Flow Matrix (from flat CSV crosstab) */}
        {crosstab.matrix && <EdaCard title="Node Type Flow Matrix" span={4} desc="Edge counts by src_type → dst_type from full dataset">
          <div style={{ overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12, fontFamily: "'JetBrains Mono',monospace" }}>
              <thead><tr>
                <th style={{ textAlign: "left", padding: "6px 8px", color: EC.muted, borderBottom: `1px solid ${EC.border}`, borderRight: `1px solid ${EC.gridline}` }}>src ↓ / dst →</th>
                {(crosstab.dst_types || []).map((d, i, arr) => <th key={d} style={{ padding: "6px 4px", color: EC.muted, borderBottom: `1px solid ${EC.border}`, borderRight: i < arr.length - 1 ? `1px solid ${EC.gridline}` : undefined, fontSize: 11 }}>{d}</th>)}
              </tr></thead>
              <tbody>{(crosstab.src_types || []).map((s, ri) => {
                const row = crosstab.matrix[ri] || [];
                const maxV = Math.max(...row);
                return (<tr key={s} style={{ borderBottom: `1px solid ${EC.gridline}` }}>
                  <td style={{ padding: "4px 8px", color: EC.text, borderRight: `1px solid ${EC.gridline}` }}>{s}</td>
                  {row.map((v, ci) => <td key={ci} style={{ padding: "2px 3px", borderRight: ci < row.length - 1 ? `1px solid ${EC.gridline}` : undefined }}><EdaHeatCell value={v} max={maxV} /></td>)}
                </tr>);
              })}</tbody>
            </table>
          </div>
        </EdaCard>}

        {/* Top Edge Paths */}
        {topPaths.length > 0 && <EdaCard title={`Top ${topPaths.length} Edge Paths`} span={4} desc="Most frequent src_type → relation → dst_type triples">
          <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
            {topPaths.map((p, i) => { const maxC = topPaths[0]?.count || 1; return (
              <div key={i} style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <div style={{ width: 280, fontSize: 12, color: EC.text, fontFamily: "'JetBrains Mono',monospace", flexShrink: 0, whiteSpace: "nowrap" }}>{p.src} → <span style={{ color: EDA_REL_C_TEXT[p.rel] || C.red }}>{p.rel}</span> → {p.dst}</div>
                <div style={{ flex: 1, height: 14, background: EC.track, borderRadius: 3, overflow: "hidden" }}><div style={{ width: `${(p.count/maxC)*100}%`, height: "100%", background: EDA_REL_C[p.rel] || EDA_PAL[i%10], borderRadius: 3 }} /></div>
                <div style={{ width: 50, fontSize: 12, color: EC.subtle, textAlign: "right", fontFamily: "'JetBrains Mono',monospace" }}>{edaFmt(p.count)}</div>
              </div>
            ); })}
          </div>
        </EdaCard>}

      </div>
    );
  };

  // ═══ COMBINED SECTION ═══
  const ComboSection = () => {
    const graphAvailable = !!graph.counts;
    const gc = graph.counts || {};
    const kgNodes = gc.nodes || "—";
    const kgEdges = gc.edges || "—";
    const flatRels = Object.keys(relDist).filter(r => r !== "no_edge");
    const graphRels = (graph.edge_relations || []).map(r => r.name);
    const graphRelMap = Object.fromEntries((graph.edge_relations || []).map(r => [r.name, r.count]));
    const sharedRels = flatRels.filter(r => graphRels.includes(r));
    const flatOnlyRels = flatRels.filter(r => !graphRels.includes(r));
    const graphOnlyRels = graphRels.filter(r => !flatRels.includes(r));
    const allRelNames = [...new Set([...flatRels, ...graphRels])];
    const nodeTypes = graph.node_types || [];
    const nodeSrcDist = graph.node_source_dist || [];
    const edgeSrcDist = graph.edge_source_dist || [];
    const degreeDist = graph.degree_dist || [];
    const schema = graph.schema || [];
    const totalDeg = degreeDist.reduce((s, d) => s + d.degree * d.count, 0);
    const totalDegNodes = degreeDist.reduce((s, d) => s + d.count, 0);
    const avgDeg = totalDegNodes > 0 ? (totalDeg / totalDegNodes).toFixed(1) : "—";

    const tblRow = { padding: "6px 10px", fontSize: 11 };
    const tblHdr = { ...tblRow, color: EC.muted, fontWeight: 700, borderBottom: `1px solid ${EC.border}`, fontSize: 12, textTransform: "uppercase", letterSpacing: "0.06em" };

    return (
      <div style={{ display: "grid", gridTemplateColumns: "repeat(4,1fr)", gap: 8 }}>
        {/* Header */}
        <EdaCard span={4}>
          <div style={{ textAlign: "center", padding: "12px 0" }}>
            <div style={{ fontSize: 18, fontWeight: 800, color: EC.text, letterSpacing: "0.05em" }}>SAME DATA, TWO REPRESENTATIONS</div>
            <div style={{ fontSize: 12, color: EC.subtle, marginTop: 6 }}>The CTI knowledge graph and the flat CSV dataset are derived from the same 4 threat intelligence feeds</div>
          </div>
        </EdaCard>

        {/* ── Side-by-side stat cards ── */}
        <EdaCard title="Knowledge Graph" span={2} desc="Multi-relational heterogeneous graph in Neo4j · Used by GNN models (R-GCN, GAT, GraphSAGE)">
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, fontSize: 12, color: EC.text }}>
            <div><span style={{ color: EC.subtle }}>Total Samples:</span> <span style={{ fontWeight: 700 }}>{graphAvailable ? edaFmt(gc.total_samples || (kgEdges || 0) * 2) : "—"}</span></div>
            <div><span style={{ color: EC.subtle }}>Nodes:</span> <span style={{ fontWeight: 700 }}>{graphAvailable ? edaFmt(kgNodes) : "—"}</span></div>
            <div><span style={{ color: EC.subtle }}>Pos/Neg:</span> <span style={{ fontWeight: 700 }}>{edaFmt(kgEdges)}/{edaFmt(gc.negative_samples || kgEdges)}</span></div>
            <div><span style={{ color: EC.subtle }}>Node Types:</span> <span style={{ fontWeight: 700 }}>{nodeTypes.length}</span></div>
            <div><span style={{ color: EC.subtle }}>Relations:</span> <span style={{ fontWeight: 700 }}>{graphRels.length + 1} ({graphRels.length} + no_edge)</span></div>
            <div><span style={{ color: EC.subtle }}>CTI Sources:</span> <span style={{ fontWeight: 700 }}>{nodeSrcDist.length}</span></div>
          </div>
        </EdaCard>
        <EdaCard title="Flat CSV Dataset" span={2} desc="Tabular feature matrix for ML training · Used by Baseline & Deep Learning models">
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, fontSize: 12, color: EC.text }}>
            <div><span style={{ color: EC.subtle }}>Total Samples:</span> <span style={{ fontWeight: 700 }}>{edaFmt(totalSamples)}</span></div>
            <div><span style={{ color: EC.subtle }}>Nodes:</span> <span style={{ fontWeight: 700 }}>{edaFmt(ds.num_nodes || (graph.counts || {}).nodes || 0)}</span></div>
            <div><span style={{ color: EC.subtle }}>Pos/Neg:</span> <span style={{ fontWeight: 700 }}>{edaFmt(ds.num_edges || 0)}/{edaFmt(ds.num_no_edges || 0)}</span></div>
            <div><span style={{ color: EC.subtle }}>Node Types:</span> <span style={{ fontWeight: 700 }}>{(graph.node_types || []).length || Object.keys(eda.node_type_distribution || {}).length}</span></div>
            <div><span style={{ color: EC.subtle }}>Classes:</span> <span style={{ fontWeight: 700 }}>{(ds.num_relation_classes || 0)} ({(ds.num_relation_classes || 1) - 1} + no_edge)</span></div>
            <div><span style={{ color: EC.subtle }}>CTI Sources:</span> <span style={{ fontWeight: 700 }}>{(graph.node_source_dist || []).length || 4}</span></div>
          </div>
        </EdaCard>

        {/* ── Dimension Comparison Table ── */}
        <EdaCard title="Dimension Comparison" span={4} desc="Structural differences between the two data representations">
          <div style={{ overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", fontFamily: "'JetBrains Mono',monospace" }}>
              <thead><tr>
                <th style={{ ...tblHdr, textAlign: "left" }}>Dimension</th>
                <th style={{ ...tblHdr, textAlign: "center", color: "#3b82f6" }}>Knowledge Graph (GNN)</th>
                <th style={{ ...tblHdr, textAlign: "center", color: C.red }}>Flat CSV (Baseline/DL)</th>
              </tr></thead>
              <tbody>{[
                { dim: "Format", kg: "Heterogeneous multi-relational graph", flat: "Fixed-width tabular matrix" },
                { dim: "Entity representation", kg: `${edaFmt(kgNodes)} nodes across ${nodeTypes.length} types`, flat: `${edaFmt(totalSamples)} rows (node-pair samples)` },
                { dim: "Relationship encoding", kg: `${graphRels.length + 1} relation types (${graphRels.length} + no_edge)`, flat: `${ds.num_relation_classes || 0} class labels (${(ds.num_relation_classes || 1) - 1} + no_edge)` },
                { dim: "Feature dimensionality", kg: (() => { const nf = gc.node_features || 0; const ef = graph.splits?.num_edge_features || 0; const bd = gc.feature_breakdown || []; const bdStr = bd.length > 0 ? bd.map(b => `${b.dims} ${b.name}`).join(", ") : ""; return nf ? `${nf} node features (${bdStr})${ef ? ` + ${ef} edge features` : ""}` : `${nodeTypes.length}-dim node-type one-hot`; })(), flat: `${ds.num_csv_numeric ?? ds.num_features ?? 0} hand-engineered features` },
                { dim: "Structural info", kg: "Full topology — multi-hop paths, neighborhoods", flat: "Flattened — degree, Adamic-Adar, Jaccard only" },
                { dim: "Negative sampling", kg: "Dynamic per-batch from non-edges", flat: `${edaFmt(ds.num_no_edges || 0)} pre-sampled no_edge rows` },
                { dim: "Federation split", kg: "Subgraphs partitioned by CTI source", flat: "Row partitions by source flags" },
                { dim: "Storage", kg: "5 unified CSVs (nodes, edges, sources, kv) → .pt cache", flat: `1 CSV file (${ds.source_csv || "multiclass_link_prediction.csv"})` },
              ].map((r, i) => <tr key={i} style={{ borderBottom: `1px solid ${EC.gridline}` }}>
                <td style={{ ...tblRow, color: EC.text, fontWeight: 700 }}>{r.dim}</td>
                <td style={{ ...tblRow, color: "#8bb8f0", textAlign: "center" }}>{r.kg}</td>
                <td style={{ ...tblRow, color: "#d4878f", textAlign: "center" }}>{r.flat}</td>
              </tr>)}</tbody>
            </table>
          </div>
        </EdaCard>

        {/* ── Relation Distribution Comparison ── */}
        {allRelNames.length > 0 && (() => {
          const gSplits = graph.splits || {};
          const graphNeg = (gSplits.train?.neg || 0) + (gSplits.val?.neg || 0) + (gSplits.test?.neg || 0);
          const relCompare = [...allRelNames, "no_edge"].map(r => ({
            name: r,
            graph: r === "no_edge" ? (graphNeg || null) : (graphRelMap[r] || null),
            flat: relDist[r] || null,
          })).sort((a, b) => ((b.graph||0) + (b.flat||0)) - ((a.graph||0) + (a.flat||0)));
          return (
            <EdaCard title="Relation Distribution — Graph vs Flat" span={4} desc="Edge/sample counts per relation type across both representations (log scale)">
              <ResponsiveContainer width="100%" height={Math.max(relCompare.length * 30, 200)} debounce={1}>
                <BarChart data={relCompare} layout="vertical" margin={{ left: 10, right: 60, top: 5, bottom: 5 }}>
                  <XAxis type="number" scale="log" domain={[1, 'auto']} allowDataOverflow tick={{ fill: EC.text, fontSize: 11 }} tickFormatter={edaFmt} />
                  <YAxis type="category" dataKey="name" tick={{ fill: EC.text, fontSize: 12, fontFamily: "'JetBrains Mono',monospace" }} width={130} />
                  <Tooltip content={<EdaTip />} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="graph" name="Graph Edges" fill={"#3b82f6"} radius={[0,4,4,0]} label={EdaLblR} />
                  <Bar dataKey="flat" name="Flat Samples" fill={C.red} radius={[0,4,4,0]} label={EdaLblR} />
                </BarChart>
              </ResponsiveContainer>
            </EdaCard>
          );
        })()}

        {/* ── Feature Lineage ── */}
        <EdaCard title="Feature Lineage" span={4} desc="How the 25 flat CSV features trace back to graph structure">
          <div style={{ overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12, fontFamily: "'JetBrains Mono',monospace" }}>
              <thead><tr>{["Category","Flat CSV Features","Graph Source","Count"].map(h => <th key={h} style={{ textAlign: "left", padding: "6px 8px", color: EC.muted, borderBottom: `1px solid ${EC.border}` }}>{h}</th>)}</tr></thead>
              <tbody>{[
                { cat: "Source Flags", feats: "src_from_*, dst_from_*", src: "node_sources.csv", n: 8 },
                { cat: "Boolean", feats: "has_colon, has_dot, has_slash, is_hash", src: "nodes.csv → value parsing", n: 8 },
                { cat: "Degree", feats: "src_degree, dst_degree", src: "edges.csv → node degree counts", n: 2 },
                { cat: "Topological", feats: "adamic_adar, common_neighbours, jaccard_index, log_degree_product", src: "2-hop neighborhoods + log degree product", n: 4 },
                { cat: "Provenance", feats: "shared_sources", src: "node_sources.csv → set intersection", n: 1 },
                { cat: "Type Density", feats: "type_pair_density", src: "edges.csv → type-pair frequency", n: 1 },
                { cat: "Value", feats: "value_substring", src: "nodes.csv → value overlap check", n: 1 },
              ].map((r, i) => <tr key={i} style={{ borderBottom: `1px solid ${EC.gridline}` }}>
                <td style={{ padding: "4px 8px", color: EDA_PAL_TEXT[i%10], fontWeight: 700 }}>{r.cat}</td>
                <td style={{ padding: "4px 8px", color: EC.text }}>{r.feats}</td>
                <td style={{ padding: "4px 8px", color: EC.subtle }}>{r.src}</td>
                <td style={{ padding: "4px 8px", color: EC.muted, textAlign: "center" }}>{r.n}</td>
              </tr>)}</tbody>
            </table>
          </div>
        </EdaCard>

        {/* ── Relation Overlap — visual ── */}
        <EdaCard title="Relation Type Overlap" span={2} desc={`${sharedRels.length + graphOnlyRels.length + flatOnlyRels.length} total relation types across both representations`}>
          <div style={{ fontSize: 12, fontFamily: "'JetBrains Mono',monospace" }}>
            {(() => {
              const total = sharedRels.length + graphOnlyRels.length + flatOnlyRels.length;
              if (!total) return null;
              const groups = [
                { rels: sharedRels, label: "Shared", color: "#22c55e", bg: "#22c55e18", border: "#22c55e40" },
                { rels: graphOnlyRels, label: "Graph-only", color: "#3b82f6", bg: "#3b82f618", border: "#3b82f640" },
                { rels: flatOnlyRels, label: "Flat-only", color: C.red, bg: `${C.red}18`, border: `${C.red}40` },
              ].filter(g => g.rels.length > 0);
              return (<>
                <div style={{ display: "flex", height: 22, borderRadius: 4, overflow: "hidden", marginBottom: 12 }}>
                  {groups.map(g => <div key={g.label} style={{ flex: Math.max(g.rels.length / total * 100, 8), background: g.color, display: "flex", alignItems: "center", justifyContent: "center", color: g.color === "#22c55e" ? "#000" : "#fff", fontSize: 12, fontWeight: 700 }}>{g.rels.length} {g.label.toLowerCase()}</div>)}
                </div>
                {groups.map(g => (
                  <div key={g.label} style={{ marginBottom: 8 }}>
                    <div style={{ color: g.color, fontSize: 12, fontWeight: 700, marginBottom: 4, textTransform: "uppercase", letterSpacing: "0.06em" }}>{g.label} ({g.rels.length})</div>
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                      {g.rels.map(r => <span key={r} style={{ fontSize: 12, background: g.bg, border: `1px solid ${g.border}`, borderRadius: 4, padding: "2px 6px", color: g.color }}>{r}</span>)}
                    </div>
                  </div>
                ))}
              </>);
            })()}
          </div>
        </EdaCard>

        {/* ── CTI Source Distribution — Graph vs Flat ── */}
        {(() => {
          // Node-provenance OR semantic on BOTH sides: each edge/row counts
          // for every feed that tags either of its endpoints.  The two bars
          // match within rounding because flat positive rows are 1:1 with
          // graph edges and the flat row-level flags derive from the same
          // node_sources.csv as the graph's node provenance.
          //
          // Bars sum to ~171K (not 101K edges) because ~49% of edges are
          // tagged by multiple feeds simultaneously — a property of unified
          // CTI graphs, not a double-count bug.
          const edgeORDist = graph.edge_source_dist_by_node_prov || [];
          const edgeORMap  = Object.fromEntries(edgeORDist.map(d => [d.name, d.count]));
          const flatMap    = Object.fromEntries(srcProvGrouped.map(d => [
            d.source,
            d.rows_either_pos ?? d.rows_either ?? Math.max(d.src_node || 0, d.dst_node || 0)
          ]));
          const allSources = [...new Set([...edgeORDist.map(d => d.name), ...srcProvGrouped.map(d => d.source)])];
          const chartData = allSources.map(s => ({
            source: s,
            gnn:  edgeORMap[s] || null,
            flat: flatMap[s]   || null,
          })).filter(r => r.gnn || r.flat);
          if (!chartData.length) return null;
          return (
            <EdaCard
              title="CTI Source Distribution — Graph vs Flat"
              span={2}
            >
              <ResponsiveContainer width="100%" height={220} debounce={1}>
                <BarChart data={chartData} margin={{ left: 10, right: 10, top: 25, bottom: 10 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke={EC.border} vertical={false} />
                  <XAxis dataKey="source" tick={{ fill: EC.text, fontSize: 11 }} />
                  <YAxis tick={{ fill: EC.text, fontSize: 11 }} tickFormatter={edaFmt} />
                  <Tooltip content={<EdaTip />} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="gnn"  name="Graph Edges"             fill={"#3b82f6"} radius={[4,4,0,0]} label={{ position: "top", fill: EC.text, fontSize: 12, formatter: edaFmt }} />
                  <Bar dataKey="flat" name="Flat Samples" fill={C.red}     radius={[4,4,0,0]} label={{ position: "top", fill: EC.text, fontSize: 12, formatter: edaFmt }} />
                </BarChart>
              </ResponsiveContainer>
            </EdaCard>
          );
        })()}

        {/* ── Node Type Distribution — Graph vs Flat ── */}

        {/* ── Data Pipeline — File Structure Comparison ── */}
        {(() => {
          const pipeline = eda.data_pipeline || null;
          if (!pipeline) {
            return (
              <EdaCard title="Data Pipeline — File Structure" span={4}>
                <div style={{ padding: 16, color: EC.muted, fontSize: 12 }}>
                  Pipeline metadata not available — re-run <code>python -m ml.eda.eda_precompute</code>.
                </div>
              </EdaCard>
            );
          }
          const HIDDEN_GRAPH_CSVS = new Set(["node_sources.csv", "edge_sources.csv"]);
          const graphFiles = (pipeline.graph_files || []).filter(g => !HIDDEN_GRAPH_CSVS.has(g.name));
          const flat = pipeline.flat_file || {};
          const gnnPt = pipeline.gnn_pt_file || null;
          const ptAccent = "#3b82f6";
          // Format a tensor manifest entry into a chip label
          const ptChipLabel = (t) => {
            if (Array.isArray(t.shape)) return `${t.name} [${t.shape.join("×")}]`;
            if (t.length != null)       return `${t.name} (${edaFmt(t.length)})`;
            if (t.value != null)        return `${t.name} = ${t.value}`;
            return t.name;
          };
          const ptChipTitle = (t) => t.dtype || t.kind || "";
          return (
            <EdaCard title="Data Pipeline — File Structure" span={4} desc="Unified CSVs feed Neo4j; the .pt tensor cache feeds the GNN; the flat CSV feeds Baseline / DL">
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
                <div>
                  <div style={{ fontSize: 12, fontWeight: 700, color: ptAccent, marginBottom: 8 }}>Unified CSVs → Neo4j</div>
                  <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                    {graphFiles.map((s, i) => {
                      const accent = EDA_PAL[i % EDA_PAL.length];
                      return (
                        <div key={s.name || i} style={{ background: EC.track, borderRadius: 6, padding: "8px 10px", borderLeft: `3px solid ${accent}`, opacity: s.exists ? 1 : 0.55 }}>
                          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                            <span style={{ fontSize: 12, fontWeight: 700, color: accent }}>{s.name}</span>
                            <span style={{ fontSize: 12, color: EC.subtle }}>
                              {s.exists ? `${edaFmt(s.rows)} rows` : "missing"}
                            </span>
                          </div>
                          <div style={{ display: "flex", flexWrap: "wrap", gap: 2, marginTop: 4 }}>
                            {(s.columns || []).map(c => (
                              <span key={c} style={{ fontSize: 12, background: `${accent}15`, border: `1px solid ${accent}30`, borderRadius: 3, padding: "1px 4px", color: accent }}>{c}</span>
                            ))}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
                <div>
                  <div style={{ fontSize: 12, fontWeight: 700, color: C.red, marginBottom: 8 }}>Flat CSV File → Baseline / DL</div>
                  <div style={{ background: EC.track, borderRadius: 6, padding: "10px 12px", borderLeft: `3px solid ${C.red}` }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <span style={{ fontSize: 12, fontWeight: 700, color: C.red }}>{flat.name || "—"}</span>
                      <span style={{ fontSize: 12, color: EC.subtle }}>
                        {edaFmt(flat.rows || 0)} rows × {(flat.columns || []).length} columns
                      </span>
                    </div>
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 2, marginTop: 6 }}>
                      {(flat.columns || []).map(c => (
                        <span key={c} style={{ fontSize: 12, background: `${C.red}15`, border: `1px solid ${C.red}30`, borderRadius: 3, padding: "1px 4px", color: C.red }}>{c}</span>
                      ))}
                    </div>
                  </div>
                  <div style={{ marginTop: 10, padding: "8px 10px", background: `${EC.border}`, borderRadius: 6 }}>
                    <div style={{ fontSize: 12, fontWeight: 700, color: C.orange, marginBottom: 4 }}>Information Lost in Flattening</div>
                    <div style={{ fontSize: 12, color: EC.muted, lineHeight: 1.5 }}>
                      Multi-hop paths · Neighborhood substructure · Edge multiplicity · KV metadata (keys/values) · Node identity across edges · Dynamic negative sampling
                    </div>
                  </div>
                  <div style={{ marginTop: 6, padding: "8px 10px", background: `${EC.border}`, borderRadius: 6 }}>
                    <div style={{ fontSize: 12, fontWeight: 700, color: "#22c55e", marginBottom: 4 }}>What Flattening Enables</div>
                    <div style={{ fontSize: 12, color: EC.muted, lineHeight: 1.5 }}>
                      Standard ML compatibility · Fixed-width input · Train/val/test row splits · Stratified sampling · Fast iteration · No GPU/GNN dependency
                    </div>
                  </div>
                </div>
              </div>
            </EdaCard>
          );
        })()}

        {/* ── Top Edge Paths — type_pair → relation mapping ── */}
        {(() => {
          const topPaths = graph.top_edge_paths || [];
          if (!topPaths.length && !tpHeatmap.length) return null;
          const logBar = (v, max) => v > 0 && max > 0 ? Math.min((v / max) * 92, 92) : 0;
          return (<>
            {topPaths.length > 0 && (() => { const maxC = topPaths[0]?.count || 1; return (
              <EdaCard title="Top Edge Paths — Graph" span={4} desc="Most frequent src → relation → dst triples from graph edges (log scale)">
                <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  {topPaths.slice(0, 12).map((p, i) => (
                    <div key={i} style={{ display: "flex", alignItems: "center", gap: 8 }}>
                      <div style={{ width: 100, fontSize: 12, color: EC.text, fontFamily: "'JetBrains Mono',monospace", flexShrink: 0, textAlign: "right" }}>{p.src}</div>
                      <div style={{ fontSize: 12, color: EDA_REL_C_TEXT[p.rel] || C.red, fontWeight: 700, width: 110, textAlign: "center", flexShrink: 0 }}>{p.rel}</div>
                      <div style={{ width: 80, fontSize: 12, color: EC.text, fontFamily: "'JetBrains Mono',monospace", flexShrink: 0 }}>{p.dst}</div>
                      <div style={{ flex: 1, height: 14, background: EC.track, borderRadius: 3, overflow: "hidden" }}><div style={{ width: `${logBar(p.count, maxC)}%`, height: "100%", background: EDA_REL_C[p.rel] || EDA_PAL[i%10], borderRadius: 3 }} /></div>
                      <div style={{ width: 55, fontSize: 12, color: EC.subtle, textAlign: "right", fontFamily: "'JetBrains Mono',monospace", paddingLeft: 8 }}>{edaFmt(p.count)}</div>
                    </div>
                  ))}
                </div>
              </EdaCard>
            ); })()}
            {tpHeatmap.length > 0 && (() => { const maxC = Object.entries(tpHeatmap[0] || {}).filter(([k]) => k !== "type_pair").reduce((s, [, v]) => s + v, 0) || 1; return (
              <EdaCard title="Top Type Pairs — Flat" span={4} desc="Most frequent src→dst type pairs from flat CSV with dominant relation (log scale)">
                <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  {tpHeatmap.slice(0, 12).map((row, i) => {
                    const total = Object.entries(row).filter(([k]) => k !== "type_pair").reduce((s, [, v]) => s + v, 0);
                    const dominantRel = Object.entries(row).filter(([k]) => k !== "type_pair").sort((a, b) => b[1] - a[1])[0];
                    const parts = (row.type_pair || "").split("→").map(s => s.trim());
                    return (
                      <div key={i} style={{ display: "flex", alignItems: "center", gap: 8 }}>
                        <div style={{ width: 100, fontSize: 12, color: EC.text, fontFamily: "'JetBrains Mono',monospace", flexShrink: 0, textAlign: "right" }}>{parts[0] || ""}</div>
                        <div style={{ fontSize: 12, color: EDA_REL_C_TEXT[dominantRel?.[0]] || C.red, fontWeight: 700, width: 110, textAlign: "center", flexShrink: 0 }}>{dominantRel?.[0] || "?"}</div>
                        <div style={{ width: 80, fontSize: 12, color: EC.text, fontFamily: "'JetBrains Mono',monospace", flexShrink: 0 }}>{parts[1] || ""}</div>
                        <div style={{ flex: 1, height: 14, background: EC.track, borderRadius: 3, overflow: "hidden" }}><div style={{ width: `${logBar(total, maxC)}%`, height: "100%", background: EDA_REL_C[dominantRel?.[0]] || EDA_PAL[i%10], borderRadius: 3 }} /></div>
                        <div style={{ width: 55, fontSize: 12, color: EC.subtle, textAlign: "right", fontFamily: "'JetBrains Mono',monospace", paddingLeft: 8 }}>{edaFmt(total)}</div>
                      </div>
                    );
                  })}
                </div>
              </EdaCard>
            ); })()}
          </>);
        })()}

        {/* ── Degree Statistics — Flat per-relation vs Graph overall ── */}
        {/* ── Why Both Representations Matter ── */}
        <EdaCard title="Why Both Representations Matter" span={4}>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(4,1fr)", gap: 12 }}>
            {[
              { icon: "⊙", title: "Graph preserves structure", desc: "Multi-hop paths, neighborhoods, and connectivity patterns — essential for GNN message passing", color: "#3b82f6" },
              { icon: "▤", title: "Flat enables baselines", desc: "Standard ML models (RF, XGBoost, MLP) need fixed-width feature vectors for training", color: "#22c55e" },
              { icon: "◆", title: "Features encode topology", desc: "Adamic-Adar, Jaccard, degrees — graph metrics distilled into tabular form bridge both worlds", color: "#d946ef" },
              { icon: "⬡", title: "Federation needs both", desc: "GNNs operate on source-partitioned subgraphs; baselines on partitioned CSV rows", color: "#f97316" },
            ].map((c, i) => (
              <div key={i} style={{ background: EC.track, borderRadius: 8, padding: "14px 16px" }}>
                <div style={{ fontSize: 20, marginBottom: 6 }}>{c.icon}</div>
                <div style={{ fontSize: 12, fontWeight: 700, color: c.color, marginBottom: 4 }}>{c.title}</div>
                <div style={{ fontSize: 12, color: EC.muted, lineHeight: 1.4 }}>{c.desc}</div>
              </div>
            ))}
          </div>
        </EdaCard>
      </div>
    );
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      <div>
        <SL>EDA Dashboard — Dataset & Graph Analysis</SL>
        <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: EC.muted, marginTop: 4 }}>Exploratory Data Analysis · 4-Tab Overview</div>
      </div>
      <div style={{ display: "flex", gap: 8 }}>
        <EdaTabBtn active={tab===0} onClick={() => setTab(0)} color={C.red}>Flat Dataset</EdaTabBtn>
        <EdaTabBtn active={tab===1} onClick={() => setTab(1)} color={C.orange}>Graph Dataset</EdaTabBtn>
        <EdaTabBtn active={tab===2} onClick={() => setTab(2)} color={C.purple}>Data Representations</EdaTabBtn>
        <EdaTabBtn active={tab===3} onClick={() => setTab(3)} color={C.cyan}>Feature Importance</EdaTabBtn>
      </div>
      {tab===0 && FlatCSVSection()}
      {tab===1 && GraphSection()}
      {tab===2 && ComboSection()}
      {tab===3 && <FeatureImportanceSection />}
    </div>
  );
}




function Overview({ liveStats, pipelineStats, setSection }) {
  const now = new Date();
  const lastUpdated = now.toLocaleString("en-GB", { day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });

  const [mlResults, setMlResults] = useState(null);   // null = loading
  const [mlStatus,  setMlStatus]  = useState("loading");

  useEffect(() => {
    const loadFromEda = () => fetchEda().then(eda => {
      if (eda?.model_metrics?.length) {
        const mapped = eda.model_metrics.map(m => {
          const k = (m.key || "").toLowerCase();
          const group = k.startsWith("federated_") ? "federated" : k.startsWith("baseline_") ? "baselines" : k.startsWith("dl_") ? "deep_learning" : "gnn";
          return {
            name: m.name, group,
            rel_acc: m.accuracy, macro_f1: m.macro_f1,
            joint_acc: m.tp_accuracy, weighted_f1: m.weighted_f1,
            cohen_kappa: m.cohen_kappa, mcc: m.mcc,
            val_joint_acc: m.val_joint_acc, roc_auc: m.auc,
          };
        });
        setMlResults({ status: "complete", models: mapped });
        setMlStatus("complete");
      } else {
        setMlStatus("pending");
      }
    }).catch(() => setMlStatus("pending"));

    fetchResults()
      .then(data => {
        if (data.status === "complete" && data.models?.length) {
          setMlResults(data); setMlStatus("complete");
        } else {
          loadFromEda();
        }
      })
      .catch(() => loadFromEda());
  }, []);

  const MODEL_COLORS = { "R-GCN": C.green, "GraphSAGE": C.green, "GAT": C.green };
  const models = mlResults?.models || [];

  const NAV_SHORTCUTS = [
    {
      id: "graph",     label: "⬡ Graph Explorer", desc: "Explore live threat graph",  color: C.green,
      stat: (() => {
        const sub = pipelineStats?.cti_max_nodes > 0;
        const n = sub && pipelineStats?.num_nodes ? pipelineStats.num_nodes : liveStats?.total_nodes;
        const e = sub && pipelineStats?.num_edges ? pipelineStats.num_edges : liveStats?.total_edges;
        return n ? `${n.toLocaleString()} nodes · ${e?.toLocaleString()} edges` : "Live graph data";
      })(),
    },
    {
      id: "results",   label: "◈ ML Results",      desc: "Full benchmark comparison",  color: C.cyan,
      stat: mlStatus === "complete" ? `${models.length} models across 4 tiers` : "Awaiting HPC results",
    },
    {
      id: "finder",    label: "◈ Relation Finder",  desc: "Query entity relationships", color: C.purple,
      stat: `${pipelineStats?.num_relation_classes ?? "—"} relation types · GNN powered`,
    },
    {
      id: "threatmap", label: "⊕ Threat Map",       desc: "Global IOC geolocation",    color: C.orange,
      stat: liveStats ? `${liveStats.node_counts?.IP?.toLocaleString() || "—"} IPs mapped` : "Global coverage",
    },
  ];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 22 }}>
      {/* Header */}
      <div>
        <div style={{ fontFamily: "'JetBrains Mono',monospace", color: C.cyan, fontSize: "0.69rem", letterSpacing: "0.2em", textTransform: "uppercase", marginBottom: 8, opacity: 0.7 }}>// Master's Thesis · Kristiania University of Applied Sciences</div>
        <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap", marginBottom: 4 }}>
          <div style={{ maxWidth: 760 }}>
            <h1 style={{ margin: 0, fontSize: "1.4rem", fontWeight: 700, lineHeight: 1.3, letterSpacing: "-0.01em" }}>Automated Relationship Discovery<br />in Cyber Threat Intelligence Knowledge Graphs</h1>
            <div style={{ marginTop: 8, fontSize: "1rem", fontWeight: 600, lineHeight: 1.35, color: C.cyan, textShadow: `0 0 18px ${C.cyan}44`, letterSpacing: "0.005em" }}>A Four-Tier Comparative Study of Centralized and Federated Models</div>
          </div>
          <div style={{ marginLeft: "auto", background: C.green + "15", border: `1px solid ${C.green}44`, borderRadius: 6, padding: "8px 14px", textAlign: "center", minWidth: 160 }}>
            <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, marginBottom: 3 }}>DSR PROGRESS</div>
            <div style={{ fontFamily: "'JetBrains Mono',monospace", fontSize: "0.85rem", color: C.green, fontWeight: 700 }}>Iteration 18 / 18</div>
            <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.green, opacity: 0.7, marginTop: 2 }}>✍ Writing Phase</div>
            <div style={{ marginTop: 6, height: 3, background: C.border, borderRadius: 2 }}>
              <div style={{ height: 3, width: "100%", background: C.green, borderRadius: 2, boxShadow: `0 0 6px ${C.green}` }} />
            </div>
          </div>
        </div>
        <p style={{ color: C.muted, marginTop: 10, maxWidth: 620, lineHeight: 1.65, fontSize: "0.85rem" }}>Automating relationship discovery between threat entities using federated graph neural networks (R-GCN, GraphSAGE, GAT) across 4 distributed CTI data sources.</p>
        {/* Tech badges + DSR badge */}
        <div style={{ display: "flex", gap: 7, marginTop: 12, flexWrap: "wrap" }}>
          {["R-GCN", "GraphSAGE", "GAT", "FedAvg/FedProx", "Link Prediction", "Neo4j", "PyTorch Geometric", "Flower FL"].map(t => <Badge key={t} color={C.purple} className="badge-hover">{t}</Badge>)}
          <Badge color={C.orange} className="badge-hover">Peffers DSR · 18 Iterations</Badge>
        </div>
        {/* Authors + supervisor */}
        <div style={{ marginTop: 12, display: "flex", gap: 18, flexWrap: "wrap" }}>
          <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted }}>
            <span style={{ color: C.cyan, marginRight: 6 }}>Authors</span>Daniel Mohr · Trym Træen
          </span>
          <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted }}>
            <span style={{ color: C.cyan, marginRight: 6 }}>Supervisor</span>Debasish Ghose
          </span>
          <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted }}>
            <span style={{ color: C.cyan, marginRight: 6 }}>Year</span>2026
          </span>
        </div>
      </div>

      {/* Merged stats + Live Neo4j */}
      <Panel glow={C.cyan}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
          <SL style={{ margin: 0 }}>Knowledge Graph · Thesis Parameters</SL>
          {liveStats && <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted }}>Last updated: {lastUpdated}</span>}
        </div>
        {/* Row 1: 6 thesis stats */}
        <div style={{ display: "grid", gridTemplateColumns: "repeat(6,1fr)", gap: 10, marginBottom: 10 }}>
          {STATS.map(s => {
            const pipeVal = s.pipelineKey && pipelineStats?.[s.pipelineKey];
            const display = pipeVal != null ? pipeVal.toLocaleString() : "—";
            const isLoading = display === "—";
            return (
              <Panel key={s.label} className="ov-stat" glow={C.cyan} style={{ textAlign: "center", padding: "14px 10px" }}>
                <div style={{ fontSize: "1.3rem", marginBottom: 5 }}>{s.icon}</div>
                <div style={{ fontFamily: "'JetBrains Mono',monospace", fontSize: "1.2rem", color: isLoading ? C.muted : C.cyan, fontWeight: 700, opacity: isLoading ? 0.4 : 1 }}>{display}</div>
                <div style={{ fontSize: "0.69rem", color: C.muted, marginTop: 3, fontFamily: "monospace" }}>{s.label}</div>
              </Panel>
            );
          })}
        </div>
        {/* Row 2: node type breakdown — semantic order: threat entities first, metadata second */}
        {liveStats && (() => {
          const SEMANTIC_ORDER = ["FileHash","filehash","URL","url","Domain","domain","IP","ipv4","ipv6","Malware","malware","Reporter","reporter","Tag","tag","FileType","file_type","IOCType","ioc_type","ThreatType","threat_type"];
          const counts = liveStats.node_counts || {};
          const entries = Object.entries(counts).filter(([,v]) => v > 0);
          const sorted = [
            ...entries.filter(([k]) => SEMANTIC_ORDER.indexOf(k) !== -1).sort(([a],[b]) => SEMANTIC_ORDER.indexOf(a) - SEMANTIC_ORDER.indexOf(b)),
            ...entries.filter(([k]) => SEMANTIC_ORDER.indexOf(k) === -1).sort(([,a],[,b]) => b - a),
          ];
          return (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(5,1fr)", gap: 8 }}>
              {sorted.map(([k, v]) => {
                const st = NODE_STYLE[k] || NODE_STYLE[k.toLowerCase()] || {};
                const color = st.color || C.muted;
                const icon  = st.icon  || "○";
                return (
                  <Panel key={k} className="node-card" style={{ textAlign: "center", padding: "10px 6px" }}>
                    <div style={{ fontSize: "1.1rem", marginBottom: 4, color }}>{icon}</div>
                    <div style={{ fontFamily: "'JetBrains Mono',monospace", fontSize: "0.95rem", color, fontWeight: 700 }}>{v?.toLocaleString()}</div>
                    <div style={{ fontSize: "0.69rem", color: C.muted, marginTop: 3, fontFamily: "monospace" }}>{k}</div>
                  </Panel>
                );
              })}
            </div>
          );
        })()}
      </Panel>

      {/* Model results callout */}
      <Panel glow={C.cyan}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
          <SL style={{ margin: 0 }}>Best Model Results</SL>
          {mlStatus === "pending" && <Badge color={C.orange}>⏳ Awaiting HPC results</Badge>}
          {mlStatus === "complete" && <Badge color={C.green}>✓ Results loaded</Badge>}
          {mlStatus === "error" && <Badge color={C.red}>✕ Load error</Badge>}
          {mlStatus === "loading" && <Badge color={C.muted}>Loading…</Badge>}
        </div>
        {(mlStatus === "pending" || mlStatus === "loading" || mlStatus === "error") ? (
          <div style={{ padding: "24px", textAlign: "center", border: `1px dashed ${C.border}`, borderRadius: 6 }}>
            <div style={{ fontSize: "1.5rem", marginBottom: 8 }}>{mlStatus === "loading" ? "⟳" : "⏳"}</div>
            <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted }}>
              {mlStatus === "loading" && "Fetching results…"}
              {mlStatus === "pending" && "HPC training results not yet available. Results will appear automatically once your HPC jobs push them via the API."}
              {mlStatus === "error" && "Could not load results from API."}
            </div>
          </div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
            {[
              { key: "baselines",      label: "Baseline Models",    color: C.cyan,   names: ["XGBoost", "Random Forest", "Logistic Regression"] },
              { key: "deep_learning",  label: "Deep Learning",      color: C.pink,   names: ["MLP", "LSTM", "CNN"] },
              { key: "gnn",            label: "GNN (Centralized)",  color: C.green,  names: ["R-GCN", "GraphSAGE", "GAT"] },
              { key: "federated",      label: "GNN Federated (FedAvg)", color: C.purple, names: [] },
            ].map(grp => {
              const groupModels = grp.names.length > 0
                ? models.filter(m => grp.names.includes(m.name))
                : models.filter(m => (m.group === "federated" || m.name.startsWith("Fed ")));
              if (groupModels.length === 0) return null;
              const globalBestAcc = Math.max(...models.map(x => x.joint_acc));
              return (
                <div key={grp.key}>
                  <div style={{ fontFamily: "monospace", fontSize: "0.69rem", letterSpacing: "0.1em", color: grp.color, textTransform: "uppercase", marginBottom: 8, borderBottom: `1px solid ${grp.color}33`, paddingBottom: 4 }}>
                    {grp.label}
                  </div>
                  <div style={{ display: "grid", gridTemplateColumns: `repeat(${Math.min(groupModels.length, 5)}, 1fr)`, gap: 10 }}>
                    {groupModels.map(m => {
                      const color = MODEL_COLORS[m.name] || grp.color;
                      const best = m.joint_acc === globalBestAcc;
                      return (
                        <div key={m.name} className="model-card" style={{ padding: "12px 16px", background: color + (best ? "18" : "0a"), border: `1px solid ${color}${best ? "66" : "22"}`, borderRadius: 6, position: "relative" }}>
                          {best && <div style={{ position: "absolute", top: 8, right: 10, fontFamily: "monospace", fontSize: "0.69rem", color: C.cyan, background: C.cyan + "20", padding: "1px 6px", borderRadius: 3 }}>★ BEST</div>}
                          <div style={{ fontFamily: "'JetBrains Mono',monospace", fontWeight: 700, color, fontSize: "0.85rem", marginBottom: 8 }}>{m.name}</div>
                          <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                            <div style={{ display: "flex", justifyContent: "space-between" }}>
                              <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted }}>Relation Acc</span>
                              <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color, fontWeight: 700 }}>{m.rel_acc?.toFixed(1)}%</span>
                            </div>
                            <div style={{ display: "flex", justifyContent: "space-between" }}>
                              <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted }}>Joint Acc</span>
                              <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color, fontWeight: 700 }}>{m.joint_acc?.toFixed(1)}%</span>
                            </div>
                            <div style={{ display: "flex", justifyContent: "space-between" }}>
                              <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted }}>Macro F1</span>
                              <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color, fontWeight: 700 }}>{m.macro_f1?.toFixed(1)}%</span>
                            </div>
                          </div>
                          <div style={{ marginTop: 8, height: 3, background: C.border, borderRadius: 2 }}>
                            <div style={{ height: 3, width: `${m.joint_acc}%`, background: color, borderRadius: 2, boxShadow: `0 0 6px ${color}` }} />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </Panel>      {/* Data sources */}
      <Panel>
        <SL>Data Sources — Federated Clients</SL>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(4,1fr)", gap: 10 }}>
          {SOURCES.map(s => (
            <div key={s.name} className="source-card" style={{ padding: "14px", background: s.color + "0c", border: `1px solid ${s.color}33`, borderRadius: 6 }}>
              <div style={{ width: 7, height: 7, borderRadius: "50%", background: s.color, marginBottom: 8, boxShadow: `0 0 8px ${s.color}` }} />
              <div style={{ color: s.color, fontFamily: "monospace", fontWeight: 700, fontSize: "0.8rem" }}>{s.name}</div>
              <div style={{ color: C.muted, fontSize: "0.69rem", marginTop: 3 }}>{s.desc}</div>
            </div>
          ))}
        </div>
      </Panel>

      {/* Canonical relation types */}
      <Panel>
        <SL>Canonical Relation Types</SL>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
          {Object.entries(REL_COLOR).map(([r, col]) => (
            <div key={r} className="rel-badge" style={{ fontFamily: "monospace", fontSize: "0.69rem", color: col, background: col + "10", border: `1px solid ${col}30`, padding: "5px 13px", borderRadius: 4 }}>{r}</div>
          ))}
        </div>
      </Panel>

      {/* Navigation shortcuts */}
      <Panel>
        <SL>Explore Dashboard</SL>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(4,1fr)", gap: 10, marginTop: 4 }}>
          {NAV_SHORTCUTS.map(n => (
            <button key={n.id} onClick={() => setSection(n.id)}
              style={{ padding: "14px", background: n.color + "0c", border: `1px solid ${n.color}33`, borderRadius: 6, cursor: "pointer", textAlign: "left", transition: "background 0.2s" }}
              onMouseOver={e => e.currentTarget.style.background = n.color + "1a"}
              onMouseOut={e => e.currentTarget.style.background = n.color + "0c"}>
              <div style={{ color: n.color, fontFamily: "'JetBrains Mono',monospace", fontWeight: 700, fontSize: "0.69rem", marginBottom: 5 }}>{n.label}</div>
              <div style={{ color: C.muted, fontSize: "0.69rem" }}>{n.desc}</div>
              <div style={{ color: n.color, fontFamily: "monospace", fontSize: "0.69rem", marginTop: 6, opacity: 0.8 }}>{n.stat}</div>
              <div style={{ color: n.color, fontSize: "0.69rem", marginTop: 6, opacity: 0.7 }}>→</div>
            </button>
          ))}
        </div>
      </Panel>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// APP SHELL
// ─────────────────────────────────────────────────────────────────────────────
// THREAT MAP  —  Leaflet · Esri Dark Gray Canvas · MarkerCluster
// Matches Grafana Geomap dark style, no extra services needed.
// ─────────────────────────────────────────────────────────────────────────────


// ─────────────────────────────────────────────────────────────────────────────
// THREAT MAP HELPERS
// ─────────────────────────────────────────────────────────────────────────────
// HIGH_RISK / MED_RISK: countries with the highest concentration of malicious IPs
// across CTI feeds (OTX, ThreatFox, URLhaus, MalwareBazaar). All IPs are IOCs.
const HIGH_RISK = new Set(["CN","RU","KP","IR","UA","BR","IN","US","DE","NL","FR","GB","TR","VN","ID"]);
const MED_RISK  = new Set(["PL","RO","HU","CZ","TH","MY","PH","NG","KE","ZA","MX","AR","CL","CO","EG"]);
function threatColor(cc) {
  if (HIGH_RISK.has(cc)) return "#ff4d6d";
  if (MED_RISK.has(cc))  return "#ff9f1c";
  return "#00f5ff";
}
function makeIcon(color) {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 14 14">
    <circle cx="7" cy="7" r="5" fill="${color}" fill-opacity="0.85" stroke="${color}" stroke-width="1.5"/>
    <circle cx="7" cy="7" r="2" fill="${color}" fill-opacity="1"/>
  </svg>`;
  return L.icon({ iconUrl: "data:image/svg+xml;base64," + btoa(svg), iconSize:[14,14], iconAnchor:[7,7], popupAnchor:[0,-8] });
}
function getFlagEmoji(cc) {
  if (!cc || cc.length !== 2) return "🌐";
  return String.fromCodePoint(...[...cc.toUpperCase()].map(c => 0x1F1E6 - 65 + c.charCodeAt(0)));
}
function riskRank(cc) {
  return HIGH_RISK.has(cc) ? 2 : MED_RISK.has(cc) ? 1 : 0;
}


// Great-circle midpoint elevated for arc drawing
function arcMidpoint(lat1, lon1, lat2, lon2, height = 0.35) {
  const mlat = (lat1 + lat2) / 2 + (Math.abs(lat2 - lat1)) * height;
  const mlon = (lon1 + lon2) / 2;
  return [mlat, mlon];
}

// ─────────────────────────────────────────────────────────────────────────────
// FEDERATION STORY COMPONENT
// ─────────────────────────────────────────────────────────────────────────────
function FederationStory({ geoData, sourceCounts, filteredData, activeSrc, fedStats }) {
  const [scenario, setScenario] = useState(null);

  const total = Object.values(sourceCounts || {}).reduce((s,v)=>s+v, 0) || geoData?.length || 0;

  // Use pre-computed stats from backend (full population, not sampled)
  const srcCoverage = useMemo(() => {
    if (!fedStats) return {};
    const out = {};
    CTI_SOURCES.forEach(src => {
      const fs = fedStats[src];
      if (fs) {
        out[src] = {
          ips:       fs.ips,
          pct:       fs.pct.toFixed(1),
          countries: fs.countries,
          highCC:    fs.high_risk,
          exclusive: fs.exclusive,
          blindSpots: fs.blind_spots,
        };
      } else {
        out[src] = { ips:0, pct:"0.0", countries:0, highCC:0, exclusive:0, blindSpots:0 };
      }
    });
    return out;
  }, [fedStats]);

  // Early return AFTER all hooks
  if (!geoData || !geoData.length || !fedStats) return null;

  // Coverage gain stats from backend
  const federated    = fedStats._federated || {};
  const fedCountries = federated.countries || 0;
  const bestSingle   = Math.max(...CTI_SOURCES.map(s => srcCoverage[s]?.countries || 0));
  const coverageGain = fedCountries - bestSingle;
  const bestSrcName  = CTI_SOURCES.reduce((a,b) => (srcCoverage[a]?.countries||0) >= (srcCoverage[b]?.countries||0) ? a : b);
  const blindSpotsPct = fedCountries > 0 ? ((coverageGain / fedCountries) * 100).toFixed(0) : "0";

  return (
    <Panel glow="#7b61ff" style={{ padding: "18px 20px" }}>
      {/* Header */}
      <div style={{ display:"flex", alignItems:"center", justifyContent:"space-between", marginBottom:14, flexWrap:"wrap", gap:10 }}>
        <div>
          <SL>Why Federated Learning?</SL>
          <h3 style={{ margin:0, fontSize:"1.05rem", color:C.text }}>Federation Story — Geographic Coverage Analysis</h3>
          <p style={{ margin:"4px 0 0", fontSize:"0.75rem", color:C.muted }}>
            Each data source sees a different slice of the global threat landscape.
            Only by federating all four can we achieve complete coverage without centralising raw threat data.
          </p>
        </div>
        {/* Key insight badge */}
        <div style={{ background:"#7b61ff18", border:"1px solid #7b61ff44", borderRadius:6, padding:"10px 16px", textAlign:"center", minWidth:180 }}>
          <div style={{ fontFamily:"monospace", fontSize:"0.69rem", color:"#7b61ff", textTransform:"uppercase", letterSpacing:"0.1em" }}>Federated vs Best Single Source</div>
          <div style={{ fontFamily:"monospace", fontSize:"1.4rem", color:"#7b61ff", fontWeight:700, margin:"4px 0 2px" }}>+{coverageGain} countries</div>
          <div style={{ fontFamily:"monospace", fontSize:"0.69rem", color:C.muted }}>{blindSpotsPct}% of countries missed by best single source</div>
        </div>
      </div>

      {/* Main grid: single-source cards + federated result */}
      <div style={{ display:"grid", gridTemplateColumns:"repeat(4,1fr) auto repeat(1,1fr)", gap:10, alignItems:"start" }}>

        {/* 4 single-source cards */}
        {CTI_SOURCES.map(src => {
          const cv = srcCoverage[src];
          const col = SOURCE_COLORS[src];
          const isActive = scenario === src;
          return (
            <div key={src}
              onClick={() => setScenario(isActive ? null : src)}
              style={{
                background: isActive ? col+"18" : "#0d1117",
                border: `1px solid ${isActive ? col : C.border}`,
                borderRadius: 6, padding: "12px 14px", cursor: "pointer",
                transition: "all 0.2s",
              }}
              onMouseEnter={e => { e.currentTarget.style.borderColor = col; }}
              onMouseLeave={e => { e.currentTarget.style.borderColor = isActive ? col : C.border; }}
            >
              <div style={{ display:"flex", alignItems:"center", gap:7, marginBottom:10 }}>
                <div style={{ width:10, height:10, borderRadius:"50%", background:col, boxShadow:`0 0 6px ${col}` }}/>
                <span style={{ fontFamily:"monospace", fontSize:"0.8rem", color:col, fontWeight:700 }}>{src}</span>
                {src === bestSrcName && <span style={{ fontSize:"0.69rem", padding:"1px 5px", background:col+"22", border:`1px solid ${col}44`, borderRadius:3, color:col }}>best single</span>}
              </div>
              <div style={{ marginBottom:7 }}>
                <div style={{ fontFamily:"monospace", fontSize:"0.69rem", color:C.muted, marginBottom:2 }}>IP Coverage</div>
                <div style={{ fontFamily:"monospace", fontSize:"1.1rem", color:C.text, fontWeight:700 }}>{cv.ips.toLocaleString()}</div>
                <div style={{ height:3, background:C.border, borderRadius:2, marginTop:4 }}>
                  <div style={{ height:"100%", width:cv.pct+"%", background:col, borderRadius:2, boxShadow:`0 0 4px ${col}88` }}/>
                </div>
                <div style={{ fontFamily:"monospace", fontSize:"0.69rem", color:C.muted, marginTop:2 }}>{cv.pct}% of all IPs</div>
              </div>
              <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:6, marginTop:8 }}>
                {[["Countries", cv.countries, col], ["High Risk", cv.highCC, "#ff4d6d"], ["Excl. Countries", cv.exclusive, col]].map(([l,v,c]) => (
                  <div key={l} className="fed-sub" style={{ background:"#ffffff08", borderRadius:4, padding:"5px 7px" }}>
                    <div style={{ fontFamily:"monospace", fontSize:"0.69rem", color:C.muted }}>{l}</div>
                    <div style={{ fontFamily:"monospace", fontSize:"0.69rem", color:c, fontWeight:700 }}>{typeof v === "number" ? v.toLocaleString() : v}</div>
                  </div>
                ))}
                <div className="fed-sub" style={{ background:"#ffffff08", borderRadius:4, padding:"5px 7px" }}>
                  <div style={{ fontFamily:"monospace", fontSize:"0.69rem", color:C.muted }}>Blind spots</div>
                  <div style={{ fontFamily:"monospace", fontSize:"0.69rem", color:"#ff4d6d", fontWeight:700 }}>
                    {(cv.blindSpots ?? (fedCountries - cv.countries)).toLocaleString()}
                  </div>
                </div>
              </div>
              <div style={{ marginTop:10, fontFamily:"monospace", fontSize:"0.69rem", color:C.muted, fontStyle:"italic" }}>
                {src==="OTX"       && "Broad IoC coverage, weak on file hashes"}
                {src==="ThreatFox" && "Strong malware C2, limited geo diversity"}
                {src==="URLhaus"   && "URL/domain focus, sparse IP telemetry"}
                {src==="MalwareBazaar" && "File hash depth, minimal network IoCs"}
              </div>
            </div>
          );
        })}

        {/* Arrow */}
        <div style={{ display:"flex", alignItems:"center", justifyContent:"center", padding:"0 6px", marginTop:30 }}>
          <div style={{ textAlign:"center" }}>
            <div style={{ fontFamily:"monospace", fontSize:"1.4rem", color:"#7b61ff" }}>⊕</div>
            <div style={{ fontFamily:"monospace", fontSize:"0.69rem", color:"#7b61ff", marginTop:2 }}>FedAvg</div>
            <div style={{ width:1, height:30, background:"#7b61ff44", margin:"6px auto 0" }}/>
          </div>
        </div>

        {/* Federated result card */}
        <div style={{
          background:"#7b61ff12", border:"2px solid #7b61ff66",
          borderRadius:6, padding:"12px 14px",
        }}>
          <div style={{ display:"flex", alignItems:"center", gap:7, marginBottom:10 }}>
            <div style={{ width:10, height:10, borderRadius:"50%", background:"#7b61ff", boxShadow:"0 0 8px #7b61ff" }}/>
            <span style={{ fontFamily:"monospace", fontSize:"0.8rem", color:"#7b61ff", fontWeight:700 }}>Federated</span>
            <span style={{ fontSize:"0.69rem", padding:"1px 5px", background:"#7b61ff22", border:"1px solid #7b61ff44", borderRadius:3, color:"#7b61ff" }}>all 4 sources</span>
          </div>
          <div style={{ marginBottom:7 }}>
            <div style={{ fontFamily:"monospace", fontSize:"0.69rem", color:C.muted, marginBottom:2 }}>Total IP Coverage</div>
            <div style={{ fontFamily:"monospace", fontSize:"1.1rem", color:"#7b61ff", fontWeight:700 }}>{total.toLocaleString()}</div>
            <div style={{ height:3, background:C.border, borderRadius:2, marginTop:4 }}>
              <div style={{ height:"100%", width:"100%", background:"linear-gradient(90deg,#00f5ff,#ff6b9d,#06d6a0,#c77dff)", borderRadius:2 }}/>
            </div>
            <div style={{ fontFamily:"monospace", fontSize:"0.69rem", color:"#7b61ff", marginTop:2 }}>100% — complete picture</div>
          </div>
          <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:6, marginTop:8 }}>
            {[["Countries", fedCountries, "#7b61ff"], ["High Risk", federated.high_risk || 0, "#ff4d6d"], ["vs Best Single", `+${coverageGain}`, "#7b61ff"], ["Data Sources", "4 × FL", "#06d6a0"]].map(([l,v,c]) => (
              <div key={l} className="fed-sub" style={{ background:"#7b61ff0a", borderRadius:4, padding:"5px 7px", border:"1px solid #7b61ff22" }}>
                <div style={{ fontFamily:"monospace", fontSize:"0.69rem", color:C.muted }}>{l}</div>
                <div style={{ fontFamily:"monospace", fontSize:"0.69rem", color:c, fontWeight:700 }}>{typeof v === "number" ? v.toLocaleString() : v}</div>
              </div>
            ))}
          </div>
          <div style={{ marginTop:10, fontFamily:"monospace", fontSize:"0.69rem", color:"#7b61ff", fontStyle:"italic" }}>
            No raw data leaves any client — only model gradients are shared via FedAvg
          </div>
        </div>
      </div>

      {/* Bottom: coverage bar comparison */}
      <div style={{ marginTop:16, paddingTop:14, borderTop:`1px solid ${C.border}` }}>
        <div style={{ fontFamily:"monospace", fontSize:"0.69rem", color:C.muted, marginBottom:10, textTransform:"uppercase", letterSpacing:"0.08em" }}>
          Country coverage — single source vs federated
        </div>
        <div style={{ display:"flex", flexDirection:"column", gap:6 }}>
          {[...CTI_SOURCES.map(src => ({ label:src, val:srcCoverage[src]?.countries||0, col:SOURCE_COLORS[src] })),
            { label:"Federated (all)", val:fedCountries, col:"#7b61ff" }
          ].map(({label,val,col}) => (
            <div key={label} className="coverage-row" style={{ display:"flex", alignItems:"center", gap:10 }}>
              <span style={{ fontFamily:"monospace", fontSize:"0.69rem", color:col, minWidth:130 }}>{label}</span>
              <div style={{ flex:1, height:10, background:C.border, borderRadius:3, overflow:"hidden" }}>
                <div style={{
                  height:"100%", borderRadius:3,
                  width:(val/fedCountries*100)+"%",
                  background:label==="Federated (all)" ? "linear-gradient(90deg,#00f5ff,#ff6b9d,#06d6a0,#c77dff)" : col,
                  boxShadow:`0 0 6px ${col}66`, transition:"width 0.4s ease",
                }}/>
              </div>
              <span style={{ fontFamily:"monospace", fontSize:"0.69rem", color:col, minWidth:40, textAlign:"right" }}>
                {val} <span style={{ color:C.muted, fontSize:"0.69rem" }}>/ {fedCountries}</span>
              </span>
            </div>
          ))}
        </div>
      </div>
    </Panel>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// THREAT MAP COMPONENT
// ─────────────────────────────────────────────────────────────────────────────
const SOURCE_COLORS = {
  "OTX":          "#00f5ff",
  "ThreatFox":    "#ff6b9d",
  "URLhaus":      "#06d6a0",
  "MalwareBazaar":"#c77dff",
  "Unknown":      "#888888",
};
const ALL_SOURCES = Object.keys(SOURCE_COLORS);
const CTI_SOURCES = ALL_SOURCES.filter(s => s !== "Unknown"); // real sources only (for Federation Story)

function ThreatMap() {
  const mapRef      = useRef(null);
  const mapInstance = useRef(null);
  const clusterRef  = useRef(null);
  const heatRef     = useRef(null);
  const arcLayerRef = useRef(null);
  const arcAnimRef  = useRef(null);

  const [geoData,      setGeoData]      = useState(null);
  const [loading,      setLoading]      = useState(true);
  const [error,        setError]        = useState(null);
  const [selected,     setSelected]     = useState(null);
  const [stats,        setStats]        = useState({ total:0, countries:0, high:0, med:0 });
  const [sourceCounts, setSourceCounts] = useState({});
  const [filterMode,   setFilterMode]   = useState("ALL");
  const [activeSrc,    setActiveSrc]    = useState(new Set(ALL_SOURCES));
  const [sortKey,      setSortKey]      = useState("count");
  const [mapMode,      setMapMode]      = useState("cluster");
  const [showArcs,     setShowArcs]     = useState(false);
  const [searchQ,      setSearchQ]      = useState("");
  const [searchRes,    setSearchRes]    = useState(null);
  const [expandedCC,   setExpandedCC]   = useState(null); // country code for relation breakdown
  const [exporting,    setExporting]    = useState(false);
  const [fedStats,     setFedStats]     = useState(null);
  const [realCC,       setRealCC]       = useState({});  // real country_counts from API (not sampled)
  // Persisted load-limit preference. Unlike the ephemeral graph-explorer state
  // (sessionStorage), this is a small, durable UI setting that should survive
  // full reloads and tab restarts → localStorage. Validated against the
  // slider's [500, 1.5M] range so a stale/garbage value can't break the fetch.
  // v2: default raised 1K → 100K. Key bumped so browsers that already stored
  // the old 1K default (it's written on mount) pick up the new default.
  const GEO_LIMIT_KEY = "ctiGeoMap.loadLimit.v2";
  const GEO_LIMIT_DEFAULT = 100000;
  const readGeoLimit = () => {
    try {
      const n = parseInt(localStorage.getItem(GEO_LIMIT_KEY), 10);
      if (Number.isFinite(n) && n >= 500 && n <= 1500000) return n;
    } catch { /* storage blocked — fall through to default */ }
    return GEO_LIMIT_DEFAULT;
  };
  // Seed BOTH from storage: if only geoLimit were restored, the initial fetch
  // would fire with the default first, then re-fetch after the debounce — a
  // wasteful double load and a flash of wrong data.
  const [geoLimit,     setGeoLimit]     = useState(readGeoLimit);
  const [debouncedLimit, setDebouncedLimit] = useState(readGeoLimit);
  const limitTimer = useRef(null);

  // Persist the slider value across reloads (cheap; writes on every tick so a
  // refresh mid-drag still restores the last position).
  useEffect(() => {
    try { localStorage.setItem(GEO_LIMIT_KEY, String(geoLimit)); } catch { /* ignore */ }
  }, [geoLimit]);

  const TARGET = { lat: 59.9139, lon: 10.7522 };

  // Debounce slider → only fetch after 400ms of no change
  useEffect(() => {
    if (limitTimer.current) clearTimeout(limitTimer.current);
    limitTimer.current = setTimeout(() => setDebouncedLimit(geoLimit), 400);
    return () => clearTimeout(limitTimer.current);
  }, [geoLimit]);

  // ── Load ──────────────────────────────────────────────────────────────────
  useEffect(() => {
    setLoading(true);
    fetchGeo({ limit: debouncedLimit })
      .then(data => {
        setGeoData(data.features || []);
        const cc = data.country_counts || {};
        setRealCC(cc);
        const high = Object.entries(cc).filter(([k]) => HIGH_RISK.has(k)).reduce((s,[,v])=>s+v,0);
        const med  = Object.entries(cc).filter(([k]) => MED_RISK.has(k)).reduce((s,[,v])=>s+v,0);
        setStats({ total: data.total||0, countries: Object.keys(cc).length, high, med });
        setSourceCounts(data.source_counts || {});
        setFedStats(data.federation_stats || null);
        setLoading(false);
      })
      .catch(e => { setError(e.message); setLoading(false); });
  }, [debouncedLimit]);

  // ── Init map ──────────────────────────────────────────────────────────────
  useEffect(() => {
    if (!mapRef.current) return;
    // Clean up previous instance if remounting (e.g. tab switch)
    if (mapInstance.current) {
      mapInstance.current.remove();
      mapInstance.current = null;
    }
    const map = L.map(mapRef.current, {
      center:[20,10], zoom:2, minZoom:1, maxZoom:10,
      zoomControl:true, attributionControl:true,
    });
    // Esri Dark Gray Canvas (base + label overlay). Keyless, but attribution
    // is required by Esri's terms. CARTO's dark_all endpoint previously used
    // here now serves "API KEY REQUIRED" placeholder tiles.
    const ESRI_ATTR = "Tiles &copy; Esri &mdash; Esri, HERE, Garmin, &copy; OpenStreetMap contributors";
    // Base layer is recoloured by the #cti-map-tint SVG filter (see JSX below)
    // so water ≈ C.bg and land ≈ dark navy, matching the dashboard palette.
    L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
      { maxZoom:16, attribution:ESRI_ATTR, className:"cti-basemap" }).addTo(map);
    L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
      { maxZoom:16, opacity:0.55 }).addTo(map);
    map.attributionControl.setPrefix(false);
    map.zoomControl.setPosition("bottomright");
    mapInstance.current = map;
    return () => {
      if (mapInstance.current) {
        mapInstance.current.remove();
        mapInstance.current = null;
      }
    };
  }, []);

  // ── Filtered data ─────────────────────────────────────────────────────────
  const filteredData = useMemo(() => {
    if (!geoData) return [];
    return geoData.filter(f => {
      const cc  = f.properties.countryCode;
      const src = f.properties.source;
      if (!activeSrc.has(src)) return false;
      if (filterMode==="HIGH") return HIGH_RISK.has(cc);
      if (filterMode==="MED")  return MED_RISK.has(cc);
      if (filterMode==="LOW")  return !HIGH_RISK.has(cc) && !MED_RISK.has(cc);
      return true;
    });
  }, [geoData, filterMode, activeSrc]);

  // ── Country stats ─────────────────────────────────────────────────────────
  // Scale sampled counts → estimated real counts
  const allSourcesActive = activeSrc.size === ALL_SOURCES.length;
  const noRiskFilter = filterMode === "ALL";

  const countryStats = useMemo(() => {
    // When no filters: use real country_counts directly for accurate numbers
    if (allSourcesActive && noRiskFilter && Object.keys(realCC).length > 0) {
      const map = {};
      // Get lat/lon and source info from sampled features
      (filteredData || []).forEach(f => {
        const { countryCode:code, country, source } = f.properties;
        const [lon,lat] = f.geometry.coordinates;
        if (!map[code]) map[code] = { code, country, count:0, lat, lon, sources:{} };
        map[code].sources[source] = (map[code].sources[source]||0) + 1;
      });
      // Override counts with real values
      for (const [code, count] of Object.entries(realCC)) {
        if (map[code]) map[code].count = count;
        else {
          // Country exists in real data but not in sample — add with count
          map[code] = { code, country: code, count, lat:0, lon:0, sources:{} };
        }
      }
      return Object.values(map).sort((a,b)=>b.count-a.count);
    }
    // With filters active: scale sampled counts to estimate real totals
    const scale = (stats.total && geoData?.length) ? stats.total / geoData.length : 1;
    const map = {};
    filteredData.forEach(f => {
      const { countryCode:code, country, source } = f.properties;
      const [lon,lat] = f.geometry.coordinates;
      if (!map[code]) map[code] = { code, country, count:0, lat, lon, sources:{} };
      map[code].count += scale;
      map[code].sources[source] = (map[code].sources[source]||0) + 1;
    });
    // Round counts
    for (const v of Object.values(map)) v.count = Math.round(v.count);
    return Object.values(map).sort((a,b)=>b.count-a.count);
  }, [filteredData, realCC, allSourcesActive, noRiskFilter, stats.total, geoData]);

  // ── Top threats (most common IPs by country bucket) ───────────────────────
  const topThreats = useMemo(() => {
    if (!filteredData.length) return [];
    const scale = (stats.total && geoData?.length) ? stats.total / geoData.length : 1;
    const useReal = allSourcesActive && noRiskFilter && Object.keys(realCC).length > 0;
    // Group by country to find hottest ones, then pick representative IPs
    const byCC = {};
    filteredData.forEach(f => {
      const cc = f.properties.countryCode;
      if (!byCC[cc]) byCC[cc] = [];
      byCC[cc].push(f.properties);
    });
    return Object.entries(byCC)
      .sort((a,b) => {
        const countA = useReal ? (realCC[a[0]]||0) : Math.round(a[1].length * scale);
        const countB = useReal ? (realCC[b[0]]||0) : Math.round(b[1].length * scale);
        return countB - countA;
      })
      .slice(0, 25)
      .map(([cc, ips]) => ({
        ...ips[0],
        count: useReal ? (realCC[cc]||0) : Math.round(ips.length * scale)
      }));
  }, [filteredData, realCC, allSourcesActive, noRiskFilter, stats.total, geoData]);

  // ── Render markers ────────────────────────────────────────────────────────
  useEffect(() => {
    if (!mapInstance.current || !filteredData.length) return;
    const map = mapInstance.current;
    if (clusterRef.current) { map.removeLayer(clusterRef.current); clusterRef.current=null; }
    if (heatRef.current)    { map.removeLayer(heatRef.current);    heatRef.current=null; }

    if (mapMode === "heat") {
      const heat = L.layerGroup();
      const sample = filteredData.length > 8000
        ? filteredData.filter((_,i) => i % Math.ceil(filteredData.length/8000)===0)
        : filteredData;
      sample.forEach(f => {
        const [lon,lat] = f.geometry.coordinates;
        const color = SOURCE_COLORS[f.properties.source] || threatColor(f.properties.countryCode);
        L.circleMarker([lat,lon], { radius:3, color:"transparent", fillColor:color, fillOpacity:0.18, weight:0 }).addTo(heat);
      });
      heat.addTo(map); heatRef.current = heat;
    } else {
      const isLarge = filteredData.length > 50000;
      const displayData = isLarge
        ? filteredData.filter((_,i) => i % Math.ceil(filteredData.length / 50000) === 0)
        : filteredData;
      const cluster = L.markerClusterGroup({
        maxClusterRadius: isLarge ? 60 : 40,
        spiderfyOnMaxZoom:true, showCoverageOnHover:false,
        chunkedLoading: true,
        chunkInterval: 50,
        chunkDelay: 1,
        disableClusteringAtZoom: isLarge ? 8 : 9,
        iconCreateFunction: c => {
          const n = c.getChildCount();
          const scale = isLarge ? Math.round(n * (filteredData.length / displayData.length)) : n;
          const sz = scale>500?44:scale>100?36:scale>10?28:22;
          const col = scale>500?"#ff4d6d":scale>100?"#ff9f1c":"#00f5ff";
          return L.divIcon({ html:`<div style="width:${sz}px;height:${sz}px;background:${col}18;border:1.5px solid ${col}99;border-radius:50%;display:flex;align-items:center;justify-content:center;font-family:monospace;font-size:${sz<30?9:11}px;color:${col};font-weight:700;box-shadow:0 0 8px ${col}44">${scale >= 1000 ? (scale/1000).toFixed(1)+"k" : scale}</div>`, className:"", iconSize:[sz,sz], iconAnchor:[sz/2,sz/2] });
        },
      });
      const markers = displayData.map(f => {
        const [lon,lat] = f.geometry.coordinates;
        const p = f.properties;
        const color = SOURCE_COLORS[p.source] || threatColor(p.countryCode);
        const marker = L.circleMarker([lat,lon], {
          radius: isLarge ? 3 : 5, color: color + "88", fillColor: color,
          fillOpacity: isLarge ? 0.4 : 0.6, weight: isLarge ? 0 : 1,
        });
        marker.on("click", () => setSelected(p));
        if (!isLarge) {
          marker.bindTooltip(`${p.ip} · ${p.country || ""}`, {
            className: "leaflet-tooltip-cti", permanent: false, opacity: 0.9, direction: "top",
          });
        } else {
          marker.on("mouseover", function() {
            if (!this.getTooltip()) {
              this.bindTooltip(`${p.ip} · ${p.country || ""}`, {
                className: "leaflet-tooltip-cti", permanent: false, opacity: 0.9, direction: "top",
              });
              this.openTooltip();
            }
          });
        }
        return marker;
      });
      cluster.addLayers(markers); // bulk add — much faster than addLayer per marker
      cluster.addTo(map); clusterRef.current = cluster;
    }
  }, [filteredData, mapMode]);

  // ── Attack arcs ───────────────────────────────────────────────────────────
  useEffect(() => {
    if (!mapInstance.current) return;
    const map = mapInstance.current;
    if (arcLayerRef.current) { map.removeLayer(arcLayerRef.current); arcLayerRef.current=null; }
    if (arcAnimRef.current)  { clearInterval(arcAnimRef.current); arcAnimRef.current=null; }
    if (!showArcs || !countryStats.length) return;
    const arcLayer = L.layerGroup().addTo(map);
    arcLayerRef.current = arcLayer;
    L.circleMarker([TARGET.lat,TARGET.lon], { radius:8, color:"#00f5ff", fillColor:"#00f5ff44", fillOpacity:1, weight:2 })
      .bindTooltip("Oslo — monitoring location (illustrative)").addTo(arcLayer);
    const arcs = countryStats.slice(0,12).map(src => {
      const color = threatColor(src.code);
      const mid = arcMidpoint(src.lat,src.lon,TARGET.lat,TARGET.lon);
      const line = L.polyline([[src.lat,src.lon],mid,[TARGET.lat,TARGET.lon]],
        { color, weight:1.2, opacity:0, dashArray:"6 4" }).addTo(arcLayer);
      return { line, color, phase: Math.random()*Math.PI*2 };
    });
    let t=0;
    arcAnimRef.current = setInterval(()=>{ t+=0.07; arcs.forEach(a=>a.line.setStyle({opacity:0.15+0.6*Math.abs(Math.sin(t+a.phase))})); },60);
    return ()=>{ if(arcAnimRef.current) clearInterval(arcAnimRef.current); };
  }, [showArcs, countryStats]);

  // ── Search ────────────────────────────────────────────────────────────────
  function doSearch(q) {
    if (!q.trim()||!mapInstance.current) { setSearchRes(null); return; }
    const lower = q.toLowerCase();
    const matches = geoData?.filter(f =>
      f.properties.ip===q ||
      f.properties.country?.toLowerCase().includes(lower) ||
      f.properties.countryCode?.toLowerCase()===lower ||
      f.properties.city?.toLowerCase().includes(lower)
    ) || [];
    if (matches.length > 0) {
      // Zoom to first match (or centroid of all matches)
      const [lon,lat] = matches[0].geometry.coordinates;
      const zoomLevel = matches.length > 50 ? 4 : 6;
      mapInstance.current.setView([lat,lon],zoomLevel,{animate:true});
      setSelected(matches[0].properties);
      setSearchRes({ count: matches.length, sample: matches[0].properties });
    } else { setSearchRes(null); }
  }

  // ── Export ────────────────────────────────────────────────────────────────
  function doExport(fmt) {
    setExporting(true);
    setTimeout(() => {
      if (fmt === "csv") {
        const esc = v => `"${String(v??"").replace(/"/g,'""')}"`;
        const header = "ip,country,countryCode,city,region,timezone,source,lat,lon";
        const rows = filteredData.map(f => {
          const p = f.properties;
          const [lon,lat] = f.geometry.coordinates;
          return [p.ip,p.country,p.countryCode,p.city||"",p.region||"",p.timezone||"",p.source,lat,lon].map(esc).join(",");
        });
        const blob = new Blob([[header,...rows].join("\n")], { type:"text/csv" });
        const a = document.createElement("a"); a.href=URL.createObjectURL(blob);
        a.download=`cti_threats_${filterMode}_${new Date().toISOString().slice(0,10)}.csv`;
        a.click();
      } else {
        const geojson = { type:"FeatureCollection", features: filteredData,
          metadata:{ exported: new Date().toISOString(), filter:filterMode, sources:[...activeSrc], total:filteredData.length }};
        const blob = new Blob([JSON.stringify(geojson,null,2)], { type:"application/json" });
        const a = document.createElement("a"); a.href=URL.createObjectURL(blob);
        a.download=`cti_threats_${filterMode}_${new Date().toISOString().slice(0,10)}.geojson`;
        a.click();
      }
      setExporting(false);
    }, 100);
  }

  const riskFilters = [{id:"ALL",label:"All",color:C.cyan},{id:"HIGH",label:"High",color:"#ff4d6d"},{id:"MED",label:"Med",color:"#ff9f1c"},{id:"LOW",label:"Low",color:C.green}];

  return (
    <div style={{display:"flex",flexDirection:"column",gap:14}}>

      {/* Header row */}
      <div style={{display:"flex",alignItems:"flex-end",justifyContent:"space-between",flexWrap:"wrap",gap:10}}>
        <div>
          <SL>Geo Intelligence</SL>
          <h2 style={{margin:0,fontSize:"1.25rem"}}>CTI Threat Actor Map</h2>
          <p style={{color:C.muted,fontSize:"0.69rem",marginTop:4}}>
            {filteredData.length.toLocaleString()} / {stats.total.toLocaleString()} IPs · Esri Dark Gray Canvas
          </p>
        </div>
        {/* Limit slider */}
        <div style={{display:"flex",flexDirection:"column",alignItems:"center",gap:3,minWidth:180}}>
          <div style={{fontFamily:"monospace",fontSize:"0.69rem",color:C.muted,letterSpacing:"0.1em",textTransform:"uppercase"}}>Load Limit</div>
          <input type="range" min={500} max={1500000} step={geoLimit < 50000 ? 500 : geoLimit < 200000 ? 5000 : 50000} value={geoLimit}
            onChange={e => setGeoLimit(+e.target.value)}
            style={{width:160,accentColor:C.cyan,cursor:"pointer"}} />
          <div style={{fontFamily:"'JetBrains Mono',monospace",fontSize:"0.75rem",color:C.cyan,fontWeight:700}}>
            {geoLimit >= 1000000 ? `${(geoLimit/1000000).toFixed(1)}M` : geoLimit >= 1000 ? `${(geoLimit/1000).toFixed(geoLimit%1000===0?0:1)}K` : geoLimit}
            {loading && <span style={{color:C.orange,marginLeft:6,fontSize:"0.69rem"}}>loading…</span>}
          </div>
        </div>
        <div style={{display:"flex",gap:7,flexWrap:"wrap",alignItems:"center"}}>
          {/* Search */}
          <div style={{display:"flex",gap:4}}>
            <input value={searchQ} onChange={e=>setSearchQ(e.target.value)} onKeyDown={e=>e.key==="Enter"&&doSearch(searchQ)}
              placeholder="IP or country…" className="rf-input"
              style={{background:"#0d1117",border:`1px solid ${C.border}`,color:C.text,fontFamily:"monospace",fontSize:"0.69rem",padding:"4px 10px",borderRadius:4,width:140}}/>
            <button onClick={()=>doSearch(searchQ)} className="tb-btn" style={{background:C.cyan+"22",border:`1px solid ${C.cyan}44`,color:C.cyan,fontFamily:"monospace",fontSize:"0.69rem",padding:"4px 10px",borderRadius:4,cursor:"pointer"}}>⌕</button>
          </div>
          {/* Map mode */}
          {["cluster","heat"].map(m=>(
            <button key={m} onClick={()=>setMapMode(m)} className="tb-btn" style={{background:mapMode===m?C.cyan+"22":"transparent",border:`1px solid ${mapMode===m?C.cyan:C.border}`,color:mapMode===m?C.cyan:C.muted,fontFamily:"monospace",fontSize:"0.69rem",padding:"4px 10px",borderRadius:4,cursor:"pointer"}}>
              {m==="cluster"?"⬡ Clusters":"◉ Density"}
            </button>
          ))}
          {/* Arcs */}
          <button onClick={()=>setShowArcs(v=>!v)} className="tb-btn" style={{background:showArcs?"#ff4d6d22":"transparent",border:`1px solid ${showArcs?"#ff4d6d":C.border}`,color:showArcs?"#ff4d6d":C.muted,fontFamily:"monospace",fontSize:"0.69rem",padding:"4px 10px",borderRadius:4,cursor:"pointer"}} title="Illustrative attack paths to monitoring location">⟶ Arcs</button>
          {/* Risk */}
          {riskFilters.map(f=>(
            <button key={f.id} onClick={()=>setFilterMode(f.id)} className="tb-btn" style={{background:filterMode===f.id?f.color+"22":"transparent",border:`1px solid ${filterMode===f.id?f.color:C.border}`,color:filterMode===f.id?f.color:C.muted,fontFamily:"monospace",fontSize:"0.69rem",padding:"4px 8px",borderRadius:4,cursor:"pointer"}}>{f.label}</button>
          ))}
          {/* Export */}
          <div style={{display:"flex",gap:3}}>
            {["csv","geojson"].map(fmt=>(
              <button key={fmt} onClick={()=>doExport(fmt)} disabled={exporting} className="tb-btn" style={{background:C.green+"11",border:`1px solid ${C.green}44`,color:C.green,fontFamily:"monospace",fontSize:"0.69rem",padding:"4px 8px",borderRadius:4,cursor:"pointer",opacity:exporting?0.5:1}}>
                ↓ {fmt.toUpperCase()}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Data source toggles */}
      <Panel style={{padding:"10px 14px"}}>
        <div style={{display:"flex",alignItems:"center",gap:12,flexWrap:"wrap"}}>
          <SL style={{margin:0,whiteSpace:"nowrap"}}>Data Sources</SL>
          {ALL_SOURCES.map(src => {
            const on = activeSrc.has(src);
            const col = SOURCE_COLORS[src];
            const cnt = sourceCounts[src]||0;
            return (
              <button key={src} onClick={()=>setActiveSrc(prev=>{const s=new Set(prev);s.has(src)?s.delete(src):s.add(src);return s;})} className="src-toggle" style={{
                background: on?col+"18":"transparent",
                border:`1px solid ${on?col:C.border}`,
                color: on?col:C.muted,
                fontFamily:"monospace",fontSize:"0.69rem",padding:"4px 14px",borderRadius:4,cursor:"pointer",
                display:"flex",alignItems:"center",gap:7,
              }}>
                <div style={{width:8,height:8,borderRadius:"50%",background:on?col:C.border,boxShadow:on?`0 0 6px ${col}`:undefined}}/>
                {src}
                <span style={{fontSize:"0.69rem",color:on?col:C.muted,opacity:0.7}}>{cnt.toLocaleString()}</span>
              </button>
            );
          })}
          <span style={{fontFamily:"monospace",fontSize:"0.69rem",color:C.muted,marginLeft:"auto"}}>
            Toggle sources to see geographic coverage per data provider
          </span>
        </div>
      </Panel>

      {/* Stats row */}
      <div style={{display:"grid",gridTemplateColumns:"repeat(4,1fr)",gap:10}}>
        {[["Total IPs",stats.total.toLocaleString(),C.cyan],["Showing",filteredData.length.toLocaleString(),C.green],["High Risk",stats.high.toLocaleString(),"#ff4d6d"],["Countries",stats.countries.toLocaleString(),C.orange]].map(([l,v,c])=>(
          <Panel key={l} className="tm-stat" glow={c} style={{padding:"10px 14px"}}>
            <div style={{color:C.muted,fontSize:"0.69rem",fontFamily:"monospace"}}>{l}</div>
            <div style={{color:c,fontSize:"1.05rem",fontFamily:"monospace",fontWeight:700,marginTop:2}}>{loading?"…":v}</div>
          </Panel>
        ))}
      </div>

      {/* Main 3-column layout: Map | Top Threats | Countries */}
      <div style={{display:"grid",gridTemplateColumns:"2fr 1fr 1fr",gap:12}}>

        {/* Map */}
        <Panel style={{padding:0,overflow:"hidden",borderRadius:8,position:"relative"}}>
          {loading&&<div style={{position:"absolute",inset:0,display:"flex",alignItems:"center",justifyContent:"center",background:"#0d1117",zIndex:999,borderRadius:8}}><span style={{fontFamily:"monospace",color:C.cyan,fontSize:"0.85rem"}}>Loading…</span></div>}
          {error&&<div style={{padding:20,color:"#ff4d6d",fontFamily:"monospace",fontSize:"0.8rem"}}>⚠ {error}</div>}
          <div ref={mapRef} style={{width:"100%",height:"58vh",borderRadius:8,background:C.bg}}/>
          {/* Linear recolour of Esri's grey tiles: water #232227 → #080c10 (C.bg),
              land #3f3f41 → #121a24, borders → ≈ C.border. sRGB space so the
              numbers map 1:1 to hex values. */}
          <svg width="0" height="0" style={{position:"absolute"}} aria-hidden="true">
            <filter id="cti-map-tint" colorInterpolationFilters="sRGB">
              <feColorMatrix type="matrix" values={
                "0.11903 0.11903 0.11903 0 -0.01765 " +
                "0.16667 0.16667 0.16667 0 -0.02157 " +
                "0.23810 0.23810 0.23810 0 -0.03529 " +
                "0       0       0       1  0"}/>
            </filter>
          </svg>
          {/* Legend */}
          <div style={{position:"absolute",bottom:32,left:10,zIndex:1000,background:"#0d111799",border:`1px solid ${C.border}`,borderRadius:5,padding:"8px 12px"}}>
            {ALL_SOURCES.filter(s=>activeSrc.has(s)).map(s=>(
              <div key={s} style={{display:"flex",alignItems:"center",gap:6,marginBottom:3}}>
                <div style={{width:8,height:8,borderRadius:"50%",background:SOURCE_COLORS[s],boxShadow:`0 0 4px ${SOURCE_COLORS[s]}`}}/>
                <span style={{fontFamily:"monospace",fontSize:"0.69rem",color:C.muted}}>{s}</span>
              </div>
            ))}
          </div>
          {searchRes&&(
            <div style={{position:"absolute",top:10,left:10,zIndex:1000,background:"#0d1117",border:`1px solid ${C.cyan}`,borderRadius:5,padding:"8px 12px",fontFamily:"monospace",fontSize:"0.69rem"}}>
              <span style={{color:C.cyan}}>⌕ {searchRes.count} result{searchRes.count>1?"s":""}</span>
              <span style={{color:C.muted,marginLeft:8}}>{searchRes.sample.country}</span>
              <button onClick={()=>setSearchRes(null)} style={{marginLeft:8,background:"none",border:"none",color:C.muted,cursor:"pointer"}}>✕</button>
            </div>
          )}
        </Panel>

        {/* Top Threats panel */}
        <Panel style={{padding:"14px 14px",display:"flex",flexDirection:"column",height:"58vh",overflow:"hidden"}}>
          <SL style={{marginBottom:10,flexShrink:0}}>Top Threat Origins</SL>
          <div style={{overflowY:"auto",flex:1}}>
            {topThreats.map((t,i)=>{
              const color = SOURCE_COLORS[t.source]||threatColor(t.countryCode);
              return (
                <div key={i} onClick={()=>{ setSelected(t); mapInstance.current?.setView([t.lat||0,t.lon||0],6,{animate:true}); }}
                  style={{padding:"7px 8px",marginBottom:5,borderRadius:4,border:`1px solid ${C.border}`,cursor:"pointer",background:"#0d1117"}}
                  onMouseEnter={e=>e.currentTarget.style.borderColor=color}
                  onMouseLeave={e=>e.currentTarget.style.borderColor=C.border}
                >
                  <div style={{display:"flex",justifyContent:"space-between",marginBottom:3}}>
                    <span style={{fontFamily:"monospace",fontSize:"0.69rem",color,fontWeight:700}}>
                      {getFlagEmoji(t.countryCode)} {t.country}
                    </span>
                    <span style={{fontFamily:"monospace",fontSize:"0.69rem",color:C.muted}}>{t.count.toLocaleString()}</span>
                  </div>
                  <div style={{fontFamily:"monospace",fontSize:"0.69rem",color:C.muted,wordBreak:"break-all"}}>{t.ip}</div>
                  <div style={{marginTop:4,display:"flex",gap:5}}>
                    <span style={{fontSize:"0.69rem",padding:"1px 6px",borderRadius:3,background:color+"18",border:`1px solid ${color}33`,color}}>{t.source}</span>
                    <span style={{fontSize:"0.69rem",padding:"1px 6px",borderRadius:3,background:threatColor(t.countryCode)+"18",border:`1px solid ${threatColor(t.countryCode)}33`,color:threatColor(t.countryCode)}}>
                      {HIGH_RISK.has(t.countryCode)?"HIGH":MED_RISK.has(t.countryCode)?"MED":"LOW"}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </Panel>

        {/* Country breakdown panel */}
        <Panel style={{padding:"14px 14px",display:"flex",flexDirection:"column",height:"58vh",overflow:"hidden"}}>
          <div style={{display:"flex",alignItems:"center",justifyContent:"space-between",marginBottom:10,flexShrink:0}}>
            <SL>Countries</SL>
            <div style={{display:"flex",gap:3}}>
              {[["count","#"],["country","A-Z"],["risk","Risk"]].map(([k,l])=>(
                <button key={k} onClick={()=>setSortKey(k)} className="tb-btn" style={{background:sortKey===k?C.cyan+"22":"transparent",border:`1px solid ${sortKey===k?C.cyan:C.border}`,color:sortKey===k?C.cyan:C.muted,fontFamily:"monospace",fontSize:"0.69rem",padding:"2px 6px",borderRadius:3,cursor:"pointer"}}>{l}</button>
              ))}
            </div>
          </div>
          <div style={{overflowY:"auto",flex:1}}>
            {[...countryStats].sort((a,b)=>sortKey==="country"?a.country.localeCompare(b.country):sortKey==="risk"?(riskRank(b.code)-riskRank(a.code)||b.count-a.count):b.count-a.count)
              .map((c,i)=>{
                const color=threatColor(c.code);
                const pct=(c.count/(stats.total||1)*100).toFixed(1);
                const barW=Math.max(2,Math.round(c.count/(countryStats[0]?.count||1)*100));
                const isExpanded=expandedCC===c.code;
                return (
                  <div key={c.code} style={{marginBottom:6}}>
                    <div className="country-row" style={{cursor:"pointer"}} onClick={()=>{
                      mapInstance.current?.setView([c.lat,c.lon],5,{animate:true});
                      setExpandedCC(isExpanded?null:c.code);
                    }}>
                      <div style={{display:"flex",justifyContent:"space-between",marginBottom:2}}>
                        <span style={{fontFamily:"monospace",fontSize:"0.69rem",color:C.text,display:"flex",alignItems:"center",gap:5}}>
                          <span style={{color:C.muted,fontSize:"0.69rem",minWidth:14}}>{i+1}</span>
                          {getFlagEmoji(c.code)} {c.country}
                        </span>
                        <span style={{fontFamily:"monospace",fontSize:"0.69rem",color,whiteSpace:"nowrap"}}>
                          {c.count.toLocaleString()} <span style={{color:C.muted,fontSize:"0.69rem"}}>{pct}%</span>
                          <span style={{color:C.muted,fontSize:"0.69rem",marginLeft:4}}>{isExpanded?"▲":"▼"}</span>
                        </span>
                      </div>
                      <div style={{height:3,background:C.border,borderRadius:2}}>
                        <div style={{height:"100%",width:barW+"%",background:color,borderRadius:2,boxShadow:`0 0 4px ${color}88`}}/>
                      </div>
                    </div>
                    {/* Expanded: source breakdown + relation types */}
                    {isExpanded && (
                      <div style={{marginTop:6,padding:"8px 10px",background:"#0d1117",borderRadius:4,border:`1px solid ${color}22`}}>
                        <div style={{fontSize:"0.69rem",color:C.muted,fontFamily:"monospace",marginBottom:6,textTransform:"uppercase",letterSpacing:"0.08em"}}>Source distribution</div>
                        {Object.entries(c.sources).sort((a,b)=>b[1]-a[1]).map(([src,cnt])=>(
                          <div key={src} style={{display:"flex",justifyContent:"space-between",marginBottom:3}}>
                            <span style={{fontFamily:"monospace",fontSize:"0.69rem",color:SOURCE_COLORS[src]}}>{src}</span>
                            <span style={{fontFamily:"monospace",fontSize:"0.69rem",color:C.muted}}>{cnt}</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                );
              })
            }
          </div>
        </Panel>
      </div>

      {/* ── Federation Story ───────────────────────────────────────────── */}
      <FederationStory geoData={geoData} sourceCounts={sourceCounts} filteredData={filteredData} activeSrc={activeSrc} fedStats={fedStats} />

      {/* IP Inspector (below map when selected) */}
      {selected && (
        <Panel glow={SOURCE_COLORS[selected.source]||threatColor(selected.countryCode)} style={{padding:16}}>
          <div style={{display:"flex",justifyContent:"space-between",alignItems:"center",marginBottom:10}}>
            <SL>IP Inspector</SL>
            <button onClick={()=>setSelected(null)} style={{background:"transparent",border:"none",color:C.muted,cursor:"pointer"}}>✕</button>
          </div>
          <div style={{display:"flex",gap:20,flexWrap:"wrap"}}>
            {[["IP",selected.ip],["Country",selected.country],["Code",selected.countryCode],["City",selected.city],["Region",selected.region],["Timezone",selected.timezone],["Source",selected.source]].map(([k,v])=>v?(
              <div key={k} className="ip-field">
                <div style={{fontSize:"0.69rem",color:C.muted,fontFamily:"monospace",textTransform:"uppercase",letterSpacing:"0.08em"}}>{k}</div>
                <div style={{fontSize:"0.69rem",color: k==="Source"?(SOURCE_COLORS[v]||C.text) : k==="IP"?(SOURCE_COLORS[selected.source]||C.cyan) : C.text,fontFamily:"monospace",fontWeight:k==="IP"?700:400}}>{v}</div>
              </div>
            ):null)}
            <div>
              <div style={{fontSize:"0.69rem",color:C.muted,fontFamily:"monospace",textTransform:"uppercase",letterSpacing:"0.08em"}}>Risk</div>
              <span style={{padding:"2px 10px",borderRadius:3,fontSize:"0.69rem",fontFamily:"monospace",background:threatColor(selected.countryCode)+"22",border:`1px solid ${threatColor(selected.countryCode)}44`,color:threatColor(selected.countryCode)}}>
                {HIGH_RISK.has(selected.countryCode)?"HIGH RISK":MED_RISK.has(selected.countryCode)?"MED RISK":"LOW RISK"}
              </span>
            </div>
          </div>
        </Panel>
      )}

      <style>{`
        .leaflet-tooltip-cti{background:transparent!important;border:none!important;box-shadow:none!important;}
        .leaflet-control-zoom a{background:#0d1117!important;color:#00f5ff!important;border-color:#1e2a3a!important;font-family:monospace!important;}
        .leaflet-control-zoom a:hover{background:#1e2a3a!important;}
        .leaflet-container{font-family:monospace!important;}
        .cti-basemap{filter:url(#cti-map-tint);}
        .leaflet-control-attribution{background:#0d1117cc!important;color:#5a6a7a!important;font-size:9px!important;}
        .leaflet-control-attribution a{color:#00f5ff99!important;}
        input[type=range]::-webkit-slider-track{background:#1e2a3a;height:3px;border-radius:2px;}
      `}</style>
    </div>
  );
}


// ─────────────────────────────────────────────────────────────────────────────
// FEDERATED CLIENT DASHBOARD
// ─────────────────────────────────────────────────────────────────────────────

const CLIENT_COLORS = [C.cyan, C.green, C.orange, C.pink];
const CLIENT_LABELS = ["Client 0 — Large org (50%)", "Client 1 — Medium org (33%)", "Client 2 — Small org (15%)", "Client 3 — Tiny org (2%)"];

class FederationErrorBoundary extends React.Component {
  constructor(props) { super(props); this.state = { hasError: false, error: null }; }
  static getDerivedStateFromError(error) { return { hasError: true, error }; }
  componentDidCatch(error, info) { console.error("[Federation]", error, info); }
  render() {
    if (this.state.hasError) {
      return React.createElement("div", { style: { padding: 30 } },
        React.createElement("div", { style: { color: "#ff4d6d", fontFamily: "monospace", fontSize: "0.9rem", marginBottom: 10 } }, "Federation dashboard error"),
        React.createElement("pre", { style: { color: "#8b949e", fontFamily: "monospace", fontSize: "0.69rem", whiteSpace: "pre-wrap" } }, String(this.state.error)),
        React.createElement("button", {
          onClick: () => this.setState({ hasError: false, error: null }),
          style: { marginTop: 12, background: "none", border: "1px solid #1e2d3d", color: "#e6edf3", fontFamily: "monospace", fontSize: "0.69rem", padding: "6px 16px", borderRadius: 4, cursor: "pointer" },
        }, "Retry"),
      );
    }
    return this.props.children;
  }
}

function FederatedClientDashboard() {
  const {
    status, experiments, selectedExperiment, setSelectedExperiment,
    selectedClientId, setSelectedClientId, clientData, allClientsData,
    clientHistory, globalHistory, allClientsHistory, clientSummaries,
  } = useFederatedClients();

  const [viewMode, setViewMode] = useState("single"); // "single" | "compare"
  const [curveMetric, setCurveMetric] = useState("joint"); // "joint" | "rel" | "tp" | "loss"

  // ── Per-relation F1 across clients (comparison bar chart data) ────────
  // MUST be above early returns so hook count is stable across renders.
  const perRelF1Compare = useMemo(() => {
    if (!allClientsData.length) return [];
    const relNames = new Set();
    allClientsData.forEach(c => {
      const pcf1 = c.test_metrics?.relation_type?.per_class_f1 || {};
      Object.keys(pcf1).forEach(r => { if (r !== "no_edge") relNames.add(r); });
    });
    return [...relNames].sort().map(rel => {
      const row = { relation: rel };
      allClientsData.forEach(c => {
        const f1 = c.test_metrics?.relation_type?.per_class_f1?.[rel];
        row[`Client ${c.client_id}`] = f1 != null ? Math.round(f1 * 10000) / 100 : null;
      });
      return row;
    });
  }, [allClientsData]);

  if (status === "loading") {
    return (
      <div style={{ textAlign: "center", padding: 60 }}>
        <div style={{ color: C.purple, fontSize: "1.2rem", animation: "spin 2s linear infinite", display: "inline-block" }}>◈</div>
        <div style={{ color: C.muted, fontFamily: "monospace", fontSize: "0.8rem", marginTop: 10 }}>Loading federated client data...</div>
      </div>
    );
  }

  if (status === "error") {
    return (
      <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
        <div>
          <SL>Federated Learning</SL>
          <h2 style={{ margin: 0, fontSize: "1.25rem" }}>Client Dashboard</h2>
        </div>
        <Panel glow={C.red} style={{ padding: "20px 24px" }}>
          <div style={{ fontFamily: "monospace", fontSize: "0.85rem", color: C.red }}>Could not load federated results</div>
          <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, marginTop: 6 }}>
            Make sure the FastAPI backend is running on port 8000.<br />
            Endpoint: <code style={{ color: C.cyan }}>GET /api/v1/results/federated/clients</code>
          </div>
        </Panel>
      </div>
    );
  }

  if (status === "pending" || !experiments.length) {
    return (
      <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
        <div>
          <SL>Federated Learning</SL>
          <h2 style={{ margin: 0, fontSize: "1.25rem" }}>Client Dashboard</h2>
        </div>
        <Panel glow={C.purple} style={{ padding: "20px 24px" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <span style={{ color: C.purple, fontSize: "1.2rem" }}>◈</span>
            <div>
              <div style={{ fontFamily: "monospace", fontSize: "0.85rem", color: C.text }}>No federated results yet</div>
              <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, marginTop: 4 }}>
                Run <code style={{ color: C.cyan }}>python -m ml.models.federated.train_federated --model rgcn</code> to generate per-client results.
                <br />The training script now saves comprehensive per-client metrics in <code style={{ color: C.cyan }}>client_results[]</code>.
              </div>
            </div>
          </div>
        </Panel>
      </div>
    );
  }

  const exp = selectedExperiment;
  const numClients = exp?.num_clients || 0;

  // ── Metrics for selected client ──────────────────────────────────────
  const cm = clientData?.test_metrics || {};
  const rt = cm.relation_type || {};
  const tp = cm.type_pair || {};
  const thm = cm.threshold_metrics || {};
  const posOnly = cm.positive_only || {};
  const linkDet = cm.link_detection || {};

  // ── Confusion matrix rendering ────────────────────────────────────────
  const cmMatrix = rt.confusion_matrix || [];
  const cmClasses = rt.per_class_f1 ? Object.keys(rt.per_class_f1).sort() : [];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      {/* Header */}
      <div>
        <SL>Federated Learning</SL>
        <h2 style={{ margin: 0, fontSize: "1.25rem" }}>Client Dashboard</h2>
        <p style={{ color: C.muted, fontSize: "0.69rem", marginTop: 5, fontFamily: "monospace" }}>
          {exp?.model_name} · {numClients} clients · {exp?.history?.length || 0} rounds · Strategy: {exp?.strategy || "FedAvg"}
        </p>
      </div>

      {/* Experiment selector (if multiple) */}
      {experiments.length > 1 && (
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          {experiments.map((e, idx) => (
            <button key={idx} onClick={() => setSelectedExperiment(idx)} style={{
              background: idx === experiments.indexOf(selectedExperiment) ? C.purple + "22" : "transparent",
              border: `1px solid ${idx === experiments.indexOf(selectedExperiment) ? C.purple + "66" : C.border}`,
              color: idx === experiments.indexOf(selectedExperiment) ? C.purple : C.muted,
              fontFamily: "monospace", fontSize: "0.69rem", padding: "4px 12px", borderRadius: 4, cursor: "pointer",
            }}>{e.model_name}</button>
          ))}
        </div>
      )}

      {/* Client selector tabs */}
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
        {Array.from({ length: numClients }, (_, i) => {
          const cs = clientSummaries[i] || {};
          const isSelected = selectedClientId === i;
          const color = CLIENT_COLORS[i] || C.muted;
          return (
            <button key={i} onClick={() => setSelectedClientId(i)} className="fed-sub" style={{
              background: isSelected ? color + "15" : C.panel,
              border: `1px solid ${isSelected ? color + "60" : C.border}`,
              borderRadius: 6, padding: "10px 16px", cursor: "pointer", textAlign: "left", flex: "1 1 140px", minWidth: 140,
            }}>
              <div style={{ fontFamily: "monospace", fontSize: "0.69rem", fontWeight: 700, color: isSelected ? color : C.text, marginBottom: 4 }}>
                Client {i}
              </div>
              <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted }}>
                {(cs.ratio * 100).toFixed(0)}% · {(cs.num_train_edges || 0).toLocaleString()} edges
              </div>
              <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted }}>
                {(cs.num_nodes || 0).toLocaleString()} nodes
              </div>
              {cs.joint_acc != null && (
                <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: color, marginTop: 3 }}>
                  Joint: {(cs.joint_acc * 100).toFixed(1)}%
                </div>
              )}
            </button>
          );
        })}
      </div>

      {/* View mode toggle */}
      <div style={{ display: "flex", alignItems: "center", gap: 0, borderBottom: `1px solid ${C.border}` }}>
        {[["single", "Client View"], ["compare", "Compare All"]].map(([k, label]) => (
          <button key={k} onClick={() => setViewMode(k)} style={{
            background: viewMode === k ? C.purple + "18" : "transparent",
            border: "none", borderBottom: viewMode === k ? `2px solid ${C.purple}` : "2px solid transparent",
            color: viewMode === k ? C.purple : C.muted,
            fontFamily: "monospace", fontSize: "0.69rem", padding: "6px 16px", cursor: "pointer",
          }}>{label}</button>
        ))}
      </div>

      {viewMode === "single" && selectedClientId !== null && (
        <>
          {/* ── Metric cards ─────────────────────────────────────────── */}
          <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 10 }}>
            {[
              [rt.accuracy != null ? (rt.accuracy * 100).toFixed(1) + "%" : "—", "Relation Accuracy", C.cyan],
              [rt.macro_f1 != null ? (rt.macro_f1 * 100).toFixed(1) + "%" : "—", "Macro F1", C.green],
              [cm.joint_accuracy != null ? (cm.joint_accuracy * 100).toFixed(1) + "%" : "—", "Joint Accuracy", C.purple],
              [thm.joint_accuracy_above_threshold != null ? (thm.joint_accuracy_above_threshold * 100).toFixed(1) + "%" : "—", `High-Conf (≥${thm.threshold || 0.8})`, C.orange],
            ].map(([v, l, c]) => (
              <Panel key={l} glow={c} style={{ padding: "11px 16px", background: c + "08" }}>
                <div style={{ color: C.muted, fontSize: "0.69rem", fontFamily: "monospace" }}>{l}</div>
                <div style={{ color: c, fontSize: "1.1rem", fontFamily: "monospace", fontWeight: 700 }}>{v}</div>
              </Panel>
            ))}
          </div>

          {/* ── Source distribution ────────────────────────────────── */}
          {clientData?.source_distribution && Object.keys(clientData.source_distribution).length > 0 && (
            <Panel glow={CLIENT_COLORS[selectedClientId]} style={{ padding: "12px 16px" }}>
              <SL>Data Sources</SL>
              <div style={{ display: "flex", gap: 16, flexWrap: "wrap", marginTop: 6 }}>
                {Object.entries(clientData.source_distribution).map(([src, count]) => (
                  <div key={src} style={{ fontFamily: "monospace", fontSize: "0.69rem" }}>
                    <span style={{ color: C.muted }}>{src}: </span>
                    <span style={{ color: CLIENT_COLORS[selectedClientId], fontWeight: 700 }}>{count.toLocaleString()}</span>
                  </div>
                ))}
              </div>
            </Panel>
          )}

          {/* ── Detailed metrics ───────────────────────────────────── */}
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
            <Panel glow={C.cyan} style={{ padding: "14px 16px" }}>
              <SL>Relation Type Metrics</SL>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "4px 16px", marginTop: 8, fontFamily: "monospace", fontSize: "0.69rem" }}>
                {[
                  ["Accuracy", rt.accuracy],
                  ["Macro F1", rt.macro_f1],
                  ["Weighted F1", rt.weighted_f1],
                  ["Precision", rt.macro_precision],
                  ["Recall", rt.macro_recall],
                  ["Cohen κ", rt.cohen_kappa],
                  ["MCC", rt.mcc],
                  ["ROC-AUC", rt.roc_auc],
                ].map(([label, val]) => (
                  <div key={label}>
                    <span style={{ color: C.muted }}>{label}: </span>
                    <span style={{ color: C.text }}>{val != null ? (val * 100).toFixed(2) + "%" : "—"}</span>
                  </div>
                ))}
              </div>
            </Panel>
            <Panel glow={C.green} style={{ padding: "14px 16px" }}>
              <SL>Type Pair Metrics</SL>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "4px 16px", marginTop: 8, fontFamily: "monospace", fontSize: "0.69rem" }}>
                {[
                  ["Accuracy", tp.accuracy],
                  ["Macro F1", tp.macro_f1],
                  ["Weighted F1", tp.weighted_f1],
                  ["Precision", tp.macro_precision],
                  ["Recall", tp.macro_recall],
                  ["Cohen κ", tp.cohen_kappa],
                  ["MCC", tp.mcc],
                  ["ROC-AUC", tp.roc_auc],
                ].map(([label, val]) => (
                  <div key={label}>
                    <span style={{ color: C.muted }}>{label}: </span>
                    <span style={{ color: C.text }}>{val != null ? (val * 100).toFixed(2) + "%" : "—"}</span>
                  </div>
                ))}
              </div>
            </Panel>
          </div>

          {/* ── Positive-only & Link detection ─────────────────────── */}
          {posOnly.joint_accuracy != null && (
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
              <Panel glow={C.orange} style={{ padding: "14px 16px" }}>
                <SL>Positive-Only (comparable to baseline/DL)</SL>
                <div style={{ fontFamily: "monospace", fontSize: "0.69rem", marginTop: 8 }}>
                  <div><span style={{ color: C.muted }}>Rel Acc: </span><span style={{ color: C.text }}>{(posOnly.relation_type?.accuracy * 100 || 0).toFixed(2)}%</span></div>
                  <div><span style={{ color: C.muted }}>Rel F1: </span><span style={{ color: C.text }}>{(posOnly.relation_type?.macro_f1 * 100 || 0).toFixed(2)}%</span></div>
                  <div><span style={{ color: C.muted }}>Joint: </span><span style={{ color: C.orange, fontWeight: 700 }}>{(posOnly.joint_accuracy * 100).toFixed(2)}%</span></div>
                </div>
              </Panel>
              <Panel glow={C.red} style={{ padding: "14px 16px" }}>
                <SL>Binary Link Detection</SL>
                <div style={{ fontFamily: "monospace", fontSize: "0.69rem", marginTop: 8 }}>
                  <div><span style={{ color: C.muted }}>Accuracy: </span><span style={{ color: C.text }}>{(linkDet.accuracy * 100 || 0).toFixed(2)}%</span></div>
                  <div><span style={{ color: C.muted }}>TPR: </span><span style={{ color: C.text }}>{(linkDet.true_positive_rate * 100 || 0).toFixed(2)}%</span></div>
                  <div><span style={{ color: C.muted }}>TNR: </span><span style={{ color: C.text }}>{(linkDet.true_negative_rate * 100 || 0).toFixed(2)}%</span></div>
                </div>
              </Panel>
            </div>
          )}

          {/* ── Training curve (single client) ─────────────────────── */}
          {clientHistory.length > 0 && (
            <Panel glow={CLIENT_COLORS[selectedClientId]} style={{ padding: "14px 16px" }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
                <SL>Training Curve — Client {selectedClientId}</SL>
                <div style={{ display: "flex", gap: 4 }}>
                  {[["joint", "Joint Acc"], ["rel", "Rel Acc"], ["tp", "TP Acc"], ["loss", "Loss"]].map(([k, l]) => (
                    <button key={k} onClick={() => setCurveMetric(k)} style={{
                      background: curveMetric === k ? C.purple + "22" : "transparent",
                      border: `1px solid ${curveMetric === k ? C.purple + "60" : C.border}`,
                      color: curveMetric === k ? C.purple : C.muted,
                      fontFamily: "monospace", fontSize: "0.69rem", padding: "2px 8px", borderRadius: 3, cursor: "pointer",
                    }}>{l}</button>
                  ))}
                </div>
              </div>
              <ResponsiveContainer width="100%" height={220}>
                <LineChart data={clientHistory}>
                  <CartesianGrid strokeDasharray="3 3" stroke={C.border} />
                  <XAxis dataKey="round" stroke={C.muted} tick={{ fontSize: 11 }} />
                  <YAxis stroke={C.muted} tick={{ fontSize: 11 }} domain={curveMetric === "loss" ? ["auto", "auto"] : [0, 1]} />
                  <Tooltip contentStyle={{ background: C.panel, border: `1px solid ${C.border}`, fontFamily: "monospace", fontSize: "0.69rem" }} />
                  {curveMetric === "joint" && <Line type="monotone" dataKey="val_joint_accuracy" stroke={CLIENT_COLORS[selectedClientId]} dot={false} strokeWidth={2} name="Joint Acc" />}
                  {curveMetric === "rel" && <Line type="monotone" dataKey="val_relation_accuracy" stroke={CLIENT_COLORS[selectedClientId]} dot={false} strokeWidth={2} name="Rel Acc" />}
                  {curveMetric === "tp" && <Line type="monotone" dataKey="val_type_pair_accuracy" stroke={CLIENT_COLORS[selectedClientId]} dot={false} strokeWidth={2} name="TP Acc" />}
                  {curveMetric === "loss" && <Line type="monotone" dataKey="train_loss" stroke={C.red} dot={false} strokeWidth={2} name="Loss" />}
                </LineChart>
              </ResponsiveContainer>
            </Panel>
          )}

          {/* ── Per-relation F1 (this client) ──────────────────────── */}
          {rt.per_class_f1 && Object.keys(rt.per_class_f1).length > 0 && (
            <Panel glow={C.cyan} style={{ padding: "14px 16px" }}>
              <SL>Per-Relation F1 — Client {selectedClientId}</SL>
              <div style={{ marginTop: 10 }}>
                {Object.entries(rt.per_class_f1).filter(([k]) => k !== "no_edge").sort((a, b) => b[1] - a[1]).map(([rel, f1]) => (
                  <div key={rel} style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 4 }}>
                    <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, width: 120, textAlign: "right", flexShrink: 0 }}>{rel}</span>
                    <div style={{ flex: 1, height: 14, background: C.border + "40", borderRadius: 3, overflow: "hidden" }}>
                      <div style={{ width: `${Math.max(0, Math.min(100, f1 * 100))}%`, height: "100%", background: CLIENT_COLORS[selectedClientId] + "90", borderRadius: 3 }} />
                    </div>
                    <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.text, width: 48, textAlign: "right" }}>{(f1 * 100).toFixed(1)}%</span>
                  </div>
                ))}
              </div>
            </Panel>
          )}

          {/* ── Confusion matrix ───────────────────────────────────── */}
          {cmMatrix.length > 0 && cmClasses.length > 0 && (
            <Panel glow={C.purple} style={{ padding: "14px 16px" }}>
              <SL>Confusion Matrix — Relation Type — Client {selectedClientId}</SL>
              <div style={{ overflowX: "auto", marginTop: 10 }}>
                <table style={{ borderCollapse: "collapse", fontFamily: "monospace", fontSize: "0.69rem", width: "100%" }}>
                  <thead>
                    <tr>
                      <th style={{ padding: "3px 6px", color: C.muted, borderBottom: `1px solid ${C.border}` }}></th>
                      {cmClasses.map(c => <th key={c} style={{ padding: "3px 4px", color: C.muted, borderBottom: `1px solid ${C.border}`, transform: "rotate(-45deg)", whiteSpace: "nowrap", fontSize: "0.69rem" }}>{c}</th>)}
                    </tr>
                  </thead>
                  <tbody>
                    {cmMatrix.map((row, i) => (
                      <tr key={i}>
                        <td style={{ padding: "3px 6px", color: C.muted, borderRight: `1px solid ${C.border}`, whiteSpace: "nowrap", fontSize: "0.69rem" }}>{cmClasses[i]}</td>
                        {row.map((val, j) => {
                          const maxInRow = Math.max(...row);
                          const intensity = maxInRow > 0 ? val / maxInRow : 0;
                          const isCorrect = i === j;
                          const bg = isCorrect
                            ? `rgba(6, 214, 160, ${intensity * 0.6})`
                            : val > 0 ? `rgba(255, 77, 109, ${intensity * 0.4})` : "transparent";
                          return (
                            <td key={j} style={{ padding: "3px 4px", textAlign: "center", background: bg, color: val > 0 ? C.text : C.border, borderRight: `1px solid ${C.border}15` }}>
                              {val}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>
          )}
        </>
      )}

      {viewMode === "compare" && (
        <>
          {/* ── Comparison metric cards ──────────────────────────────── */}
          <Panel glow={C.purple} style={{ padding: "14px 16px" }}>
            <SL>Client Comparison — Test Metrics</SL>
            <div style={{ overflowX: "auto", marginTop: 10 }}>
              <table style={{ borderCollapse: "collapse", fontFamily: "monospace", fontSize: "0.69rem", width: "100%" }}>
                <thead>
                  <tr style={{ borderBottom: `1px solid ${C.border}` }}>
                    <th style={{ padding: "6px 12px", textAlign: "left", color: C.muted }}>Metric</th>
                    {Array.from({ length: numClients }, (_, i) => (
                      <th key={i} style={{ padding: "6px 12px", textAlign: "right", color: CLIENT_COLORS[i] }}>Client {i}</th>
                    ))}
                    <th style={{ padding: "6px 12px", textAlign: "right", color: C.purple }}>Global</th>
                  </tr>
                </thead>
                <tbody>
                  {[
                    ["Rel Accuracy", c => c.test_metrics?.relation_type?.accuracy, exp?.global_test_metrics?.relation_type?.accuracy],
                    ["Rel Macro F1", c => c.test_metrics?.relation_type?.macro_f1, exp?.global_test_metrics?.relation_type?.macro_f1],
                    ["TP Accuracy", c => c.test_metrics?.type_pair?.accuracy, exp?.global_test_metrics?.type_pair?.accuracy],
                    ["Joint Acc", c => c.test_metrics?.joint_accuracy, exp?.global_test_metrics?.joint_accuracy],
                    ["ROC-AUC", c => c.test_metrics?.relation_type?.roc_auc, exp?.global_test_metrics?.relation_type?.roc_auc],
                    ["Cohen κ", c => c.test_metrics?.relation_type?.cohen_kappa, exp?.global_test_metrics?.relation_type?.cohen_kappa],
                    ["Link Det Acc", c => c.test_metrics?.link_detection?.accuracy, exp?.global_test_metrics?.link_detection?.accuracy],
                  ].map(([label, getter, globalVal]) => (
                    <tr key={label} style={{ borderBottom: `1px solid ${C.border}20` }}>
                      <td style={{ padding: "5px 12px", color: C.muted }}>{label}</td>
                      {allClientsData.map((c, i) => {
                        const val = getter(c);
                        return (
                          <td key={i} style={{ padding: "5px 12px", textAlign: "right", color: C.text }}>
                            {val != null ? (val * 100).toFixed(2) + "%" : "—"}
                          </td>
                        );
                      })}
                      <td style={{ padding: "5px 12px", textAlign: "right", color: C.purple, fontWeight: 700 }}>
                        {globalVal != null ? (globalVal * 100).toFixed(2) + "%" : "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>

          {/* ── Fairness metrics ────────────────────────────────────── */}
          {exp?.fairness_metrics && (
            <Panel glow={C.orange} style={{ padding: "14px 16px" }}>
              <SL>Fairness — Performance Variance Across Clients</SL>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 10, marginTop: 10 }}>
                {[
                  ["Joint Acc", exp.fairness_metrics.joint_accuracy],
                  ["Rel Acc", exp.fairness_metrics.relation_type_accuracy],
                  ["TP Acc", exp.fairness_metrics.type_pair_accuracy],
                ].map(([label, fm]) => fm && (
                  <div key={label} style={{ background: C.panel, border: `1px solid ${C.border}`, borderRadius: 5, padding: "10px 14px" }}>
                    <div style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, marginBottom: 4 }}>{label}</div>
                    <div style={{ fontFamily: "monospace", fontSize: "0.69rem" }}>
                      <div><span style={{ color: C.muted }}>Mean: </span><span style={{ color: C.green }}>{(fm.mean * 100).toFixed(2)}%</span></div>
                      <div><span style={{ color: C.muted }}>Std: </span><span style={{ color: fm.std > 0.03 ? C.orange : C.text }}>{(fm.std * 100).toFixed(2)}%</span></div>
                      <div><span style={{ color: C.muted }}>Range: </span><span style={{ color: C.text }}>{fm.range != null ? (fm.range * 100).toFixed(2) + "%" : "—"}</span></div>
                    </div>
                  </div>
                ))}
              </div>
            </Panel>
          )}

          {/* ── All clients training curves overlaid ─────────────────── */}
          {allClientsHistory.length > 0 && (
            <Panel glow={C.purple} style={{ padding: "14px 16px" }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
                <SL>Training Curves — All Clients</SL>
                <div style={{ display: "flex", gap: 4 }}>
                  {[["joint", "Joint Acc"], ["rel", "Rel Acc"], ["tp", "TP Acc"], ["loss", "Loss"]].map(([k, l]) => (
                    <button key={k} onClick={() => setCurveMetric(k)} style={{
                      background: curveMetric === k ? C.purple + "22" : "transparent",
                      border: `1px solid ${curveMetric === k ? C.purple + "60" : C.border}`,
                      color: curveMetric === k ? C.purple : C.muted,
                      fontFamily: "monospace", fontSize: "0.69rem", padding: "2px 8px", borderRadius: 3, cursor: "pointer",
                    }}>{l}</button>
                  ))}
                </div>
              </div>
              <ResponsiveContainer width="100%" height={260}>
                <LineChart data={allClientsHistory}>
                  <CartesianGrid strokeDasharray="3 3" stroke={C.border} />
                  <XAxis dataKey="round" stroke={C.muted} tick={{ fontSize: 11 }} />
                  <YAxis stroke={C.muted} tick={{ fontSize: 11 }} domain={curveMetric === "loss" ? ["auto", "auto"] : [0, 1]} />
                  <Tooltip contentStyle={{ background: C.panel, border: `1px solid ${C.border}`, fontFamily: "monospace", fontSize: "0.69rem" }} />
                  <Legend wrapperStyle={{ fontFamily: "monospace", fontSize: "0.69rem" }} />
                  {Array.from({ length: numClients }, (_, i) => {
                    const suffix = curveMetric === "joint" ? "joint" : curveMetric === "rel" ? "rel" : curveMetric === "tp" ? "tp" : "loss";
                    return (
                      <Line key={i} type="monotone" dataKey={`c${i}_${suffix}`} stroke={CLIENT_COLORS[i]}
                        dot={false} strokeWidth={1.5} name={`Client ${i}`} strokeOpacity={0.85} />
                    );
                  })}
                </LineChart>
              </ResponsiveContainer>
            </Panel>
          )}

          {/* ── Per-relation F1 comparison ──────────────────────────── */}
          {perRelF1Compare.length > 0 && (
            <Panel glow={C.cyan} style={{ padding: "14px 16px" }}>
              <SL>Per-Relation F1 — Client Comparison</SL>
              <ResponsiveContainer width="100%" height={Math.max(200, perRelF1Compare.length * 36)}>
                <BarChart data={perRelF1Compare} layout="vertical" margin={{ left: 90, right: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke={C.border} />
                  <XAxis type="number" domain={[0, 100]} stroke={C.muted} tick={{ fontSize: 11 }} />
                  <YAxis type="category" dataKey="relation" stroke={C.muted} tick={{ fontSize: 12, fill: C.muted }} width={85} />
                  <Tooltip contentStyle={{ background: C.panel, border: `1px solid ${C.border}`, fontFamily: "monospace", fontSize: "0.69rem" }} />
                  <Legend wrapperStyle={{ fontFamily: "monospace", fontSize: "0.69rem" }} />
                  {Array.from({ length: numClients }, (_, i) => (
                    <Bar key={i} dataKey={`Client ${i}`} fill={CLIENT_COLORS[i]} fillOpacity={0.7} radius={[0, 2, 2, 0]} />
                  ))}
                </BarChart>
              </ResponsiveContainer>
            </Panel>
          )}

          {/* ── Communication cost ──────────────────────────────────── */}
          {exp?.communication_metrics && (
            <Panel glow={C.muted} style={{ padding: "12px 16px" }}>
              <SL>Communication Cost</SL>
              <div style={{ display: "flex", gap: 20, marginTop: 8, fontFamily: "monospace", fontSize: "0.69rem" }}>
                <div><span style={{ color: C.muted }}>Per model: </span><span style={{ color: C.text }}>{(exp.communication_metrics.bytes_per_model / 1024 / 1024).toFixed(2)} MB</span></div>
                <div><span style={{ color: C.muted }}>Per round: </span><span style={{ color: C.text }}>{(exp.communication_metrics.bytes_per_round / 1024 / 1024).toFixed(2)} MB</span></div>
                <div><span style={{ color: C.muted }}>Total: </span><span style={{ color: C.orange, fontWeight: 700 }}>{exp.communication_metrics.total_megabytes} MB</span></div>
              </div>
            </Panel>
          )}
        </>
      )}
    </div>
  );
}



export default function App() {
  const [section, setSection] = useState(() => {
    const hash = window.location.hash.replace("#", "");
    const valid = ["overview","graph","results","federation","finder","threatmap","eda"];
    return valid.includes(hash) ? hash : "overview";
  });

  // Keep URL hash in sync with active section
  useEffect(() => {
    if (section === "overview") {
      history.replaceState(null, "", window.location.pathname);
    } else {
      history.replaceState(null, "", "#" + section);
    }
  }, [section]);
  const health = useHealth();
  const apiOnline = health.api === "ok";
  const [liveStats, setLiveStats] = useState(null);
  const [pipelineStats, setPipelineStats] = useState(null);

  useEffect(() => {
    if (apiOnline) {
      fetchStats().then(setLiveStats).catch(() => {});
      fetchPipelineStats().then(setPipelineStats).catch(() => {});
    }
  }, [apiOnline, health.ml]);

  const NAV = [
    { id: "overview",    label: "Overview",           color: C.cyan   },
    "sep",
    { id: "graph",       label: "⬡ Graph Explorer",   color: C.green  },
    { id: "threatmap",   label: "⊕ Threat Map",       color: C.pink   },
    "sep",
    { id: "eda",         label: "◈ EDA",              color: C.yellow },
    { id: "results",     label: "◈ ML Results",       color: C.orange },
    { id: "federation",  label: "◆ Federation",       color: C.purple },
    "sep",
    { id: "finder",      label: "⇗ Relation Finder",  color: C.purple },
  ];

  const statusColor = { ok: C.green, offline: C.red, checking: C.orange }[health.api] || C.muted;

  return (
    <div style={{ height: "100vh", display: "flex", flexDirection: "column", background: C.bg, color: C.text, fontFamily: "'Segoe UI',system-ui,sans-serif", backgroundImage: `radial-gradient(ellipse at 20% 10%, ${C.cyan}05 0%, transparent 50%), radial-gradient(ellipse at 80% 90%, ${C.purple}05 0%, transparent 50%)` }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&display=swap');
        * { box-sizing: border-box; }
        input::placeholder { color: #2e3f50; }
        ::-webkit-scrollbar { width: 5px; height: 5px; }
        ::-webkit-scrollbar-track { background: ${C.bg}; }
        ::-webkit-scrollbar-thumb { background: ${C.border}; border-radius: 3px; }
        select option { background: #0d1117; color: #e6edf3; }
        /* Table rows */
        .tbl-row { transition: background 0.2s; }
        .tbl-row:hover { background: #111d2b; }
        /* Nav */
        .nav-btn { transition: color 0.2s, background 0.2s; }
        /* Metric tabs */
        .tab-btn { transition: color 0.15s, background 0.15s; }
        .tab-btn:hover { background: #0d1f2e; color: #00f5ff !important; }
        /* Group filters */
        .filter-btn { transition: all 0.2s; }
        .filter-btn:hover { filter: brightness(1.6); transform: translateY(-1px); }
        /* History rows */
        .hist-row { transition: background 0.2s; }
        .hist-row:hover { background: #111d2b; }
        /* ML stat cards */
        .stat-card { transition: all 0.25s ease; }
        .stat-card:hover { border-color: #00f5ffaa !important; transform: translateY(-4px); box-shadow: 0 8px 24px #00f5ff25, 0 0 12px #00f5ff15; background: #101922 !important; }
        /* GNN pending cards */
        .pending-card { transition: all 0.25s ease; }
        .pending-card:hover { background: #141e2a !important; border-color: currentColor !important; transform: translateY(-2px); box-shadow: 0 6px 20px #0008; }
        /* Tech badges */
        .badge-hover { transition: all 0.2s ease; cursor: default; }
        .badge-hover:hover { transform: translateY(-2px); filter: brightness(1.5); box-shadow: 0 4px 12px #c77dff40; }
        /* Overview thesis stats */
        .ov-stat { transition: all 0.25s ease; }
        .ov-stat:hover { border-color: #00f5ffaa !important; transform: translateY(-4px); box-shadow: 0 8px 24px #00f5ff25, 0 0 12px #00f5ff15; background: #101922 !important; }
        /* Node type cards */
        .node-card { transition: all 0.25s ease; }
        .node-card:hover { transform: translateY(-3px); background: #121a24 !important; border-color: #2a4060 !important; box-shadow: 0 6px 18px #0006; }
        /* Data source cards */
        .source-card { transition: all 0.25s ease; }
        .source-card:hover { transform: translateY(-4px); filter: brightness(1.3); box-shadow: 0 8px 24px #0008; }
        /* Relation badges */
        .rel-badge { transition: all 0.2s ease; cursor: default; }
        .rel-badge:hover { transform: translateY(-2px) scale(1.05); filter: brightness(1.5); }
        /* Model result cards */
        .model-card { transition: all 0.25s ease; }
        .model-card:hover { transform: translateY(-4px); box-shadow: 0 8px 24px #00f5ff20; background: #101922 !important; }
        /* Toolbar buttons */
        .tb-btn { transition: all 0.2s ease; }
        .tb-btn:hover { filter: brightness(1.6); transform: translateY(-2px); box-shadow: 0 4px 12px #0006; }
        /* Inputs */
        .rf-input { transition: border-color 0.2s, box-shadow 0.2s; }
        .rf-input:focus { border-color: #00f5ff !important; box-shadow: 0 0 12px #00f5ff44, 0 0 4px #00f5ff22; }
        /* Reasoning cards */
        .reasoning-card { transition: all 0.2s; }
        .reasoning-card:hover { background: #182030 !important; border-left: 2px solid #00f5ff; padding-left: 7px; }
        /* Predict button */
        .predict-btn { transition: all 0.25s ease; }
        .predict-btn:hover:not(:disabled) { box-shadow: 0 0 24px #00f5ff50, 0 4px 12px #00f5ff30; transform: translateY(-2px); background: #00f5ff18 !important; }
        /* Source toggles */
        .src-toggle { transition: all 0.2s ease; }
        .src-toggle:hover { filter: brightness(1.5); transform: translateY(-2px); box-shadow: 0 4px 12px #0006; }
        /* Threat map stats */
        .tm-stat { transition: all 0.25s ease; }
        .tm-stat:hover { transform: translateY(-4px); box-shadow: 0 8px 20px #0008; background: #101922 !important; }
        /* Country rows */
        .country-row { transition: background 0.2s; border-radius: 4px; padding: 4px 6px; margin: -4px -6px; }
        .country-row:hover { background: #111d2b; }
        /* IP fields */
        .ip-field { transition: background 0.2s; border-radius: 4px; padding: 6px 8px; }
        .ip-field:hover { background: #141e2a; }
        /* Coverage rows */
        .coverage-row { transition: all 0.2s; border-radius: 4px; padding: 4px 6px; margin: -4px -6px; }
        .coverage-row:hover { background: #111d2b; }
        /* Federation sub-stats */
        .fed-sub { transition: all 0.2s ease; }
        .fed-sub:hover { transform: translateY(-2px); box-shadow: 0 4px 12px #0008; background: #ffffff12 !important; }
        @keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
      `}</style>

      <header style={{ borderBottom: `1px solid ${C.border}`, padding: "0 26px", background: C.panel + "ee", backdropFilter: "blur(12px)", position: "sticky", top: 0, zIndex: 100, display: "flex", alignItems: "center", gap: 18, height: 65 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <GlowText size="0.95rem">◈</GlowText>
          <span style={{ fontFamily: "'JetBrains Mono',monospace", fontWeight: 700, fontSize: "0.85rem" }}>CTI Graph Intelligence</span>
          <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted, background: C.cyan + "18", border: `1px solid ${C.cyan}30`, padding: "1px 7px", borderRadius: 3 }}>v0.1.0</span>
        </div>
        <nav style={{ display: "flex", alignItems: "center" }}>
          {NAV.map((n, i) => n === "sep" ? (
            <div key={`sep-${i}`} style={{ width: 1, height: 20, background: C.border, margin: "0 6px" }} />
          ) : (
            <button key={n.id} className="nav-btn" onClick={() => setSection(n.id)}
              onMouseEnter={e => { if (section !== n.id) { e.currentTarget.style.color = n.color; e.currentTarget.style.background = n.color + "0c"; }}}
              onMouseLeave={e => { if (section !== n.id) { e.currentTarget.style.color = C.muted; e.currentTarget.style.background = "none"; }}}
              style={{ background: "none", border: "none", borderBottom: section === n.id ? `2px solid ${n.color}` : "2px solid transparent", color: section === n.id ? n.color : C.muted, fontFamily: "'JetBrains Mono',monospace", fontSize: "0.69rem", padding: "0 12px", height: 50, cursor: "pointer", transition: "color 0.2s, background 0.2s" }}>{n.label}</button>
          ))}
        </nav>
        <div style={{ marginLeft: "auto", display: "flex", gap: 8, alignItems: "center" }}>
          {/* Component health */}
          <div style={{ display: "flex", gap: 5, fontFamily: "monospace", fontSize: "0.69rem" }}>
            <span style={{ color: statusColor }}>API {health.api === "ok" ? "●" : health.api === "checking" ? "○" : "✕"}</span>
            <span style={{ color: health.neo4j === "connected" ? C.green : C.red }}>{health.backend === "local" ? "Graph" : "Neo4j"} ●</span>
            <span style={{ color: health.ml === "loaded" ? C.green : C.red }}>ML ●</span>
          </div>
          <Badge color={C.purple}>GNN + Federated</Badge>
        </div>
      </header>

      <div style={{ display: "flex", flexDirection: "column", flex: 1, overflowY: "auto" }}>
        <main style={{ maxWidth: 1300, width: "100%", margin: "0 auto", padding: "24px 20px", flex: 1 }}>
          {section === "overview" && <Overview liveStats={liveStats} pipelineStats={pipelineStats} setSection={setSection} />}
          {section === "graph"   && <GraphExplorer apiOnline={apiOnline} siteMode={health.backend === "local"} />}
          {section === "results" && <MLResults liveStats={liveStats} pipelineStats={pipelineStats} />}
          {section === "federation" && <FederationErrorBoundary><FederatedClientDashboard /></FederationErrorBoundary>}
          {section === "finder"  && <RelationFinder apiOnline={apiOnline} siteMode={health.backend === "local"} />}
          {section === "threatmap" && <ThreatMap />}
          {section === "eda" && <EdaDashboard />}
        </main>

        <footer style={{ borderTop: `1px solid ${C.border}`, padding: "12px 26px", display: "flex", justifyContent: "space-between", alignItems: "center", flexShrink: 0 }}>
          <span style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.muted }}>© 2026 · Automated Relationship Discovery in CTI Knowledge Graphs · Kristiania University of Applied Sciences</span>
          <div style={{ display: "flex", gap: 12 }}>{["DSR Methodology", "R-GCN · GraphSAGE · GAT", "FedAvg/FedProx", "Neo4j"].map(t => <span key={t} style={{ fontFamily: "monospace", fontSize: "0.69rem", color: C.border }}>{t}</span>)}</div>
        </footer>
      </div>
    </div>
  );
}
