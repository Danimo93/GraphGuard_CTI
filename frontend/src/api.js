/**
 * api.js  — thin wrapper around the FastAPI /api/v1 endpoints.
 *
 * In dev  (vite proxy):  requests go to http://localhost:8000
 * In prod (static build): requests go to the same origin
 */

const BASE = "/api/v1";

async function get(path, params = {}) {
  const qs = new URLSearchParams(
    Object.fromEntries(Object.entries(params).filter(([, v]) => v !== undefined && v !== null))
  ).toString();
  const url = qs ? `${BASE}${path}?${qs}` : `${BASE}${path}`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`API ${res.status}: ${url}`);
  return res.json();
}

async function post(path, body) {
  const res = await fetch(`${BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`API ${res.status}: ${path}`);
  return res.json();
}

// ── Graph endpoints ──────────────────────────────────────────────────────────

/** GET /api/v1/health */
export const fetchHealth = () => get("/health");

/** GET /api/v1/graphs/stats */
export const fetchStats = () => get("/graphs/stats");

/**
 * GET /api/v1/graphs/nodes
 * @param {{ label?, source?, search?, skip?, limit? }} opts
 */
export const fetchNodes = (opts = {}) => get("/graphs/nodes", opts);

/**
 * GET /api/v1/graphs/nodes/{node_id}
 */
export const fetchNode = (nodeId) => get(`/graphs/nodes/${encodeURIComponent(nodeId)}`);

/**
 * GET /api/v1/graphs/edges
 * @param {{ rel_type?, source_id?, skip?, limit? }} opts
 */
export const fetchEdges = (opts = {}) => get("/graphs/edges", opts);

/**
 * GET /api/v1/graphs/subgraph/{node_id}
 * @param {string} nodeId
 * @param {{ depth?, limit? }} opts
 */
export const fetchSubgraph = (nodeId, opts = {}) =>
  get(`/graphs/subgraph/${encodeURIComponent(nodeId)}`, opts);

/**
 * GET /api/v1/graphs/search
 * @param {string} q
 * @param {{ label?, limit? }} opts
 */
export const searchNodes = (q, opts = {}) => get("/graphs/search", { q, ...opts });

/**
 * GET /api/v1/graphs/graph
 * Returns edges + their endpoint nodes in one query — IDs always match.
 */
export const fetchGraph = (opts = {}) => get("/graphs/graph", opts);

/**
 * GET /api/v1/graphs/geo
 * Returns geolocated IPs as GeoJSON with federation stats.
 * @param {{ limit?, country? }} opts
 */
export const fetchGeo = (opts = {}) => get("/graphs/geo", opts);

/**
 * GET /api/v1/graphs/rel-types
 * Returns all relation types in Neo4j with counts.
 */
export const fetchRelTypes = () => get("/graphs/rel-types");

/**
 * GET /api/v1/graphs/pipeline-stats
 * Returns ML pipeline stats (training graph size, feature dim, class counts).
 * These differ from Neo4j stats — they reflect the full training dataset.
 */
export const fetchPipelineStats = () => get("/graphs/pipeline-stats");

// ── EDA endpoint ────────────────────────────────────────────────────────────

/**
 * GET /api/v1/eda
 * Returns pre-computed EDA summary from data/eda/eda_summary.json.
 * Run `python -m ml.eda.eda_precompute` to generate.
 */
export const fetchEda = () => get("/eda/");

// ── Results endpoint ─────────────────────────────────────────────────────────

/**
 * GET /api/v1/results
 * Returns ML benchmark results from data/ml_results.json.
 * Returns { status: "pending" } if the file doesn't exist yet.
 */
export const fetchResults = () => get("/results/");

/**
 * GET /api/v1/results/federated/clients
 * Returns per-client federated learning results for the client dashboard.
 * Returns { status: "pending", experiments: [] } if no federated results exist.
 */
export const fetchFederatedClients = () => get("/results/federated/clients");

/**
 * POST /api/v1/predict/links
 * Ask the GNN model to predict likely new links for a given node.
 *
 * @param {{ node_id: string, node_type: string, node_value: string, depth?: number }} payload
 * @returns {Promise<{ predictions: Array<{source_id, target_id, relation, confidence, reason}> }>}
 */
export const predictLinks = (payload) => post("/predict/links", payload);

/**
 * POST /api/v1/predict/relation
 * Predict the relation type between two specific nodes.
 *
 * @param {{ src_type, src_value, dst_type, dst_value }} payload
 * @returns {Promise<{ predictions: Array<{relation, confidence, reasoning}>, summary, threat_context, model_note }>}
 */
export const predictRelation = (payload) => post("/predict/relation", payload);

// ── Model management endpoints ──────────────────────────────────────────────

/**
 * GET /api/v1/predict/models
 * List available GNN model checkpoints with load status.
 */
export const fetchModels = () => get("/predict/models");

/**
 * POST /api/v1/predict/load
 * Load a specific model checkpoint for real GNN inference.
 * @param {string} runName — experiment directory name (e.g. "gnn_rgcn_20260310")
 */
export const loadModel = (runName) => post("/predict/load", { run_name: runName });

/**
 * POST /api/v1/predict/unload
 * Unload the current model to free memory.
 */
export const unloadModel = () => post("/predict/unload", {});

// ── ANOVA endpoints ──────────────────────────────────────────────────────────

/**
 * GET /api/v1/results/anova
 * Returns ANOVA tests on per-relation F1 across tiers, paradigm × architecture,
 * and federated client fairness.
 */
export const fetchResultsAnova = () => get("/results/anova");

/**
 * GET /api/v1/eda/anova
 * Returns precomputed ANOVA tests on numeric features grouped by
 * relation_type, src_type, dst_type, and type_pair.
 * Run `python -m ml.eda.anova_precompute` to generate.
 */
export const fetchEdaAnova = () => get("/eda/anova");
