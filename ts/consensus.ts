// consensus.ts
//
// DAG-based maximum-expected-accuracy (MEA) consensus MSA decoder.
//
// Implements the algorithm of Herman, Novak, Lyngso, Szabo, Miklos & Hein
// (2015), "Efficient representation of uncertainty in multiple sequence
// alignments using directed acyclic graphs", BMC Bioinformatics 16:108
// (DOI: 10.1186/s12859-015-0516-1).  The N-leaf algorithm generalises the
// classical Holmes & Durbin (1998) "Dynamic programming alignment accuracy"
// pairwise MEA decoder (J Comput Biol 5(3):493-504, DOI: 10.1089/cmb.1998.5.493)
// from a 2D grid to a directed acyclic graph whose nodes are MSA columns
// drawn from the posterior sample.
//
// Algorithm overview (terms in [brackets] are the paper's notation):
//
// 1. INPUT.  A list of K posterior-sampled MSAs $M_1, \ldots, M_K$ (each is an
//    `MSA = MSAColumn[]`, with `MSAColumn = Map<Node, SeqPos>`).  The K samples
//    share a common set of leaf nodes (or more generally a common node set,
//    e.g. all leaves), and each leaf sequence has a fixed length common to
//    all samples.
//
// 2. COLUMN-EQUIVALENCE.  Two columns are deemed equivalent iff they map
//    identical node sets to identical residue positions.  We canonicalise each
//    column to a stable string key (sorted "node:pos" tuples joined by "|").
//    The posterior weight of a unique column is the number of samples in
//    which any equivalent column appears, divided by K (so weights lie in
//    [0, 1] and sum across columns in any single sample to that sample's
//    column count).
//
// 3. DAG.  Nodes are the unique columns plus a virtual SOURCE and SINK.
//    Edges follow the column adjacency observed in the input samples: for
//    each sampled MSA $M_k = [C_0, C_1, \ldots, C_{n-1}]$, we add the
//    directed edges $\textsc{SOURCE} \to C_0$, $C_i \to C_{i+1}$ for
//    $i = 0..n-2$, and $C_{n-1} \to \textsc{SINK}$.  Identical columns
//    (under {@link columnKey}) appearing in multiple samples are merged
//    into a single DAG node, and parallel edges are deduplicated.  This
//    matches Herman et al. 2015's column-graph construction: the DAG
//    encodes exactly the set of MSAs that are unions of sampled column
//    sequences, and every traversal SOURCE -> SINK corresponds to a valid
//    MSA in the support of the posterior.
//
// 4. DP.  Topologically sort the DAG (Kahn's algorithm).  Run the classical
//    longest-weighted-path recursion: $f(X) = w(X) + \max_{P \in \pred(X)} f(P)$,
//    where SOURCE has weight 0.  The "MEA score" is $f(\textsc{SINK})$.
//    The DP is identical to Holmes & Durbin 1998's recursion under the
//    2-leaf reduction (where the column DAG is the $(L_x+1) \times (L_y+1)$
//    grid with edges $(i,j) \to (i+1,j)$, $(i,j) \to (i,j+1)$, and
//    $(i,j) \to (i+1,j+1)$).
//
// 5. TRACEBACK.  Walk back from SINK via the argmax-predecessor pointers
//    to reconstruct the consensus column sequence.  Each consensus column
//    carries its posterior weight as a per-column reliability score in
//    [0, 1].
//
// Complexity: O(E + C log C) where C is the number of unique columns and
// E the number of unique adjacency edges (bounded by the total number of
// column transitions across all samples, i.e. roughly $K \cdot L$ where L
// is the per-sample column count).  Typical posterior MSA traces (K ~ 100,
// columns/sample ~ 100, so C ~ a few hundred to a few thousand) finish in
// well under a second.
//
// Acyclicity note.  The DAG is acyclic for posterior samples drawn from
// the joint phylo+MSA MCMC: each unique column has a fixed (Node, SeqPos)
// signature, and any two columns sharing a leaf are strictly ordered on
// that leaf's residue index.  A cycle would require two completely
// disjoint columns to appear in opposite orders in two different samples
// — possible in principle for sparsely populated columns but vanishingly
// rare in practice.  If a cycle is encountered during topological sort,
// {@link decodeConsensus} throws explicitly; the caller can filter the
// input to remove pathological samples.

import { Node } from './tree';
import { SeqPos } from './sequence';
import { MSA, MSAColumn } from './msa';

/**
 * Canonical string identity for an MSA column.
 *
 * Two columns yield the same key iff they map an identical set of nodes to
 * identical residue positions.  Format: sorted-by-node "node:pos" pairs
 * joined by "|", e.g. "1:0|2:0|5:0".  Used as the Map key for column
 * deduplication and DAG-node identity.
 */
export type ColumnKey = string;

/**
 * Computes the canonical column key for a `MSAColumn`.
 *
 * @param col The MSA column
 * @returns A stable string key derived from the sorted (node, position) pairs
 */
export function columnKey(col: MSAColumn): ColumnKey {
  // Sort by node index for canonicalisation.  `Map` preserves insertion order,
  // not natural order, so we cannot rely on iteration order.
  const entries: [Node, SeqPos][] = Array.from(col.entries());
  entries.sort((a, b) => a[0] - b[0]);
  return entries.map(([n, p]) => `${n}:${p}`).join('|');
}

/**
 * A node in the column DAG, representing a unique MSA column observed across
 * the posterior sample together with its posterior weight.
 *
 * `SOURCE` and `SINK` are virtual sentinels (column = empty, weight = 0).
 */
export interface ColumnNode {
  /** Canonical key.  Special values 'SOURCE' and 'SINK' identify the sentinels. */
  key: ColumnKey;
  /** The MSA column itself; empty for SOURCE and SINK. */
  column: MSAColumn;
  /**
   * Posterior weight: count of samples containing an equivalent column,
   * divided by K (the total number of samples).  In [0, 1].  Zero for
   * SOURCE and SINK.
   */
  weight: number;
  /** Raw count (pre-normalisation).  Useful for tie-breaking / diagnostics. */
  count: number;
}

/**
 * The column DAG produced by {@link buildColumnDAG}.
 *
 * Nodes are indexed by their canonical key; the SOURCE and SINK sentinels are
 * keyed 'SOURCE' and 'SINK' (these strings cannot collide with any real
 * column key, which is always a non-empty "node:pos|..." string with at
 * least one ':' character — SOURCE and SINK have no colons).  Adjacency is
 * stored as forward (`successors`) and backward (`predecessors`) maps for
 * the DP.
 */
export interface ColumnDAG {
  nodes: Map<ColumnKey, ColumnNode>;
  /** key -> set of successor keys */
  successors: Map<ColumnKey, Set<ColumnKey>>;
  /** key -> set of predecessor keys */
  predecessors: Map<ColumnKey, Set<ColumnKey>>;
  /** Number of input samples K (so weights = count/K). */
  numSamples: number;
}

export const SOURCE_KEY: ColumnKey = 'SOURCE';
export const SINK_KEY: ColumnKey = 'SINK';

/**
 * Builds the column DAG from a set of posterior-sampled MSAs.
 *
 * Algorithm (see file header):
 *
 *   - Deduplicate columns by canonical {@link columnKey}; tally posterior
 *     counts.  Weight = count / K where K = number of input samples.
 *   - For each input MSA $M = [C_0, \ldots, C_{n-1}]$, add directed edges
 *     $\textsc{SOURCE} \to C_0$, $C_i \to C_{i+1}$, and $C_{n-1} \to \textsc{SINK}$.
 *     Edges are deduplicated (a parallel edge from a second sample
 *     containing the same column adjacency is a no-op).
 *
 * Sequence-length consistency is not enforced here — the DAG admits any
 * MSA reachable by concatenating observed column adjacencies, which is
 * exactly the support of the empirical posterior over column sequences.
 *
 * @param samples The list of posterior-sampled MSAs
 * @returns The column DAG
 */
export function buildColumnDAG(samples: MSA[]): ColumnDAG {
  const K = samples.length;
  const nodes = new Map<ColumnKey, ColumnNode>();

  // First pass: deduplicate columns, tally counts.
  for (const msa of samples) {
    for (const col of msa) {
      const k = columnKey(col);
      const existing = nodes.get(k);
      if (existing === undefined) {
        // Snapshot the column to a fresh Map so the DAG is independent of
        // the caller's data.
        const snapshot: MSAColumn = new Map(col);
        nodes.set(k, { key: k, column: snapshot, weight: 0, count: 1 });
      } else {
        existing.count += 1;
      }
    }
  }
  // Normalise weights = count / K.
  for (const v of nodes.values()) {
    v.weight = K > 0 ? v.count / K : 0;
  }

  // Add SOURCE and SINK sentinels.  Their keys ('SOURCE'/'SINK') cannot
  // collide with any real column key, which has the form "node:pos|..." and
  // always contains at least one colon.
  const emptyCol: MSAColumn = new Map();
  nodes.set(SOURCE_KEY, { key: SOURCE_KEY, column: emptyCol, weight: 0, count: 0 });
  nodes.set(SINK_KEY,   { key: SINK_KEY,   column: emptyCol, weight: 0, count: 0 });

  const successors = new Map<ColumnKey, Set<ColumnKey>>();
  const predecessors = new Map<ColumnKey, Set<ColumnKey>>();
  for (const k of nodes.keys()) {
    successors.set(k, new Set());
    predecessors.set(k, new Set());
  }

  const addEdge = (from: ColumnKey, to: ColumnKey) => {
    successors.get(from)!.add(to);
    predecessors.get(to)!.add(from);
  };

  // Edge construction: for each input MSA, add SOURCE -> first, internal
  // adjacencies, and last -> SINK.  Set-based dedup means parallel edges
  // collapse to one.
  for (const msa of samples) {
    if (msa.length === 0) continue;
    const keys = msa.map(columnKey);
    addEdge(SOURCE_KEY, keys[0]);
    for (let i = 0; i + 1 < keys.length; i++) {
      addEdge(keys[i], keys[i + 1]);
    }
    addEdge(keys[keys.length - 1], SINK_KEY);
  }

  // Edge case: no non-empty samples.  Connect SOURCE directly to SINK so
  // traceback returns an empty MSA cleanly.
  if (samples.every(m => m.length === 0)) {
    addEdge(SOURCE_KEY, SINK_KEY);
  }

  return { nodes, successors, predecessors, numSamples: K };
}

/**
 * Topological order over the DAG nodes.
 *
 * Computed by Kahn's algorithm (repeatedly extract a node with no remaining
 * unprocessed predecessors).  Acyclicity holds for posterior samples drawn
 * from the joint phylo+MSA MCMC: each unique column has a fixed
 * (Node, SeqPos) signature, and any two columns sharing a leaf are
 * strictly ordered on that leaf's residue index — so following a cycle
 * through two columns sharing a leaf would force the residue index to
 * decrease, which is impossible.  Ties (multiple ready nodes at once) are
 * broken by canonical-key order for determinism.
 *
 * @throws Error if a cycle is detected.  In practice this can only happen
 *         when two completely disjoint columns appear in opposite orders
 *         in two different input samples; see the acyclicity note in the
 *         file header.
 */
function topologicalOrder(dag: ColumnDAG): ColumnKey[] {
  const inDegree = new Map<ColumnKey, number>();
  for (const k of dag.nodes.keys()) {
    inDegree.set(k, dag.predecessors.get(k)!.size);
  }
  const ready: ColumnKey[] = [];
  for (const [k, d] of inDegree.entries()) {
    if (d === 0) ready.push(k);
  }
  ready.sort();

  const order: ColumnKey[] = [];
  while (ready.length > 0) {
    // Pop smallest key for determinism.
    const k = ready.shift()!;
    order.push(k);
    for (const succ of dag.successors.get(k)!) {
      const d = inDegree.get(succ)! - 1;
      inDegree.set(succ, d);
      if (d === 0) {
        // Insert succ in sorted position so the queue stays sorted.
        let lo = 0, hi = ready.length;
        while (lo < hi) {
          const mid = (lo + hi) >>> 1;
          if (ready[mid] < succ) lo = mid + 1; else hi = mid;
        }
        ready.splice(lo, 0, succ);
      }
    }
  }

  if (order.length !== dag.nodes.size) {
    throw new Error(
      `topologicalOrder: cycle detected (visited ${order.length} of ${dag.nodes.size} nodes)`
    );
  }
  return order;
}

/**
 * Result of the consensus decoding: a single MSA together with per-column
 * reliability scores in [0, 1] (the posterior weight of each chosen column).
 */
export interface ConsensusResult {
  consensus: MSA;
  columnReliabilities: number[];
  /** MEA score: sum of posterior weights along the chosen path. */
  meaScore: number;
}

/**
 * Decodes the maximum-expected-accuracy consensus MSA from a column DAG.
 *
 * Runs the longest-weighted-path DP (Herman et al. 2015, §"DAG algorithm").
 * Each DAG node carries score $w(X) + \max_{P \in \pred(X)} f(P)$; the
 * traceback follows the argmax pointers from SINK back to SOURCE.
 *
 * @param dag The column DAG produced by {@link buildColumnDAG}
 * @returns The consensus MSA, per-column reliability scores, and the MEA score
 */
export function decodeConsensus(dag: ColumnDAG): ConsensusResult {
  const order = topologicalOrder(dag);
  const score = new Map<ColumnKey, number>();
  const parent = new Map<ColumnKey, ColumnKey | null>();

  for (const k of order) {
    const node = dag.nodes.get(k)!;
    let best = -Infinity;
    let bestParent: ColumnKey | null = null;
    const preds = dag.predecessors.get(k)!;
    if (preds.size === 0) {
      // SOURCE has no predecessors.
      best = 0;
      bestParent = null;
    } else {
      for (const p of preds) {
        const ps = score.get(p);
        if (ps === undefined) continue; // not yet computed -> topology bug
        if (ps > best) {
          best = ps;
          bestParent = p;
        }
      }
    }
    score.set(k, best + node.weight);
    parent.set(k, bestParent);
  }

  // Traceback from SINK.
  const path: ColumnKey[] = [];
  let cur: ColumnKey | null = SINK_KEY;
  while (cur !== null && cur !== SOURCE_KEY) {
    if (cur !== SINK_KEY) path.push(cur);
    cur = parent.get(cur) ?? null;
  }
  path.reverse();

  const consensus: MSA = [];
  const columnReliabilities: number[] = [];
  for (const k of path) {
    const node = dag.nodes.get(k)!;
    // Defensive copy so callers can mutate the result without disturbing the DAG.
    consensus.push(new Map(node.column));
    columnReliabilities.push(node.weight);
  }

  return {
    consensus,
    columnReliabilities,
    meaScore: score.get(SINK_KEY) ?? 0,
  };
}

/**
 * Convenience: build the column DAG from a list of posterior-sampled MSAs
 * and decode the MEA consensus in one call.
 *
 * @param samples The list of posterior-sampled MSAs
 * @returns The MEA consensus MSA, per-column reliability scores, and the MEA score
 */
export function decodeMEA(samples: MSA[]): ConsensusResult {
  const dag = buildColumnDAG(samples);
  return decodeConsensus(dag);
}

/**
 * Decodes the maximum-a-posteriori (MAP) / FSA-style consensus from the
 * column DAG.  Differs from {@link decodeConsensus} (MEA) in the per-
 * column score:
 *
 *   - MEA chooses the path maximising Σ w_k  (linear in the per-column
 *     posterior weights).  Tolerant of low-weight columns when the sum
 *     compensates.
 *   - MAP chooses the path maximising Σ log w_k  (= log of product).
 *     Penalises low-weight columns harshly; matches the FSA convention
 *     of Bradley et al. 2009 (`PLOS Comput. Biol.` 5(5):e1000392) where
 *     the per-column reliability is the posterior of that exact column.
 *
 * The per-column reliabilities returned are the same posterior weights
 * either way — only the scoring differs.  Zero-weight columns (which
 * cannot appear in a path) are filtered by the DAG construction; if
 * any path-feasible column has w = 0 we treat log(0) as −∞ and refuse
 * to include it in the MAP path.
 */
export function decodeMAP(samples: MSA[]): ConsensusResult {
  const dag = buildColumnDAG(samples);
  const order = topologicalOrder(dag);
  const score = new Map<ColumnKey, number>();
  const parent = new Map<ColumnKey, ColumnKey | null>();
  for (const k of order) {
    const node = dag.nodes.get(k)!;
    let best = -Infinity;
    let bestParent: ColumnKey | null = null;
    const preds = dag.predecessors.get(k)!;
    if (preds.size === 0) {
      best = 0;
      bestParent = null;
    } else {
      for (const p of preds) {
        const ps = score.get(p);
        if (ps === undefined) continue;
        if (ps > best) {
          best = ps;
          bestParent = p;
        }
      }
    }
    // log-weight contribution; SOURCE / SINK carry weight 0, which is
    // exactly the right neutral element for the additive log-score
    // (log 1 = 0).  Interior columns with weight 0 collapse to −∞.
    const w = (k === SOURCE_KEY || k === SINK_KEY) ? 0
      : (node.weight > 0 ? Math.log(node.weight) : -Infinity);
    score.set(k, best + w);
    parent.set(k, bestParent);
  }
  const path: ColumnKey[] = [];
  let cur: ColumnKey | null = SINK_KEY;
  while (cur !== null && cur !== SOURCE_KEY) {
    if (cur !== SINK_KEY) path.push(cur);
    cur = parent.get(cur) ?? null;
  }
  path.reverse();
  const consensus: MSA = [];
  const columnReliabilities: number[] = [];
  for (const k of path) {
    const node = dag.nodes.get(k)!;
    consensus.push(new Map(node.column));
    columnReliabilities.push(node.weight);
  }
  return {
    consensus,
    columnReliabilities,
    // For MAP we report the log-product (the actual score being
    // optimised); callers can `Math.exp(meaScore)` to recover the
    // raw posterior probability product if they want.
    meaScore: score.get(SINK_KEY) ?? -Infinity,
  };
}
