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
//    matches Herman et al. 2015's column-graph construction.  The graph is a
//    compact record of the sampled columns and their posterior weights; note
//    that an arbitrary SOURCE -> SINK walk over its adjacency edges is NOT
//    necessarily a valid MSA (it can revisit a residue reachable through two
//    conflicting columns).  Validity is enforced by the decoder, which searches
//    the frontier lattice rather than this adjacency graph — see
//    {@link decodeConsensus}.  The adjacency edges are retained only as a
//    representation of the sampled alignments; the decoder does not consult them.
//
// 4. DP.  Decode the maximum-expected-accuracy alignment as a longest-weighted
//    path over the FRONTIER LATTICE: a state is the vector of per-sequence
//    consumed-counts, the start is all-zero, and the goal is (L_1, ..., L_N).
//    A column may be applied at a frontier only when it consumes exactly the
//    next unconsumed residue of each of its member sequences, advancing those
//    counts by one.  Maximising the summed column weight over origin->goal
//    paths is the MEA objective.  Under the 2-sequence reduction this is
//    exactly Holmes & Durbin 1998's (L_x+1) x (L_y+1) accuracy grid with
//    match / gap-x / gap-y moves; the N-sequence lattice is the Herman et al.
//    2015 generalisation.  See {@link decodeConsensus} for why this guarantees
//    a residue-valid MSA (each residue consumed exactly once) — the key
//    property a naive longest-path over the column-ADJACENCY graph lacks.
//
// 5. TRACEBACK.  Walk back from the goal frontier via the stored predecessor /
//    column pointers to reconstruct the consensus column sequence.  Each
//    consensus column carries its posterior weight as a per-column reliability
//    score in [0, 1].
//
// Complexity: the frontier lattice is explored sparsely — only states reachable
// from the origin through observed columns are materialised, and each of the K
// samples is itself one complete origin->goal path, so the goal is always
// reachable.  For typical posterior traces (sequences that largely agree) the
// reachable-state count is a small multiple of the summed sequence length;
// highly divergent samples can enlarge it, so the search is capped (and throws
// past the cap) rather than risking a blow-up.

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

/** Default cap on the number of distinct candidate columns fed to the
 *  frontier-lattice DP.  A diffuse / well-mixed posterior can produce far more
 *  distinct columns than the true alignment has (each a near-singleton); beyond
 *  this many {@link decodeConsensus} keeps the backbone plus the highest-weight
 *  columns and drops the rest (see the thinning note there).  Bounds the lattice
 *  on high-sequence-count families. */
export const DEFAULT_MAX_CANDIDATE_COLUMNS = 4000;
/** Default per-level beam width for {@link decodeConsensus}.  The N-sequence MEA
 *  frontier lattice is exponential in the number of *independent* indel columns —
 *  single-residue insertions/deletions can be applied in any relative order, so a
 *  realistic posterior (and even one diffuse sample) explodes the state space.
 *  The search is therefore beam-limited: at each total-consumed-count level only
 *  the highest-scoring `beamWidth` frontiers are expanded (the backbone path is
 *  always retained, so the goal stays reachable and the result is a valid MSA).
 *  Turns an exponential decode into O(beamWidth · totalLen · fanout). */
export const DEFAULT_BEAM_WIDTH = 1000;
/** Floor for the (size-adapted) beam width — even a giant high-D family keeps at
 *  least this many frontiers per level beyond the protected backbone. */
export const MIN_BEAM_WIDTH = 4;
/** Target ceiling on total decode work, in (state · O(D)-key) units.  Per state
 *  the DP does O(D) work (scan every sequence's exposed residue, hash the
 *  D-length frontier), and there are ≈ beam · totalLen states, so work ≈
 *  beam · totalLen · D.  The beam is shrunk to keep this under budget: small
 *  alignments stay at {@link DEFAULT_BEAM_WIDTH}; long / high-sequence-count
 *  giants drop toward {@link MIN_BEAM_WIDTH} (≈ the backbone), which is the right
 *  answer for them anyway — a 100+-sequence family with a handful of posterior
 *  samples has no confident column consensus to recover. */
export const DEFAULT_WORK_BUDGET = 30_000_000;
/** Runaway guard on total frontier-lattice states.  With the beam limiting the
 *  work this only trips on a pathological input; {@link decodeMEA} then escalates
 *  the discard threshold and ultimately returns the backbone sample. */
export const DEFAULT_FRONTIER_CAP = 50_000_000;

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
 * Result of the consensus decoding: a single MSA together with per-column
 * reliability scores in [0, 1] (the posterior weight of each chosen column).
 */
export interface ConsensusResult {
  consensus: MSA;
  columnReliabilities: number[];
  /** MEA score: the total posterior weight summed along the chosen alignment. */
  meaScore: number;
}

/**
 * Decodes the maximum-expected-accuracy (MEA) consensus MSA.
 *
 * This is the N-sequence generalisation of the Holmes & Durbin (1998) pairwise
 * "alignment accuracy" dynamic program — equivalently the alignment-DAG MEA of
 * Herman et al. (2015) (full citations in the file header).  The MEA alignment
 * maximises the sum, over its columns, of each column's posterior reliability
 * (its frequency across the K samples), subject to being a **valid** MSA: every
 * residue of every sequence appears in exactly one column, and the columns admit
 * a global order consistent with every sequence's residue order.
 *
 * We compute it as a longest-weighted path over the **frontier lattice**, not
 * over the column-adjacency graph.  A frontier `f = (f_1, …, f_N)` records how
 * many residues of each sequence have been consumed; the path runs from the
 * all-zero frontier to the goal `(L_1, …, L_N)`.  A candidate column `c` (member
 * sequences `M_c` at residue positions `pos_{c,n}`) is *applicable* at `f` iff
 * `f_n = pos_{c,n}` for every member `n ∈ M_c` — it consumes exactly the next
 * unconsumed residue of each member — and applying it advances `f` to
 * `f + 1_{M_c}`.  Since every step advances each member by exactly one and the
 * path spans `0 → (L_1, …, L_N)`, **every residue is consumed exactly once**, so
 * the decoded column sequence is always a valid MSA.
 *
 * This is precisely the property the older column-adjacency longest-path lacked:
 * a path could route SOURCE→X→…→Y→SINK through two columns X, Y that both claim
 * the same residue (reachable transitively even though no single sample contains
 * both), yielding an "alignment" in which a sequence gained or lost residues.
 * The frontier formulation makes that structurally impossible — once a residue
 * is consumed it cannot be exposed again.
 *
 * The lattice is explored sparsely: only frontiers reachable from the origin via
 * observed columns are materialised, and each posterior sample is itself a
 * complete origin→goal path, so the goal is always reachable.  Frontiers are
 * processed in order of increasing total consumed-count — a valid topological
 * order of the lattice, since every applicable column raises the count by
 * `|M_c| ≥ 1`.
 *
 * @param dag The column multiset produced by {@link buildColumnDAG} (used here
 *            for its deduplicated columns and posterior weights; the adjacency
 *            edges are not consulted by the frontier DP).
 * @returns The consensus MSA, per-column reliability scores, and the MEA score.
 */
/** Thrown by {@link decodeConsensus} when the frontier-lattice state count
 *  exceeds its cap (a very divergent posterior).  {@link decodeMEA} catches it
 *  and retries with a higher discard threshold, ultimately falling back to the
 *  single highest-weight sampled alignment. */
export class MEACapExceededError extends Error {}

/**
 * @param opts.minCount    Discard columns appearing in fewer than this many
 *   samples (default 1 = keep all).  Raising it shrinks the lattice on a
 *   divergent posterior — see {@link decodeMEA}, which escalates it.
 * @param opts.requiredKeys Column keys to keep regardless of `minCount` — a
 *   "backbone" of one complete sample, so the goal stays reachable at any
 *   threshold (and the worst case is that one sample's linear path).
 * @param opts.frontierCap  Max lattice states before throwing
 *   {@link MEACapExceededError} (default 5,000,000).
 */
export function decodeConsensus(
  dag: ColumnDAG,
  opts?: { minCount?: number; requiredKeys?: Set<ColumnKey>; frontierCap?: number; maxCandidateColumns?: number; beamWidth?: number },
): ConsensusResult {
  const minCount = opts?.minCount ?? 1;
  const required = opts?.requiredKeys;
  // Collect the sequence (node) set across all candidate columns.
  const nodeSet = new Set<Node>();
  for (const [k, node] of dag.nodes.entries()) {
    if (k === SOURCE_KEY || k === SINK_KEY) continue;
    for (const n of node.column.keys()) nodeSet.add(n);
  }
  if (nodeSet.size === 0) {
    return { consensus: [], columnReliabilities: [], meaScore: 0 };
  }
  const seqNodes = Array.from(nodeSet).sort((a, b) => a - b);
  const dimOf = new Map<Node, number>();
  seqNodes.forEach((n, i) => dimOf.set(n, i));
  const D = seqNodes.length;

  // Candidate columns as (key, weight, member (dim,pos) list); track per-dim lengths.
  type Cand = { key: ColumnKey; column: MSAColumn; weight: number; members: { dim: number; pos: number }[] };
  const allCands: Cand[] = [];
  const L = new Array<number>(D).fill(0);
  for (const [k, node] of dag.nodes.entries()) {
    if (k === SOURCE_KEY || k === SINK_KEY) continue;
    const members: { dim: number; pos: number }[] = [];
    for (const [n, p] of node.column.entries()) {
      const d = dimOf.get(n)!;
      members.push({ dim: d, pos: p });
      if (p + 1 > L[d]) L[d] = p + 1;
    }
    if (members.length === 0) continue; // empty columns carry no residues
    // `L` above is computed from ALL columns (the true per-sequence lengths);
    // the lattice search uses only columns past the discard threshold plus the
    // backbone, so a divergent posterior can be pruned without losing the goal.
    if (node.count >= minCount || required?.has(k)) {
      allCands.push({ key: k, column: node.column, weight: node.weight, members });
    }
  }

  // Thin the candidate set so the frontier lattice cannot blow up combinatorially
  // on a diffuse posterior (which can yield thousands of distinct near-singleton
  // columns).  Always keep the `required` backbone — it guarantees the goal stays
  // reachable — and fill the remainder with the highest-weight columns up to
  // `maxCandidateColumns`.  Dropped columns carry negligible posterior weight
  // (≈1/K each), so the MEA optimum is essentially preserved while the search
  // collapses onto the dominant-mode columns.  Deterministic: weight descending,
  // ties broken by canonical key.
  const maxCands = opts?.maxCandidateColumns ?? DEFAULT_MAX_CANDIDATE_COLUMNS;
  let cands: Cand[];
  if (allCands.length > maxCands) {
    const req: Cand[] = [];
    const rest: Cand[] = [];
    for (const c of allCands) (required?.has(c.key) ? req : rest).push(c);
    rest.sort((a, b) => (b.weight - a.weight) || (a.key < b.key ? -1 : a.key > b.key ? 1 : 0));
    cands = req.concat(rest.slice(0, Math.max(0, maxCands - req.length)));
  } else {
    cands = allCands;
  }

  // Index candidate columns by each member residue (dim:pos), so that at a
  // frontier we only examine columns whose next residue is currently exposed.
  const byResidue = new Map<string, number[]>();
  cands.forEach((c, ci) => {
    for (const { dim, pos } of c.members) {
      const rk = `${dim}:${pos}`;
      let arr = byResidue.get(rk);
      if (!arr) { arr = []; byResidue.set(rk, arr); }
      arr.push(ci);
    }
  });

  const originKey = new Array(D).fill(0).join(',');
  const goalKey = L.join(',');
  const totalLen = L.reduce((a, b) => a + b, 0);

  // Backbone frontier path: greedily apply the `required` (backbone) columns from
  // the origin, recording every frontier visited.  These frontiers are exempt
  // from beam pruning below, so the goal stays reachable at any beam width — the
  // worst case is simply that the decode returns the backbone (a complete, valid
  // sample).  Deterministic: at each step apply the applicable backbone column
  // with the smallest canonical key.
  const protectedFrontiers = new Set<string>();
  if (required && required.size > 0) {
    const reqByResidue = new Map<string, number[]>();
    cands.forEach((c, ci) => {
      if (!required.has(c.key)) return;
      for (const { dim, pos } of c.members) {
        const rk = `${dim}:${pos}`;
        let a = reqByResidue.get(rk); if (!a) { a = []; reqByResidue.set(rk, a); } a.push(ci);
      }
    });
    const f = new Array(D).fill(0);
    let fKey = originKey;
    protectedFrontiers.add(fKey);
    for (let guard = 0; fKey !== goalKey && guard <= totalLen; guard++) {
      let bestCi = -1, bestK = '';
      for (let dim = 0; dim < D; dim++) {
        if (f[dim] >= L[dim]) continue;
        const list = reqByResidue.get(`${dim}:${f[dim]}`);
        if (!list) continue;
        for (const ci of list) {
          const ms = cands[ci].members;
          let ok = true; for (const m of ms) { if (f[m.dim] !== m.pos) { ok = false; break; } }
          if (ok && (bestCi === -1 || cands[ci].key < bestK)) { bestCi = ci; bestK = cands[ci].key; }
        }
      }
      if (bestCi === -1) break;            // backbone incomplete (shouldn't happen)
      for (const m of cands[bestCi].members) f[m.dim]++;
      fKey = f.join(',');
      protectedFrontiers.add(fKey);
    }
  }

  // best[frontier] = max total weight to reach it; back[frontier] = (pred, column).
  const best = new Map<string, number>();
  const back = new Map<string, { from: string; colIdx: number }>();
  best.set(originKey, 0);
  // Frontiers bucketed by total consumed-count; processed in ascending order.
  const buckets: Set<string>[] = Array.from({ length: totalLen + 1 }, () => new Set<string>());
  buckets[0].add(originKey);

  const FRONTIER_CAP = opts?.frontierCap ?? DEFAULT_FRONTIER_CAP;
  // Size-adapt the beam so total decode work (≈ beam · totalLen · D) stays within
  // budget: small alignments keep the full beam; long / high-sequence-count giants
  // shrink it toward the backbone.  The protected backbone keeps the decode valid
  // at any width.
  const beamWidth = opts?.beamWidth
    ?? Math.max(MIN_BEAM_WIDTH, Math.min(DEFAULT_BEAM_WIDTH, Math.floor(DEFAULT_WORK_BUDGET / ((totalLen + 1) * D))));
  let frontierCount = 1;

  for (let s = 0; s <= totalLen; s++) {
    let level: Iterable<string> = buckets[s];
    if (buckets[s].size > beamWidth) {
      // Beam: expand only the top-`beamWidth` frontiers by reach-score (tie-break
      // by key, for determinism), but ALWAYS retain backbone-path frontiers so the
      // goal stays reachable.  Pruned frontiers were never expanded (we prune
      // before expanding), so they have no successors and are safe to free.
      const arr = Array.from(buckets[s]);
      arr.sort((a, b) => (best.get(b)! - best.get(a)!) || (a < b ? -1 : a > b ? 1 : 0));
      const keep = new Set<string>();
      for (let i = 0; i < arr.length && keep.size < beamWidth; i++) keep.add(arr[i]);
      if (protectedFrontiers.size) {
        for (const fk of buckets[s]) if (protectedFrontiers.has(fk)) keep.add(fk);
      }
      for (const fk of buckets[s]) if (!keep.has(fk)) { best.delete(fk); back.delete(fk); }
      level = keep;
    }
    for (const fKey of level) {
      const fScore = best.get(fKey)!;
      const f = fKey.split(',').map(Number);
      const tried = new Set<number>();
      for (let dim = 0; dim < D; dim++) {
        if (f[dim] >= L[dim]) continue;            // sequence already fully consumed
        const list = byResidue.get(`${dim}:${f[dim]}`);
        if (!list) continue;
        for (const ci of list) {
          if (tried.has(ci)) continue;
          tried.add(ci);
          // Applicable iff every member's exposed residue matches the frontier.
          const members = cands[ci].members;
          let ok = true;
          for (const m of members) { if (f[m.dim] !== m.pos) { ok = false; break; } }
          if (!ok) continue;
          const f2 = f.slice();
          for (const m of members) f2[m.dim]++;
          const f2Key = f2.join(',');
          const cand = fScore + cands[ci].weight;
          const prev = best.get(f2Key);
          if (prev === undefined) {
            frontierCount++;
            if (frontierCount > FRONTIER_CAP) {
              throw new MEACapExceededError(
                `decodeConsensus: frontier-lattice search exceeded ${FRONTIER_CAP} states ` +
                `at minCount=${minCount}; raise the discard threshold.`);
            }
            best.set(f2Key, cand);
            back.set(f2Key, { from: fKey, colIdx: ci });
            buckets[f2.reduce((a, b) => a + b, 0)].add(f2Key);
          } else if (cand > prev) {
            best.set(f2Key, cand);
            back.set(f2Key, { from: fKey, colIdx: ci });
          }
        }
      }
    }
    buckets[s].clear();   // frontiers at this count are finalised; free them
  }

  const meaScore = best.get(goalKey);
  if (meaScore === undefined) {
    // Unreachable goal means the samples don't jointly cover every residue,
    // which cannot happen for genuine MSAs — guard loudly rather than emit junk.
    throw new Error('decodeConsensus: goal frontier unreachable (input samples are not valid MSAs over one residue set)');
  }

  // Traceback from goal to origin.
  const pathCols: number[] = [];
  let cur = goalKey;
  while (cur !== originKey) {
    const step = back.get(cur)!;
    pathCols.push(step.colIdx);
    cur = step.from;
  }
  pathCols.reverse();

  const consensus: MSA = [];
  const columnReliabilities: number[] = [];
  for (const ci of pathCols) {
    // Defensive copy so callers can mutate the result without disturbing the DAG.
    consensus.push(new Map(cands[ci].column));
    columnReliabilities.push(cands[ci].weight);
  }

  return { consensus, columnReliabilities, meaScore };
}

/**
 * Convenience: build the column DAG from a list of posterior-sampled MSAs
 * and decode the MEA consensus in one call.
 *
 * @param samples The list of posterior-sampled MSAs
 * @returns The MEA consensus MSA, per-column reliability scores, and the MEA score
 */
/**
 * MEA objective.
 *   - `'tcs'` (default): maximise expected TOTAL-COLUMN score — each column
 *     scores its posterior frequency `P(C)` (expected column-correctness).
 *   - `'sps'`: maximise (an approximation of) expected SUM-OF-PAIRS — scale each
 *     column's posterior weight by its number of ungapped residue pairs
 *     `C(r,2) = r(r-1)/2`, so dense columns (more aligned rows) count more.
 *     This is the column-as-unit approximation `Σ_{pairs∈C} P(a~b) ≈ P(C)·C(r,2)`;
 *     the exact form would weight each pair by its own co-alignment posterior
 *     `P(a~b) ≥ P(C)`.
 */
export type MEAObjective = 'tcs' | 'sps';

export function decodeMEA(
  samples: MSA[],
  objective: MEAObjective = 'tcs',
  opts?: { sampleScores?: number[]; frontierCap?: number; maxCandidateColumns?: number; beamWidth?: number; onDegrade?: (minCount: number) => void },
): ConsensusResult {
  const dag = buildColumnDAG(samples);
  if (objective === 'sps') {
    for (const node of dag.nodes.values()) {
      const r = node.column.size;            // ungapped rows in this column
      node.weight *= (r * (r - 1)) / 2;      // × #pairs (0 for r<2, i.e. singletons)
    }
  }
  // Backbone = the single highest-probability sampled alignment: the one with
  // the largest summed column weight (the posterior-central / MAP-like sample),
  // or the argmax of caller-supplied per-sample scores if given.  Keeping its
  // columns at every threshold guarantees the goal stays reachable, and makes
  // the terminal fallback "return that one sample" — exactly the right answer
  // when the posterior is so diffuse that no column repeats (all weights equal).
  const backbone = representativeSampleKeys(samples, dag, opts?.sampleScores);

  // Graceful degradation for a divergent posterior: escalate the discard
  // threshold (drop columns below `minCount` samples) until the frontier-lattice
  // search fits, instead of throwing.  Always terminates — once `minCount`
  // exceeds every column's count, only the backbone (one sample) remains, whose
  // lattice is a single linear path.
  const maxCount = samples.length;
  let minCount = 1;
  for (;;) {
    try {
      return decodeConsensus(dag, {
        minCount, requiredKeys: backbone,
        frontierCap: opts?.frontierCap, maxCandidateColumns: opts?.maxCandidateColumns,
        beamWidth: opts?.beamWidth,
      });
    } catch (e) {
      if (e instanceof MEACapExceededError && minCount <= maxCount) {
        minCount = minCount < 2 ? 2 : Math.ceil(minCount * 1.7);
        opts?.onDegrade?.(minCount);
        continue;
      }
      // Escalation exhausted, or an unexpected decode failure on a pathological
      // trace (e.g. a beam that pruned the only path to an incomplete backbone):
      // return the representative sample directly — always a valid MSA drawn from
      // the posterior, and never a hang or a crash.  Beam limiting + the protected
      // backbone make this branch effectively unreachable in practice.
      return backboneConsensus(samples, dag, opts?.sampleScores);
    }
  }
}

/** Build a {@link ConsensusResult} directly from the single most-representative
 *  sample (the {@link decodeMEA} backbone) — the guaranteed terminal fallback.
 *  Each chosen column carries its posterior weight as the reliability, and the
 *  MEA score is their sum (consistent with {@link decodeConsensus}). */
function backboneConsensus(samples: MSA[], dag: ColumnDAG, sampleScores?: number[]): ConsensusResult {
  if (samples.length === 0) return { consensus: [], columnReliabilities: [], meaScore: 0 };
  let bestIdx = 0, bestScore = -Infinity;
  samples.forEach((msa, i) => {
    const score = sampleScores ? (sampleScores[i] ?? -Infinity)
      : msa.reduce((s, c) => s + (dag.nodes.get(columnKey(c))?.weight ?? 0), 0);
    if (score > bestScore) { bestScore = score; bestIdx = i; }
  });
  const consensus: MSA = [];
  const columnReliabilities: number[] = [];
  let meaScore = 0;
  for (const c of samples[bestIdx]) {
    const w = dag.nodes.get(columnKey(c))?.weight ?? 0;
    consensus.push(new Map(c));
    columnReliabilities.push(w);
    meaScore += w;
  }
  return { consensus, columnReliabilities, meaScore };
}

/** The column keys of the single most-representative sample (highest summed
 *  column posterior-weight, or argmax `sampleScores` if provided) — a complete,
 *  valid origin→goal path used as the MEA backbone / terminal fallback. */
function representativeSampleKeys(samples: MSA[], dag: ColumnDAG, sampleScores?: number[]): Set<ColumnKey> {
  const keys = new Set<ColumnKey>();
  if (samples.length === 0) return keys;
  let bestIdx = 0, bestScore = -Infinity;
  samples.forEach((msa, i) => {
    const score = sampleScores ? (sampleScores[i] ?? -Infinity)
      : msa.reduce((s, c) => s + (dag.nodes.get(columnKey(c))?.weight ?? 0), 0);
    if (score > bestScore) { bestScore = score; bestIdx = i; }
  });
  for (const c of samples[bestIdx]) keys.add(columnKey(c));
  return keys;
}
