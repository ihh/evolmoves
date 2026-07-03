/**
 * EvolBrews 0D — canonical candidate featurizer for the neural attachment proposal.
 *
 * A regraft candidate `(j, x, edge=(l,n))` on a history `H` is mapped to a FROZEN vector
 * of cheap CANONICAL scalars — the inputs a learned residual `f_θ` (an
 * `attachmentPolicy.candidateScorer`, `\secref{pluggableattach}`) would consume.  The
 * ONE correctness obligation of the whole 0D groundwork lives here:
 *
 *   `extractCandidateFeatures` MUST be a deterministic function of the CANONICAL history
 *   — invariant under (a) child-order permutation at every internal node and (b) a
 *   consistent leaf relabelling — so that the forward selection density `q(c|H)` and the
 *   reverse `q(c'|H')` featurise the corresponding candidate IDENTICALLY.  A non-canonical
 *   featurizer silently breaks the Metropolis–Hastings ratio (flux DB is provably blind to
 *   selection-weight bugs — memory `flux-db-blind-to-selection-potential`), so the
 *   invariance test `nn-features-invariance.test.ts` is the sole correctness gate, not a
 *   statistical one.
 *
 * Every feature below is a COUNT or a branch LENGTH keyed by a canonical (order-free)
 * `BranchKey` or a leaf-count — none reads a raw node id, child ORDER, or leaf label — so
 * the vector is invariant by construction.  The list is FROZEN at v1
 * ({@link FEATURE_SCHEMA_VERSION}); logged trajectories must stay replayable for the
 * offline reward join, so appending a feature is a schema-version bump, never an in-place
 * edit of the v1 layout.
 */
import { Real } from './mathutil';
import { Node, Tree, BranchKey, makeBranchKey, parseBranch, degree } from './tree';
import { History } from './history';
import { bfsNodeDepths } from './mcmc-runner';

/** Frozen feature-schema version.  Logged trajectory rows carry it so a replay can reject
 *  a mismatched featurizer.  BUMP (never mutate the v1 layout) to add/reorder features. */
export const FEATURE_SCHEMA_VERSION = 1;

/** Ordered, human-readable names of the v1 features (index-aligned with the returned
 *  Float32Array).  Exported for the logger's header + the invariance test's diagnostics. */
export const FEATURE_NAMES_V1: readonly string[] = [
    'sSubst',          // β-less carried-homology substitution score of this candidate
    'candidateBranchLen', // length of the target edge (l,n)
    'pendantBranchLen',   // length of the pruned edge (j,x)
    'mergedBranchLen',    // length of the reverse-target merged edge (i,k) [0 if absent]
    'xSubtreeLeafCount',  // number of leaves in the pruned subtree x
    'graphDistJToL',      // graph (edge-count) distance from j to the near endpoint l
] as const;

/** The v1 feature vector length. */
export const FEATURE_DIM_V1 = FEATURE_NAMES_V1.length;

/** Inputs to {@link extractCandidateFeatures}: the prune geometry + the base score.  A
 *  direct read of {@link import('./priors').AttachScorerCtx}'s fields, kept as a local
 *  shape so the featurizer has no import cycle with the scorer-context definition. */
export interface CandidateFeatureInput {
    /** The base history the candidate is scored against. */
    history: History;
    /** The internal node the subtree is pruned from. */
    j: Node;
    /** The pruned subtree root. */
    x: Node;
    /** The near endpoint of the candidate target edge (`j`-reachable). */
    l: Node;
    /** The far endpoint of the candidate target edge. */
    n: Node;
    /** The β-less carried-homology substitution score `s(l,n)` (`-Infinity` if unscorable). */
    sSubst: Real;
}

/** Leaf count of the subtree rooted at `x` when the edge `(j,x)` is cut — i.e. the
 *  number of degree-1 nodes reachable from `x` without traversing `j`.  A pure count
 *  (no node ids leak out), hence leaf-relabel and child-order invariant.  A leaf `x`
 *  itself counts as 1. */
export function prunedSubtreeLeafCount(tree: Tree, j: Node, x: Node): number {
    const cut = makeBranchKey(j, x);
    const seen = new Set<Node>([x]);
    const stack: Node[] = [x];
    while (stack.length > 0) {
        const u = stack.pop()!;
        for (const bk of tree) {
            if (bk === cut) continue;           // never cross the pruned edge
            const [a, b] = parseBranch(bk);
            const v = a === u ? b : (b === u ? a : null);
            if (v !== null && v !== j && !seen.has(v)) { seen.add(v); stack.push(v); }
        }
    }
    let leaves = 0;
    for (const v of seen) if (degree(v, tree) === 1) leaves++;
    // A degree-1 `x` grafted-super-leaf case: the single-node subtree is one leaf.
    return leaves > 0 ? leaves : (seen.size === 1 ? 1 : 0);
}

/**
 * Map a regraft candidate to its FROZEN v1 canonical feature vector.  All fields are
 * order-free branch lengths (keyed by canonical {@link BranchKey}), leaf COUNTS, or the
 * supplied β-less substitution score — so the vector is bit-identical under child-order
 * permutation and consistent leaf relabelling (the sole 0D correctness gate).
 *
 * A missing branch length (the merged (i,k) edge does not exist in `H` before the graft)
 * maps to 0 — a deterministic, canonical default.  Non-finite lengths never occur for a
 * valid history; `sSubst` may be `-Infinity` (unscorable candidate) and is passed through
 * unchanged so downstream can mask it.
 */
export function extractCandidateFeatures(input: CandidateFeatureInput): Float32Array {
    const { history, j, x, l, n, sSubst } = input;
    const bl = history.branchLength;
    const candLen = bl.get(makeBranchKey(l, n)) ?? 0;
    const pendLen = bl.get(makeBranchKey(j, x)) ?? 0;
    // The reverse-target merged edge is (i,k) — i is j's OTHER neighbour, but before the
    // graft it does not exist, so we use the two branches that WOULD merge: the sum of
    // (i,j) and (j,k) over j's non-x neighbours.  Canonical: sum over the (unordered) set
    // of j's non-x incident branch lengths, which is order-free.
    let mergedLen = 0;
    for (const bk of history.tree) {
        const [a, b] = parseBranch(bk);
        const other = a === j ? b : (b === j ? a : null);
        if (other !== null && other !== x) mergedLen += (bl.get(bk) ?? 0);
    }
    const xLeaves = prunedSubtreeLeafCount(history.tree, j, x);
    const depths = bfsNodeDepths(history.tree, j);
    const graphDistJToL = depths.get(l) ?? 0;

    const out = new Float32Array(FEATURE_DIM_V1);
    out[0] = sSubst;
    out[1] = candLen;
    out[2] = pendLen;
    out[3] = mergedLen;
    out[4] = xLeaves;
    out[5] = graphDistJToL;
    return out;
}
