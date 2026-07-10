/**
 * EvolBrew 0D — canonical candidate featurizer for the neural attachment proposal.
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
import { Real } from '../../mathutil';
import { Node, Tree, BranchKey, makeBranchKey, parseBranch, degree } from '../../tree';
import { History } from '../../history';
import { bfsNodeDepths } from '../../mcmc-runner';
import { BiSSMParams, encodeSubtreeSSM, initSelectiveSSM, SSM_DE } from '../shared/ssm';

/** Feature-schema version.  Logged trajectory rows carry it so a replay can reject a mismatched
 *  featurizer.  BUMP (never mutate a shipped layout) to add/reorder features.
 *  v2 (2026-07-03): the branch-length + count + distance features are now SCALE-INVARIANT (normalised
 *  by the tree's own mean branch length / leaf count / graph radius), so a weight learned on one Pfam
 *  family's divergence scale TRANSFERS to a family at a different scale — the diagnosed v1 transfer killer.
 *  v3 (2026-07-03): + `sSubstRankFrac` — the candidate's normalised RANK within the candidate set's sSubst
 *  ordering.  A NONLINEAR, scale-invariant transform of the base score that a linear-in-sSubst policy
 *  cannot express (`β·sSubst` is affine); lets the residual encode ordinal preference ("favour the top
 *  candidates regardless of the likelihood gap").  Needs the candidate-set sSubst (`setSSubst`); absent ⇒
 *  neutral 0.5.  A constant-per-set feature would cancel in the softmax — rank varies per candidate. */
export const FEATURE_SCHEMA_VERSION = 3;

/** Ordered, human-readable names of the features (index-aligned with the returned Float32Array).
 *  Symbol kept as `_V1` for import stability across the nn-kernel tooling; it holds the v2 layout
 *  (see {@link FEATURE_SCHEMA_VERSION}).  Exported for the logger header + the invariance test. */
export const FEATURE_NAMES_V1: readonly string[] = [
    'sSubst',          // β-less carried-homology substitution score (the anchor / base logit; freeze for transfer)
    'candBLnorm',      // candidate edge length / MEAN tree branch length  (scale-invariant)
    'pendBLnorm',      // pruned edge length / mean tree branch length     (scale-invariant)
    'mergedBLnorm',    // reverse-merged edge length / mean tree branch length
    'xLeafFrac',       // pruned-subtree leaves / TOTAL leaves             (size-invariant)
    'graphDistNorm',   // graph distance j→l / MAX graph distance from j   (position, size-invariant)
    'candIsTerminal',  // 1 if the far endpoint n is a leaf (terminal target edge) else 0
    'sSubstRankFrac',  // normalised rank of this candidate's sSubst in the set (0=worst..1=best); NONLINEAR
] as const;

/** The v1 feature vector length. */
export const FEATURE_DIM_V1 = FEATURE_NAMES_V1.length;

/** Inputs to {@link extractCandidateFeatures}: the prune geometry + the base score.  A
 *  direct read of {@link import('../../priors').AttachScorerCtx}'s fields, kept as a local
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
    /** The FULL candidate-set sSubst array (this candidate's value included), for the rank feature.
     *  Order-independent (rank is over VALUES) ⇒ invariant.  Absent ⇒ rank defaults to a neutral 0.5. */
    setSSubst?: Real[];
}

/** The leaf SET of the subtree rooted at `x` when the edge `(j,x)` is cut — the degree-1 nodes reachable
 *  from `x` without traversing `j`.  A root-free undirected BFS (no arbitrary max-id root, unlike
 *  `Leaves()`/`Descendants()`), returning a Set built by membership (order-free) — so the residue-string-
 *  sorted SSM aggregation over it is relabel- and child-order-invariant.  A degree-1 `x` (a leaf pruned as a
 *  single-node subtree) is itself the one leaf.  Shared by the leaf COUNT feature and the SSM subtree encoder
 *  (`ts/nn-ssm.ts`); the symmetric candidate-KEY region uses `prunedSubtreeLeafSet(tree, l, n)`. */
export function prunedSubtreeLeafSet(tree: Tree, j: Node, x: Node): Set<Node> {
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
    const leaves = new Set<Node>();
    for (const v of seen) if (degree(v, tree) === 1) leaves.add(v);
    // A degree-1 `x` grafted-super-leaf case: the single-node subtree is one leaf.
    if (leaves.size === 0 && seen.size === 1) leaves.add(x);
    return leaves;
}

/** Leaf count of the subtree rooted at `x` when the edge `(j,x)` is cut.  A pure count (no node ids leak
 *  out), hence leaf-relabel and child-order invariant. */
export function prunedSubtreeLeafCount(tree: Tree, j: Node, x: Node): number {
    return prunedSubtreeLeafSet(tree, j, x).size;
}

/** Ordered names of the per-PRUNE context features (the attention query input `g`).  Per-prune (same for
 *  every candidate of a given (j,x)) ⇒ they condition the query, not the softmax over candidates. */
export const CONTEXT_FEATURE_NAMES: readonly string[] = [
    'bias',            // constant 1 (lets the query have an unconditional component)
    'xLeafFrac',       // pruned-subtree leaves / total leaves (how big a subtree is being moved)
    'nCandFrac',       // #candidate edges / (2·nLeaves) (how much attachment freedom)
    'detachDegFrac',   // degree(j) / nLeaves (how connected the detachment point is)
] as const;
export const CONTEXT_DIM = CONTEXT_FEATURE_NAMES.length;

/** The per-PRUNE context vector `g` for the attention query — a deterministic, order-free function of the
 *  history + (j, x) + candidate count.  Same invariance obligation as {@link extractCandidateFeatures}. */
export function extractContextFeatures(history: History, j: Node, x: Node, nCandidates: number): number[] {
    const nodes = new Set<Node>();
    for (const bk of history.tree) { const [a, b] = parseBranch(bk); nodes.add(a); nodes.add(b); }
    let totalLeaves = 0;
    for (const v of nodes) if (degree(v, history.tree) === 1) totalLeaves++;
    const xLeaves = prunedSubtreeLeafCount(history.tree, j, x);
    return [
        1,
        totalLeaves > 0 ? xLeaves / totalLeaves : 0,
        totalLeaves > 0 ? nCandidates / (2 * totalLeaves) : 0,
        totalLeaves > 0 ? degree(j, history.tree) / totalLeaves : 0,
    ];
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
    // Scale normaliser: MEAN tree branch length (a mean over canonical BranchKeys ⇒ order-free ⇒
    // invariant).  Dividing the branch-length features by it makes them dimensionless, so a learned
    // weight transfers across families of different divergence scale.  Guard the degenerate 0.
    let blSum = 0, blCount = 0;
    for (const v of bl.values()) { blSum += v; blCount++; }
    const meanBL = (blCount > 0 && blSum > 0) ? blSum / blCount : 1;

    const candLen = bl.get(makeBranchKey(l, n)) ?? 0;
    const pendLen = bl.get(makeBranchKey(j, x)) ?? 0;
    // reverse-target merged edge: sum of j's non-x incident branch lengths (order-free set).
    let mergedLen = 0;
    for (const bk of history.tree) {
        const [a, b] = parseBranch(bk);
        const other = a === j ? b : (b === j ? a : null);
        if (other !== null && other !== x) mergedLen += (bl.get(bk) ?? 0);
    }
    const xLeaves = prunedSubtreeLeafCount(history.tree, j, x);
    // total leaves (order-free count of degree-1 nodes) for size-invariant normalisation.
    const nodes = new Set<Node>();
    for (const bk of history.tree) { const [a, b] = parseBranch(bk); nodes.add(a); nodes.add(b); }
    let totalLeaves = 0;
    for (const v of nodes) if (degree(v, history.tree) === 1) totalLeaves++;

    const depths = bfsNodeDepths(history.tree, j);
    const graphDistJToL = depths.get(l) ?? 0;
    let maxDist = 0;
    for (const d of depths.values()) if (d > maxDist) maxDist = d;

    // rank of this candidate's sSubst within the set (0 = lowest score .. 1 = highest); fractional for ties.
    // A NONLINEAR, scale-invariant read of the base score.  Over VALUES ⇒ node-relabel/order invariant.
    let rankFrac = 0.5;
    const set = input.setSSubst;
    if (set && set.length > 1) {
        let below = 0, ties = 0;
        for (const s of set) { if (s < sSubst) below++; else if (s === sSubst) ties++; }
        rankFrac = (below + (ties > 0 ? (ties - 1) / 2 : 0)) / (set.length - 1);
        if (!Number.isFinite(rankFrac)) rankFrac = 0.5;
    }

    const out = new Float32Array(FEATURE_DIM_V1);
    out[0] = sSubst;                                                  // anchor (base logit); freeze for transfer
    out[1] = candLen / meanBL;                                       // scale-invariant
    out[2] = pendLen / meanBL;
    out[3] = mergedLen / meanBL;
    out[4] = totalLeaves > 0 ? xLeaves / totalLeaves : 0;            // size-invariant
    out[5] = maxDist > 0 ? graphDistJToL / maxDist : 0;              // position, size-invariant
    out[6] = degree(n, history.tree) === 1 ? 1 : 0;                  // terminal target edge?
    out[7] = rankFrac;                                               // NONLINEAR ordinal read of sSubst
    return out;
}

// ---------------------------------------------------------------------------
// Selective-SSM attention inputs (`\secref{nnssm}`) — the geometry featurizers COMPOSED with the SSM
// subtree embeddings into the attention query `g` and key `f_c`.  The SSM block is a Float64 attention input
// (NOT part of the logged Float32 geometry vector — it is recomputed from the history's ungapped sequences,
// which the featuriser reads canonically).  Both blocks are canonical, so the composed residual preserves the
// MH ratio (the sole obligation of `\secref{nnresidual}`); the full-pipeline invariance is gated by
// `nn-ssm-invariance.test.ts` (attention-residual case) / `nn-features-invariance.test.ts`.
// ---------------------------------------------------------------------------

/** Per-MOVE selective-SSM context: the frozen params + a fresh `Node → embedding` cache (each leaf encoded
 *  ONCE across the query subtree and all candidate key subtrees). */
export interface SSMContext { params: BiSSMParams; rowCache: Map<Node, number[]>; }

/** Build a fresh per-move SSM context for an alphabet of size `Din` (params memoised by (seed,Din)).
 *  PARKED (Ian, 2026-07-10): `ts/nn/shared/ssm.ts` is the deprecated hand-rolled Mamba TOY.  Axis-C must
 *  migrate to the REAL selectssm Mamba (single-source burn, as axis-A now is — see nn-kernel-status) before
 *  use; this throws LOUDLY until then. */
export function makeSSMContext(Din: number, opts?: { seed?: number }): SSMContext {
    throw new Error(
        'Axis-C selective-SSM featurizer is PARKED — ts/nn/shared/ssm.ts is a deprecated hand-rolled Mamba toy; '
        + 'migrate axis-C to the real selectssm Mamba (single-source burn, like axis-A) before use. See the '
        + 'nn-kernel-status memory. Remove this guard in ts/nn/attach/features.ts:makeSSMContext once migrated.',
    );
    return { params: initSelectiveSSM(Din, opts), rowCache: new Map<Node, number[]>() };
}

/** The attention QUERY dimension when the SSM block is present: geometry context ⊕ SSM (`{@link CONTEXT_DIM}`
 *  + `{@link SSM_DE}` = 20). */
export const ATTENTION_CONTEXT_DIM = CONTEXT_DIM + SSM_DE;
/** The attention KEY dimension when the SSM block is present: geometry candidate ⊕ SSM (`{@link
 *  FEATURE_DIM_V1}` + `{@link SSM_DE}` = 24). */
export const ATTENTION_CANDIDATE_DIM = FEATURE_DIM_V1 + SSM_DE;

/** Attention QUERY vector `g`: the geometry context features, optionally followed by the SSM embedding of the
 *  PRUNED subtree `S(x)` (leaves reachable from `x` without crossing `j`).  `ssm` absent ⇒ geometry only
 *  (length {@link CONTEXT_DIM}); present ⇒ length {@link ATTENTION_CONTEXT_DIM}.  Float64. */
export function attentionQueryFeatures(
    history: History, j: Node, x: Node, nCandidates: number, ssm?: SSMContext,
): number[] {
    const g = extractContextFeatures(history, j, x, nCandidates);
    if (!ssm) return g;
    return g.concat(encodeSubtreeSSM(history, prunedSubtreeLeafSet(history.tree, j, x), ssm.params, ssm.rowCache));
}

/** Attention KEY vector `f_c`: the geometry candidate features, optionally followed by the SSM embedding of
 *  the CANDIDATE REGION `S(c)` (the far side of the candidate edge — leaves reachable from `n` without
 *  crossing `l`, the mirror of the query's pruned subtree).  `ssm` absent ⇒ geometry only (length {@link
 *  FEATURE_DIM_V1}); present ⇒ length {@link ATTENTION_CANDIDATE_DIM}.  Float64. */
export function attentionKeyFeatures(input: CandidateFeatureInput, ssm?: SSMContext): number[] {
    const f = Array.from(extractCandidateFeatures(input));
    if (!ssm) return f;
    return f.concat(encodeSubtreeSSM(input.history, prunedSubtreeLeafSet(input.history.tree, input.l, input.n), ssm.params, ssm.rowCache));
}
