/**
 * Axis-A move-type policy — canonical STATE featurizer (`doc/plans/nn-movetype-policy.md`, M-A1/M-A2(b)).
 *
 * The class-head residual `g_θ(class; x)` consumes a FROZEN vector of CANONICAL features of the current
 * history `x`.  It is GRAPH-LEVEL (one per state), not per-candidate — the structural difference from axis C.
 * Two kinds of feature, and the distinction matters (Ian, 2026-07-10):
 *
 *   • STATE-DEPENDENT (vary WITHIN a chain) — the within-chain signal a state-dependent policy exploits:
 *     alignment length + how GAPPY/RAGGED the current alignment is (`gapFrac`, `partialColFrac`,
 *     `colOccupancyEntropy` — a "window onto alignment uncertainty"), and the branch-length dispersion.
 *   • DATASET DESCRIPTORS (constant within a chain, vary ACROSS datasets) — for cross-dataset generalisation
 *     in fresh-sim training: `nLeaves`, `meanLeafSeqLen`, and the compositional {@link extractMoveTypeSeqEmbedding}
 *     (a Mamba encoding of the UNGAPPED leaf sequences — "detect homology even when unaligned").  Constant
 *     within one chain, so blind to within-chain state; they let the policy condition on WHAT KIND of data
 *     this is.
 *
 * CORRECTNESS OBLIGATION (same as axis C): every feature MUST be a deterministic, CANONICAL function of the
 * history — invariant under child-order permutation + leaf relabel — so `p(m|x)` is well-defined as a function
 * of the STATE, not its node-id representation.  Flux DB is blind to a selection-weight bug
 * ([[flux-db-blind-to-selection-potential]]), so the invariance test `nn-movetype-features-invariance` is the
 * sole gate.  Every scalar is a count/ratio/SORTED-multiset reduction; the seq embedding is `encodeSubtreeSSM`
 * (residue-string-sorted mean ⇒ order/label-free).  BUMP {@link MOVETYPE_FEATURE_SCHEMA_VERSION} (never mutate
 * a shipped layout) to add features so logged trajectories stay replayable.
 *
 * Chain-eligible when wired into a live residual: `Math.sqrt` (IEEE-deterministic) is exempt, but the
 * occupancy-entropy `log` routes through `Util.log`, and the SSM's transcendentals route through `Util.*` —
 * so the whole featurizer is det-math-safe.
 */
import { Util } from '../../mathutil';
import { Node, parseBranch, degree } from '../../tree';
import { History, BuildMSA } from '../../history';
import { initSelectiveSSM, encodeSubtreeSSM, SSM_DE } from '../shared/ssm';

/** Feature-schema version — logged move-type trajectory rows carry it so a replay can reject a mismatch.
 *  v2 (2026-07-10): + `partialColFrac`, `colOccupancyEntropy` (alignment-uncertainty) appended after v1. */
export const MOVETYPE_FEATURE_SCHEMA_VERSION = 2;

/** The frozen v1 scalar layout. */
export const MOVETYPE_FEATURE_NAMES_V1: readonly string[] = [
    'bias', 'nLeaves', 'alignLen', 'alignLenPerLeaf', 'meanBranchLen', 'branchLenCV', 'gapFrac', 'meanLeafSeqLen',
] as const;

/** The current scalar layout = v1 ++ the v2 alignment-uncertainty features (APPENDED — never reorder v1). */
export const MOVETYPE_STATE_FEATURE_NAMES: readonly string[] = [
    ...MOVETYPE_FEATURE_NAMES_V1,
    'partialColFrac',      // fraction of MSA columns with 1 ≤ residues < nLeaves (ragged / indel-ambiguous)
    'colOccupancyEntropy', // normalised entropy of the per-column residue-count distribution (alignment raggedness)
] as const;
export const MOVETYPE_STATE_FEATURE_DIM = MOVETYPE_STATE_FEATURE_NAMES.length;
/** The compositional sequence-embedding block dim (appended when `alphabetSize` is supplied). */
export const MOVETYPE_SEQ_EMBED_DIM = SSM_DE;

/** The canonical graph-level STATE scalar vector (all cheap; the alignment-uncertainty scalars are the
 *  within-chain signal).  Deterministic + invariant under child-order permutation and leaf relabel. */
export function extractMoveTypeStateFeatures(history: History): Float32Array {
    const nodes = new Set<Node>();
    for (const bk of history.tree) { const [a, b] = parseBranch(bk); nodes.add(a); nodes.add(b); }
    const leaves: Node[] = [];
    for (const v of nodes) if (degree(v, history.tree) === 1) leaves.push(v);
    const nLeaves = leaves.length;

    // Branch-length reductions (SORTED ⇒ float-order-independent).
    const bl = [...history.branchLength.values()].sort((a, b) => a - b);
    let blSum = 0; for (const l of bl) blSum += l;
    const meanBL = bl.length > 0 ? blSum / bl.length : 0;
    let varSum = 0; for (const l of bl) varSum += (l - meanBL) * (l - meanBL);
    const blCV = (bl.length > 0 && meanBL > 0) ? Math.sqrt(varSum / bl.length) / meanBL : 0;

    // One MSA pass: column count + occupancy stats (partial-column fraction + occupancy entropy) + residues.
    const msa = BuildMSA(history);
    const alignLen = msa.length;
    const occCount = new Map<number, number>();   // #residues-in-column → number of such columns
    let partial = 0;
    for (const col of msa) {
        let occ = 0;
        for (const v of leaves) if (col.has(v)) occ++;
        if (occ >= 1 && occ < nLeaves) partial++;
        occCount.set(occ, (occCount.get(occ) ?? 0) + 1);
    }
    const partialColFrac = alignLen > 0 ? partial / alignLen : 0;
    let ent = 0;
    if (alignLen > 0) for (const c of occCount.values()) { const p = c / alignLen; ent -= p * Util.log(p); }
    // normalise by log(#possible occupancy levels = nLeaves+1) so it sits in [0,1].
    const colOccupancyEntropy = (alignLen > 0 && nLeaves > 0) ? ent / Util.log(nLeaves + 1) : 0;

    const leafLens = leaves.map(v => history.seqLen.get(v) ?? 0).sort((a, b) => a - b);
    let resSum = 0; for (const L of leafLens) resSum += L;
    const meanLeafSeqLen = nLeaves > 0 ? resSum / nLeaves : 0;
    const gapFrac = (nLeaves > 0 && alignLen > 0) ? 1 - resSum / (nLeaves * alignLen) : 0;

    return Float32Array.from([
        1, nLeaves, alignLen, nLeaves > 0 ? alignLen / nLeaves : 0, meanBL, blCV, gapFrac, meanLeafSeqLen,
        partialColFrac, colOccupancyEntropy,
    ]);
}

/** The compositional sequence embedding (`MOVETYPE_SEQ_EMBED_DIM`): the Mamba encoding of the UNGAPPED leaf
 *  sequences (`encodeSubtreeSSM` over ALL leaves — residue-string-sorted mean ⇒ order/label-invariant).  A
 *  DATASET DESCRIPTOR (constant within a chain, varies across datasets) — "detect homology even when
 *  unaligned."  `alphabetSize` = the residue-type count (fixed per run; any fixed value is canonical, the true
 *  size is most expressive). */
export function extractMoveTypeSeqEmbedding(history: History, alphabetSize: number): Float32Array {
    const params = initSelectiveSSM(alphabetSize);
    const leaves = new Set<Node>();
    const nodes = new Set<Node>();
    for (const bk of history.tree) { const [a, b] = parseBranch(bk); nodes.add(a); nodes.add(b); }
    for (const v of nodes) if (degree(v, history.tree) === 1) leaves.add(v);
    return Float32Array.from(encodeSubtreeSSM(history, leaves, params));
}

/** The FULL feature vector: the state scalars, optionally ++ the compositional sequence embedding (when
 *  `alphabetSize` is given).  Dim = `MOVETYPE_STATE_FEATURE_DIM` (+ `MOVETYPE_SEQ_EMBED_DIM` with the embedding). */
export function extractMoveTypeFeatures(history: History, opts?: { alphabetSize?: number }): Float32Array {
    const scalars = extractMoveTypeStateFeatures(history);
    if (opts?.alphabetSize === undefined) return scalars;
    const emb = extractMoveTypeSeqEmbedding(history, opts.alphabetSize);
    const out = new Float32Array(scalars.length + emb.length);
    out.set(scalars, 0); out.set(emb, scalars.length);
    return out;
}

/** Feature dim for a given option (so the class head sizes its weight vectors). */
export function moveTypeFeatureDim(opts?: { alphabetSize?: number }): number {
    return MOVETYPE_STATE_FEATURE_DIM + (opts?.alphabetSize === undefined ? 0 : MOVETYPE_SEQ_EMBED_DIM);
}
