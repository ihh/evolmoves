/**
 * Axis-A move-type policy — canonical STATE featurizer (`doc/plans/nn-movetype-policy.md`, M-A1).
 *
 * The class-head residual `g_θ(class; x)` consumes a FROZEN vector of cheap CANONICAL scalars of the current
 * history `x` — the "what kind of change does this state want" context (n_leaves, alignment length, tree
 * divergence + balance, gappiness).  It is a GRAPH-LEVEL vector (one per state), not a per-candidate one — the
 * structural difference from the axis-C candidate featurizer.
 *
 * CORRECTNESS OBLIGATION (same as axis C): `extractMoveTypeStateFeatures` MUST be a deterministic function of
 * the CANONICAL history — invariant under (a) child-order permutation at every internal node and (b) a
 * consistent leaf relabelling — so `p(m|x)` is well-defined as a function of the STATE, not its node-id
 * representation (the chain can revisit the same physical state with relabelled nodes after topology moves).
 * A non-canonical featurizer silently breaks the move-type selection ratio, and flux DB is provably blind to
 * it ([[flux-db-blind-to-selection-potential]]) — so the invariance test `nn-movetype-features-invariance`
 * is the sole correctness gate.  Every scalar is a leaf/column COUNT, a ratio, or a SORTED-multiset reduction
 * of branch lengths / sequence lengths — none reads a raw node id, child ORDER, or leaf label — so the vector
 * is order/label-invariant by construction (sorted sums are float-order-independent).
 *
 * IMPORTANT — when this featurizer is wired into a live residual (M-A2), it becomes chain-eligible and its
 * transcendentals must route through `Util.*` (the det-math seam).  In M-A1 it is training-data substrate
 * only (not runner-wired), so plain `Math` is used; the one transcendental (`sqrt`, for the branch-length CV)
 * is below the Float32 quantisation of the output anyway.  BUMP {@link MOVETYPE_FEATURE_SCHEMA_VERSION} (never
 * mutate a shipped layout) to add/reorder features so logged trajectories stay replayable.
 */
import { Node, parseBranch, degree } from '../../tree';
import { History, BuildMSA } from '../../history';

/** Feature-schema version — logged move-type trajectory rows carry it so a replay can reject a mismatch. */
export const MOVETYPE_FEATURE_SCHEMA_VERSION = 1;

/** The FROZEN v1 layout.  All canonical (order/label-free).  Appending ⇒ a schema-version bump. */
export const MOVETYPE_FEATURE_NAMES_V1: readonly string[] = [
    'bias',             // constant 1 (unconditional component of the class logits)
    'nLeaves',          // leaf count
    'alignLen',         // MSA column count
    'alignLenPerLeaf',  // alignLen / nLeaves (how "spread" the alignment is)
    'meanBranchLen',    // mean branch length (overall divergence scale)
    'branchLenCV',      // std/mean of branch lengths (clock-ness / heterogeneity, scale-free)
    'gapFrac',          // 1 − residues/(nLeaves·alignLen) (how gappy the alignment is)
    'meanLeafSeqLen',   // mean ungapped leaf sequence length
] as const;
export const MOVETYPE_FEATURE_DIM_V1 = MOVETYPE_FEATURE_NAMES_V1.length;

/**
 * The canonical graph-level state feature vector for the move-type class head.  Deterministic + invariant
 * under child-order permutation and consistent leaf relabelling (sorted-multiset reductions + counts only).
 */
export function extractMoveTypeStateFeatures(history: History): Float32Array {
    // Leaf set (degree 1) — a count, label-free.
    const nodes = new Set<Node>();
    for (const bk of history.tree) { const [a, b] = parseBranch(bk); nodes.add(a); nodes.add(b); }
    const leaves: Node[] = [];
    for (const v of nodes) if (degree(v, history.tree) === 1) leaves.push(v);
    const nLeaves = leaves.length;

    // Branch-length multiset reductions — SORTED so the sums are float-order-independent (invariant).
    const bl = [...history.branchLength.values()].sort((a, b) => a - b);
    let blSum = 0; for (const l of bl) blSum += l;
    const meanBL = bl.length > 0 ? blSum / bl.length : 0;
    let varSum = 0; for (const l of bl) varSum += (l - meanBL) * (l - meanBL);
    const blCV = (bl.length > 0 && meanBL > 0) ? Math.sqrt(varSum / bl.length) / meanBL : 0;

    // Alignment: column count (structure-determined, label-free) + total leaf residues (SORTED sum).
    const alignLen = BuildMSA(history).length;
    const leafLens = leaves.map(v => history.seqLen.get(v) ?? 0).sort((a, b) => a - b);
    let resSum = 0; for (const L of leafLens) resSum += L;
    const meanLeafSeqLen = nLeaves > 0 ? resSum / nLeaves : 0;
    const gapFrac = (nLeaves > 0 && alignLen > 0) ? 1 - resSum / (nLeaves * alignLen) : 0;

    return Float32Array.from([
        1,
        nLeaves,
        alignLen,
        nLeaves > 0 ? alignLen / nLeaves : 0,
        meanBL,
        blCV,
        gapFrac,
        meanLeafSeqLen,
    ]);
}
