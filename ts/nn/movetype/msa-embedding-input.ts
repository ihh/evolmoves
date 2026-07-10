/**
 * Axis-A move-type MSA-embedding — the TS INPUT-ASSEMBLY half (`doc/plans/nn-movetype-policy.md`, Ian
 * 2026-07-10).  The learnable net (selectssm Mamba → mean-pool → readout MLP → class head) lives in burn and
 * is called for its forward only; THIS is the selectssm-independent input it consumes, assembled on the det
 * seam in TS so the whole thing stays reproducible.
 *
 * The Mamba sees an aligned, tree-augmented MSA as a `(rows = nodes, cols = alignment columns, D)` tensor:
 *   - rows = EVERY node (leaf + internal) — the internal-node marginals inject the tree-structure signal
 *     ("Felsenstein for cheap tree structure"), the leaves the observed sequence.
 *   - per `(node, column)` feature = the node's posterior residue distribution in that column (the PSWM entry,
 *     the softmax of the root-invariant `computeColumnNodeMarginals` γ_v) ++ a GAP channel; an ABSENT node
 *     (gap in that column) is the one-hot gap vector `[0…0, 1]`.  So `D = sub.getSize() + 1`.
 *
 * CANONICALITY (the sole DB gate — flux is blind to a selection-weight bug, [[flux-db-blind-to-selection-potential]]):
 * the posterior marginal at a PHYSICAL node is root-invariant for a reversible Q, and BuildMSA's column order is
 * a function of the alignment, so each physical node's row is a canonical function of the history; the ROWS are
 * then sorted by content (a relabel-invariant key) so the flattened tensor is order/label-invariant.  The
 * marginals are a Felsenstein DP, though, so invariance holds up to the DP's float summation order (which the
 * arbitrary max-id root can perturb) — the invariance TEST measures the actual deviation rather than assuming
 * bit-identity (unlike the exact scalar featurizer).
 */
import { Util, logSumExp } from '../../mathutil';
import { Node, parseBranch } from '../../tree';
import { History, BuildMSA } from '../../history';
import { RateMatrix } from '../../submat';
import { precomputeFelsensteinParams } from '../../felsenstein';
import { computeColumnNodeMarginals } from '../../felsenstein-marginals';
import { ColumnResidues } from '../../msa';

export interface MambaInput {
    /** Row-major `(nodes, cols, featDim)` f32 — the selectssm `bidir_forward` input. */
    data: Float32Array;
    nodes: number;
    cols: number;
    /** `sub.getSize() + 1` (posterior residue distribution ++ gap channel). */
    featDim: number;
}

/** Lexicographic order over row content — the relabel-invariant key for a canonical row order. */
function rowCompare(a: Float32Array, b: Float32Array): number {
    const n = Math.min(a.length, b.length);
    for (let i = 0; i < n; i++) if (a[i] !== b[i]) return a[i] - b[i];
    return a.length - b.length;
}

/**
 * Assemble the `(nodes, cols, sub.getSize()+1)` Mamba input for a history under substitution model `sub`.
 * Rows canonicalised by content; per-`(node,col)` = softmax(γ_v) ++ gap, absent nodes = `[0…0,1]`.
 */
export function assembleMoveTypeMambaInput(history: History, sub: RateMatrix): MambaInput {
    const nodeSet = new Set<Node>();
    for (const bk of history.tree) { const [a, b] = parseBranch(bk); nodeSet.add(a); nodeSet.add(b); }
    const allNodes = [...nodeSet];
    // Arbitrary deterministic root (max id, the project convention); the normalized marginal is root-invariant
    // for reversible Q, so this choice does not change the physical-node rows.
    let root = allNodes[0];
    for (const v of allNodes) if (v > root) root = v;

    const aug = sub.getSize();          // marginal width (augmented alphabet)
    const featDim = aug + 1;            // + gap channel
    const prefels = precomputeFelsensteinParams(sub, history.branchLength, history.tree, root);
    const msa = BuildMSA(history);
    const cols = msa.length;
    const rowLen = cols * featDim;

    // Every row starts as all-gap; present (node,col) cells overwrite with the normalized marginal + gap off.
    const rows = new Map<Node, Float32Array>();
    for (const v of allNodes) {
        const r = new Float32Array(rowLen);
        for (let c = 0; c < cols; c++) r[c * featDim + aug] = 1;   // gap channel on
        rows.set(v, r);
    }
    for (let c = 0; c < cols; c++) {
        const col = msa[c];
        const colResidues = ColumnResidues(col, history.seqs);
        const marg = computeColumnNodeMarginals(prefels, col, colResidues, root, aug - 1);
        for (const [v, gamma] of marg) {
            const lse = logSumExp(gamma);
            const r = rows.get(v)!;
            const base = c * featDim;
            for (let i = 0; i < aug; i++) r[base + i] = Util.exp(gamma[i] - lse);
            r[base + aug] = 0;   // present ⇒ gap off
        }
    }

    // Canonical row order (content-sorted ⇒ order/label-invariant), then flatten.
    const sorted = [...rows.values()].sort(rowCompare);
    const data = new Float32Array(allNodes.length * rowLen);
    for (let i = 0; i < sorted.length; i++) data.set(sorted[i], i * rowLen);
    return { data, nodes: allNodes.length, cols, featDim };
}
