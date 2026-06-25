/**
 * DP-0 — paired-column Felsenstein for the cap-2 TKF-DP coevolution model
 * (LaTeX `\secref{tkfdp-pair-ctmc}`).
 *
 * A 2-element key cluster {i, j} with site-class assignment (n₁, n₂) evolves
 * under a joint CTMC on the k²-state pair alphabet (a, b) — indexed a·k+b.  The
 * pair rate matrix `Q_pair` Boltzmann-modulates the per-class single-site rates
 * `Q^(n₁)`, `Q^(n₂)` by the shared symmetric Potts matrix H
 * (\eqref{tkfdp-qpair-site-a}–\eqref{tkfdp-qpair-double}); its stationary is
 * `π_ab ∝ π_a^(n₁) π_b^(n₂) exp(-H[a,b])` (\eqref{tkfdp-pair-stationary}).
 *
 * Per the spec, "Felsenstein pruning on a pair cluster proceeds exactly as for a
 * singleton column, with per-node CLV vectors of length k² rather than k".  So
 * this reuses the existing single-column Felsenstein (`felsenstein.ts`) verbatim
 * on (a) a fresh k²-size `DenseRateMatrix` (`Q_pair` with the joint equilibrium)
 * and (b) a synthetic joint column whose leaf observation is `res_i·k + res_j`.
 *
 * Validated by the factorable-null reduction (`\secref{tkfdp-reduction}`): at
 * H ≡ 0, `Q_pair = Q₁ ⊕ Q₂` (Kronecker sum) and `π_ab = π_a π_b`, so the joint
 * Felsenstein factorises through the tensor-product leaf observations and
 *   log p_pair(c_i, c_j) = log p_single(c_i; Q₁) + log p_single(c_j; Q₂).
 *
 * Scope (DP-0): the joint column is formed over leaves present in BOTH columns;
 * this is exact when the two columns share a present-node set (gapless or
 * identical-gap pairs).  Marginalising a partner that is absent at some leaves
 * (degenerate-observation handling) is a later refinement and is asserted
 * against here rather than silently mis-scored.
 */
import { Real } from './mathutil';
import { Node, Tree } from './tree';
import { History } from './history';
import { MSAColumn, ColumnNodes, ColumnResidues } from './msa';
import { DenseRateMatrix } from './submat';
import { NodeSymMap, createDummyAlphabetMapping } from './sequence';
import { precomputeFelsensteinParams, ColumnLogProb, BranchExpCache } from './felsenstein';

/**
 * Build the k²×k² pair rate matrix `Q_pair` for class-pair (n₁, n₂) from the two
 * per-class single-site `DenseRateMatrix`es and the shared symmetric Potts matrix
 * `H` (k×k).  Only single-coordinate moves are non-zero (\eqref{tkfdp-qpair-double});
 * the joint equilibrium is `π_ab ∝ π_a π_b exp(-H[a,b])`.  The joint alphabet is a
 * dummy k²-symbol mapping with state `(a,b) ↦ a·k+b`.
 */
export function buildPairRateMatrix(Q1: DenseRateMatrix, Q2: DenseRateMatrix, H: number[][]): DenseRateMatrix {
  const k = Q1.getSize();
  if (Q2.getSize() !== k) throw new Error(`buildPairRateMatrix: Q1/Q2 size mismatch (${k} vs ${Q2.getSize()})`);
  if (H.length !== k || H.some((r) => r.length !== k)) throw new Error(`buildPairRateMatrix: H must be ${k}×${k}`);
  const pi1 = Q1.getEqmProbs(), pi2 = Q2.getEqmProbs();
  const M1 = Q1.getMatrix(), M2 = Q2.getMatrix();
  const k2 = k * k;

  // Joint equilibrium π_ab ∝ π_a π_b exp(-H[a,b]), normalised over the k² states.
  const jointEqm = new Array<number>(k2);
  let z = 0;
  for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) { const p = pi1[a] * pi2[b] * Math.exp(-H[a][b]); jointEqm[a * k + b] = p; z += p; }
  for (let s = 0; s < k2; s++) jointEqm[s] /= z;

  const mapping = createDummyAlphabetMapping(Array.from({ length: k2 }, (_unused, s) => `${Math.floor(s / k)}_${s % k}`));
  const Q = new DenseRateMatrix(mapping, jointEqm);
  for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) {
    const src = a * k + b;
    // (a,b) → (a',b): Q₁[a,a'] · exp(-½(H[a',b] - H[a,b]))   (\eqref{tkfdp-qpair-site-a})
    for (let ap = 0; ap < k; ap++) if (ap !== a) {
      Q.setRate(src, ap * k + b, (M1.get([a, ap]) as number) * Math.exp(-0.5 * (H[ap][b] - H[a][b])));
    }
    // (a,b) → (a,b'): Q₂[b,b'] · exp(-½(H[a,b'] - H[a,b]))   (\eqref{tkfdp-qpair-site-b})
    for (let bp = 0; bp < k; bp++) if (bp !== b) {
      Q.setRate(src, a * k + bp, (M2.get([b, bp]) as number) * Math.exp(-0.5 * (H[a][bp] - H[a][b])));
    }
    // double moves (a≠a' AND b≠b') stay 0 (\eqref{tkfdp-qpair-double}).
  }
  Q.setNegativeDiagonal();
  return Q;
}

/** Joint present-node sets must agree (DP-0 identical-presence scope). */
function sameNodes(a: Set<Node>, b: Set<Node>): boolean {
  if (a.size !== b.size) return false;
  for (const n of a) if (!b.has(n)) return false;
  return true;
}

/**
 * `P_pair(c_i, c_j | history, Q_pair)` — the joint Felsenstein log-probability of
 * a coevolving column pair (\eqref{tkfdp-ppair-marg} inner term).  `colI`/`colJ`
 * are two MSA columns with the SAME present-node set; the leaf observation is the
 * joint residue `res_i·k + res_j`.
 */
export function pairColumnLogProb(
  history: History, root: Node, colI: MSAColumn, colJ: MSAColumn, Qpair: DenseRateMatrix,
  branchExpCache?: BranchExpCache,
): Real {
  const nodesI = ColumnNodes(colI), nodesJ = ColumnNodes(colJ);
  if (!sameNodes(nodesI, nodesJ)) {
    throw new Error('pairColumnLogProb (DP-0): colI and colJ must share a present-node set (identical-presence pairs only)');
  }
  const k = Math.round(Math.sqrt(Qpair.getSize()));
  const resI = ColumnResidues(colI, history.seqs), resJ = ColumnResidues(colJ, history.seqs);
  const jointResidues: NodeSymMap = new Map();
  for (const [node, ri] of resI) {
    const rj = resJ.get(node);
    if (rj === undefined) throw new Error('pairColumnLogProb (DP-0): a leaf has a residue in colI but not colJ');
    jointResidues.set(node, ri * k + rj);
  }
  const params = precomputeFelsensteinParams(Qpair, history.branchLength, history.tree, root, branchExpCache);
  // colI doubles as the joint MSAColumn — same present nodes, the partial-order
  // positions are unused by the Felsenstein column DP.
  return ColumnLogProb(jointResidues, colI, history.tree, params, root);
}
