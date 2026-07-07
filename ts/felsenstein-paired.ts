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
 * Two entry points:
 *   - {@link pairColumnLogProb} — the SAME-presence joint kernel: forms the joint column
 *     over leaves present in BOTH columns and prunes one `Q_pair` over the whole shared
 *     present-set.  Exact when the two columns share a present-node set; it ASSERTS against
 *     a differing present-set rather than silently mis-scoring.
 *   - {@link pairColumnLogProbPartial} — the GENERAL partial-presence kernel
 *     (`\secref{tkfdp-pair-ctmc}`, "Partial presence"): the two columns need NOT share a
 *     present-set.  The coupling is gated PER BRANCH — `Q_pair` only on branches where both
 *     columns are matched (present at both endpoints); a column inserted/deleted on a branch
 *     evolves as a singleton there.  It reduces EXACTLY to {@link pairColumnLogProb} when the
 *     present-sets coincide.  The cap-2 sampler is presence-AGNOSTIC (any two columns may
 *     pair, `\secref{tkfdp-crp-prior}`), so cross-presence pairs route here; the WASM kernel
 *     (`ts/wasm/felsenstein-paired-wasm.ts`) only implements the same-presence case and
 *     returns null for cross-presence, so the host falls back to this TS kernel.
 */
import { Real, logSumExp , Util } from './mathutil';
import { Node, SubtreeRoot, makeBranchKey } from './tree';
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

  // Marginal-consistent joint equilibrium (A1, main.tex \secref{tkfdp},
  // eq:tkfdp-pair-marginal-consistency).  The side potentials h₁,h₂ — here as the
  // multiplicative scalings r=e^{-h₁}, c=e^{-h₂} — are the Sinkhorn/IPF correction
  // that makes the pair stationary marginalise to the per-class backgrounds π₁,π₂,
  // which is what makes the cluster substitution process REVERSIBLE under partial
  // presence (without it, the partial-presence pair likelihood is root-dependent).
  // Kernel K[a,b] = π_a π_b e^{-H[a,b]}; at H≡0, r=c=1 and this reduces exactly to
  // the independent product π₁⊗π₂ (no change to the H=0 / factorable-null path).
  const K: number[][] = [];
  for (let a = 0; a < k; a++) { K[a] = []; for (let b = 0; b < k; b++) K[a][b] = pi1[a] * pi2[b] * Util.exp(-H[a][b]); }
  const r = new Array<number>(k).fill(1), c = new Array<number>(k).fill(1);
  for (let it = 0; it < 1000; it++) {
    let maxErr = 0;
    for (let a = 0; a < k; a++) { let s = 0; for (let b = 0; b < k; b++) s += K[a][b] * c[b]; const rn = s > 0 ? pi1[a] / s : 0; maxErr = Math.max(maxErr, Math.abs(rn - r[a])); r[a] = rn; }
    for (let b = 0; b < k; b++) { let s = 0; for (let a = 0; a < k; a++) s += r[a] * K[a][b]; const cn = s > 0 ? pi2[b] / s : 0; maxErr = Math.max(maxErr, Math.abs(cn - c[b])); c[b] = cn; }
    if (maxErr < 1e-14) break;
  }
  // Fix the Sinkhorn GAUGE (r→rt, c→c/t leaves the joint invariant but rescales the
  // per-coordinate flip rates, so it must be pinned or the generator is ill-defined and
  // not symmetric under column swap).  Normalise so the effective destination distributions
  // π₁^eff ∝ π₁·r and π₂^eff ∝ π₂·c are probabilities — the gauge-invariant convention that
  // matches the bare-π destination used at H≡0.
  let nr = 0, nc = 0;
  for (let a = 0; a < k; a++) nr += pi1[a] * r[a];
  for (let b = 0; b < k; b++) nc += pi2[b] * c[b];
  if (nr > 0) for (let a = 0; a < k; a++) r[a] /= nr;
  if (nc > 0) for (let b = 0; b < k; b++) c[b] /= nc;
  const jointEqm = new Array<number>(k2);
  let z = 0;
  for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) { const p = r[a] * c[b] * K[a][b]; jointEqm[a * k + b] = p; z += p; }
  for (let s = 0; s < k2; s++) jointEqm[s] /= z;

  const mapping = createDummyAlphabetMapping(Array.from({ length: k2 }, (_unused, s) => `${Math.floor(s / k)}_${s % k}`));
  const Q = new DenseRateMatrix(mapping, jointEqm);
  for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) {
    const src = a * k + b;
    // (a,b) → (a',b): S₁[a,a'] · π₁^eff[a'] · exp(-½(H[a',b] - H[a,b])), π₁^eff ∝ π₁ e^{-h₁};
    // M₁[a,a'] already carries the bare π₁[a'] destination, so multiply by r[a'].
    for (let ap = 0; ap < k; ap++) if (ap !== a) {
      Q.setRate(src, ap * k + b, (M1.get([a, ap]) as number) * r[ap] * Util.exp(-0.5 * (H[ap][b] - H[a][b])));
    }
    // (a,b) → (a,b'): M₂[b,b'] · c[b'] · exp(-½(H[a,b'] - H[a,b]))
    for (let bp = 0; bp < k; bp++) if (bp !== b) {
      Q.setRate(src, a * k + bp, (M2.get([b, bp]) as number) * c[bp] * Util.exp(-0.5 * (H[a][bp] - H[a][b])));
    }
    // double moves (a≠a' AND b≠b') stay 0 (\eqref{eq:tkfdp-qpair-double}).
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

/**
 * Caches for {@link pairColumnLogProbPartial}: one length-keyed `log exp(Q·ℓ)` cache
 * per single-site class matrix and for the joint pair matrix, so a sweep that scores
 * many pairs under the same `(Q1, Q2, H)` amortises the matrix exponentials.
 */
export interface PairPartialCaches {
  q1?: BranchExpCache;
  q2?: BranchExpCache;
  pair?: BranchExpCache;
}

/**
 * `P_pair(c_i, c_j | history)` with PARTIAL PRESENCE (`\secref{tkfdp-pair-ctmc}`,
 * "Partial presence"): the two columns need NOT share a present-node set.  The coupling
 * is applied per branch, gated by matching — a column is *matched* on a branch when it is
 * present at both endpoints.  On a branch where BOTH columns are matched the pair evolves
 * under the joint pair CTMC `Q_pair`; on any branch where a column is inserted/deleted
 * (present at only one endpoint, hence not matched) the present column evolves under its
 * single-site CTMC, exactly as a singleton.  The likelihood is a postorder pruning over
 * the UNION present-set `U = P_i ∪ P_j`, with a per-node conditional-likelihood vector of
 * length `k²` where both present and `k` where one present.
 *
 * Each branch's parent→child transition is either the coupled `Q_pair` (both matched) or a
 * PER-COLUMN factorised transition: independently for each column x, `Q_x` if matched
 * (present at both endpoints), the equilibrium `π_x` if inserted (absent at parent, present
 * at child — its insertion prior), a no-op if deleted (present at parent, absent at child —
 * the deleted state is unconstrained below), nothing if absent.  At `H≡0`, `Q_pair` factors
 * into `Q_1 ⊗ Q_2`, so EVERY branch factorises and this reduces to
 * `p_single(c_i) + p_single(c_j)`; when `P_i = P_j` every branch is doubly matched and this
 * equals {@link pairColumnLogProb}.  Subtrees that never overlap (`P_i ∩ P_j = ∅`) carry no
 * coupling and reduce to the independent sum directly.
 */
export function pairColumnLogProbPartial(
  history: History, root: Node, colI: MSAColumn, colJ: MSAColumn,
  Q1: DenseRateMatrix, Q2: DenseRateMatrix, H: number[][], caches?: PairPartialCaches,
): Real {
  const k = Q1.getSize();
  const Pi = ColumnNodes(colI), Pj = ColumnNodes(colJ);
  const resI = ColumnResidues(colI, history.seqs), resJ = ColumnResidues(colJ, history.seqs);

  // No shared present node ⇒ no doubly-matched branch ⇒ the pair is independent.
  let overlap = false;
  for (const n of Pi) if (Pj.has(n)) { overlap = true; break; }
  const p1 = precomputeFelsensteinParams(Q1, history.branchLength, history.tree, root, caches?.q1);
  const p2 = precomputeFelsensteinParams(Q2, history.branchLength, history.tree, root, caches?.q2);
  if (!overlap) {
    return ColumnLogProb(resI, colI, history.tree, p1, root)
         + ColumnLogProb(resJ, colJ, history.tree, p2, root);
  }

  const Qpair = buildPairRateMatrix(Q1, Q2, H);
  const pp = precomputeFelsensteinParams(Qpair, history.branchLength, history.tree, root, caches?.pair);
  const logPi1 = p1.logPi, logPi2 = p2.logPi, logPiPair = pp.logPi;

  const U = new Set<Node>([...Pi, ...Pj]);
  const pairRoot = SubtreeRoot(U, root, history.tree);
  const clv = new Map<Node, Real[]>();   // per node: log-vector, length k² if both present else k

  for (const node of pp.postorderNodes) {
    if (!U.has(node)) continue;
    const bi = Pi.has(node), bj = Pj.has(node);
    const dim = bi && bj ? k * k : k;

    // Initialise with the observation indicator if this node has observed residues
    // (a present leaf), else log 1 (latent internal).  This precedes the child sum so
    // that an OBSERVED node which is also an internal node of the rooted tree — i.e. the
    // root when the root happens to be a leaf — contributes BOTH its observation and its
    // subtree, exactly as `computeFelsensteinMatrix` does.
    const vec = new Array<Real>(dim).fill(0);
    const ri = resI.get(node), rj = resJ.get(node);
    if (ri !== undefined || rj !== undefined) {
      vec.fill(-Infinity);
      if (bi && bj) vec[(ri as number) * k + (rj as number)] = 0;
      else if (bi) vec[ri as number] = 0;
      else vec[rj as number] = 0;
    }

    for (const child of (pp.parentToChildrenMap.get(node) ?? [])) {
      if (!U.has(child)) continue;
      const ci = Pi.has(child), cj = Pj.has(child);
      const childVec = clv.get(child)!;
      const bk = makeBranchKey(node, child);
      const contrib = new Array<Real>(dim).fill(-Infinity);

      if (bi && bj && ci && cj) {
        // Both matched ⇒ the coupled joint transition.
        const logQp = pp.branchMatrixLogExponentials.get(bk)![0];
        for (let s = 0; s < dim; s++) {
          const terms: Real[] = [];
          for (let t = 0; t < k * k; t++) terms.push((logQp.get([s, t]) as number) + childVec[t]);
          contrib[s] = logSumExp(terms);
        }
      } else {
        // Factorised per column.  i status: matched / inserted / deleted / absent.
        const iMatched = bi && ci, jMatched = bj && cj;
        const iInserted = !bi && ci, jInserted = !bj && cj;
        const logQ1b = iMatched ? (p1.branchMatrixLogExponentials.get(bk)![0]) : undefined;
        const logQ2b = jMatched ? (p2.branchMatrixLogExponentials.get(bk)![0]) : undefined;
        const cDimJ = cj ? k : 1;   // child state stride: (a_c, b_c) ↦ a_c*cDimJ + b_c
        for (let s = 0; s < dim; s++) {
          const an = bi && bj ? Math.floor(s / k) : (bi ? s : -1);   // i state at node (−1 = absent)
          const bn = bi && bj ? s % k : (bj ? s : -1);               // j state at node
          const terms: Real[] = [];
          for (let ac = 0; ac < (ci ? k : 1); ac++) {
            for (let bc = 0; bc < (cj ? k : 1); bc++) {
              // Per-branch transition+birth factor.  A1 (main.tex \secref{tkfdp}):
              // a column INSERTED on a branch where its partner is present draws from the
              // pair stationary's conditional/joint (conditional-Boltzmann insertion), not
              // the bare per-class equilibrium.  Marginal-consistency makes π1=Σ_b π_J(·,b),
              // π2=Σ_a π_J(a,·), so log π_J(ac|bc)=logJ−logPi2[bc], log π_J(bc|ac)=logJ−logPi1[ac].
              let birth: Real;
              if (ci && cj) {
                // Both present at child; each is matched or inserted (both-matched is the
                // coupled branch above), so ≥1 is an insertion joining a present partner.
                const logJ = logPiPair[ac * k + bc];
                if (iInserted && jInserted) birth = logJ;                                              // joint birth π_J(ac,bc)
                else if (iInserted) birth = (logJ - logPi2[bc]) + (logQ2b!.get([bn, bc]) as number);    // i born π_J(ac|bc), j matched
                else if (jInserted) birth = (logQ1b!.get([an, ac]) as number) + (logJ - logPi1[ac]);    // j born π_J(bc|ac), i matched
                else birth = (logQ1b!.get([an, ac]) as number) + (logQ2b!.get([bn, bc]) as number);    // both matched (unreachable here)
              } else if (ci) {
                birth = iMatched ? (logQ1b!.get([an, ac]) as number) : (iInserted ? logPi1[ac] : 0);   // i alone: matched ⇒ Q1, inserted (no partner) ⇒ bare π1
              } else if (cj) {
                birth = jMatched ? (logQ2b!.get([bn, bc]) as number) : (jInserted ? logPi2[bc] : 0);
              } else {
                birth = 0;   // neither present at child
              }
              terms.push(birth + childVec[ac * cDimJ + bc]);
            }
          }
          contrib[s] = logSumExp(terms);
        }
      }
      for (let s = 0; s < dim; s++) vec[s] += contrib[s];
    }
    clv.set(node, vec);
  }

  // Root prior at the union's subtree root: equilibrium of the columns present there.
  const rootVec = clv.get(pairRoot)!;
  const ri = Pi.has(pairRoot), rj = Pj.has(pairRoot);
  const terms: Real[] = [];
  if (ri && rj) for (let s = 0; s < k * k; s++) terms.push(logPiPair[s] + rootVec[s]);
  else if (ri) for (let a = 0; a < k; a++) terms.push(logPi1[a] + rootVec[a]);
  else for (let b = 0; b < k; b++) terms.push(logPi2[b] + rootVec[b]);
  return logSumExp(terms);
}
