/**
 * Holmes-Rubin (2002) expectation E-step for the GTR substitution process on a
 * `History`: posterior-expected substitution counts `N_ij` and dwell times `T_i`
 * (marginalised over ancestral states), plus the substitution log-likelihood and
 * the root-state occupancy.  These are the sufficient statistics of the
 * data-informed block-Gibbs move (`\secref{subparamgibbs}`).
 *
 * Method (validated against Monte Carlo in `ts/experiments/diag-hr-*.ts`):
 *  - symmetrise the reversible generator S = D^½ Q D^-½ = U Λ Uᵀ;
 *  - per branch, the endpoint-conditioned integral
 *      I_ij^{ab}(t) = (√(π_i π_b)/√(π_a π_j)) Σ_kl U_ak U_ik U_jl U_bl J^{kl}(t),
 *      J^{kl}(t) = ∫₀ᵗ e^{λk s} e^{λl(t−s)} ds;
 *  - marginalise ancestral states by inside-outside; the P_ab(t) factor cancels,
 *    leaving, in the eigenbasis (Otil_k = Σ_a o(a) U_ak/√π_a, Itil_l = Σ_b in(b) U_bl √π_b),
 *      T_i = (UGUᵀ)_ii,  N_ij = Q_ij (√π_i/√π_j) (UGUᵀ)_ij,
 *    where G = Σ_cols Σ_branches J(t)∘(Otil⊗Itil) / Z_col.
 *
 * Only leaves carry observations (internal nodes are always marginalised); a valid
 * MSA column's present nodes form a CONNECTED induced subtree (a residue cannot be
 * in a child without its parent unless inserted, which roots the subtree), so the
 * induced subtree is run directly with no branch contraction.  Per-node rescaling
 * keeps protein-scale histories from underflowing.
 */
import * as math from 'mathjs';
import { History, BuildMSA } from '../history';
import { ColumnNodes, ColumnResidues, MSAColumn } from '../msa';
import { Node, Children, parseBranch, makeBranchKey, GetTreeNodes } from '../tree';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { Real, logSumExp , Util } from '../mathutil';
import { symEigWasm } from '../wasm/symeig-wasm';
import { desymExpRatio } from '../desym';

export interface HolmesRubinStats {
  /** substitution log-likelihood Σ_cols log Z_col */
  logL: Real;
  /** posterior-expected i→j substitution counts, summed over columns × branches */
  Nij: Real[][];
  /** posterior-expected dwell time in state i, summed over columns × branches */
  Ti: Real[];
  /** expected root-state occupancy s_i (Σ_cols P(inducedRoot = i | data)) */
  rootOcc: Real[];
}

interface Eig { lam: Real[]; U: Real[][]; sq: Real[]; }

function symEig(Q: number[][], pi: number[], A: number): Eig {
  const sq = pi.map(Math.sqrt);
  // Prefer the Rust engine's reversible eigensolve (`nalgebra::SymmetricEigen`, via WASM) — it is
  // BIT-IDENTICAL to the engine's Holmes-Rubin E-step AND cross-runtime DETERMINISTIC (unlike mathjs
  // `math.eigs`, an iterative QR whose last bit differs V8 vs JSC and vs nalgebra).  This is the SAME
  // "WASM-everywhere" fix the reversible `exp(Q·t)` already applies to the likelihood: the E-step's
  // eigensolve was the LAST unshared one, which leaked ~1 ULP into the per-class profile-mixture
  // block-Gibbs proposal densities (`doc/findings/rust-port-cmixture-estep-eigensolve-1ulp-2026-09-30.md`).
  // `sym_eig` rebuilds the symmetrised S from Q+pi identically to the mathjs branch below ⇒ the
  // decomposed matrix is bit-identical; the eigenbasis order is nalgebra's (the E-step reconstruction is
  // order-invariant).  Falls back to mathjs when the WASM kernel is unavailable (fresh checkout / browser
  // pre-init), where there is no engine to match anyway.
  const we = symEigWasm(Q, pi);
  if (we) return { lam: we.lam, U: we.U, sq };
  // Floor √π_j in the symmetrising division (sibling of the freqBlockGibbs ρ=Q/π fix):
  // a frequency π_j≈0 on a hot rung gives sq[j]=0 → Q_ij·sq[i]/0 = 0·∞ = NaN.  No-op for
  // any normal π; keeps the symmetric S finite so the E-step yields finite stats.
  const S = Array.from({ length: A }, (_, i) => Array.from({ length: A }, (_, j) => sq[i] * Q[i][j] / Math.max(sq[j], 1e-150)));
  for (let i = 0; i < A; i++) for (let j = i + 1; j < A; j++) { const m = 0.5 * (S[i][j] + S[j][i]); S[i][j] = m; S[j][i] = m; }
  const e: any = math.eigs(S).eigenvectors;
  const lam: number[] = new Array(A); const U: number[][] = Array.from({ length: A }, () => new Array(A).fill(0));
  for (let k = 0; k < A; k++) {
    lam[k] = typeof e[k].value === 'number' ? e[k].value : e[k].value.re;
    const v = Array.isArray(e[k].vector) ? e[k].vector : e[k].vector.toArray();
    for (let i = 0; i < A; i++) U[i][k] = typeof v[i] === 'number' ? v[i] : v[i].re;
  }
  return { lam, U, sq };
}

/** Choose a deterministic root: the lowest-indexed maximum-degree internal node. */
export function chooseRoot(history: History): Node {
  const nodes = [...GetTreeNodes(history.tree)];
  const deg = new Map<Node, number>();
  for (const bk of history.tree) { const [a, b] = parseBranch(bk); deg.set(a, (deg.get(a) ?? 0) + 1); deg.set(b, (deg.get(b) ?? 0) + 1); }
  let best = nodes[0], bestDeg = -1;
  for (const n of nodes) { const d = deg.get(n) ?? 0; if (d > bestDeg || (d === bestDeg && n < best)) { if (d >= 2) { best = n; bestDeg = d; } } }
  return best;
}

export function holmesRubinEStep(history: History, sub: DenseRateMatrix): HolmesRubinStats {
  const A = sub.getSize();
  const pi = sub.getEqmProbs();
  const Mq = sub.getMatrix();
  const Q: number[][] = Array.from({ length: A }, (_, i) => Array.from({ length: A }, (_, j) => Mq.get([i, j]) as number));
  const { lam, U, sq } = symEig(Q, pi, A);

  // root + global parent map
  const root = chooseRoot(history);
  const childrenOf = new Map<Node, Node[]>();
  const parentOf = new Map<Node, Node>();
  { const seen = new Set<Node>([root]); const stack = [root];
    while (stack.length) { const n = stack.pop()!; const kids = Children(n, history.tree, root); childrenOf.set(n, kids); for (const c of kids) if (!seen.has(c)) { seen.add(c); parentOf.set(c, n); stack.push(c); } } }

  // per-branch P(t) and J(t), keyed by child node (branch parent→child)
  const Pb = new Map<Node, number[][]>(); const Jb = new Map<Node, number[][]>();
  const branchLen = (c: Node): number => history.branchLength.get(makeBranchKey(parentOf.get(c)!, c))!;
  for (const c of parentOf.keys()) {
    const t = branchLen(c);
    // `P(t) = exp(Q·t)` via the SHARED, GUARDED de-symmetrisation (`ts/desym.ts`, task #190 stage
    // 2).  This expression used to be written out here AND in the sibling below, neither of them
    // covered by the PI_COND_FLOOR guard that `exp(Q·t)` has had since task #189.
    Pb.set(c, desymExpRatio(Q, pi, U, lam, A, t));
    Jb.set(c, Array.from({ length: A }, (_, k) => Array.from({ length: A }, (_, l) => Math.abs(lam[k] - lam[l]) < 1e-9 ? t * Util.exp(lam[k] * t) : (Util.exp(lam[k] * t) - Util.exp(lam[l] * t)) / (lam[k] - lam[l]))));
  }

  const Gtot: number[][] = Array.from({ length: A }, () => new Array(A).fill(0));
  const rootOcc = new Array(A).fill(0);
  let logL = 0;

  const msa = BuildMSA(history);
  for (const col of msa) {
    const present = ColumnNodes(col);
    if (present.size === 0) continue;
    const residues = ColumnResidues(col, history.seqs);   // leaves only
    // induced parent/children within present nodes; induced root = present node
    // whose global parent is absent (or is the global root).
    const indChildren = new Map<Node, Node[]>(); let indRoot: Node | undefined;
    for (const n of present) {
      const p = parentOf.get(n);
      if (p === undefined || !present.has(p)) indRoot = (indRoot === undefined || n < indRoot) ? n : indRoot;
      else indChildren.set(p, [...(indChildren.get(p) ?? []), n]);
    }
    if (indRoot === undefined) continue;
    // postorder of the induced subtree
    const post: Node[] = []; const stack: [Node, boolean][] = [[indRoot, false]];
    while (stack.length) { const [n, done] = stack.pop()!; if (done) { post.push(n); continue; } stack.push([n, true]); for (const c of (indChildren.get(n) ?? [])) stack.push([c, false]); }

    // inside (scaled to sum 1 per node; track log-scale)
    const inV = new Map<Node, number[]>(); const logScaleIn = new Map<Node, number>();
    const isLeaf = (n: Node) => (indChildren.get(n)?.length ?? 0) === 0;
    for (const n of post) {
      let v: number[];
      if (isLeaf(n)) {
        const r = residues.get(n);
        v = (r === undefined || r < 0 || r >= A) ? new Array(A).fill(1) : Array.from({ length: A }, (_, a) => a === r ? 1 : 0);
      } else {
        v = new Array(A).fill(1);
        for (const c of indChildren.get(n)!) { const P = Pb.get(c)!, ic = inV.get(c)!; for (let a = 0; a < A; a++) { let s = 0; for (let b = 0; b < A; b++) s += P[a][b] * ic[b]; v[a] *= s; } }
      }
      let sum = 0; for (let a = 0; a < A; a++) sum += v[a];
      let ls = 0; if (sum > 0) { for (let a = 0; a < A; a++) v[a] /= sum; ls = Util.log(sum); }
      let childScale = 0; for (const c of (indChildren.get(n) ?? [])) childScale += logScaleIn.get(c)!;
      inV.set(n, v); logScaleIn.set(n, ls + childScale);
    }
    let zRoot = 0; for (let a = 0; a < A; a++) zRoot += pi[a] * inV.get(indRoot)![a];
    const logZ = Util.log(zRoot) + logScaleIn.get(indRoot)!;
    logL += logZ;
    // A column with zero root likelihood (zRoot=0, e.g. all root-profile mass on a
    // residue whose frequency drifted to ~0 on a hot rung) contributes −∞ to logL and
    // ZERO to the expected counts.  Skip it — otherwise rootOcc/zRoot = …/0 = NaN and
    // the eigenbasis weight w = exp(·−logZ) = exp(+∞) = ∞ poison the E-step.
    if (!Number.isFinite(logZ)) continue;
    for (let a = 0; a < A; a++) rootOcc[a] += pi[a] * inV.get(indRoot)![a] / zRoot;

    // outside (scaled). outVroot = π; outInto_c(a) = outV[parent](a) Π_{siblings} msg_s(a).
    const outV = new Map<Node, number[]>(); const logScaleOut = new Map<Node, number>();
    const outInto = new Map<Node, number[]>(); const logScaleInto = new Map<Node, number>();
    outV.set(indRoot, [...pi]); logScaleOut.set(indRoot, 0);
    // msg_c(a) = Σ_b P_c(a,b) inV[c](b)  (scaled inside, so msg carries logScaleIn[c]); built per parent below
    const msg = new Map<Node, number[]>();
    const preo = [...post].reverse();
    for (const n of preo) {
      const kids = indChildren.get(n) ?? [];
      for (const c of kids) { const P = Pb.get(c)!, ic = inV.get(c)!; msg.set(c, Array.from({ length: A }, (_, a) => { let s = 0; for (let b = 0; b < A; b++) s += P[a][b] * ic[b]; return s; })); }
      for (const c of kids) {
        const ov = outV.get(n)!; let oi = ov.map((x, a) => x * kids.filter(s => s !== c).reduce((p, s) => p * msg.get(s)![a], 1));
        let sib = 0; for (const s of kids) if (s !== c) sib += logScaleIn.get(s)!;
        // rescale outInto
        let sum = 0; for (let a = 0; a < A; a++) sum += oi[a]; let ls = 0; if (sum > 0) { oi = oi.map(x => x / sum); ls = Util.log(sum); }
        outInto.set(c, oi); logScaleInto.set(c, logScaleOut.get(n)! + sib + ls);
        // outV[c](b) = Σ_a outInto_c(a) P_c(a,b)
        const P = Pb.get(c)!; let ovc = Array.from({ length: A }, (_, b) => { let s = 0; for (let a = 0; a < A; a++) s += oi[a] * P[a][b]; return s; });
        let sum2 = 0; for (let b = 0; b < A; b++) sum2 += ovc[b]; let ls2 = 0; if (sum2 > 0) { ovc = ovc.map(x => x / sum2); ls2 = Util.log(sum2); }
        outV.set(c, ovc); logScaleOut.set(c, logScaleInto.get(c)! + ls2);
      }
    }

    // eigenbasis accumulation over induced branches (all child nodes with an outside message)
    for (const c of outInto.keys()) {
      const o = outInto.get(c)!, inn = inV.get(c)!;
      const w = Util.exp(logScaleInto.get(c)! + logScaleIn.get(c)! - logZ);   // (outInto·inV/Z) scale factor
      const Ot = new Array(A).fill(0), It = new Array(A).fill(0);
      for (let k = 0; k < A; k++) { let so = 0, si = 0; for (let a = 0; a < A; a++) { so += o[a] * U[a][k] / Math.max(sq[a], 1e-150); si += inn[a] * U[a][k] * sq[a]; } Ot[k] = so; It[k] = si; }
      const J = Jb.get(c)!;
      for (let k = 0; k < A; k++) for (let l = 0; l < A; l++) Gtot[k][l] += J[k][l] * Ot[k] * It[l] * w;
    }
  }

  // back-transform
  const VGV = Array.from({ length: A }, (_, i) => Array.from({ length: A }, (_, j) => { let s = 0; for (let k = 0; k < A; k++) for (let l = 0; l < A; l++) s += U[i][k] * U[j][l] * Gtot[k][l]; return s; }));
  const Ti = Array.from({ length: A }, (_, i) => VGV[i][i]);
  const Nij = Array.from({ length: A }, (_, i) => Array.from({ length: A }, (_, j) => i === j ? 0 : (Q[i][j] * (sq[i] / Math.max(sq[j], 1e-150)) * VGV[i][j])));
  return { logL, Nij, Ti, rootOcc };
}

// ============================================================================
// Mixture-aware Holmes–Rubin E-step (LaTeX \secref{subparamgibbsmix}).
//
// For an immutable site-class mixture (per-class blocks Q_c, equilibria π_c,
// weights w_c) the E-step marginalises the latent per-column class assignment —
// the Rao-Blackwellised EM E-step.  Per column, the class responsibility is
// γ_c = w_c L^c / Z_mix (Z_mix = Σ w_c L^c), and the per-class statistics are the
// single-class statistics under Q_c, accumulated weighted by γ_c.  The per-class
// column normaliser cancels (γ_c / L^c = w_c / Z_mix), so in the eigenbasis the
// single-class branch weight exp(scale − logZ_c) becomes exp(scale + log w_c −
// log Z_mix).  At C=1 this is byte-equivalent to {@link holmesRubinEStep}; if all
// C classes are identical it gives per-class stats = w_c × the single-class ones.
// ============================================================================

/** Per-class precomputation: eigenbasis of the symmetrised generator + per-branch
 *  P(t)/J(t), and log of the class weight.  Mirrors the head of {@link holmesRubinEStep}. */
interface ClassPrep {
  A: number; pi: number[]; lam: number[]; U: number[][]; sq: number[]; Q: number[][];
  Pb: Map<Node, number[][]>; Jb: Map<Node, number[][]>; logW: number;
}
function prepClass(history: History, dense: DenseRateMatrix, weight: number, parentOf: Map<Node, Node>): ClassPrep {
  const A = dense.getSize();
  const pi = dense.getEqmProbs();
  const Mq = dense.getMatrix();
  const Q: number[][] = Array.from({ length: A }, (_, i) => Array.from({ length: A }, (_, j) => Mq.get([i, j]) as number));
  const { lam, U, sq } = symEig(Q, pi, A);
  const Pb = new Map<Node, number[][]>(), Jb = new Map<Node, number[][]>();
  const branchLen = (c: Node): number => history.branchLength.get(makeBranchKey(parentOf.get(c)!, c))!;
  for (const c of parentOf.keys()) {
    const t = branchLen(c);
    // Shared, GUARDED de-symmetrisation — see the sibling call in `holmesRubinEStep`.
    Pb.set(c, desymExpRatio(Q, pi, U, lam, A, t));
    Jb.set(c, Array.from({ length: A }, (_, k) => Array.from({ length: A }, (_, l) => Math.abs(lam[k] - lam[l]) < 1e-9 ? t * Util.exp(lam[k] * t) : (Util.exp(lam[k] * t) - Util.exp(lam[l] * t)) / (lam[k] - lam[l]))));
  }
  return { A, pi, lam, U, sq, Q, Pb, Jb, logW: Util.log(weight) };
}

/** One class's contribution for one column: the column log-likelihood `logZ`, the
 *  normalised root posterior, and per induced branch the eigenbasis vectors
 *  `(Ot, It)`, the `J(t)` matrix, and the inside/outside log-scale.  The branch
 *  weight is applied by the caller (`exp(scale − logZ_c)` single-class, or
 *  `exp(scale + log w_c − log Z_mix)` mixture).  Mirrors the column body of
 *  {@link holmesRubinEStep} (NOT shared with it, so the single-class move stays
 *  byte-identical; the C=1 reduction test pins the equivalence). */
interface ColContrib { logZ: number; normRoot: number[]; branches: Array<{ Ot: number[]; It: number[]; J: number[][]; scale: number }>; }
function columnEigContribs(prep: ClassPrep, indChildren: Map<Node, Node[]>, indRoot: Node, post: Node[], residues: Map<Node, number>): ColContrib {
  const { A, pi, U, sq, Pb, Jb } = prep;
  const inV = new Map<Node, number[]>(); const logScaleIn = new Map<Node, number>();
  const isLeaf = (n: Node) => (indChildren.get(n)?.length ?? 0) === 0;
  for (const n of post) {
    let v: number[];
    if (isLeaf(n)) {
      const r = residues.get(n);
      v = (r === undefined || r < 0 || r >= A) ? new Array(A).fill(1) : Array.from({ length: A }, (_, a) => a === r ? 1 : 0);
    } else {
      v = new Array(A).fill(1);
      for (const c of indChildren.get(n)!) { const P = Pb.get(c)!, ic = inV.get(c)!; for (let a = 0; a < A; a++) { let s = 0; for (let b = 0; b < A; b++) s += P[a][b] * ic[b]; v[a] *= s; } }
    }
    let sum = 0; for (let a = 0; a < A; a++) sum += v[a];
    let ls = 0; if (sum > 0) { for (let a = 0; a < A; a++) v[a] /= sum; ls = Util.log(sum); }
    let childScale = 0; for (const c of (indChildren.get(n) ?? [])) childScale += logScaleIn.get(c)!;
    inV.set(n, v); logScaleIn.set(n, ls + childScale);
  }
  let zRoot = 0; for (let a = 0; a < A; a++) zRoot += pi[a] * inV.get(indRoot)![a];
  const logZ = Util.log(zRoot) + logScaleIn.get(indRoot)!;
  if (!Number.isFinite(logZ)) return { logZ, normRoot: new Array(A).fill(0), branches: [] };
  const normRoot = Array.from({ length: A }, (_, a) => pi[a] * inV.get(indRoot)![a] / zRoot);

  const outV = new Map<Node, number[]>(); const logScaleOut = new Map<Node, number>();
  const outInto = new Map<Node, number[]>(); const logScaleInto = new Map<Node, number>();
  outV.set(indRoot, [...pi]); logScaleOut.set(indRoot, 0);
  const msg = new Map<Node, number[]>();
  const preo = [...post].reverse();
  for (const n of preo) {
    const kids = indChildren.get(n) ?? [];
    for (const c of kids) { const P = Pb.get(c)!, ic = inV.get(c)!; msg.set(c, Array.from({ length: A }, (_, a) => { let s = 0; for (let b = 0; b < A; b++) s += P[a][b] * ic[b]; return s; })); }
    for (const c of kids) {
      const ov = outV.get(n)!; let oi = ov.map((x, a) => x * kids.filter(s => s !== c).reduce((p, s) => p * msg.get(s)![a], 1));
      let sib = 0; for (const s of kids) if (s !== c) sib += logScaleIn.get(s)!;
      let sum = 0; for (let a = 0; a < A; a++) sum += oi[a]; let ls = 0; if (sum > 0) { oi = oi.map(x => x / sum); ls = Util.log(sum); }
      outInto.set(c, oi); logScaleInto.set(c, logScaleOut.get(n)! + sib + ls);
      const P = Pb.get(c)!; let ovc = Array.from({ length: A }, (_, b) => { let s = 0; for (let a = 0; a < A; a++) s += oi[a] * P[a][b]; return s; });
      let sum2 = 0; for (let b = 0; b < A; b++) sum2 += ovc[b]; let ls2 = 0; if (sum2 > 0) { ovc = ovc.map(x => x / sum2); ls2 = Util.log(sum2); }
      outV.set(c, ovc); logScaleOut.set(c, logScaleInto.get(c)! + ls2);
    }
  }

  const branches: ColContrib['branches'] = [];
  for (const c of outInto.keys()) {
    const o = outInto.get(c)!, inn = inV.get(c)!;
    const scale = logScaleInto.get(c)! + logScaleIn.get(c)!;
    const Ot = new Array(A).fill(0), It = new Array(A).fill(0);
    for (let k = 0; k < A; k++) { let so = 0, si = 0; for (let a = 0; a < A; a++) { so += o[a] * U[a][k] / Math.max(sq[a], 1e-150); si += inn[a] * U[a][k] * sq[a]; } Ot[k] = so; It[k] = si; }
    branches.push({ Ot, It, J: Jb.get(c)!, scale });
  }
  return { logZ, normRoot, branches };
}

/** Per-class responsibility-weighted statistics plus the mixture log-likelihood
 *  and the expected per-class assignment masses.  See \secref{subparamgibbsmix}. */
export interface HolmesRubinMixtureStats {
  /** mixture substitution log-likelihood Σ_cols log Z_mix */
  logL: Real;
  /** per-class responsibility-weighted {@link HolmesRubinStats} (its `logL` is unused, 0). */
  perClass: HolmesRubinStats[];
  /** expected per-class assignment mass `n_c = Σ_cols γ_c` (Σ_c n_c = # scored columns). */
  classMass: Real[];
}

/** Mixture-aware Holmes–Rubin E-step over a {@link BlockyRateMatrix} (the R5 seam). */
export function holmesRubinMixtureEStep(history: History, blocky: BlockyRateMatrix): HolmesRubinMixtureStats {
  const C = blocky.getNumClasses();
  const root = chooseRoot(history);
  const parentOf = new Map<Node, Node>();
  { const seen = new Set<Node>([root]); const stack = [root];
    while (stack.length) { const n = stack.pop()!; for (const c of Children(n, history.tree, root)) if (!seen.has(c)) { seen.add(c); parentOf.set(c, n); stack.push(c); } } }
  const preps = Array.from({ length: C }, (_, c) => prepClass(history, blocky.getClassDense(c), blocky.getClassWeight(c), parentOf));
  const A = preps[0].A;
  const G = Array.from({ length: C }, () => Array.from({ length: A }, () => new Array(A).fill(0)));
  const rootOcc = Array.from({ length: C }, () => new Array(A).fill(0));
  const classMass = new Array(C).fill(0);
  let logL = 0;

  const msa = BuildMSA(history);
  for (const col of msa) {
    const present = ColumnNodes(col);
    if (present.size === 0) continue;
    const residues = ColumnResidues(col, history.seqs);
    const indChildren = new Map<Node, Node[]>(); let indRoot: Node | undefined;
    for (const n of present) {
      const p = parentOf.get(n);
      if (p === undefined || !present.has(p)) indRoot = (indRoot === undefined || n < indRoot) ? n : indRoot;
      else indChildren.set(p, [...(indChildren.get(p) ?? []), n]);
    }
    if (indRoot === undefined) continue;
    // Canonicalise the induced-children order (ascending node id) so the child-scale summation at every
    // node — hence the per-column logZ and the responsibility `γ_c` (classMass / rootOcc) — is reproducible
    // and matches the Rust engine (`holmes_rubin_mixture_estep`) bit-for-bit.  `present` Set-iteration order
    // is build-history-dependent; the branch weights cancel the scaling so `Ti`/`Nij` were robust to it, but
    // the direct responsibility sum `γ_c` is NOT — the order leaked into the C-mixture per-class-π moves
    // (the GTR rate-mixture's shared π cancels it in the softmax, so it surfaced only here).
    for (const kids of indChildren.values()) kids.sort((a, b) => a - b);
    const post: Node[] = []; const stack: [Node, boolean][] = [[indRoot, false]];
    while (stack.length) { const [n, done] = stack.pop()!; if (done) { post.push(n); continue; } stack.push([n, true]); for (const c of (indChildren.get(n) ?? [])) stack.push([c, false]); }

    const cc = preps.map(p => columnEigContribs(p, indChildren, indRoot!, post, residues));
    // log Z_mix = logsumexp_c (log w_c + logZ_c); classes with logZ_c = −∞ drop out.
    const terms = cc.map((r, c) => Number.isFinite(r.logZ) ? preps[c].logW + r.logZ : -Infinity);
    const logZmix = logSumExp(terms);
    if (!Number.isFinite(logZmix)) continue;
    logL += logZmix;
    for (let c = 0; c < C; c++) {
      if (!Number.isFinite(terms[c])) continue;
      const gamma = Util.exp(terms[c] - logZmix);
      classMass[c] += gamma;
      for (let a = 0; a < A; a++) rootOcc[c][a] += gamma * cc[c].normRoot[a];
      const Gc = G[c];
      for (const br of cc[c].branches) {
        const wB = Util.exp(br.scale + preps[c].logW - logZmix);   // = γ_c · exp(scale − logZ_c)
        const J = br.J, Ot = br.Ot, It = br.It;
        for (let k = 0; k < A; k++) for (let l = 0; l < A; l++) Gc[k][l] += J[k][l] * Ot[k] * It[l] * wB;
      }
    }
  }

  const perClass: HolmesRubinStats[] = preps.map((p, c) => {
    const { U, sq, Q } = p, Gc = G[c];
    const VGV = Array.from({ length: A }, (_, i) => Array.from({ length: A }, (_, j) => { let s = 0; for (let k = 0; k < A; k++) for (let l = 0; l < A; l++) s += U[i][k] * U[j][l] * Gc[k][l]; return s; }));
    const Ti = Array.from({ length: A }, (_, i) => VGV[i][i]);
    const Nij = Array.from({ length: A }, (_, i) => Array.from({ length: A }, (_, j) => i === j ? 0 : (Q[i][j] * (sq[i] / Math.max(sq[j], 1e-150)) * VGV[i][j])));
    return { logL: 0, Nij, Ti, rootOcc: rootOcc[c] };
  });
  return { logL, perClass, classMass };
}

/** Expected substitution rate of a generator at its equilibrium: `Σ_i π_i·(−M_ii)`. */
function equilibriumRate(dense: DenseRateMatrix, pi: Real[]): Real {
  const M = dense.getMatrix();
  let s = 0;
  for (let i = 0; i < pi.length; i++) s += pi[i] * (-(M.get([i, i]) as number));
  return s;
}

/** Pooled Holmes–Rubin sufficient statistics for a SHARED-ρ/π GTR generator under a rate
 *  MIXTURE (+Γ / +I / +I+Γ) — the aggregation of `\secref{gtrmixgibbs}` (`\eqref{eq:gtrmixpool}`).
 *  Every mixture class shares one base generator `Q_base` and differs only by a scalar rate
 *  `s_c` (class generator `s_c·Q_base`); the shared-parameter conditionals therefore POOL the
 *  per-class responsibility-weighted statistics of {@link holmesRubinMixtureEStep} as
 *    N_ij = Σ_c N^(c)_ij  (plain count sum),
 *    T̃_i = Σ_c s_c·T^(c)_i  (RATE-weighted dwell — the exposure of the shared ρ),
 *    r_x = Σ_c r^(c)_x  (root occupancy sum),
 *  where `s_c` is recovered as the class generator's equilibrium-flux ratio (0 for the invariant
 *  class ⇒ it drops out of the substitution statistics).  Returns a base-alphabet
 *  {@link HolmesRubinStats} the GTR block conditionals consume unchanged (with the BASE Q/π,
 *  not the block-diagonal augmented matrix).  At C=1 this is the single-class statistics. */
export function holmesRubinGtrMixtureEStep(history: History, blocky: BlockyRateMatrix, baseDense: DenseRateMatrix): HolmesRubinStats {
  const A = baseDense.getSize();
  const pi = baseDense.getEqmProbs();
  const rateBase = equilibriumRate(baseDense, pi);
  const C = blocky.getNumClasses();
  const scale = Array.from({ length: C }, (_, c) => equilibriumRate(blocky.getClassDense(c), pi) / rateBase);
  const mix = holmesRubinMixtureEStep(history, blocky);
  const Nij = Array.from({ length: A }, () => new Array(A).fill(0));
  const Ti = new Array(A).fill(0);
  const rootOcc = new Array(A).fill(0);
  for (let c = 0; c < C; c++) {
    const pc = mix.perClass[c], sc = scale[c];
    for (let i = 0; i < A; i++) {
      Ti[i] += sc * pc.Ti[i];
      rootOcc[i] += pc.rootOcc[i];
      for (let j = 0; j < A; j++) Nij[i][j] += pc.Nij[i][j];
    }
  }
  return { logL: mix.logL, Nij, Ti, rootOcc };
}

/** Per-domain responsibility-weighted Holmes–Rubin statistics for MixDom parameter training
 *  (LaTeX `\secref{mixdomtrain}`, #240).  Structurally identical to {@link holmesRubinMixtureEStep}
 *  but the per-column-per-class weight is the SEGMENTATION responsibility `γ_d(j)` (supplied
 *  externally from {@link import('./mixdom').mixdomSegmentPosteriors}), NOT the i.i.d. mixture ratio.
 *  The branch (dwell/transition) accumulator weight is `γ_d(j)·exp(scale − logZ_d)` = `γ_d(j)/U(j,d)`
 *  times the unnormalised branch contribution (the C-mixture `γ_c/L^c=w_c/Z_mix` cancellation does
 *  NOT hold for MixDom, so the `1/U(j,d)` is applied explicitly via `−logZ_d`); the root occupancy
 *  takes `γ_d(j)` directly.
 *
 *  `msa` MUST be the same column array (and order) fed to `mixdomPrecompute`/`mixdomSegmentPosteriors`
 *  so `gamma[j][d]` aligns with `msa[j]`; `domainQs[d]` is domain d's RAW substitution generator. */
export function holmesRubinMixDomEStep(
  history: History,
  msa: MSAColumn[],
  domainQs: DenseRateMatrix[],
  gamma: number[][],
): { perDomain: HolmesRubinStats[]; domainMass: number[] } {
  const D = domainQs.length;
  const root = chooseRoot(history);
  const parentOf = new Map<Node, Node>();
  { const seen = new Set<Node>([root]); const stack = [root];
    while (stack.length) { const n = stack.pop()!; for (const c of Children(n, history.tree, root)) if (!seen.has(c)) { seen.add(c); parentOf.set(c, n); stack.push(c); } } }
  const preps = domainQs.map((Q) => prepClass(history, Q, 1, parentOf));   // weight 1: γ_d(j) supplied externally
  const A = preps[0].A;
  const G = Array.from({ length: D }, () => Array.from({ length: A }, () => new Array<number>(A).fill(0)));
  const rootOcc = Array.from({ length: D }, () => new Array<number>(A).fill(0));
  const domainMass = new Array<number>(D).fill(0);

  for (let j = 0; j < msa.length; j++) {
    const col = msa[j];
    const present = ColumnNodes(col);
    if (present.size === 0) continue;
    const residues = ColumnResidues(col, history.seqs);
    const indChildren = new Map<Node, Node[]>(); let indRoot: Node | undefined;
    for (const n of present) {
      const p = parentOf.get(n);
      if (p === undefined || !present.has(p)) indRoot = (indRoot === undefined || n < indRoot) ? n : indRoot;
      else indChildren.set(p, [...(indChildren.get(p) ?? []), n]);
    }
    if (indRoot === undefined) continue;
    const post: Node[] = []; const stack: [Node, boolean][] = [[indRoot, false]];
    while (stack.length) { const [n, done] = stack.pop()!; if (done) { post.push(n); continue; } stack.push([n, true]); for (const c of (indChildren.get(n) ?? [])) stack.push([c, false]); }

    for (let d = 0; d < D; d++) {
      const g = gamma[j][d];
      if (!(g > 1e-15)) continue;
      const cc = columnEigContribs(preps[d], indChildren, indRoot, post, residues);
      if (!Number.isFinite(cc.logZ)) continue;   // impossible column under domain d → no contribution
      domainMass[d] += g;
      for (let a = 0; a < A; a++) rootOcc[d][a] += g * cc.normRoot[a];
      const Gd = G[d];
      for (const br of cc.branches) {
        const wB = g * Util.exp(br.scale - cc.logZ);   // = γ_d(j)/U(j,d) × exp(scale)
        const { J, Ot, It } = br;
        for (let k = 0; k < A; k++) for (let l = 0; l < A; l++) Gd[k][l] += J[k][l] * Ot[k] * It[l] * wB;
      }
    }
  }

  const perDomain: HolmesRubinStats[] = preps.map((p, d) => {
    const { U, sq, Q } = p, Gd = G[d];
    const VGV = Array.from({ length: A }, (_, i) => Array.from({ length: A }, (_, j) => { let s = 0; for (let k = 0; k < A; k++) for (let l = 0; l < A; l++) s += U[i][k] * U[j][l] * Gd[k][l]; return s; }));
    const Ti = Array.from({ length: A }, (_, i) => VGV[i][i]);
    const Nij = Array.from({ length: A }, (_, i) => Array.from({ length: A }, (_, j) => i === j ? 0 : (Q[i][j] * (sq[i] / Math.max(sq[j], 1e-150)) * VGV[i][j])));
    return { logL: 0, Nij, Ti, rootOcc: rootOcc[d] };
  });
  return { perDomain, domainMass };
}
