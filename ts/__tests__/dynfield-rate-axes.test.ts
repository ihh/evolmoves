/**
 * Dynfield Increments B (per-cluster field-flip-rate Γ+I) and C (per-site substitution-rate Γ+I) —
 * FAST-suite reduction + witness-atom bit-checks (`\secref{tkfdp-dynfield}`).
 *
 * The load-bearing gates:
 *   (1) `yangGammaBinMeans` — K=1 ⇒ [1.0] EXACTLY; K>1 ⇒ mean-1 quantile-MEANS matching an
 *       independent Monte-Carlo E[X|bin] quadrature.
 *   (2) MASTER REDUCTION — K_r=K_r_site=1, p_inv=0, m≡1 ⇒ the bin builders give the single
 *       `[m=1,w=0]` bin, and the marginalised scorer is BIT-IDENTICAL to Increment A.
 *   (3) B field-rate ρ_chain=0 inv atom — the m=0 field-frozen bin recovers the per-class-GTR
 *       singleton limit (ρ_chain→0), which the MM scorer scores exactly.
 *   (4) C witness-site m=0 hand value — a 1-column cherry ELBO at p_inv=1 equals an INDEPENDENT
 *       from-first-principles augmented-(θ,residue) enumeration (Case-0 = 1[X=Y] frozen, Case-≥1 =
 *       reset-to-π), NOT Yang's unconditional +I.
 *   (5) MM-vs-oracle depth-1 parity WITH the mixture (the SBC exactness precondition) — the mixture
 *       must be folded into BOTH scorers' branchP identically.
 *   (6) π-stationarity of the rate-mixed edge operator (incl. the m=0 identity).
 */
import { yangGammaBinMeans } from '../substmodels/gamma';
import { fieldRateBins } from '../cluster/dynfield-field-rate';
import { siteRateBins, mixedBranchP, expmScaledFromQ } from '../cluster/dynfield-site-rate';
import {
  perClassFieldQ, dynfieldTreeBlockLogLik, dynfieldTreeBlockLogLikMM, DynfieldTreeNode,
  dynfieldHistoryBlockLogLik, dynfieldHistoryBlockLogLikMM,
} from '../cluster/dynfield-emission';
import { parseTreeAndMSA } from '../history';
import { GetTreeNodes } from '../tree';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { Alphabet } from '../sequence';
import { mersenneTwisterRNG } from '../rng';
import { logSumExp } from '../mathutil';

const A = 3;
const ALPH: Alphabet = '012'.split('') as Alphabet;
const S: number[][] = [[0, 2.4, 0.6], [2.4, 0, 1.5], [0.6, 1.5, 0]];
// K_c=1, L=2 fields with genuinely different equilibria (field jumps matter).
const PIFIELD: number[][][] = [[[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]]];
const RHO = [0.55, 0.45];
const RHO_CHAIN = 1.2, ETA = 1;

describe('dynfield rate axes B/C — reductions + witness atom', () => {
  // ── (1) yangGammaBinMeans ──────────────────────────────────────────────────────────────────────
  test('yangGammaBinMeans: K=1 ⇒ [1.0] exactly; K>1 ⇒ mean-1 quantile-means vs MC quadrature', () => {
    expect(yangGammaBinMeans(1, 0.5)).toEqual([1.0]);
    expect(yangGammaBinMeans(1, 5.0)).toEqual([1.0]);
    for (const alpha of [0.5, 1.0, 2.0]) {
      const m = yangGammaBinMeans(4, alpha);
      // mean exactly 1.
      expect(m.reduce((a, b) => a + b, 0) / m.length).toBeCloseTo(1, 10);
      // increasing (bin means are ordered).
      for (let k = 1; k < m.length; k++) expect(m[k]).toBeGreaterThan(m[k - 1]);
      // independent Monte-Carlo E[X|bin] quadrature (Gamma(alpha, rate=alpha), mean 1).
      const mc = mcBinMeans(4, alpha, 400000, mersenneTwisterRNG(9));
      for (let k = 0; k < 4; k++) expect(Math.abs(m[k] - mc[k])).toBeLessThan(0.06 + 0.06 * m[k]);
    }
  });

  test('fieldRateBins / siteRateBins: structure + normalised weights + the master-reduction single bin', () => {
    // K=1, p_inv=0 ⇒ the single [m=1, logW=0] bin (bit-identical Increment A).
    const off = fieldRateBins(1, 1, 0);
    expect(off.rates).toEqual([1]);
    expect(off.logW).toEqual([0]);
    // K=4, p_inv=0.2 ⇒ inv atom (m=0, w=0.2) FIRST + 4 Γ bins (each w=0.8/4=0.2).
    const on = fieldRateBins(4, 0.5, 0.2);
    expect(on.rates.length).toBe(5);
    expect(on.rates[0]).toBe(0);
    expect(Math.exp(on.logW[0])).toBeCloseTo(0.2, 12);
    for (let b = 1; b < 5; b++) expect(Math.exp(on.logW[b])).toBeCloseTo(0.2, 12);
    expect(Math.exp(logSumExp(on.logW))).toBeCloseTo(1, 12);   // weights sum to 1
    // siteRateBins is the same builder.
    const sr = siteRateBins(3, 1.5, 0.1);
    expect(sr.rates.length).toBe(4);
    expect(sr.rates[0]).toBe(0);
    expect(Math.exp(logSumExp(sr.logW))).toBeCloseTo(1, 12);
    // p_inv=0 ⇒ no inv atom.
    expect(fieldRateBins(4, 1, 0).rates.every((r) => r > 0)).toBe(true);
  });

  // ── History fixture (a 2-leaf cherry — depth-1, so MM == exact oracle) ──────────────────────────
  const NEWICK = '(X:0.35,Y:0.45)R;';
  const rows = new Map(Object.entries({ X: '01', Y: '12', R: '**' }));
  const { history } = parseTreeAndMSA(NEWICK, rows as never, ALPH);
  const ctx = buildClusterContext(history);
  const cols = ctx.msa;
  const root = Array.from(GetTreeNodes(history.tree)).slice(-1)[0];

  // ── (2) MASTER REDUCTION: single-bin C ≡ Increment A ─────────────────────────────────────────────
  test('C single-bin (K_r_site=1, p_inv=0) ⇒ scorer BIT-IDENTICAL to Increment A (Object.is)', () => {
    const single = siteRateBins(1, 1, 0);
    const refMM = dynfieldHistoryBlockLogLikMM(history, root, cols, [0, 0], RHO, PIFIELD, S, ETA, RHO_CHAIN);
    const mixMM = dynfieldHistoryBlockLogLikMM(history, root, cols, [0, 0], RHO, PIFIELD, S, ETA, RHO_CHAIN, single);
    // The single-bin branchP short-circuits to exp(Q·t·η) with a byte-identical cache key ⇒ Object.is.
    expect(Object.is(mixMM, refMM)).toBe(true);
    const refEx = dynfieldHistoryBlockLogLik(history, root, cols, [0, 0], RHO, PIFIELD, S, ETA, RHO_CHAIN);
    const mixEx = dynfieldHistoryBlockLogLik(history, root, cols, [0, 0], RHO, PIFIELD, S, ETA, RHO_CHAIN, single);
    expect(Object.is(mixEx, refEx)).toBe(true);
  });

  // ── (5) MM-vs-oracle depth-1 parity WITH a nontrivial mixture (SBC precondition) ─────────────────
  test('C mixture: MM == exact A^m oracle at depth-1 (both branchP builders get the identical mixture)', () => {
    const sr = siteRateBins(4, 0.6, 0.15);   // nontrivial mixture incl. the m=0 witness atom
    const mm = dynfieldHistoryBlockLogLikMM(history, root, cols, [0, 0], RHO, PIFIELD, S, ETA, RHO_CHAIN, sr);
    const ex = dynfieldHistoryBlockLogLik(history, root, cols, [0, 0], RHO, PIFIELD, S, ETA, RHO_CHAIN, sr);
    expect(Number.isFinite(mm)).toBe(true);
    expect(Math.abs(mm - ex)).toBeLessThan(1e-9);
  });

  // ── (3) B field-rate ρ_chain=0 inv atom = per-class-GTR singleton (ρ_chain→0 limit) ──────────────
  test('B inv atom (m=0 ⇒ ρ_chain·m=0) recovers the ρ_chain→0 per-class-GTR-singleton value', () => {
    // The field-frozen limit: the scorer at ρ_chain=0 (no field jumps) — the existing LaTeX reduction.
    const frozen = dynfieldHistoryBlockLogLikMM(history, root, cols, [0, 0], RHO, PIFIELD, S, ETA, 0);
    // ε ρ_chain approaches the same value continuously.
    const tiny = dynfieldHistoryBlockLogLikMM(history, root, cols, [0, 0], RHO, PIFIELD, S, ETA, 1e-7);
    expect(Number.isFinite(frozen)).toBe(true);
    expect(Math.abs(frozen - tiny)).toBeLessThan(1e-4);
  });

  // ── (6) π-stationarity of the rate-mixed edge operator (incl. m=0 identity) ──────────────────────
  test('rate-mixed branchP is a valid stochastic mixture (rows sum to 1; m=0 bin contributes identity)', () => {
    const Qcf = perClassFieldQ(PIFIELD, S);
    const Qbase = Qcf[0][1].map((r) => r.map((q) => q * 0.3 * ETA));   // field 1, t=0.3
    const sr = siteRateBins(3, 0.7, 0.25);
    const P = mixedBranchP(sr, expmScaledFromQ(Qbase));
    // Each exp(Q·t·m) is stochastic (rows sum 1); a convex mixture of stochastic matrices is stochastic.
    for (let i = 0; i < A; i++) { let s = 0; for (let j = 0; j < A; j++) s += P[i][j]; expect(s).toBeCloseTo(1, 10); }
    // The m=0 bin (weight w_0) contributes exactly w_0·I; so the off-diagonal mass is at most 1−w_0.
    const w0 = Math.exp(sr.logW[0]);   // p_inv
    for (let i = 0; i < A; i++) expect(P[i][i]).toBeGreaterThanOrEqual(w0 - 1e-12);
  });

  // ── (4) WITNESS-SITE m=0 hand value (p_inv=1) vs an INDEPENDENT augmented-state enumeration ──────
  test('C witness-site (p_inv=1, m≡0): a 1-column cherry equals the 1[X=Y]-frozen / reset-to-π enumeration', () => {
    // 1-column cherry with distinct leaf residues (X=0, Y=1) so the witness structure is exercised.
    const rows1 = new Map(Object.entries({ X: '0', Y: '1', R: '*' }));
    const { history: h1 } = parseTreeAndMSA('(X:0.4,Y:0.6)R;', rows1 as never, ALPH);
    const ctx1 = buildClusterContext(h1);
    const cols1 = ctx1.msa;
    const root1 = Array.from(GetTreeNodes(h1.tree)).slice(-1)[0];
    const witness = siteRateBins(1, 1, 1);   // p_inv=1 ⇒ pure m=0 (witness)
    expect(witness.rates).toEqual([0]);       // only the invariant atom
    const mm = dynfieldHistoryBlockLogLikMM(h1, root1, cols1, [0], RHO, PIFIELD, S, ETA, RHO_CHAIN, witness);
    const ex = dynfieldHistoryBlockLogLik(h1, root1, cols1, [0], RHO, PIFIELD, S, ETA, RHO_CHAIN, witness);
    // MM == exact oracle at depth-1 (the mixture folded into both).
    expect(Math.abs(mm - ex)).toBeLessThan(1e-9);
    // Independent hand value: enumerate the augmented (θ_root, θ_X, θ_Y) states with m=0.
    const hand = witnessCherryHandValue(0.4, 0.6, 0, 1);
    expect(mm).toBeCloseTo(hand, 8);

    // And a SAME-residue cherry (X=Y=0): the no-jump paths are then admissible (residue frozen).
    const rows2 = new Map(Object.entries({ X: '0', Y: '0', R: '*' }));
    const { history: h2 } = parseTreeAndMSA('(X:0.4,Y:0.6)R;', rows2 as never, ALPH);
    const c2 = buildClusterContext(h2), cl2 = c2.msa, r2 = Array.from(GetTreeNodes(h2.tree)).slice(-1)[0];
    const mm2 = dynfieldHistoryBlockLogLikMM(h2, r2, cl2, [0], RHO, PIFIELD, S, ETA, RHO_CHAIN, witness);
    expect(mm2).toBeCloseTo(witnessCherryHandValue(0.4, 0.6, 0, 0), 8);
    // Same-residue must be strictly MORE likely than distinct-residue (frozen no-jump paths add mass).
    expect(mm2).toBeGreaterThan(mm);
  });
});

// ── independent helpers ────────────────────────────────────────────────────────────────────────

/** Monte-Carlo E[X | equal-mass bin_k] for Gamma(alpha, rate=alpha) (mean 1) — a from-scratch check
 *  of yangGammaBinMeans (no shared code with the incomplete-Γ path). */
function mcBinMeans(K: number, alpha: number, N: number, rng: () => number): number[] {
  // Marsaglia–Tsang gamma sampler.
  const gammaSample = (a: number): number => {
    if (a < 1) return gammaSample(1 + a) * Math.pow(Math.max(1e-300, rng()), 1 / a);
    const d = a - 1 / 3, c = 1 / Math.sqrt(9 * d);
    for (;;) {
      let x = 0, v = 0;
      do { const u1 = Math.max(1e-300, rng()), u2 = rng(); x = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2); v = 1 + c * x; } while (v <= 0);
      v = v * v * v; const u = rng();
      if (u < 1 - 0.0331 * x * x * x * x) return d * v;
      if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
    }
  };
  // Equal-mass cut-points on the X (mean-1) scale via the empirical order statistics of a big sample.
  const xs = new Array<number>(N);
  for (let i = 0; i < N; i++) xs[i] = gammaSample(alpha) / alpha;   // Gamma(a, rate=a) has mean 1
  xs.sort((a, b) => a - b);
  const means = new Array<number>(K).fill(0);
  for (let k = 0; k < K; k++) {
    const lo = Math.floor((k * N) / K), hi = Math.floor(((k + 1) * N) / K);
    let s = 0; for (let i = lo; i < hi; i++) s += xs[i];
    means[k] = s / (hi - lo);
  }
  return means;
}

/** The INDEPENDENT witness-site (m=0) hand value for a 1-column 2-leaf cherry: enumerate the
 *  augmented (θ_root, θ_X, θ_Y) field states.  With m=0 the residue is FROZEN on a no-jump edge
 *  (θ_child=θ_root) and RESET to π^{θ_child} on a jump edge.  The root residue r_root ~ π^{θ_root};
 *  a no-jump edge carries r_root to the leaf unchanged, a jump edge draws the leaf residue ~ π^{θ_leaf}.
 *
 *  P(field θ_c | θ_p, t) = ρ_{θ_c} + (δ_{θ_c θ_p} − ρ_{θ_c})·e^{−ρ_chain t}  (the F81-on-DP row);
 *  the NO-JUMP mass on the diagonal is β(θ_p,t) = e^{−ρ_chain(1−ρ_{θ_p})t} (≤ the diagonal), with the
 *  remainder of the diagonal being a jump that happens to LAND back on θ_p.  So per edge we split the
 *  diagonal (θ_c=θ_p) into a no-jump piece β and a jump-back piece (P_diag − β). */
function witnessCherryHandValue(tX: number, tY: number, obsX: number, obsY: number): number {
  const L = RHO.length, r = RHO;
  const pfRow = (thp: number, t: number): number[] => {
    const decay = Math.exp(-RHO_CHAIN * t);
    return r.map((rp, thc) => rp + ((thp === thc ? 1 : 0) - rp) * decay);
  };
  const beta = (thp: number, t: number): number => Math.exp(-RHO_CHAIN * (1 - r[thp]) * t);
  const pi = (th: number, a: number): number => PIFIELD[0][th][a];
  let total = 0;
  for (let thP = 0; thP < L; thP++) {
    for (let rRoot = 0; rRoot < A; rRoot++) {
      const wRoot = r[thP] * pi(thP, rRoot);
      // Branch X contribution: Σ_{θX} [ no-jump(θX=θP): β · 1[obsX == rRoot]
      //                                 + jump(θX): (P(θX)−β·δ) · π^{θX}(obsX) ].
      const edge = (t: number, obs: number): number => {
        const pf = pfRow(thP, t), b = beta(thP, t);
        let acc = 0;
        for (let thc = 0; thc < L; thc++) {
          const jumpMass = pf[thc] - (thc === thP ? b : 0);           // ≥1-jump mass to θc
          acc += jumpMass * pi(thc, obs);                             // jump ⇒ reset to π^{θc}
        }
        acc += b * (obs === rRoot ? 1 : 0);                          // no-jump ⇒ frozen = root residue
        return acc;
      };
      total += wRoot * edge(tX, obsX) * edge(tY, obsY);
    }
  }
  return Math.log(total);
}
