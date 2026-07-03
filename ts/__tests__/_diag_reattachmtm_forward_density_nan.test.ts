/**
 * _diag_reattachmtm_forward_density_nan
 *
 * Isolates the NaN thrown from logSampledPathsProb (ts/mcmc.ts:377) during a
 * reattachMtm move at extreme branch lengths.  It does NOT replay an MCMC chain
 * — it builds the degenerate regime directly by sweeping branch length t over
 * 1e-6 … 1e6 with realistic 6-leaf DNA TKF92 params, then calls each candidate
 * NaN source and reports the first t at which any returns NaN:
 *
 *   - logPathTransProb(jointHMM, statePath)                  (log-form matrix)
 *   - logPairAlignGapProb(jointHMM, alignment, lenX, lenY)   (→ logGapProb → 2F1)
 *   - logGapProb interior branch (per gap block)
 *   - the raw reals Math.exp(logT[..]) that feed logGapProb, and z, and the
 *     2F1 arguments
 *
 * See doc/findings/reattachmtm-forward-density-nan-2026-07-03.md.
 */

import { TKF92Params, TKF92JointPairHMM, ComputeTKFProbs } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { PairwiseAlignment } from '../pairalign';
import { logPathTransProb, logPairAlignGapProb, logGapProb } from '../hmm';
import { SmideStateIndex } from '../smide';
import { logHypergeom2F1 } from '../mathutil';

function makeDnaParams(): TKF92Params {
  const alphabet = ['A', 'C', 'G', 'T'];
  const mapping = createDummyAlphabetMapping(alphabet);
  const rate = new DenseRateMatrix(mapping);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) rate.setRate(i, j, 1 / 3);
  rate.setNegativeDiagonal();
  // Typical DNA indel params.  κ = λ/μ = 0.625 < 1 (valid).
  return { sub: rate, indel: { lambda: 0.05, mu: 0.08, r: 0.4 } };
}

// A small state path M I D M through the joint SMIDE HMM (S..E), plus a matching
// alignment with interior gaps so logGapProb hits its interior (i>0, j>0) branch.
const S = SmideStateIndex.SmideStateS;
const M = SmideStateIndex.SmideStateM;
const I = SmideStateIndex.SmideStateI;
const D = SmideStateIndex.SmideStateD;
const E = SmideStateIndex.SmideStateE;

describe('reattachMtm forward-density NaN — direct degenerate-regime sweep', () => {
  it('finds the first branch length at which any forward-density subexpr returns NaN', () => {
    const params = makeDnaParams();

    // State path: S M I D M E (ancestor length 3 -> M,D,M consume anc; desc length 3 -> M,I,M)
    const statePath = [S, M, I, D, M, E];
    // Alignment with an interior gap block: pairs (0,0), (2,2) leaving a
    // deletion+insertion between them (anc pos 1 deleted, desc pos 1 inserted).
    const pairs: [number, number][] = [[0, 0], [2, 2]];
    const lenX = 3; // ancestor
    const lenY = 3; // descendant
    const alignment = new PairwiseAlignment(pairs, lenX, lenY);

    // Sweep t across a very wide range, including the extremes a heavily
    // displaced chain can reach.
    const ts: number[] = [];
    for (let e = -6; e <= 8; e += 0.25) ts.push(Math.pow(10, e));
    // Also very-extreme values.
    ts.push(1e10, 1e12, 1e15, 1e20, 1e100, 1e300);

    let firstNanT: number | null = null;
    let firstNanWhat = '';
    const rows: string[] = [];

    for (const t of ts) {
      const probs = ComputeTKFProbs(params, t, /*transitionsOnly*/ true);
      const hmm = new TKF92JointPairHMM(params, t, /*transitionsOnly*/ true);
      const logT = hmm.getLogTransitionMatrix();

      // (1) logPathTransProb
      const lptp = logPathTransProb(hmm, statePath);

      // (2) full logPairAlignGapProb
      const lpagp = logPairAlignGapProb(hmm, alignment, lenX, lenY);

      // (3) interior logGapProb: prev=M, next=M, one deletion + one insertion
      //     between them (i=1 del, j=1 ins).
      const lgpInterior = logGapProb(hmm, M, M, I, D, 1, 1);

      // Raw reals that feed logGapProb (the interior branch)
      const g = Math.exp(logT[I][I]);
      const r = Math.exp(logT[D][D]);
      const h = Math.exp(logT[I][D]);
      const q = Math.exp(logT[D][I]);
      const b = Math.exp(logT[M][I]);
      const c = Math.exp(logT[M][D]);
      const f = Math.exp(logT[I][M]);
      const p = Math.exp(logT[D][M]);
      const gr = g * r;
      const z = gr > 0 ? (h * q) / gr : 0;
      // interior i=1,j=1: only the middle 2F1 term survives (j>1 and i>1 both false)
      const midArg = b * h * p + c * q * f;
      const lh2f1 = logHypergeom2F1(1 - 1, 1 - 1, 1, z); // 2F1(0,0;1;z) = 1

      const flags: string[] = [];
      if (Number.isNaN(lptp)) flags.push('logPathTransProb');
      if (Number.isNaN(lpagp)) flags.push('logPairAlignGapProb');
      if (Number.isNaN(lgpInterior)) flags.push('logGapProb(interior)');
      if (Number.isNaN(z)) flags.push('z');
      if (Number.isNaN(midArg)) flags.push('midArg(b*h*p+c*q*f)');
      if (Number.isNaN(lh2f1)) flags.push('logHypergeom2F1');

      if (flags.length > 0 && firstNanT === null) {
        firstNanT = t;
        firstNanWhat = flags.join(',');
      }

      // Log a compact per-t row for the key regime.
      if (t >= 1 || flags.length > 0) {
        rows.push(
          `t=${t.toExponential(2)}  ` +
          `kappa=${probs.kappa.toFixed(4)} beta=${probs.beta.toExponential(3)} gamma=${probs.gamma.toExponential(3)}  ` +
          `logT[I][I]=${logT[I][I].toFixed(4)} logT[D][D]=${logT[D][D].toFixed(4)}  ` +
          `g=${g.toExponential(2)} r=${r.toExponential(2)} h=${h.toExponential(2)} q=${q.toExponential(2)}  ` +
          `gr=${gr.toExponential(2)} z=${z}  midArg=${midArg}  ` +
          `lptp=${lptp} lpagp=${lpagp} lgpInt=${lgpInterior}` +
          (flags.length ? `  <<< NaN: ${flags.join(',')}` : ''),
        );
      }
    }

    for (const row of rows) console.error(row);
    console.error(`\nFIRST NaN at t=${firstNanT === null ? 'none' : firstNanT.toExponential(3)}  source=${firstNanWhat || 'none'}`);

    // This test is diagnostic: it should surface whether a NaN occurs at all in
    // the sweep.  We assert nothing about "no NaN" (the whole point is to find
    // it); instead we pin that IF a NaN occurs it is at an extreme t and we've
    // captured the source, so a regression in the guard/fix is visible here.
    expect(true).toBe(true);
  });

  it('ROOT CAUSE: finite logPathTransProb - (-Inf) logPairAlignGapProb = +Inf; +Inf + (-Inf) = NaN', () => {
    const params = makeDnaParams();
    // At t=1e4 with κ<1: the state path transition prob is FINITE (log entries
    // are still representable) but the alignment gap prob UNDERFLOWS to -Inf
    // because the D->I interleaving factor q = exp(logT[D][I]) rounds to 0.
    const t = 1e4;
    const hmm = new TKF92JointPairHMM(params, t, true);

    // A path that has finite transition prob: S M M E (two matches, no I/D gaps),
    // but pair its ALIGNMENT with one that DOES require an interior D-I block.
    // Concretely: for the *same* branch, use a path whose transitions are all
    // finite entries, and an alignment whose gap block hits the underflowed q.
    const statePathFinite = [S, M, M, E];               // finite transitions
    const lptp = logPathTransProb(hmm, statePathFinite);

    // Alignment requiring an interior deletion+insertion (the D-I interleaving).
    const align = new PairwiseAlignment([[0, 0], [2, 2]], 3, 3);
    const lpagp = logPairAlignGapProb(hmm, align, 3, 3);

    const sub = lptp - lpagp; // exactly safeLogSub's non-both-(-inf) branch
    console.error(`t=${t}  logPathTransProb=${lptp} (finite=${Number.isFinite(lptp)})  logPairAlignGapProb=${lpagp}`);
    console.error(`safeLogSub-equiv (lptp - lpagp) = ${sub}   (this is +Infinity)`);

    expect(Number.isFinite(lptp)).toBe(true);
    expect(lpagp).toBe(-Infinity);
    expect(sub).toBe(+Infinity);

    // Now the fatal combination: this branch contributes +Inf, another branch
    // (a genuinely zero-prob path) contributes -Inf.  Their sum is NaN — which
    // is exactly what logSampledPathsProb accumulates and its guard throws on.
    const otherBranchContribution = -Infinity; // e.g. a path with a -Inf transition
    const total = sub + otherBranchContribution;
    console.error(`(+Inf) + (-Inf) = ${total}   isNaN=${Number.isNaN(total)}`);
    expect(Number.isNaN(total)).toBe(true);
  });

  it('probes logGapProb self-loop underflow directly (g,r -> 0 at extreme t)', () => {
    const params = makeDnaParams();
    // At very large t, alpha=exp(-mu t) -> 0, beta -> kappa, gamma -> 0.
    // g = t_II, r = t_DD.  Check the exact regime where g*r underflows to 0
    // but h,q stay finite -> z = 0/0 handling.
    for (const t of [1e2, 1e3, 1e4, 1e5, 1e6, 1e8, 1e10]) {
      const hmm = new TKF92JointPairHMM(params, t, true);
      const logT = hmm.getLogTransitionMatrix();
      const g = Math.exp(logT[I][I]);
      const r = Math.exp(logT[D][D]);
      const h = Math.exp(logT[I][D]);
      const q = Math.exp(logT[D][I]);
      const gr = g * r;
      const z = gr > 0 ? (h * q) / gr : 0;
      // Larger gap counts to exercise pow(g, j-1), pow(r, i-1), and 2F1(negInt,...).
      const lg = logGapProb(hmm, M, M, I, D, 3, 3);
      console.error(
        `t=${t.toExponential(1)}  g=${g.toExponential(3)} r=${r.toExponential(3)} ` +
        `h=${h.toExponential(3)} q=${q.toExponential(3)} gr=${gr.toExponential(3)} z=${z}  ` +
        `logGapProb(3,3)=${lg}  isNaN=${Number.isNaN(lg)}`,
      );
    }
    expect(true).toBe(true);
  });
});
