import {
  TKF92IndelParams,
  TKF92Params,
  ComputeTKFProbs,
  TKF92JointPairHMM,
  TriadStateIndex,
  TriadStateType,
  TriadStateToSmideStates,
  MidAlphabet,
  MidAlphabetSymIndex,
  TriadHMM,
  TriadElim,
  TriadForwardMatrix,
  SplitTriadPath,
  ComposeTriadPath,
} from '../tkf';
import { DenseRateMatrix } from '../submat';
import { SmideStateIndex, SmideForwardMatrix } from '../smide';
import { createDummyAlphabetMapping } from '../sequence';
import { PairHMMStateType } from '../hmm';
import { logPathTransProb } from '../hmm';
import { LogProfile } from '../felsenstein';
import { FullEnvelope } from '../envelope';
import { Real, Util, logSumExp } from '../mathutil';

describe('TKF92 Model Tests', () => {
  let alphabet: string[];
  let alphabetMapping: any;
  let rateMatrix: DenseRateMatrix;
  let tkf92indelParams: TKF92IndelParams;
  let tkf91indelParams: TKF92IndelParams;
  let tkf92Params: TKF92Params;
  let tkf91Params: TKF92Params;

  beforeEach(() => {
    alphabet = ['A', 'C', 'G', 'T'];
    alphabetMapping = createDummyAlphabetMapping(alphabet);
    
    // Create a simple rate matrix
    rateMatrix = new DenseRateMatrix(alphabetMapping);
    rateMatrix.setRate(0, 1, 0.1); // A->C
    rateMatrix.setRate(0, 2, 0.2); // A->G
    rateMatrix.setRate(0, 3, 0.3); // A->T
    rateMatrix.setRate(1, 0, 0.1); // C->A
    rateMatrix.setRate(1, 2, 0.4); // C->G
    rateMatrix.setRate(1, 3, 0.2); // C->T
    rateMatrix.setRate(2, 0, 0.2); // G->A
    rateMatrix.setRate(2, 1, 0.4); // G->C
    rateMatrix.setRate(2, 3, 0.1); // G->T
    rateMatrix.setRate(3, 0, 0.3); // T->A
    rateMatrix.setRate(3, 1, 0.2); // T->C
    rateMatrix.setRate(3, 2, 0.1); // T->G
    rateMatrix.setNegativeDiagonal();

    tkf92indelParams = {
      lambda: 0.1,
      mu: 0.2,
      r: 0.5
    };

    tkf91indelParams = {
      lambda: 0.1,
      mu: 0.2,
      r: 0
    };

    tkf92Params = {
      sub: rateMatrix,
      indel: tkf92indelParams
    };

    tkf91Params = {
      sub: rateMatrix,
      indel: tkf91indelParams
    };
  });

  describe('ComputeTKFProbs', () => {
    it('should compute TKF probabilities correctly', async () => {
      const t = 1.0;
      const probs = ComputeTKFProbs(tkf92Params, t);

      expect(probs.alpha).toBeCloseTo(Math.exp(-tkf92indelParams.mu * t));
      expect(probs.kappa).toBeCloseTo(tkf92indelParams.lambda / tkf92indelParams.mu);
      expect(probs.nu).toBeCloseTo(tkf92indelParams.r + (1 - tkf92indelParams.r) * (tkf92indelParams.lambda / tkf92indelParams.mu));
      expect(probs.alphabet).toEqual(alphabet);
      expect(probs.pi).toHaveLength(alphabet.length);
      // exp_Qt is now per-block: single class ⇒ one block of alphabet.length².
      expect(probs.exp_Qt).toHaveLength(1);
      expect(probs.exp_Qt[0]).toHaveLength(alphabet.length);
    });

    it('should have valid probability values', async () => {
      const t = 0.5;
      const probs = ComputeTKFProbs(tkf92Params, t);

      expect(probs.alpha).toBeGreaterThanOrEqual(0);
      expect(probs.alpha).toBeLessThanOrEqual(1);
      expect(probs.beta).toBeGreaterThanOrEqual(0);
      expect(probs.beta).toBeLessThanOrEqual(1);
      expect(probs.gamma).toBeGreaterThanOrEqual(0);
      expect(probs.gamma).toBeLessThanOrEqual(1);
      expect(probs.kappa).toBeGreaterThan(0);
      expect(probs.nu).toBeGreaterThan(0);
    });

    // Regression test for the iter-16629 stall (2026-05-24): BranchSliding
    // can drive a branch length to ~1e-15.  At that t, mu*t is below
    // ulp(1.0), so exp(-mu*t) rounds to 1.0 exactly; the formula then
    // produces gamma = 1 - 0/0 = NaN, which propagates into the triad
    // HMM transition matrix and traps TriadRestoreNullState in its
    // Geometric(1-q) sampling loop with q = NaN.
    //
    // The fix is to substitute the L'Hopital limits (gamma → 0 as
    // t → 0, beta → 0 as t → 0).  Test that ComputeTKFProbs returns
    // finite values across the full t spectrum: 0, tiny, normal, huge.
    it('returns finite gamma and beta across the full t spectrum', async () => {
      const ts = [0, 1e-300, 1e-200, 1e-100, 1e-50, 1e-20, 1e-15, 1e-10, 1e-5,
                  0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0];
      for (const t of ts) {
        const probs = ComputeTKFProbs(tkf92Params, t);
        expect(Number.isFinite(probs.alpha)).toBe(true);
        expect(Number.isFinite(probs.beta)).toBe(true);
        expect(Number.isFinite(probs.gamma)).toBe(true);
        expect(probs.alpha).toBeGreaterThanOrEqual(0);
        expect(probs.alpha).toBeLessThanOrEqual(1);
        expect(probs.beta).toBeGreaterThanOrEqual(0);
        expect(probs.beta).toBeLessThanOrEqual(1);
        expect(probs.gamma).toBeGreaterThanOrEqual(0);
        expect(probs.gamma).toBeLessThanOrEqual(1);
      }
    });

    it('beta and gamma match their L\'Hopital limits at t → 0 and t → ∞', async () => {
      const kappa = tkf92indelParams.lambda / tkf92indelParams.mu;

      // t = 0 exactly: limits hit on the dot.
      const at_zero = ComputeTKFProbs(tkf92Params, 0);
      expect(at_zero.beta).toBe(0);
      expect(at_zero.gamma).toBe(0);

      // t very small but nonzero: limits approached, both at most O(t).
      // Pre-fix, this regime hit alpha = 1.0 exactly (mu*t < ulp(1)),
      // forcing gamma = 1 − 0/0 = NaN; post-fix the limit substitutes.
      const at_tiny = ComputeTKFProbs(tkf92Params, 1e-15);
      expect(Number.isFinite(at_tiny.beta)).toBe(true);
      expect(Number.isFinite(at_tiny.gamma)).toBe(true);
      expect(at_tiny.beta).toBeLessThan(1e-14);  // O(λt)
      expect(at_tiny.gamma).toBeLessThan(1e-14); // O(t) too

      // t → ∞ limit: beta → kappa, gamma → 0.  (alpha = exp(-mu*t)
      // underflows to 0 in float64 when mu*t > ~745.)
      const at_huge = ComputeTKFProbs(tkf92Params, 1e6);
      expect(at_huge.alpha).toBe(0);
      expect(at_huge.beta).toBeCloseTo(kappa, 10);
      expect(at_huge.gamma).toBe(0);
    });

    // ★ logGamma is a LOG-PROBABILITY: ≤ 0 everywhere, and → −∞ (not +∞) as
    // t → ∞, because γ → 0.  THIS IS THE ASSERTION THAT WAS MISSING, and its
    // absence is how a +∞ shipped: γ's cancellation-free numerator
    // S = d·φ(λt) + λ·φ(−dt) contains e^{λt}, so it OVERFLOWS for λt > ~709.78,
    // and log(+∞) = +∞ then inverted the sign of the limit.  No differential
    // gate could see it — the Rust twin shares the expression, so
    // engine-logsub-parity was comparing +∞ to +∞ in that regime.
    //
    // BOTH rate regimes are exercised because WHICH of α's underflow and S's
    // overflow comes first depends on μ/λ, and the two produce DIFFERENT
    // failures:
    //   • μ = 1.1λ (the production defaults, μ/λ > 745.13/709.78 ≈ 1.0498):
    //     α underflows first ⇒ the direct product is 0·∞ = NaN (loud).
    //   • μ = 1.001λ (μ/λ < 1.0498): S overflows first ⇒ finite·∞ = +∞, which
    //     clamp01 turns into γ = 1 — SILENT, and in a regime where the correct
    //     γ is still an ordinary number (9.65e-4 at λ=0.01, t=7.1e4), so the
    //     obvious `alpha === 0` guard is wrong here too (it would give 0).
    it('gamma and logGamma stay probabilities past the e^{λt} overflow onset, in both rate regimes', async () => {
      const regimes: Array<[number, number]> = [
        [0.01, 0.011],     // production defaults: α underflows first ⇒ was NaN
        [0.01, 0.01001],   // μ = 1.001λ:          S overflows first ⇒ was +∞ / γ = 1
        [0.1, 0.2],        // the fixture above
        [1.0, 1.000001],
      ];
      const ts = [0, 1e-300, 1e-100, 1e-20, 1e-12, 1e-8, 1e-4, 0.01, 0.35, 1.0,
                  10.0, 100.0, 1e3, 1e4, 7.1e4, 1e5, 1e6, 1e8, 1e12];
      for (const [lambda, mu] of regimes) {
        const p: TKF92Params = { sub: rateMatrix, indel: { lambda, mu, r: 0.5 } };
        for (const t of ts) {
          const q = ComputeTKFProbs(p, t, true);
          const where = `λ=${lambda} μ=${mu} t=${t}`;
          expect(Number.isFinite(q.gamma)).toBe(true);
          expect(q.gamma).toBeGreaterThanOrEqual(0);
          expect(q.gamma).toBeLessThanOrEqual(1);
          // A log-probability: never NaN, never above 0.
          expect(Number.isNaN(q.logGamma)).toBe(false);
          if (!(q.logGamma <= 0)) throw new Error(`logGamma = ${q.logGamma} > 0 at ${where}`);
          // log(1−γ) is the sum log μ + log E1 − log denomMix − log(1−α), so its
          // ABSOLUTE error is a few ULP of the largest summand — and where the true
          // value is ~0⁻ that rounds microscopically POSITIVE.  Measured worst
          // +2.27e-13 (λ=1e-4, t=1e-300, where the summands reach ~700) and
          // ≤ 1.4e-87 for any reachable branch length t ∈ [1e-9, 1e3].  That is a
          // pre-existing property of the four-log form, a different class from the
          // +∞ this test exists to catch, so the bound is DERIVED from the summand
          // scale rather than asserted as ≤ 0 (which would be false) or clamped.
          expect(Number.isNaN(q.log1mGamma)).toBe(false);
          const ulpBound = 64 * Number.EPSILON
                         * Math.max(1, Math.abs(q.log1mAlpha), Math.abs(q.logAlpha));
          if (!(q.log1mGamma <= ulpBound)) {
            throw new Error(`log1mGamma = ${q.log1mGamma} exceeds the ${ulpBound} ULP bound at ${where}`);
          }
        }
        // t → ∞ limits, checked WELL past the overflow onset.  ⚠ CORRECTED: this used
        // to assert `far.logGamma === -Infinity`, which PINNED THE DEFECT — γ → 0 is a
        // LIMIT, but at any FINITE t log γ is a finite number, and the only reason the
        // pre-fix code returned −∞ here is that it formed the real-space product α·S and
        // underflowed it.  Measured at λ=0.01, μ=0.011, t=1e12 the truth is
        // log γ = −1.0000000024e9, which the fixed code now returns.  So the assertion
        // becomes the STRONGER one: finite, hugely negative, and equal to the independent
        // asymptote ln d − ln(d + λ(1−e^{−dt})) − d·t.  (Real-space γ = 0 still holds —
        // exp(−1e9) underflows — so that line is unchanged.)
        const far = ComputeTKFProbs(p, 1e12, true);
        expect(far.gamma).toBe(0);
        expect(Number.isFinite(far.logGamma)).toBe(true);
        expect(far.logGamma).toBeLessThan(-1e5);
        const dFar = mu - lambda;
        const asymFar = Math.log(dFar)
          - Math.log(dFar + lambda * -Math.expm1(-dFar * 1e12)) - dFar * 1e12;
        // Absolute bound = a few ULP of the largest summand in the assembly (logα = −μt).
        const farBound = 8 * Number.EPSILON * Math.max(mu * 1e12, Math.abs(asymFar), 1);
        if (!(Math.abs(far.logGamma - asymFar) <= farBound)) {
          throw new Error(`logGamma at t=1e12, λ=${lambda} μ=${mu}: got ${far.logGamma}, `
            + `asymptote ${asymFar} (|Δ| ${Math.abs(far.logGamma - asymFar)} > ${farBound})`);
        }
      }
    });

    // ★ THE DOMAIN-EDGE GUARD, and the reason `logGamma <= 0` was not enough.
    //
    // `-Infinity <= 0` is TRUE, so the #196 gates — which assert exactly that — were
    // blind BY CONSTRUCTION to the UNDERFLOW that the #196 repair itself introduced:
    // it replaced the `+∞` with a bounded REAL-SPACE PRODUCT `α·S` and logged that,
    // and the product underflows once e^{−dt} does, so past `dt > ~745` the code
    // returned `logGamma = -Infinity` for a value log space represents perfectly well
    // (measured λ=0.01, μ/λ=1.1, t=1e6: `α·S = 0` ⇒ `−∞` against a true
    // log γ = −1002.397895).  A log-probability at a FINITE branch length is a FINITE
    // number unless the probability is exactly zero, and γ = α·S/(D·(1−α)) is zero
    // only at t = 0 — so over a spectrum of strictly positive t the assertion has to
    // be `Number.isFinite`, not `<= 0`.
    //
    // The spectrum is laid out in units of 1/λ so it straddles BOTH failure points at
    // once, for both rate ratios:
    //   • the e^{λt} OVERFLOW onset at λt ≈ 709.78 (709 / 710 / 711 bracket it);
    //   • the α·S UNDERFLOW point at d·t ≈ 745, i.e. λt ≈ 7450 at μ/λ = 1.1 and
    //     λt ≈ 7.45e5 at μ/λ = 1.001 — hence those two landmarks in the list.
    // All three regimes (representable S; overflowed S with representable α·S;
    // overflowed S with underflowed α·S) are therefore visited.
    it('logGamma is finite and negative straddling BOTH the overflow onset and the α·S underflow point', async () => {
      const lambdaT = [500, 709, 709.78, 710, 711, 1000, 7449, 7450, 7451,
                       1e4, 1e5, 7.45e5, 1e6, 1e7, 1e10];
      let cells = 0;
      for (const lambda of [1e-4, 0.01, 0.5]) {
        for (const ratio of [1.1, 1.001]) {
          const mu = lambda * ratio;
          const d = mu - lambda;
          const p: TKF92Params = { sub: rateMatrix, indel: { lambda, mu, r: 0.5 } };
          for (const lt of lambdaT) {
            const t = lt / lambda;
            const q = ComputeTKFProbs(p, t, true);
            const where = `λ=${lambda} μ/λ=${ratio} λt=${lt} dt=${d * t}`;
            if (!Number.isFinite(q.logGamma)) {
              throw new Error(`logGamma = ${q.logGamma} is not finite at ${where} — a `
                + `log-probability at a finite branch length.  NB \`logGamma <= 0\` passes `
                + `for -Infinity, which is exactly how the underflow survived #196.`);
            }
            if (!(q.logGamma <= 0)) throw new Error(`logGamma = ${q.logGamma} > 0 at ${where}`);
            // INDEPENDENT reference where the asymptote is valid (d·t ≫ 1):
            //   γ → (d/D)·e^{−dt},  D = d + λ(1−e^{−dt})
            // — a closed form sharing no code with the φ / log-φ machinery.
            if (d * t > 50) {
              const asym = Math.log(d)
                - Math.log(d + lambda * -Math.expm1(-d * t)) - d * t;
              const bound = 8 * Number.EPSILON * Math.max(mu * t, Math.abs(asym), 1);
              if (!(Math.abs(q.logGamma - asym) <= bound)) {
                throw new Error(`logGamma = ${q.logGamma} vs asymptote ${asym} at ${where} `
                  + `(|Δ| ${Math.abs(q.logGamma - asym)} > bound ${bound})`);
              }
            }
            cells++;
          }
        }
      }
      expect(cells).toBe(3 * 2 * lambdaT.length);
    });

    // Past the overflow onset the correct γ is NOT the t→∞ limit — in the
    // S-overflows-first regime it is an ordinary number that the pre-fix code
    // replaced with 1 (and an `alpha === 0` guard would replace with 0).  These
    // references are 80-digit mpmath, so this is an ABSOLUTE check, not a
    // differential one (see doc/findings/tkf91-gamma-reformulation-2026-11-20.md).
    it('gamma is ACCURATE past the overflow onset, not merely finite', async () => {
      const cells: Array<[number, number, number, number]> = [
        // λ,    μ,        t,      γ (mpmath, dps 60)
        [0.01, 0.01001, 7.1e4, 9.652274402494815911e-4],
        [0.01, 0.01001, 1e5,   5.8105748745882834601e-4],
        [0.01, 0.01001, 1e6,   4.5356632318104901647e-8],
        [0.01, 0.011,   7.1e4, 1.329532933864834269e-32],
        [0.01, 0.011,   1e5,   3.3818872509283163189e-45],
      ];
      for (const [lambda, mu, t, want] of cells) {
        const q = ComputeTKFProbs({ sub: rateMatrix, indel: { lambda, mu, r: 0.5 } }, t, true);
        const rel = Math.abs(q.gamma - want) / want;
        if (!(rel < 1e-9)) {
          throw new Error(`γ at λ=${lambda} μ=${mu} t=${t}: got ${q.gamma}, mpmath ${want} (rel ${rel})`);
        }
        const relLog = Math.abs(q.logGamma - Math.log(want)) / Math.abs(Math.log(want));
        if (!(relLog < 1e-9)) {
          throw new Error(`logγ at λ=${lambda} μ=${mu} t=${t}: got ${q.logGamma}, mpmath ${Math.log(want)}`);
        }
      }
    });

    // The cells where real-space γ UNDERFLOWS to 0 but log γ is an ordinary number —
    // i.e. exactly where the #196 bounded-product repair returned `-Infinity`.  Real γ
    // cannot discriminate here (it is 0 both before and after the fix), so the
    // assertion has to be on log γ, against a HIGH-PRECISION reference.
    //
    // References: mpmath at dps 60, printed to 22 significant digits; verified
    // dps-STABLE (log S moves ≤ 1.3e-58 between dps 60 and dps 120) and cross-checked
    // against the independent asymptote ln(d/D) − d·t (agreeing to ≤ 1e-117).
    //
    // Tolerance DERIVED, not fitted: the assembly is
    // logα + log S − log denomMix − log(1−α) with logα = −μt the dominant summand, so
    // its ABSOLUTE error is a few ULP of max(μt, |log S|).  Measured worst coefficient
    // 0.76; the bound uses 8, i.e. ~10× headroom.
    it('logGamma is accurate where real-space γ has underflowed to 0 (the #196 −∞ regime)', async () => {
      // λ,  μ,       t,     log γ (mpmath dps 60),  pre-fix value
      const cells: Array<[number, number, number, number, string]> = [
        [0.01, 0.011,   1e6,   -1002.397895272799257934, '-Infinity'],
        [1e-4, 0.00011, 1e8,   -1002.397895272799637084, '-Infinity'],
        [1.0,  2.0,     1000,  -1000.693147180559945309, '-Infinity'],
        [0.5,  0.55,    3000,   -152.3978952727985029634, 'finite (bounded-product arm)'],
        [0.01, 0.01001, 1e5,      -7.450660860294897888369, 'finite (bounded-product arm)'],
      ];
      for (const [lambda, mu, t, want, prefix] of cells) {
        const q = ComputeTKFProbs({ sub: rateMatrix, indel: { lambda, mu, r: 0.5 } }, t, true);
        const bound = 8 * Number.EPSILON * Math.max(mu * t, Math.abs(want), 1);
        if (!(Math.abs(q.logGamma - want) <= bound)) {
          throw new Error(`logγ at λ=${lambda} μ=${mu} t=${t}: got ${q.logGamma}, `
            + `mpmath ${want} (|Δ| ${Math.abs(q.logGamma - want)} > bound ${bound}); `
            + `pre-fix this cell read ${prefix}`);
        }
      }
    });
  });

  describe('TKF92JointPairHMM', () => {
    it('should create a valid joint pair HMM', async () => {
      const t = 1.0;
      const jointHMM = new TKF92JointPairHMM(tkf92Params, t);

      expect(jointHMM.getNumStates()).toBe(5);
      expect(jointHMM.getAlphabet()).toEqual(alphabet);
      
      const transMatrix = jointHMM.getLogTransitionMatrix().map(row => row.map(Math.exp));
      expect(transMatrix).toHaveLength(5);
      expect(transMatrix[0]).toHaveLength(5);
      
      // Check that probabilities are valid
      for (let i = 0; i < 4; i++) {
        for (let j = 1; j < 5; j++) {
          expect(transMatrix[i][j]).toBeGreaterThan(0);
          expect(transMatrix[i][j]).toBeLessThan(1);
        }
      }
      for (let i = 0; i < 5; i++) {
        expect(transMatrix[i][0]).toBe(0);  // transitions to start state
        expect(transMatrix[4][i]).toBe(0);  // transitions from end state
      }
    });
  });

  // The 6-state TKF92 conditional pair HMM was removed in the strip-J
  // refactor (June 2026).  Its role is filled by the boundary-preserving
  // TKF92 triad construction (TKF91 base + r-correction); see
  // doc/archive/proposals/triad-strip-J.md.

  describe('TriadStateType', () => {
    it('should correctly classify triad states', async () => {
      expect(TriadStateType(TriadStateIndex.SS)).toBe(PairHMMStateType.StateTypeS);
      expect(TriadStateType(TriadStateIndex.EE)).toBe(PairHMMStateType.StateTypeE);
      expect(TriadStateType(TriadStateIndex.MM)).toBe(PairHMMStateType.StateTypeM);
      expect(TriadStateType(TriadStateIndex.sI)).toBe(PairHMMStateType.StateTypeI);
      expect(TriadStateType(TriadStateIndex.mI)).toBe(PairHMMStateType.StateTypeI);
      expect(TriadStateType(TriadStateIndex.IM)).toBe(PairHMMStateType.StateTypeI);
      expect(TriadStateType(TriadStateIndex.iI)).toBe(PairHMMStateType.StateTypeI);
      expect(TriadStateType(TriadStateIndex.MD)).toBe(PairHMMStateType.StateTypeD);
      expect(TriadStateType(TriadStateIndex.ID)).toBe(PairHMMStateType.StateTypeN);
      expect(TriadStateType(TriadStateIndex.Ds)).toBe(PairHMMStateType.StateTypeD);
      expect(TriadStateType(TriadStateIndex.Dm)).toBe(PairHMMStateType.StateTypeD);
      expect(TriadStateType(TriadStateIndex.Di)).toBe(PairHMMStateType.StateTypeD);
      expect(TriadStateType(TriadStateIndex.Dd)).toBe(PairHMMStateType.StateTypeD);
    });
  });

  describe('TriadStateToSmideStates', () => {
    it('should correctly decompose triad states', async () => {
      expect(TriadStateToSmideStates(TriadStateIndex.SS)).toEqual([SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateS]);
      expect(TriadStateToSmideStates(TriadStateIndex.MM)).toEqual([SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateM]);
      expect(TriadStateToSmideStates(TriadStateIndex.sI)).toEqual([SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateI]);
      expect(TriadStateToSmideStates(TriadStateIndex.mI)).toEqual([SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateI]);
      expect(TriadStateToSmideStates(TriadStateIndex.IM)).toEqual([SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateM]);
      expect(TriadStateToSmideStates(TriadStateIndex.iI)).toEqual([SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateI]);
      expect(TriadStateToSmideStates(TriadStateIndex.MD)).toEqual([SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateD]);
      expect(TriadStateToSmideStates(TriadStateIndex.ID)).toEqual([SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateD]);
      expect(TriadStateToSmideStates(TriadStateIndex.Ds)).toEqual([SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateS]);
      expect(TriadStateToSmideStates(TriadStateIndex.Dm)).toEqual([SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateM]);
      expect(TriadStateToSmideStates(TriadStateIndex.Di)).toEqual([SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateI]);
      expect(TriadStateToSmideStates(TriadStateIndex.Dd)).toEqual([SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateD]);
      expect(TriadStateToSmideStates(TriadStateIndex.EE)).toEqual([SmideStateIndex.SmideStateE, SmideStateIndex.SmideStateE]);
    });
  });

  describe('MidAlphabet', () => {
    it('should have correct alphabet', async () => {
      expect(MidAlphabet).toEqual(['N', 'M', 'I', 'D']);
    });

    it('should have correct symbol indices', async () => {
      expect(MidAlphabetSymIndex.M).toBe(1);
      expect(MidAlphabetSymIndex.I).toBe(2);
      expect(MidAlphabetSymIndex.D).toBe(3);
    });
  });

  describe('TriadHMM', () => {
    let triadHMM: TriadHMM;

    beforeEach(() => {
      triadHMM = new TriadHMM(tkf92Params, 0.5, 0.3);
    });

    it('should create a valid triad HMM', async () => {
      // 13 states after strip-J: SS, sI, MM, mI, MD, IM, iI, ID, Ds,
      // Dm, Di, Dd, EE.
      expect(triadHMM.getNumStates()).toBe(13);
      expect(triadHMM.getAlphabet()).toEqual(MidAlphabet);

      const transMatrix = triadHMM.getLogTransitionMatrix().map(row => row.map(Math.exp));
      expect(transMatrix).toHaveLength(13);
      expect(transMatrix[0]).toHaveLength(13);

      // Check that probabilities are valid
      for (let i = 0; i < 13; i++) {
        for (let j = 0; j < 13; j++) {
          expect(transMatrix[i][j]).toBeGreaterThanOrEqual(0);
          expect(transMatrix[i][j]).toBeLessThanOrEqual(1);
        }
      }
    });

    it('should have correct log emission function', async () => {
      // Log-form emit: 0 means emit (real prob 1), -Infinity means not emit.
      const emit = triadHMM.getLogEmissionFunction();

      expect(emit(TriadStateIndex.SS, null, null)).toBe(0);
      expect(emit(TriadStateIndex.SS, null, MidAlphabetSymIndex.M)).toBe(-Infinity);
      expect(emit(TriadStateIndex.EE, null, null)).toBe(0);
      expect(emit(TriadStateIndex.EE, null, MidAlphabetSymIndex.M)).toBe(-Infinity);

      expect(emit(TriadStateIndex.MM, null, MidAlphabetSymIndex.M)).toBe(0);
      expect(emit(TriadStateIndex.MM, null, MidAlphabetSymIndex.I)).toBe(-Infinity);
      expect(emit(TriadStateIndex.MM, null, MidAlphabetSymIndex.D)).toBe(-Infinity);

      expect(emit(TriadStateIndex.sI, null, MidAlphabetSymIndex.I)).toBe(0);
      expect(emit(TriadStateIndex.mI, null, MidAlphabetSymIndex.I)).toBe(0);
      expect(emit(TriadStateIndex.IM, null, MidAlphabetSymIndex.I)).toBe(0);
      expect(emit(TriadStateIndex.iI, null, MidAlphabetSymIndex.I)).toBe(0);

      expect(emit(TriadStateIndex.MD, null, MidAlphabetSymIndex.D)).toBe(0);
      expect(emit(TriadStateIndex.Ds, null, MidAlphabetSymIndex.D)).toBe(0);
      expect(emit(TriadStateIndex.Dm, null, MidAlphabetSymIndex.D)).toBe(0);
      expect(emit(TriadStateIndex.Di, null, MidAlphabetSymIndex.D)).toBe(0);
      expect(emit(TriadStateIndex.Dd, null, MidAlphabetSymIndex.D)).toBe(0);
    });
  });

  describe('TriadElim', () => {
    let triadHMM: TriadHMM;
    let elimHMM: TriadHMM;

    beforeEach(() => {
      triadHMM = new TriadHMM(tkf92Params, 0.5, 0.3);
      elimHMM = TriadElim(triadHMM);
    });

    it('should eliminate null state transitions', async () => {
      const transMatrix = elimHMM.getLogTransitionMatrix().map(row => row.map(Math.exp));
      const INSDEL = TriadStateIndex.ID;

      // No transitions into or out of INSDEL
      for (let i = 0; i < 13; i++) {
        expect(transMatrix[i][INSDEL]).toBe(0);
        expect(transMatrix[INSDEL][i]).toBe(0);
      }
    });

    it('should preserve valid transition probabilities', async () => {
      const transMatrix = elimHMM.getLogTransitionMatrix().map(row => row.map(Math.exp));
      for (let i = 0; i < 13; i++) {
        for (let j = 0; j < 13; j++) {
          expect(transMatrix[i][j]).toBeGreaterThanOrEqual(0);
          expect(transMatrix[i][j]).toBeLessThanOrEqual(1);
        }
      }
    });
  });

  describe('SplitTriadPath', () => {
    it('should correctly split a simple triad path', async () => {
      const triadPath: TriadStateIndex[] = [
        TriadStateIndex.SS,
        TriadStateIndex.MM,
        TriadStateIndex.MM,
        TriadStateIndex.EE
      ];

      const [path1, path2] = SplitTriadPath(triadPath);

      expect(path1).toEqual([
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateE
      ]);

      expect(path2).toEqual([
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateE
      ]);
    });

    it('should handle complex triad paths with inserts and deletes', async () => {
      const triadPath: TriadStateIndex[] = [
        TriadStateIndex.SS,
        TriadStateIndex.sI,
        TriadStateIndex.IM,
        TriadStateIndex.Dm,
        TriadStateIndex.MD,
        TriadStateIndex.Dd,
        TriadStateIndex.Dd,
        TriadStateIndex.EE
      ];

      const [path1, path2] = SplitTriadPath(triadPath);

      expect(path1).toEqual([
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateI,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateE
      ]);

      // path2 is now 5-state SMIDE (no J distinction).  sI contributes
      // an I; IM/Dm contribute M; MD/Dd contribute D; EE contributes E.
      expect(path2).toEqual([
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateI,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateE
      ]);
    });
  });

  describe('ComposeTriadPath', () => {
    it('should correctly compose simple joint/cond paths', async () => {
      const path1: SmideStateIndex[] = [
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateI,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateE
      ];

      // path2 is 5-state SMIDE; the I before the first M/D maps to sI.
      const path2: SmideStateIndex[] = [
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateI,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateE
      ];

      const triadPath = ComposeTriadPath(path1, path2);

      expect(triadPath).toEqual([
        TriadStateIndex.SS,
        TriadStateIndex.sI,
        TriadStateIndex.IM,
        TriadStateIndex.Dm,
        TriadStateIndex.MD,
        TriadStateIndex.Dd,
        TriadStateIndex.Dd,
        TriadStateIndex.EE
      ]);
    });

    it('should handle insertions correctly', async () => {
      const path1: SmideStateIndex[] = [
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateE
      ];

      const path2: SmideStateIndex[] = [
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateI,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateE
      ];

      const triadPath = ComposeTriadPath(path1, path2);

      expect(triadPath).toEqual([
        TriadStateIndex.SS,
        TriadStateIndex.sI,
        TriadStateIndex.MM,
        TriadStateIndex.EE
      ]);
    });

    it('should handle a valid decomposable path', async () => {
      const originalPath: TriadStateIndex[] = [
        TriadStateIndex.SS,
        TriadStateIndex.MM,
        TriadStateIndex.mI,
        TriadStateIndex.MM,
        TriadStateIndex.EE
      ];

      const [path1, path2] = SplitTriadPath(originalPath);
      const reconstructed = ComposeTriadPath(path1, path2);

      expect(reconstructed).toEqual(originalPath);
    });
  });

  describe('TriadForwardMatrix', () => {
    let elimHMM: TriadHMM;

    beforeEach(() => {
      const triadHMM = new TriadHMM(tkf92Params, 0.5, 0.3);
      elimHMM = TriadElim(triadHMM);
    });

    it('should compute forward probabilities correctly', async () => {
      const output: MidAlphabetSymIndex[] = [
        MidAlphabetSymIndex.M,
        MidAlphabetSymIndex.M
      ];
      const trans = elimHMM.getLogTransitionMatrix().map(row => row.map(Math.exp));

      const matrix = new TriadForwardMatrix(elimHMM, output);

      expect(matrix.logF).toHaveLength(output.length + 1);
      expect(matrix.logF[0]).toHaveLength(13);

      expect(matrix.logF[0][TriadStateIndex.SS]).toBe(0);

      const expectedLogLike = Math.log(trans[TriadStateIndex.SS][TriadStateIndex.MM] * trans[TriadStateIndex.MM][TriadStateIndex.MM] * trans[TriadStateIndex.MM][TriadStateIndex.EE]);
      expect(matrix.logF[output.length][TriadStateIndex.EE]).toBeCloseTo(expectedLogLike);
    });

    it('should support traceback', async () => {
      const output: MidAlphabetSymIndex[] = [
        MidAlphabetSymIndex.M,
        MidAlphabetSymIndex.M
      ];
      const matrix = new TriadForwardMatrix(elimHMM, output);
      const mockRng = () => 0.5;
      const result = matrix.traceback(mockRng);
      expect(result.path).toHaveLength(output.length + 2);
      expect(result.path[0]).toBe(TriadStateIndex.SS);
      expect(result.path[result.path.length - 1]).toBe(TriadStateIndex.EE);
      expect(typeof result.logProb).toBe('number');
    });
  });

  describe('TKF91 triad reduces to direct joint pair HMM', () => {
    // At r=0 (TKF91) the boundary-preserving r-correction is the identity;
    // the 13-state triad transition probabilities are exactly the products
    // of TKF91 joint × TKF91 cond entries.  Marginalising out the middle
    // node should reproduce P(α-β) directly under joint(t1+t2).
    it('matches direct joint(t1+t2) likelihood at r=0', async () => {
      const t1 = 0.3;
      const t2 = 0.2;
      const totalTime = t1 + t2;

      const shortSequence: MidAlphabetSymIndex[] = [
        MidAlphabetSymIndex.M,
        MidAlphabetSymIndex.M,
      ];

      function check(params: TKF92Params, midSequence: MidAlphabetSymIndex[], tol: number) {
        const triadHMM = new TriadHMM(params, t1, t2);
        const elimHMM = TriadElim(triadHMM);
        const jointHMM_ac = new TKF92JointPairHMM(params, totalTime);

        const acPath = [SmideStateIndex.SmideStateS]
          .concat(midSequence.map(s => (s as number) as SmideStateIndex))
          .concat([SmideStateIndex.SmideStateE]);
        const acPathLogProb = logPathTransProb(jointHMM_ac, acPath);

        const forwardMatrix = new TriadForwardMatrix(elimHMM, midSequence);
        const triadLogProb = forwardMatrix.logF[midSequence.length][TriadStateIndex.EE];

        expect(acPathLogProb).toBeGreaterThan(-Infinity);
        expect(Math.abs(acPathLogProb - triadLogProb)).toBeLessThanOrEqual(tol);
      }

      // At r=0 the marginalisation property of the 13-state triad
      // (sum out middle node = direct joint) should be exact.
      check(tkf91Params, shortSequence, 1e-9);
    });
  });

  describe('Additional Utility Functions', () => {
    it('should handle edge cases in SplitTriadPath', async () => {
      const emptyPath: TriadStateIndex[] = [];
      const [path1, path2] = SplitTriadPath(emptyPath);
      expect(path1).toEqual([]);
      expect(path2).toEqual([]);
    });

    it('should handle minimal paths in ComposeTriadPath', async () => {
      const minPath1: SmideStateIndex[] = [
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateE
      ];
      const minPath2: SmideStateIndex[] = [
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateE
      ];

      const result = ComposeTriadPath(minPath1, minPath2);
      expect(result).toEqual([
        TriadStateIndex.SS,
        TriadStateIndex.EE
      ]);
    });

    it('should validate triad state types are consistent', async () => {
      // Test that all triad states map to valid PairHMM state types
      for (let i = 0; i < 13; i++) {
        const stateType = TriadStateType(i as TriadStateIndex);
        expect([
          PairHMMStateType.StateTypeS,
          PairHMMStateType.StateTypeM,
          PairHMMStateType.StateTypeI,
          PairHMMStateType.StateTypeD,
          PairHMMStateType.StateTypeN,
          PairHMMStateType.StateTypeE
        ]).toContain(stateType);
      }
    });

    it('should validate triad state decomposition is complete', async () => {
      // Test that all triad states can be decomposed to SMIDE states
      for (let i = 0; i < 13; i++) {
        const [state1, state2] = TriadStateToSmideStates(i as TriadStateIndex);
        expect([
          SmideStateIndex.SmideStateS,
          SmideStateIndex.SmideStateM,
          SmideStateIndex.SmideStateI,
          SmideStateIndex.SmideStateD,
          SmideStateIndex.SmideStateE
        ]).toContain(state1);
        expect([
          SmideStateIndex.SmideStateS,
          SmideStateIndex.SmideStateM,
          SmideStateIndex.SmideStateI,
          SmideStateIndex.SmideStateD,
          SmideStateIndex.SmideStateE
        ]).toContain(state2);
      }
    });
  });

  describe('Jukes-Cantor Forward Matrix vs Manual Enumeration', () => {
    it('should match manually enumerated path probabilities for AC->CG', async () => {
      // Set up Jukes-Cantor substitution model
      const alpha = 0.1; // substitution rate
      const t = 0.5; // evolutionary time
      
      const jcMatrix = new DenseRateMatrix(alphabetMapping);
      // Set all off-diagonal rates to alpha
      for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) {
          if (i !== j) {
            jcMatrix.setRate(i, j, alpha);
          }
        }
      }
      jcMatrix.setNegativeDiagonal();
      
      // Create TKF parameters with JC substitution model
      const jcTkfParams: TKF92Params = {
        sub: jcMatrix,
        indel: tkf92indelParams
      };
      
      // Compute TKF probabilities
      const tkfProbs = ComputeTKFProbs(jcTkfParams, t);
      
      // Create joint pair HMM
      const jointHMM = new TKF92JointPairHMM(jcTkfParams, t);
      
      // Jukes-Cantor probabilities
      const expTerm = Math.exp(-4 * alpha * t);
      const pDiag = 0.25 + 0.75 * expTerm;  // P(same nucleotide)
      const pOffDiag = 0.25 - 0.25 * expTerm;  // P(different nucleotide)
      
      // Sequences: ancestor AC, descendant CG
      // A=0, C=1, G=2, T=3
      const ancestorProf: LogProfile = [
        [0, -Infinity, -Infinity, -Infinity],  // Position 0: A
        [-Infinity, 0, -Infinity, -Infinity]   // Position 1: C
      ];
      const ancestorSeq = [0, 1]; // AC
      
      const descendantProf: LogProfile = [
        [-Infinity, 0, -Infinity, -Infinity],  // Position 0: C
        [-Infinity, -Infinity, 0, -Infinity]   // Position 1: G
      ];
      const descendantSeq = [1, 2]; // CG
      
      // Compute forward matrix probability
      const envelope = FullEnvelope(ancestorProf.length, descendantProf.length, jointHMM.getNumStates());
      const forwardMatrix = new SmideForwardMatrix(jointHMM, ancestorProf, descendantProf, envelope);
      const forwardLogProb = forwardMatrix.getLogForward();
      
      // Manual enumeration of all possible state paths for length-2 sequences
      const paths = [
        'SMME',    // S -> M -> M -> E
        'SMIDE',   // S -> M -> I -> D -> E  
        'SMDIE',   // S -> M -> D -> I -> E
        'SIDME',   // S -> I -> D -> M -> E
        'SDIME',   // S -> D -> I -> M -> E
        'SIMDE',   // S -> I -> M -> D -> E
        'SDMIE',   // S -> D -> M -> I -> E
        'SIIDDE',  // S -> I -> I -> D -> D -> E
        'SDDIIE',  // S -> D -> D -> I -> I -> E
        'SIDDIE',  // S -> I -> D -> D -> I -> E
        'SDIIDE',  // S -> D -> I -> I -> D -> E
        'SIDIDE',  // S -> I -> D -> I -> D -> E
        'SDIDIE'   // S -> D -> I -> D -> I -> E
      ];
      
      const manualLogProbs: Real[] = [];
      
      for (const pathStr of paths) {
        let logProb = 0;
        
        // Convert path string to state indices
        const stateSeq = pathStr.split('').map(c => {
          switch (c) {
            case 'S': return SmideStateIndex.SmideStateS;
            case 'M': return SmideStateIndex.SmideStateM;
            case 'I': return SmideStateIndex.SmideStateI;
            case 'D': return SmideStateIndex.SmideStateD;
            case 'E': return SmideStateIndex.SmideStateE;
            default: throw new Error(`Unknown state: ${c}`);
          }
        });
        
        // Calculate transition probabilities using TKF probabilities
        const transMatrix = jointHMM.getLogTransitionMatrix().map(row => row.map(Math.exp));
        for (let i = 0; i < stateSeq.length - 1; i++) {
          logProb += Util.log(transMatrix[stateSeq[i]][stateSeq[i + 1]]);
        }
        
        // Calculate emission probabilities based on path
        let ancPos = 0, descPos = 0;
        
        for (let i = 1; i < stateSeq.length - 1; i++) { // Skip S and E states
          const state = stateSeq[i];
          
          switch (state) {
            case SmideStateIndex.SmideStateM:
              // Match: emit both ancestor and descendant symbols
              const ancSym = ancestorSeq[ancPos];
              const descSym = descendantSeq[descPos];
              
              // Use manually computed probabilities
              const emitProb = (ancSym === descSym ? pDiag : pOffDiag) / 4;
              logProb += Util.log(emitProb);
              
              ancPos++;
              descPos++;
              break;
              
            case SmideStateIndex.SmideStateI:
              logProb += Util.log(0.25);
              descPos++;
              break;
              
            case SmideStateIndex.SmideStateD:
              logProb += Util.log(0.25); 
              ancPos++;
              break;
          }
        }
        
        manualLogProbs.push(logProb);
      }
      
      // Sum all path probabilities in log space
      const manualTotalLogProb = logSumExp(manualLogProbs);
      
      // Compare forward matrix result with manual enumeration
      // They should match within numerical precision
      expect(forwardLogProb).toBeCloseTo(manualTotalLogProb, 10);
    });
  });
});
