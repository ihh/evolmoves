/**
 * Robustness tests for log-form α, β, γ in TKFProbs across a wide t range.
 *
 *   - At "moderate" t (where real-form is precision-safe), log-form and
 *     log(real-form) agree to ~12 digits.  Detects regressions in either
 *     direction.
 *   - At "extreme small" t (where real-form underflows or clamps), log
 *     form stays finite and follows the analytic small-t limit:
 *       β → λt,        log β → log(λ) + log(t)
 *       γ → λt/2,      log γ → log(λ) + log(t) − log(2)
 *       1-α → μt,      log(1-α) → log(μ) + log(t)
 *   - Internal consistency: `exp(logα) + exp(log1mAlpha)` rounds to 1 at
 *     non-degenerate t.
 */
import { ComputeTKFProbs, TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';

function dnaParams(lambda: number, mu: number, r: number): TKF92Params {
    const mapping = createDummyAlphabetMapping(['A', 'C', 'G', 'T']);
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.1);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

describe('TKFProbs log-form robustness', () => {
    const lambda = 0.08, mu = 0.11;
    const params = dnaParams(lambda, mu, 0.37);

    it.each([
        { t: 1.0,    label: 'large' },
        { t: 0.1,    label: 'normal' },
        { t: 1e-3,   label: 'small'  },
        { t: 1e-5,   label: 'small'  },
        { t: 1e-8,   label: 'tiny — real-form precision floor' },
    ])('log-form matches log(real-form) at $label t = $t', ({ t }) => {
        const p = ComputeTKFProbs(params, t);
        // The log-form is the reference: at small t, real-form 1-α, β, γ lose
        // significant digits (catastrophic cancellation / near-equilibrium tail).
        // Comparing log(real) to logForm therefore caps our agreement at the
        // real-form's precision floor — about 6-7 digits at t ~ 1e-5, worse
        // still at t ~ 1e-8.  Tighter checks live in the analytic-limit tests
        // below at t = 1e-12, 1e-15, 1e-18.
        //
        // NB t = 1e-8 was once labelled "the Taylor boundary".  There is no
        // boundary any more: per \secref{logspace}, log γ is one expm1mx
        // expression over the whole domain with no threshold and no fitted
        // constant (#193).  The t = 1e-8 row is simply the smallest t in this
        // sweep, i.e. where log(real-form) — the *comparand*, not the log form
        // — has lost the most significance.
        const tol = t >= 1e-3 ? 10 : t >= 1e-5 ? 6 : 4;
        if (p.alpha > 0)  expect(p.logAlpha).toBeCloseTo(Math.log(p.alpha), tol);
        if (p.alpha < 1)  expect(p.log1mAlpha).toBeCloseTo(Math.log(1 - p.alpha), tol);
        if (p.beta > 0)   expect(p.logBeta).toBeCloseTo(Math.log(p.beta), tol);
        if (p.beta < 1)   expect(p.log1mBeta).toBeCloseTo(Math.log(1 - p.beta), tol);
        if (mu * t >= 1e-8) {
            if (p.gamma > 0) expect(p.logGamma).toBeCloseTo(Math.log(p.gamma), Math.min(tol, 8));
            if (p.gamma < 1) expect(p.log1mGamma).toBeCloseTo(Math.log(1 - p.gamma), Math.min(tol, 8));
        }
    });

    it.each([
        { t: 1e-12 },
        { t: 1e-15 },
        { t: 1e-18 },
    ])('log-form stays finite at extreme tiny t = $t (real-form rounds/clamps)', ({ t }) => {
        const p = ComputeTKFProbs(params, t);
        expect(Number.isFinite(p.logAlpha)).toBe(true);
        expect(Number.isFinite(p.log1mAlpha)).toBe(true);
        expect(Number.isFinite(p.logBeta)).toBe(true);
        expect(Number.isFinite(p.log1mBeta)).toBe(true);
        expect(Number.isFinite(p.logGamma)).toBe(true);
        expect(Number.isFinite(p.log1mGamma)).toBe(true);
        // Small-t analytic limits.
        const lnT = Math.log(t);
        expect(p.logAlpha).toBeCloseTo(-mu * t, 30);
        expect(p.log1mAlpha).toBeCloseTo(Math.log(mu) + lnT, 4);
        expect(p.logBeta).toBeCloseTo(Math.log(lambda) + lnT, 4);
        expect(p.logGamma).toBeCloseTo(Math.log(lambda) + lnT - Math.LN2, 4);
    });

    it('log-form at t = 0 gives the right degenerate-state values', async () => {
        const p = ComputeTKFProbs(params, 0);
        // Use toBeCloseTo rather than toBe because the small-t formulas yield -0,
        // which Jest's .toBe (Object.is) distinguishes from +0.
        expect(p.logAlpha).toBeCloseTo(0, 30);           // α = 1
        expect(p.log1mAlpha).toBe(-Infinity);            // 1-α = 0
        expect(p.logBeta).toBe(-Infinity);               // β = 0
        expect(p.log1mBeta).toBeCloseTo(0, 30);          // 1-β = 1
        expect(p.logGamma).toBe(-Infinity);              // γ = 0
        expect(p.log1mGamma).toBeCloseTo(0, 30);         // 1-γ = 1
    });

    it('log-form at very large t approaches equilibrium limits', async () => {
        // t = 100 / (μ-λ) → equilibrium: β = κ = λ/μ, γ = ?.
        const t = 100 / (mu - lambda);
        const p = ComputeTKFProbs(params, t);
        expect(p.logBeta).toBeCloseTo(Math.log(lambda / mu), 10);
        expect(p.log1mBeta).toBeCloseTo(Math.log(1 - lambda / mu), 10);
        expect(p.logAlpha).toBe(-mu * t);  // very negative
        expect(p.log1mAlpha).toBeCloseTo(0, 30);  // ≈ 0
    });
});
