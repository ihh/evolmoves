/**
 * `sampleByCumulative` right-edge regression: when `u ≥ Σweights` (float accumulation), the fallback must
 * return the last NON-ZERO-weight index — never a zero-weight (inactive/disabled) move.  Regression for the
 * bug where the policy path selected a weight-0 Mode-2 move (`timeValidSlide`, last in the enumeration) in a
 * Mode-1 chain via the naive `weights.length-1` fallback, which then threw.
 */
import { sampleByCumulative, sumWeights } from '../nn/movetype/policy';

describe('nn/movetype — sampleByCumulative right-edge fallback', () => {
    it('never returns a trailing zero-weight index', () => {
        const w = [1.0, 2.0, 0.5, 0, 0];   // last two are inactive (weight 0)
        const s = sumWeights(w);
        // u exactly at / past the right edge (float rounding) must NOT pick index 3 or 4.
        for (const u of [s, s + 1e-12, s * (1 + 1e-15)]) {
            const i = sampleByCumulative(w, u);
            expect(w[i]).toBeGreaterThan(0);
            expect(i).toBe(2);   // the last non-zero index
        }
    });

    it('interior draws are unaffected', () => {
        const w = [1.0, 2.0, 0.5, 0, 0];
        expect(sampleByCumulative(w, 0.5)).toBe(0);
        expect(sampleByCumulative(w, 1.5)).toBe(1);
        expect(sampleByCumulative(w, 3.2)).toBe(2);
    });
});
