/**
 * Tests for the per-class ESS-per-second guidance derivation (`web/src/panels/ess-guidance.ts`,
 * sampler-intent-redesign increment 4).  The testable core is "which class lags + which lever to
 * suggest": `buildClassEssRates` turns the worker's raw `{ ess, wallSeconds }` into an ESS/s rate
 * table, and `deriveEssGuidance` flags a materially-slow class and names its `--class-weight-*` lever.
 * Pure (plain-number inputs, no DOM / History).
 */
import { describe, it, expect } from 'vitest';
import { buildClassEssRates, deriveEssGuidance, LAG_RATIO } from '../panels/ess-guidance';
import type { MoveClass } from '../../../ts/moves/move-descriptor';

describe('buildClassEssRates', () => {
    it('computes ESS/s = ess / wallSeconds and sorts slowest-first', () => {
        const rates = buildClassEssRates(
            { alignment: 100, topology: 20 },
            { alignment: 10, topology: 10 },
        );
        expect(rates.map((r) => r.cls)).toEqual(['topology', 'alignment']); // 2/s < 10/s
        expect(rates.find((r) => r.cls === 'alignment')!.essPerSec).toBeCloseTo(10);
        expect(rates.find((r) => r.cls === 'topology')!.essPerSec).toBeCloseTo(2);
    });

    it('attaches the class-effort lever key + label for a known class', () => {
        const [r] = buildClassEssRates({ topology: 50 }, { topology: 5 });
        expect(r.leverKey).toBe('classWeightTopology');
        expect(r.leverLabel).toBe('Topology');
        expect(r.label).toBe('Topology');
    });

    it('omits a class missing either ess or wall-clock, or with a non-finite value', () => {
        const rates = buildClassEssRates(
            { alignment: 100, topology: Infinity, param: 10 },
            { alignment: 10, topology: 5 /* param wall missing */ },
        );
        expect(rates.map((r) => r.cls).sort()).toEqual(['alignment']); // topology frozen(∞), param no wall
    });

    it('sets essPerSec 0 when wall-clock is 0 (unmeasurable)', () => {
        const [r] = buildClassEssRates({ alignment: 100 }, { alignment: 0 });
        expect(r.essPerSec).toBe(0);
    });
});

describe('deriveEssGuidance', () => {
    it('flags a class that is materially (≥LAG_RATIO×) slower than the median of the others', () => {
        // topology 1/s vs alignment 10/s + branchLength 12/s (median 11) ⇒ 11× slower ⇒ lagging.
        const rates = buildClassEssRates(
            { topology: 10, alignment: 100, branchLength: 120 },
            { topology: 10, alignment: 10, branchLength: 10 },
        );
        const g = deriveEssGuidance(rates);
        expect(g.lagging?.cls).toBe('topology');
        expect(g.message).toContain('Topology');
        expect(g.message).toContain('Topology effort lever'); // names the concrete Goals lever
    });

    it('stays silent when the classes are balanced (within LAG_RATIO)', () => {
        const rates = buildClassEssRates(
            { topology: 80, alignment: 100, branchLength: 90 },
            { topology: 10, alignment: 10, branchLength: 10 },
        );
        const g = deriveEssGuidance(rates);
        expect(g.lagging).toBeNull();
        expect(g.message).toBeNull();
    });

    it('needs ≥2 measurable classes to compare', () => {
        const g = deriveEssGuidance(buildClassEssRates({ topology: 10 }, { topology: 10 }));
        expect(g.lagging).toBeNull();
        expect(g.message).toBeNull();
    });

    it('respects the LAG_RATIO boundary ("at least LAG_RATIO× slower": equality flags, less does not)', () => {
        // others both at 10/s (median 10); worst param at exactly 10/LAG_RATIO = 5/s ⇒ AT LEAST 2× ⇒ flagged.
        const atBoundary = buildClassEssRates(
            { param: 5, alignment: 10, topology: 10 },
            { param: 1, alignment: 1, topology: 1 },
        );
        expect(deriveEssGuidance(atBoundary).lagging?.cls).toBe<MoveClass>('param');

        // worst only 1.67× slower (6/s vs median 10/s) ⇒ within LAG_RATIO ⇒ NOT flagged.
        const withinRatio = buildClassEssRates(
            { param: 6, alignment: 10, topology: 10 },
            { param: 1, alignment: 1, topology: 1 },
        );
        expect(deriveEssGuidance(withinRatio).lagging).toBeNull();
    });
});
