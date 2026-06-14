/**
 * Tests for #71 — auto-adjusting kernel (move-mix) weights.
 *
 * Two layers:
 *   1. `reweightMovesByESJD` (pure helper): direction, total-preservation,
 *      ergodicity floor, dead-window no-op, single-move degeneracy.
 *   2. `runMCMC` integration: bit-identical when off / when on-but-never-fired
 *      (the ESJD accumulation must not perturb the RNG stream), and that an
 *      engaged adapter actually re-balances the weights while preserving the
 *      active-builtin total and respecting the floor.
 *
 * The diminishing-adaptation validity argument (Roberts & Rosenthal 2007) is
 * structural — the per-step gain decays so Σ perturbations is finite and the
 * chain stays ergodic without a freeze — and is documented at the helper; here
 * we pin the mechanism, not the asymptotic law.
 */
import {
    runMCMC, MCMCConfig, MoveType, reweightMovesByESJD,
} from '../mcmc-runner';
import { parseTreeAndMSA } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

function dnaTKFParams(): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) matrix.setRate(i, j, 0.1);
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
}

function makeTestHistory() {
    return parseTreeAndMSA(
        '((a:1,b:1)e:1,(c:1,d:1)f:1)g;',
        new Map([
            ['a', 'AC-'], ['b', 'AC-'], ['c', '-AC'], ['d', '-AC'],
            ['e', '**-'], ['f', '-**'], ['g', '***'],
        ]),
        dnaAlphabet,
    ).history;
}

function baseConfig(overrides: Partial<MCMCConfig> = {}): MCMCConfig {
    return {
        seed: 7,
        numIterations: 30,
        params: dnaTKFParams(),
        moveWeights: {
            alignSubtree: 1, treeScale: 1, branchSlide: 1,
            pruneGraftAlign: 0, pruneGraft: 0,
        },
        subtreeExpansionProb: 0.5,
        bandWidth: Infinity,
        thinning: 1,
        logScaleBound: 0.1,
        ...overrides,
    };
}

const M = (entries: [string, number][]) => new Map(entries as [MoveType, number][]);

describe('reweightMovesByESJD (pure helper)', () => {
    const active: MoveType[] = ['alignSubtree', 'treeScale'];

    it('grows the higher-ESJD move and preserves the active total', () => {
        const cur = M([['alignSubtree', 1], ['treeScale', 1]]);
        const changed = reweightMovesByESJD(
            active, cur,
            M([['alignSubtree', 10], ['treeScale', 1]]),   // AS jumps 10× more
            M([['alignSubtree', 5], ['treeScale', 5]]),
            2, 0.4,
        );
        expect(changed).toBe(true);
        expect(cur.get('alignSubtree')!).toBeGreaterThan(cur.get('treeScale')!);
        expect(cur.get('alignSubtree')! + cur.get('treeScale')!).toBeCloseTo(2, 9);
    });

    it('honours the ergodicity floor under sustained one-sided pressure', () => {
        const cur = M([['alignSubtree', 1], ['treeScale', 1]]);
        const floor = 0.1 * 2 / 2;   // floorFrac · activeTotal / nActive = 0.1
        for (let k = 0; k < 100; k++) {
            reweightMovesByESJD(
                active, cur,
                M([['alignSubtree', 1000], ['treeScale', 1e-6]]),
                M([['alignSubtree', 1], ['treeScale', 1]]),
                2, 0.4,
            );
        }
        // The loser shrinks but NEVER drops below the floor — that is the
        // ergodicity guarantee.  Its resting point sits a little above the floor
        // because the per-step shrink is clamped (×0.7, never →0), so the
        // reserve-share term stays positive at equilibrium; we assert the
        // bound, not the (clamp-dependent) fixed point.
        expect(cur.get('treeScale')!).toBeGreaterThanOrEqual(floor - 1e-9);
        expect(cur.get('treeScale')!).toBeLessThan(1);            // it did shrink
        expect(cur.get('alignSubtree')!).toBeGreaterThan(1);      // winner grew
        expect(cur.get('alignSubtree')! + cur.get('treeScale')!).toBeCloseTo(2, 9);
    });

    it('is a no-op on a dead window (zero total ESJD)', () => {
        const cur = M([['alignSubtree', 1], ['treeScale', 1]]);
        const before = new Map(cur);
        const changed = reweightMovesByESJD(
            active, cur,
            M([['alignSubtree', 0], ['treeScale', 0]]),
            M([['alignSubtree', 5], ['treeScale', 5]]),
            2, 0.4,
        );
        expect(changed).toBe(false);
        expect(cur).toEqual(before);
    });

    it('leaves a single active move unchanged (degenerate)', () => {
        const cur = M([['alignSubtree', 1]]);
        const changed = reweightMovesByESJD(
            ['alignSubtree'], cur,
            M([['alignSubtree', 42]]), M([['alignSubtree', 7]]),
            1, 0.4,
        );
        // total of one move = activeTotal regardless ⇒ renorm pins it back to 1.
        expect(cur.get('alignSubtree')!).toBeCloseTo(1, 12);
        expect(changed).toBe(true);
    });

    it('per-step factor is clamped (one window cannot swing a weight > ±40%)', () => {
        const cur = M([['alignSubtree', 1], ['treeScale', 1]]);
        // Extreme ratio; pre-renorm factor would be huge but is clamped to 1.4.
        reweightMovesByESJD(
            active, cur,
            M([['alignSubtree', 1e9], ['treeScale', 1]]),
            M([['alignSubtree', 1], ['treeScale', 1]]),
            2, 5.0,   // large gain to try to blow past the clamp
        );
        // After clamp the adjusted weights are AS×1.4, TS×0.7 (sum 2.1); the
        // reserve-floor split (floor 0.1 each, reserve 1.8 by share) gives
        // AS = 0.1 + 1.8·(1.4/2.1) = 1.3,  TS = 0.1 + 1.8·(0.7/2.1) = 0.7.
        expect(cur.get('alignSubtree')!).toBeCloseTo(1.3, 9);
        expect(cur.get('treeScale')!).toBeCloseTo(0.7, 9);
    });
});

describe('runMCMC auto-adjusting move weights', () => {
    it('off ⇒ bit-identical trajectory + no finalMoveWeights', async () => {
        const history = makeTestHistory();
        const rOff1 = await runMCMC(history, baseConfig());
        const rOff2 = await runMCMC(history, baseConfig({ adaptMoveWeights: false }));
        expect(rOff2.logLikelihoods).toEqual(rOff1.logLikelihoods);
        expect(rOff2.logHRs).toEqual(rOff1.logHRs);
        expect(rOff1.finalMoveWeights).toBeUndefined();
        expect(rOff2.finalMoveWeights).toBeUndefined();
    });

    it('on but interval never reached ⇒ bit-identical (accumulation has no RNG side-effect)', async () => {
        const history = makeTestHistory();
        const rOff = await runMCMC(history, baseConfig());
        const rNever = await runMCMC(history, baseConfig({
            adaptMoveWeights: true, moveWeightAdaptInterval: 100000,
        }));
        // The ESJD accumulation runs every iter but the re-tune never fires,
        // so the proposal weights — and thus the RNG stream — are untouched.
        expect(rNever.logLikelihoods).toEqual(rOff.logLikelihoods);
        expect(rNever.logHRs).toEqual(rOff.logHRs);
        // finalMoveWeights present (auto-weighting was on) but equals the initial mix.
        const fw = rNever.finalMoveWeights!;
        expect(fw.get('alignSubtree')!).toBeCloseTo(1, 9);
        expect(fw.get('treeScale')!).toBeCloseTo(1, 9);
        expect(fw.get('branchSlide')!).toBeCloseTo(1, 9);
    });

    it('engaged ⇒ re-balances weights, preserves active total + floor', async () => {
        const history = makeTestHistory();
        const r = await runMCMC(history, baseConfig({
            numIterations: 60, adaptMoveWeights: true,
            moveWeightAdaptInterval: 10, moveWeightAdaptGain: 0.5,
        }));
        const fw = r.finalMoveWeights!;
        expect(fw).toBeDefined();
        // Active set = exactly the moves that started with positive weight.
        expect(new Set(fw.keys())).toEqual(new Set<MoveType>(['alignSubtree', 'treeScale', 'branchSlide']));
        // Active-builtin total is held constant (3 moves × initial weight 1).
        const sum = [...fw.values()].reduce((a, b) => a + b, 0);
        expect(sum).toBeCloseTo(3, 6);
        // Ergodicity floor respected (0.1 · 3 / 3 = 0.1).
        for (const w of fw.values()) expect(w).toBeGreaterThanOrEqual(0.1 - 1e-9);
        // Adaptation actually moved at least one weight off its initial value.
        const moved = [...fw.values()].some((w) => Math.abs(w - 1) > 1e-3);
        expect(moved).toBe(true);
    });

    it('only adapts moves that started active (disabled moves stay disabled)', async () => {
        const history = makeTestHistory();
        const r = await runMCMC(history, baseConfig({
            numIterations: 40,
            moveWeights: { alignSubtree: 1, treeScale: 1, pruneGraftAlign: 0, pruneGraft: 0, branchSlide: 0 },
            adaptMoveWeights: true, moveWeightAdaptInterval: 10,
        }));
        const fw = r.finalMoveWeights!;
        expect(new Set(fw.keys())).toEqual(new Set<MoveType>(['alignSubtree', 'treeScale']));
        expect(fw.has('branchSlide')).toBe(false);     // never enters the adapted set
        expect([...fw.values()].reduce((a, b) => a + b, 0)).toBeCloseTo(2, 6);
    });
});
