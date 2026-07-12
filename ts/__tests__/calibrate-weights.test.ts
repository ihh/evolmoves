/**
 * Unit coverage for the move-weight calibrator (`ts/calibrate-weights.ts`): the topology-ESS fit
 * engine + both fixture builders + the emitted artifact.  Kept small/fast (tiny DNA, few iters) —
 * this asserts the machinery runs, ranks by the ESS objective, and reduces sensibly; the scientific
 * calibration is an offline CLI run, not a jest test.
 */
import {
    calibrateWeights, referenceFixture, simulateFixture, simulatedFixtureSet,
    calibratedWeightsArtifact, DEFAULT_PILOT_MOVE_WEIGHTS,
} from '../calibrate-weights';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { mersenneTwisterRNG } from '../rng';
import { setGpuPolicy } from '../gpu-policy';

setGpuPolicy('neither');

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function params(): TKF92Params {
    const m = new DenseRateMatrix(createDummyAlphabetMapping(dna));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, 0.25);
    m.setNegativeDiagonal();
    return { sub: m, indel: { lambda: 0.02, mu: 0.022, r: 0.5 } };
}

describe('calibrate-weights', () => {
    test('simulateFixture builds a valid warm-start History with the requested leaves', () => {
        const f = simulateFixture('sim', 5, params(), dna, mersenneTwisterRNG(1), { branchScale: 0.4 });
        expect(f.h0.seqs.size).toBe(5);          // one sequence per leaf
        expect(f.h0.tree.size).toBeGreaterThan(0);
        expect(f.params).toBeDefined();
    });

    test('referenceFixture builds from aligned rows and rejects < 3 sequences', () => {
        const rows = new Map<string, string>([
            ['a', 'ACGTACGT'], ['b', 'AC-TACGT'], ['c', 'ACGTA-GT'], ['d', 'ACGTACG-'],
        ]);
        const f = referenceFixture('ref', rows, params(), dna);
        expect(f.h0.seqs.size).toBe(4);
        expect(() => referenceFixture('bad', new Map([['a', 'AC'], ['b', 'AC']]), params(), dna)).toThrow();
    });

    test('fit runs, ranks by topology-ESS, and reduces on a single-point grid', async () => {
        const f = simulateFixture('sim', 5, params(), dna, mersenneTwisterRNG(2), { branchScale: 0.5 });
        const res = await calibrateWeights([f], { topologyGrid: [1, 2], iterations: 150, reps: 1, seed: 99 });
        expect(res.ranked).toHaveLength(2);
        // ranked is sorted by the objective (topoESS) descending.
        expect(res.ranked[0].topoESS).toBeGreaterThanOrEqual(res.ranked[1].topoESS);
        expect(res.best).toBe(res.ranked[0]);
        expect(res.classWeights.topology).toBe(res.best.topologyWeight);
        // every grid point carries the ESJD/accept diagnostics alongside the objective.
        for (const p of res.ranked) {
            expect(Number.isFinite(p.topoESS)).toBe(true);
            expect(Number.isFinite(p.topoESJD)).toBe(true);
            expect(p.topoAccept).toBeGreaterThanOrEqual(0);
        }

        // single-point grid ⇒ that point is the best, no edge warning ambiguity.
        const one = await calibrateWeights([f], { topologyGrid: [1], iterations: 120, reps: 1, seed: 7 });
        expect(one.ranked).toHaveLength(1);
        expect(one.best.topologyWeight).toBe(1);
        expect(one.optimumAtEdge).toBe(false);
    });

    test('emitted artifact has the calibrated class weights + the pilot mix + ESS objective tag', async () => {
        const f = simulateFixture('sim', 5, params(), dna, mersenneTwisterRNG(3), { branchScale: 0.4 });
        const res = await calibrateWeights([f], { topologyGrid: [1, 3], iterations: 120, reps: 1, seed: 5 });
        const art = calibratedWeightsArtifact(res);
        expect(art.objective).toBe('topology-ess');
        expect(art.classWeights.topology).toBe(res.best.topologyWeight);
        expect(art.moveWeights).toEqual(DEFAULT_PILOT_MOVE_WEIGHTS);
        expect(typeof art.note).toBe('string');
    });

    test('simulatedFixtureSet produces one fixture per (leaf count × perCount)', () => {
        const set = simulatedFixtureSet(params(), dna, { leafCounts: [5, 6], perCount: 2, seed: 11, branchScale: 0.4 });
        expect(set).toHaveLength(4);
        expect(new Set(set.map(f => f.name)).size).toBe(4);   // distinct names
    });
});
