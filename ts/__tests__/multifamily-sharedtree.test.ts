/**
 * F2.8 Inc 6 (6a/6b) — multi-family MODE-B: a SHARED tree across families with
 * per-family rate multipliers r_f (r_0 ≡ 1 reference) and per-family alignments.
 *
 * Validates:
 *  - the materialization primitive (effective lengths = r·b_e);
 *  - makeSharedTreeGlobalTarget materializes r_f·b_e correctly (its per-family
 *    data-LL EQUALS makeTargetLogLikelihood on a history scaled by r_f·b_e), and
 *    scaling b_e scales every family's effective lengths;
 *  - the runner runs end-to-end, holds the shared invariants (r_0=1, b_e a valid
 *    map, all families keep ONE shared topology), and proposes the global moves;
 *  - DIRECTIONAL correctness: when family 1's data is far more diverged than the
 *    (reference) family 0, the rate-multiplier move drives r_1 > 1 (family 1
 *    lengthens its branches relative to the shared, family-0-anchored b_e).
 */
import {
    scaleBranchLengths, materializeEffectiveLengths, makeSharedTreeGlobalTarget,
    runSharedTreeMultiFamilyMCMC, RATE_MULTIPLIER_SLOT,
} from '../multifamily-sharedtree';
import { buildTargetConfig } from '../mcmc-runner';
import { makeTargetLogLikelihood } from '../mcmc';
import { emptyExtraState, StateSlot, CollectionState } from '../priors';
import { parseTreeAndMSA, History } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { BranchLengthMap } from '../tree';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function dnaParams(): TKF92Params {
    const m = new DenseRateMatrix(createDummyAlphabetMapping(dna));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, 0.25);
    m.setNegativeDiagonal();
    return { sub: m, indel: { lambda: 0.02, mu: 0.04, r: 0.5 } };
}
const TREE = '((a:0.2,b:0.2)e:0.2,(c:0.2,d:0.2)f:0.2)g;';
// Ungapped alignments so the rate / branch-length channel is what's exercised.
const mkHist = (seqs: Record<string, string>): History =>
    parseTreeAndMSA(TREE, new Map(Object.entries(seqs)), dna).history;
// Reference family: near-identical leaves (short branches optimal).
const histRef = (): History => mkHist({ a: 'ACGACG', b: 'ACGACG', c: 'ACGACG', d: 'ACGTCG', e: '******', f: '******', g: '******' });
// Diverged family: very different leaves (wants longer effective branches ⇒ r>1).
const histDiv = (): History => mkHist({ a: 'ACGACG', b: 'TGCATT', c: 'CATGAC', d: 'GTACGT', e: '******', f: '******', g: '******' });

const bEslot = (bE: BranchLengthMap): StateSlot => ({ kind: 'RealMap', value: bE });

describe('mode-b primitives', () => {
    test('scaleBranchLengths / materializeEffectiveLengths scale every branch by r', () => {
        const h = histRef();
        const scaled = scaleBranchLengths(h.branchLength, 2.5);
        for (const [k, v] of h.branchLength) expect(scaled.get(k)).toBeCloseTo(v * 2.5, 12);
        const mat = materializeEffectiveLengths(h, h.branchLength, 0.5);
        for (const [k, v] of h.branchLength) expect(mat.branchLength.get(k)).toBeCloseTo(v * 0.5, 12);
        expect(mat.tree).toBe(h.tree); // topology untouched
    });
});

describe('makeSharedTreeGlobalTarget — effective-length materialization', () => {
    const base = dnaParams();
    const families = [
        { history: histRef(), extra: emptyExtraState() },
        { history: histDiv(), extra: emptyExtraState() },
    ];
    const bE = histRef().branchLength;
    const rate = [1, 1.7];
    const config = { seed: 1, numIterations: 1, params: base, moveWeights: {} } as never;
    const { targetConfig } = buildTargetConfig([], undefined);

    test('per-family data-LL equals makeTargetLogLikelihood at r_f·b_e', async () => {
        const target = makeSharedTreeGlobalTarget(families, rate, config, [], targetConfig, () => 0);
        const g = new Map<string, StateSlot>([['tree.branchLengths', bEslot(bE)]]);
        const got = await target.familyDataLogLik(g);
        for (let f = 0; f < families.length; f++) {
            const direct = await makeTargetLogLikelihood(base, undefined)(
                materializeEffectiveLengths(families[f].history, bE, rate[f]));
            expect(got[f]).toBeCloseTo(direct, 9);
        }
    });

    test('scaling b_e scales every family\'s effective lengths (LL responds)', async () => {
        const target = makeSharedTreeGlobalTarget(families, rate, config, [], targetConfig, () => 0);
        const g1 = new Map<string, StateSlot>([['tree.branchLengths', bEslot(bE)]]);
        const g2 = new Map<string, StateSlot>([['tree.branchLengths', bEslot(scaleBranchLengths(bE, 1.5))]]);
        const ll1 = await target.familyDataLogLik(g1);
        const ll2 = await target.familyDataLogLik(g2);
        for (let f = 0; f < families.length; f++) expect(Math.abs(ll1[f] - ll2[f])).toBeGreaterThan(1e-6);
    });
});

describe('runSharedTreeMultiFamilyMCMC — end-to-end + invariants', () => {
    const base = dnaParams();
    const mkCollection = (): CollectionState => ({
        families: [
            { history: histRef(), extra: emptyExtraState() },
            { history: histDiv(), extra: emptyExtraState() },
        ],
        globalExtra: new Map<string, StateSlot>([['tree.branchLengths', bEslot(histRef().branchLength)]]),
    });

    test('runs, keeps r_0=1, a valid shared b_e, ONE shared topology, and proposes global moves', async () => {
        const res = await runSharedTreeMultiFamilyMCMC(
            mkCollection(),
            { seed: 3, numIterations: 12, params: base, moveWeights: { alignSubtree: 1 }, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true } as never,
            { rounds: 4, globalMovesPerRound: 2 },
        );
        expect(res.globalAcceptance!.proposed).toBeGreaterThan(0);
        const bE = res.globalExtra.get('tree.branchLengths')!.value as BranchLengthMap;
        expect(bE.size).toBe(histRef().branchLength.size);
        for (const v of bE.values()) expect(v).toBeGreaterThan(0);
        // r_0 stayed the reference; both families kept the SAME topology (branch set).
        expect((res.families[0].finalExtra.get(RATE_MULTIPLIER_SLOT)!.value as number[])[0]).toBe(1);
        const t0 = [...res.families[0].finalHistory.tree].sort();
        const t1 = [...res.families[1].finalHistory.tree].sort();
        expect(t1).toEqual(t0);
    });

    test('DIRECTIONAL: a far-more-diverged family 1 drives its rate multiplier r_1 > 1', async () => {
        // Average final r_1 over a few seeds (single draws are noisy); the diverged
        // family wants longer effective branches than the family-0-anchored b_e.
        let sum = 0; const K = 4;
        for (let s = 0; s < K; s++) {
            const res = await runSharedTreeMultiFamilyMCMC(
                mkCollection(),
                { seed: 100 + s * 13, numIterations: 40, params: base, moveWeights: { alignSubtree: 1 }, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true } as never,
                { rounds: 20, globalMovesPerRound: 2, rateScaleBound: 0.4 },
            );
            sum += (res.families[1].finalExtra.get(RATE_MULTIPLIER_SLOT)!.value as number[])[0];
        }
        expect(sum / K).toBeGreaterThan(1.0);
    });
});
