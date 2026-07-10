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
    runSharedTreeMultiFamilyMCMC, proposeSharedTopologyStep, proposeSharedTopologyMTM,
    buildSharedTreeCollection, RATE_MULTIPLIER_SLOT,
} from '../multifamily-sharedtree';
import { buildTargetConfig, bindExtra } from '../mcmc-runner';
import { mersenneTwisterRNG } from '../rng';
import { makeTargetLogLikelihood, computeLogSub } from '../mcmc';
import { emptyExtraState, StateSlot, CollectionState, LogTargetTerm, Operator, ChainState } from '../priors';
import { parseTreeAndMSA, History, suppressDegree2Nodes } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { BranchLengthMap } from '../tree';
import { linkShared } from '../linkage';
import { goldmanYangKaKsPrior, buildGY94RateMatrix, N_SENSE_CODONS } from '../substmodels/goldman-yang';
import { codonAlphabet, tokenizeCodonRow } from '../substmodels/codon';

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

describe('runSharedTreeMultiFamilyMCMC — shared genuine-NNI topology move (Inc 6c, single-try)', () => {
    const base = dnaParams();
    // Suppress the degree-2 root ⇒ an unrooted 4-taxon tree (one internal edge,
    // 2 NNI interchanges) so the shared-topology move has somewhere to go.
    // BOTH families share this topology; family 0 is the rate reference (r_0=1),
    // so the shared b_e = family 0's branch lengths.
    const suppress = (h: History): History => suppressDegree2Nodes(h);
    // Input groups (a,b)|(c,d), but the DATA prefers (a,c)|(b,d): a≡c, b≡d.
    const favA = (): History => suppress(mkHist({ a: 'ACGTAC', b: 'TGCATG', c: 'ACGTAC', d: 'TGCATG', e: '******', f: '******', g: '******' }));
    const favB = (): History => suppress(mkHist({ a: 'ACGTAC', b: 'TGCATG', c: 'ACGTAC', d: 'TGCATG', e: '******', f: '******', g: '******' }));
    const mkColl = (): CollectionState => {
        const h0 = favA();
        return {
            families: [{ history: h0, extra: emptyExtraState() }, { history: favB(), extra: emptyExtraState() }],
            globalExtra: new Map<string, StateSlot>([['tree.branchLengths', bEslot(h0.branchLength)]]),
        };
    };
    // bipartition of the {a,b,c,d} leaves implied by the (single) internal edge.
    const leafGrouping = (h: History): string => {
        // crude leaf-set-on-each-side-of-the-internal-edge key (the 4-taxon quartet)
        const names = h.nodeName;
        const internal = [...h.tree].map((bk) => bk).filter((bk) => {
            const deg = (node: number) => [...h.tree].filter((b) => { const lo = b & 0x3ffffff, hi = (b - lo) / 0x4000000; return lo === node || hi === node; }).length;
            const lo = bk & 0x3ffffff, hi = (bk - lo) / 0x4000000;
            return deg(lo) >= 3 && deg(hi) >= 3;
        });
        void names; void internal;
        // Use the canonical topology key: sorted set of branch keys is enough to
        // distinguish the 3 quartets for a fixed leaf labelling.
        return [...h.tree].sort((a, b) => a - b).join(',');
    };

    test('keeps ONE shared topology across families, valid b_e, r_0=1; the move is proposed', async () => {
        const coll = mkColl();
        const res = await runSharedTreeMultiFamilyMCMC(
            coll,
            { seed: 5, numIterations: 16, params: base, moveWeights: { alignSubtree: 1 }, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true } as never,
            { rounds: 8, globalMovesPerRound: 1, topologyMovesPerRound: 2 },
        );
        // proposed counts include the topology proposals (8 rounds × 2).
        expect(res.globalAcceptance!.proposed).toBeGreaterThanOrEqual(8 * 2);
        // shared-tree invariant: both families have the IDENTICAL branch-key set.
        const t0 = [...res.families[0].finalHistory.tree].sort((a, b) => a - b);
        const t1 = [...res.families[1].finalHistory.tree].sort((a, b) => a - b);
        expect(t1).toEqual(t0);
        // b_e valid (one positive entry per branch).
        const bE = res.globalExtra.get('tree.branchLengths')!.value as BranchLengthMap;
        expect(bE.size).toBe(t0.length);
        for (const v of bE.values()) expect(v).toBeGreaterThan(0);
        expect((res.families[0].finalExtra.get(RATE_MULTIPLIER_SLOT)!.value as number[])[0]).toBe(1);
    });

    test('ONCE-COUNTING: the shared b_e prior + topology prior are counted ONCE (not per family)', async () => {
        // The load-bearing mode-b property a flux-DB gate is blind to: the SHARED
        // priors enter the accept ratio as a SINGLE difference, never summed over
        // families.  We score ONE topology step with N=2 families and recompute the
        // diffs from scratch, asserting the move used 1× (not 2×).
        const sumKeys = (h: History): number => [...h.tree].reduce((s, kk) => s + kk, 0);
        const blLP = (bE: BranchLengthMap): number => { let s = 0; for (const v of bE.values()) s += -v; return s; };
        const topoLP = (h: History): number => sumKeys(h);  // per-quartet-distinct (branch-key set changes under NNI)
        const h0 = favA();
        const families = [
            { history: h0, extra: new Map<string, StateSlot>([[RATE_MULTIPLIER_SLOT, { kind: 'RealArray', value: [1] }]]) },
            { history: favB(), extra: new Map<string, StateSlot>([[RATE_MULTIPLIER_SLOT, { kind: 'RealArray', value: [1] }]]) },
        ];
        const rate = [1, 1];
        const config = { seed: 1, numIterations: 1, params: base, moveWeights: {} } as never;
        const { targetConfig } = buildTargetConfig([], undefined);
        const target = makeSharedTreeGlobalTarget(families, rate, config, [], targetConfig, blLP);
        const curBE = h0.branchLength;
        const currentGlobal = new Map<string, StateSlot>([['tree.branchLengths', bEslot(curBE)]]);
        const currentLL = await target.familyDataLogLik(currentGlobal);

        // Try a few RNG seeds until a step actually scores a move (att != null).
        let scored = 0;
        for (let s = 0; s < 12 && scored < 3; s++) {
            const tRng = mersenneTwisterRNG(1000 + s);
            const res = await proposeSharedTopologyStep(
                tRng, (5000 + s) >>> 0,
                // fresh copies so the in-place accept of one trial doesn't leak into the next
                families.map((f) => ({ history: f.history, extra: new Map(f.extra) })),
                [...rate], currentGlobal, [...currentLL], config, target, blLP, topoLP, Infinity, Infinity,
            );
            if (!res.debug) continue;
            scored++;
            const { dTopoPrior, dPriorBE, proposedRefHistory, proposedBE } = res.debug;
            // recomputed SINGLE differences:
            const expTopo = topoLP(proposedRefHistory) - topoLP(h0);
            const expBE = blLP(proposedBE) - blLP(curBE);
            expect(dTopoPrior).toBeCloseTo(expTopo, 9);            // counted ONCE
            expect(dPriorBE).toBeCloseTo(expBE, 9);                // counted ONCE
            // and NOT 2× (the per-family-summed bug) — guard against a false pass when the diff is ~0:
            if (Math.abs(expTopo) > 1e-6) expect(Math.abs(dTopoPrior - 2 * expTopo)).toBeGreaterThan(1e-6);
        }
        expect(scored).toBeGreaterThan(0);
    });

    test('DIRECTIONAL: the move migrates the shared topology toward the data-favoured quartet', async () => {
        // The input groups (a,b)|(c,d) but a≡c, b≡d ⇒ the data favour a different
        // quartet.  Over enough topology moves the shared tree should leave the
        // (unfavoured) input quartet for at least some seeds.
        const inputKey = leafGrouping(favA());
        let changed = 0; const K = 6;
        for (let s = 0; s < K; s++) {
            const res = await runSharedTreeMultiFamilyMCMC(
                mkColl(),
                { seed: 200 + s * 17, numIterations: 30, params: base, moveWeights: { alignSubtree: 1 }, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true } as never,
                { rounds: 15, globalMovesPerRound: 0, topologyMovesPerRound: 3 },
            );
            if (leafGrouping(res.families[0].finalHistory) !== inputKey) changed++;
        }
        expect(changed).toBeGreaterThan(0); // the topology moved away from the unfavoured input in ≥1 seed
    });

    test('MTM K=1 reduces EXACTLY to the single-try move (same logAccept, same accept decision)', async () => {
        // Lever 1's load-bearing reduction: at K=1 the pooled-pga MTM IS the
        // validated single-try move (logZF−logZR = Σ_f pgaLogHR_f), and consumes
        // the SAME RNG (no pickProportionalLog draw at K=1), so it is bit-identical.
        const blLP = (bE: BranchLengthMap): number => { let s = 0; for (const v of bE.values()) s += -v; return s; };
        const topoLP = (): number => 0;
        const config = { seed: 1, numIterations: 1, params: base, moveWeights: {} } as never;
        const { targetConfig } = buildTargetConfig([], undefined);
        const mkFams = () => [
            { history: favA(), extra: new Map<string, StateSlot>([[RATE_MULTIPLIER_SLOT, { kind: 'RealArray', value: [1] }]]) },
            { history: favB(), extra: new Map<string, StateSlot>([[RATE_MULTIPLIER_SLOT, { kind: 'RealArray', value: [1] }]]) },
        ];
        const run = async (mtm: boolean) => {
            const fams = mkFams(); const rate = [1, 1];
            const tgt = makeSharedTreeGlobalTarget(fams, rate, config, [], targetConfig, blLP);
            const g = new Map<string, StateSlot>([['tree.branchLengths', bEslot(fams[0].history.branchLength)]]);
            const ll = await tgt.familyDataLogLik(g);
            const res = mtm
                ? await proposeSharedTopologyMTM(mersenneTwisterRNG(424242), 9090, fams, rate, g, ll, config, tgt, blLP, topoLP, Infinity, Infinity, 1)
                : await proposeSharedTopologyStep(mersenneTwisterRNG(424242), 9090, fams, rate, g, ll, config, tgt, blLP, topoLP, Infinity, Infinity);
            return { res, tree: [...fams[0].history.tree].sort((a, b) => a - b) };
        };
        const single = await run(false);
        const mtm1 = await run(true);
        expect(mtm1.res.accepted).toBe(single.res.accepted);
        expect(mtm1.res.debug!.logAccept).toBeCloseTo(single.res.debug!.logAccept, 9);
        expect(mtm1.res.debug!.dPriorBE).toBeCloseTo(single.res.debug!.dPriorBE, 9);
        expect(mtm1.tree).toEqual(single.tree);
    });

    test('MTM K>1 runs, stays synced, accepts (uniform + data-guided)', async () => {
        const blLP = (bE: BranchLengthMap): number => { let s = 0; for (const v of bE.values()) s += -v; return s; };
        const config = { seed: 1, numIterations: 1, params: base, moveWeights: {} } as never;
        const { targetConfig } = buildTargetConfig([], undefined);
        for (const beta of [undefined, 0.3]) {
            const fams = [
                { history: favA(), extra: new Map<string, StateSlot>([[RATE_MULTIPLIER_SLOT, { kind: 'RealArray', value: [1] }]]) },
                { history: favB(), extra: new Map<string, StateSlot>([[RATE_MULTIPLIER_SLOT, { kind: 'RealArray', value: [1] }]]) },
            ];
            const rate = [1, 1];
            const tgt = makeSharedTreeGlobalTarget(fams, rate, config, [], targetConfig, blLP);
            let g = new Map<string, StateSlot>([['tree.branchLengths', bEslot(fams[0].history.branchLength)]]);
            let ll = await tgt.familyDataLogLik(g);
            const tRng = mersenneTwisterRNG(31337);
            let accepts = 0;
            for (let s = 0; s < 20; s++) {
                const res = await proposeSharedTopologyMTM(tRng, (7000 + s) >>> 0, fams, rate, g, ll, config, tgt, blLP, () => 0, Infinity, Infinity, 4, beta);
                if (res.accepted) { g = res.currentGlobal; ll = res.currentLL; accepts++; }
                // synced invariant holds every step.
                expect([...fams[1].history.tree].sort((a, b) => a - b)).toEqual([...fams[0].history.tree].sort((a, b) => a - b));
            }
            expect(accepts).toBeGreaterThan(0);
        }
    });

    test('buildSharedTreeCollection (Inc 6d): assembles a shared-tree collection + runs end-to-end with MTM + data-guided', async () => {
        const h0 = favA();
        const { collection } = buildSharedTreeCollection([h0, favB()]);
        expect(collection.families).toHaveLength(2);
        expect((collection.families[0].extra.get(RATE_MULTIPLIER_SLOT)!.value as number[])[0]).toBe(1);
        const bE = collection.globalExtra.get('tree.branchLengths')!.value as BranchLengthMap;
        expect(bE.size).toBe(h0.tree.size);

        // full mode-b run: shared topology (MTM + data-guided) + b_e + rates + alignments.
        const res = await runSharedTreeMultiFamilyMCMC(
            collection,
            { seed: 9, numIterations: 16, params: base, moveWeights: { alignSubtree: 1 }, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true } as never,
            { rounds: 8, globalMovesPerRound: 1, topologyMovesPerRound: 2, topologyMtmK: 4, dataGuidedBeta: 0.3 },
        );
        // synced shared tree + valid b_e survive the whole run.
        const t0 = [...res.families[0].finalHistory.tree].sort((a, b) => a - b);
        expect([...res.families[1].finalHistory.tree].sort((a, b) => a - b)).toEqual(t0);
        const bEout = res.globalExtra.get('tree.branchLengths')!.value as BranchLengthMap;
        expect(bEout.size).toBe(t0.length);
        for (const v of bEout.values()) expect(v).toBeGreaterThan(0);
    });

    test('buildSharedTreeCollection rejects families on different trees', () => {
        const diffTree = suppressDegree2Nodes(mkHist({ a: 'ACGTAC', b: 'TGCATG', c: 'ACGTAC', d: 'TGCATG', e: '******', f: '******', g: '******' }));
        // a 5-leaf tree has a different branch-key set than the 4-leaf favA.
        const fiveLeaf = suppressDegree2Nodes(parseTreeAndMSA(
            '(((a:.2,b:.2)x:.2,c:.2)y:.2,(d:.2,e2:.2)z:.2)r;',
            new Map([['a', 'AC'], ['b', 'AC'], ['c', 'AC'], ['d', 'AC'], ['e2', 'AC'], ['x', '**'], ['y', '**'], ['z', '**'], ['r', '**']]), dna,
        ).history);
        void diffTree;
        expect(() => buildSharedTreeCollection([favA(), fiveLeaf])).toThrow(/shared tree|differs/i);
    });

    test('DATA-GUIDED (lever 2): pooled carried-substitution selection runs, stays synced, and migrates', async () => {
        // dataGuidedBeta draws the interchange ∝ exp(Σ_f β·carried logSub) — biased
        // toward the data-favoured quartet — and is Hastings-corrected (DB-exact).
        const inputKey = leafGrouping(favA());
        let changed = 0; const K = 6;
        for (let s = 0; s < K; s++) {
            const res = await runSharedTreeMultiFamilyMCMC(
                mkColl(),
                { seed: 300 + s * 19, numIterations: 30, params: base, moveWeights: { alignSubtree: 1 }, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true } as never,
                { rounds: 15, globalMovesPerRound: 0, topologyMovesPerRound: 3, dataGuidedBeta: 0.3 },
            );
            // synced tree invariant must still hold under the data-guided proposal.
            const t0 = [...res.families[0].finalHistory.tree].sort((a, b) => a - b);
            const t1 = [...res.families[1].finalHistory.tree].sort((a, b) => a - b);
            expect(t1).toEqual(t0);
            if (leafGrouping(res.families[0].finalHistory) !== inputKey) changed++;
        }
        expect(changed).toBeGreaterThan(0);
    });
});

// ============================================================================
// F2.8 — --shared-tree × PER-FAMILY factor-override composition.  A shared tree
// across families, each family carrying its OWN Goldman–Yang ω (a per-family
// 'substitution-felsenstein' override).  The tree stays genuinely shared; the
// override factor is applied per family, reading each family's own codon.omega.
// ============================================================================
describe('runSharedTreeMultiFamilyMCMC — per-family substitution override composition', () => {
    const FREQS = Array(N_SENSE_CODONS).fill(1 / N_SENSE_CODONS);
    // A 61-state codon base: buildGY94 (unit-rate, uniform freqs) is a valid
    // reversible codon Q for the indel-emission eqm; ω is the override's own scalar.
    const codonBase = (): TKF92Params => ({ sub: buildGY94RateMatrix(1, 2, FREQS, true), indel: { lambda: 0.02, mu: 0.04, r: 0.5 } });
    const CODON_TREE = '((A:0.3,B:0.3)P:0.2,C:0.4)R;';
    const codonHist = (rows: Record<string, string>): History =>
        parseTreeAndMSA(CODON_TREE, new Map(Object.entries(rows)), codonAlphabet(), '-', undefined, (r) => tokenizeCodonRow(r)).history;
    // Two families' single-codon alignments (kept to 1 column: each 61-state
    // Felsenstein eval is costly, so a minimal fixture keeps the suite fast);
    // internal P,R are placeholders (3 chars).
    const rowsA = { A: 'TTT', B: 'TTC', C: 'TTG', P: '***', R: '***' };
    const rowsB = { A: 'TTT', B: 'TTT', C: 'TTT', P: '***', R: '***' };
    const omegaSlot = (w: number): StateSlot => ({ kind: 'RealArray', value: [w] });

    test('the override is applied PER FAMILY (each family reads its OWN codon.omega)', async () => {
        const gy = goldmanYangKaKsPrior({ codonFreqs: FREQS });
        const base = codonBase();
        const h = codonHist(rowsA);
        // IDENTICAL data in both families, but different ω ⇒ any LL difference is
        // due to the per-family override reading the family's own slot.
        const families = [
            { history: h, extra: new Map<string, StateSlot>([['codon.omega', omegaSlot(0.2)]]) },
            { history: h, extra: new Map<string, StateSlot>([['codon.omega', omegaSlot(1.5)]]) },
        ];
        const rate = [1, 1];
        const config = { seed: 1, numIterations: 1, params: base, moveWeights: {} } as never;
        const { targetConfig } = buildTargetConfig([gy], undefined);
        const target = makeSharedTreeGlobalTarget(families, rate, config, [], targetConfig, () => 0);
        const g = new Map<string, StateSlot>([['tree.branchLengths', bEslot(h.branchLength)]]);
        const [ll0, ll1] = await target.familyDataLogLik(g);
        // Same data, different ω ⇒ the per-family override MUST make the LLs differ.
        expect(Math.abs(ll0 - ll1)).toBeGreaterThan(1e-6);
        // Each family's LL equals an INDEPENDENT scoring at that family's own ω.
        const direct = async (w: number): Promise<number> => {
            const { targetConfig: tc } = buildTargetConfig([gy], undefined);
            return makeTargetLogLikelihood(base, bindExtra(tc, new Map<string, StateSlot>([['codon.omega', omegaSlot(w)]])))(h);
        };
        expect(ll0).toBeCloseTo(await direct(0.2), 9);
        expect(ll1).toBeCloseTo(await direct(1.5), 9);
    });

    // A LIGHTWEIGHT (4-state DNA) per-family 'substitution-felsenstein' override —
    // same SHAPE as the real GY plugin (owns a positive scalar slot; its override
    // rebuilds a matrix from the slot; a multiplicative slide resamples it) but
    // cheap enough for a full end-to-end loop (the 61-codon GY eval is ~5s each).
    // Composition is model-agnostic, so this proves the runner threads a per-family
    // override through the full block + sweep loop; GY (above) proves the numbers.
    const SCALE_SLOT = 'test.subScale';
    const dnaScaledQ = (s: number): DenseRateMatrix => {
        const m = new DenseRateMatrix(createDummyAlphabetMapping(dna));
        for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, 0.25 * s);
        m.setNegativeDiagonal();
        return m;
    };
    const readScale = (st: ChainState): number => (st.extra.get(SCALE_SLOT)?.value as number[] | undefined)?.[0] ?? 1;
    const dnaScaleOverrideTerm = (): LogTargetTerm => {
        const op: Operator = {
            name: 'subScaleSlide', constraints: { preserves: [] }, effectClass: ['param'], weight: 1, kind: 'mh',
            propose(state, rng) {
                const x = readScale(state);
                const xNew = x * Math.exp(0.2 * (rng() * 2 - 1));
                const patched = new Map(state.extra);
                patched.set(SCALE_SLOT, { kind: 'RealArray', value: [xNew] });
                return { proposed: { history: state.history, extra: patched }, logHR: Math.log(xNew) - Math.log(x) };
            },
        };
        return {
            name: 'dna-sub-scale',
            requiredConstraints: {},
            stateSchema: [{ slotName: SCALE_SLOT, kind: 'RealArray' }],
            operators: [op],
            likelihoodFactorOverrides: new Map([['substitution-felsenstein',
                async (history, _params, extra) => computeLogSub(history, dnaScaledQ((extra.get(SCALE_SLOT)?.value as number[] | undefined)?.[0] ?? 1))]]),
            logProb: (st: ChainState) => { const s = readScale(st); return s > 0 ? -s : -Infinity; },  // Exp(1)
            sampleInitial: () => new Map<string, StateSlot>([[SCALE_SLOT, { kind: 'RealArray', value: [1] }]]),
        };
    };

    test('runs end-to-end (DNA override): ONE shared tree, r_0=1, and each family carries its own resampled override slot', async () => {
        const term = dnaScaleOverrideTerm();
        const base = dnaParams();
        const { collection } = buildSharedTreeCollection([histRef(), histDiv()]);
        const res = await runSharedTreeMultiFamilyMCMC(
            collection,
            { seed: 7, numIterations: 12, params: base, priorTerms: [term], moveWeights: { alignSubtree: 1 }, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true } as never,
            { rounds: 4, globalMovesPerRound: 1 },
        );
        // Shared-tree invariant: both families keep the IDENTICAL branch-key set.
        const t0 = [...res.families[0].finalHistory.tree].sort((a, b) => a - b);
        expect([...res.families[1].finalHistory.tree].sort((a, b) => a - b)).toEqual(t0);
        // Each family carries its OWN override slot (per-family scope).
        for (let f = 0; f < 2; f++) {
            const w = res.families[f].finalExtra.get(SCALE_SLOT);
            expect(w).toBeDefined();
            expect((w!.value as number[])[0]).toBeGreaterThan(0);
        }
        // Family 0 is the rate reference.
        expect((res.families[0].finalExtra.get(RATE_MULTIPLIER_SLOT)!.value as number[])[0]).toBe(1);
    });

    test('a POOLED (global-scoped) override is REFUSED under --shared-tree', async () => {
        const gy = goldmanYangKaKsPrior({ codonFreqs: FREQS });
        const base = codonBase();
        const { collection } = buildSharedTreeCollection([codonHist(rowsA), codonHist(rowsA)]);
        await expect(runSharedTreeMultiFamilyMCMC(
            collection,
            { seed: 1, numIterations: 4, params: base, priorTerms: [gy], moveWeights: { alignSubtree: 1 }, bandWidth: Infinity, burnIn: 0, skipSampledHistoriesStorage: true } as never,
            // Mark codon.omega GLOBAL ⇒ a pooled override ⇒ the shared-tree block
            // can't score under it ⇒ refuse.
            { rounds: 2, linkage: linkShared(['codon.omega']) },
        )).rejects.toThrow(/POOLED|global-scoped/i);
    });

    test('override + shared-topology moves is REFUSED (topology move scores bare TKF92)', async () => {
        const gy = goldmanYangKaKsPrior({ codonFreqs: FREQS });
        const base = codonBase();
        const { collection } = buildSharedTreeCollection([codonHist(rowsA), codonHist(rowsA)]);
        await expect(runSharedTreeMultiFamilyMCMC(
            collection,
            { seed: 1, numIterations: 4, params: base, priorTerms: [gy], moveWeights: { alignSubtree: 1 }, bandWidth: Infinity, burnIn: 0, skipSampledHistoriesStorage: true } as never,
            { rounds: 2, topologyMovesPerRound: 1 },
        )).rejects.toThrow(/shared-topology moves are not yet supported/i);
    });
});
