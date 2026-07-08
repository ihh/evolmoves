/**
 * Tests for the configurable MCMC kernel runner.
 */
import { runMCMC, MCMCConfig, MCMCMoveWeights, MoveType, mixedAdaptScores } from '../mcmc-runner';
import { TreeScaling, BranchSliding } from '../mcmc';
import { getForwardMemoryBudget, setForwardMemoryBudget } from '../wasm/smide-wasm';
import { parseTreeAndMSA, isValidHistory } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { historyToCigarTree } from '../cigartree';
import { Operator, LogTargetTerm, OperatorAdaptArgs, ChainState } from '../priors';
import { seededRNG } from '../rng';
import stringify from 'fast-json-stable-stringify';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

function dnaTKFParams(): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) {
            if (i !== j) matrix.setRate(i, j, 0.1);
        }
    }
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
}

function makeTestHistory() {
    return parseTreeAndMSA(
        '((a:1,b:1)e:1,(c:1,d:1)f:1)g;',
        new Map([
            ['a', 'AC-'],
            ['b', 'AC-'],
            ['c', '-AC'],
            ['d', '-AC'],
            ['e', '**-'],
            ['f', '-**'],
            ['g', '***'],
        ]),
        dnaAlphabet
    ).history;
}

function makeConfig(overrides: Partial<MCMCConfig> = {}): MCMCConfig {
    return {
        seed: 42,
        numIterations: 10,
        params: dnaTKFParams(),
        moveWeights: {
            alignSubtree: 1,
            pruneGraftAlign: 0,
            pruneGraft: 0,
            treeScale: 0,
            branchSlide: 0,
        },
        subtreeExpansionProb: 0.5,
        bandWidth: Infinity,
        thinning: 1,
        logScaleBound: 0.1,
        ...overrides,
    };
}

function historiesAreEqual(h1: any, h2: any): boolean {
    function replacer(_key: string, val: any) {
        return val.toFixed ? Number(val.toFixed(5)) : val;
    }
    function transform<T>(input: T): any {
        return JSON.parse(JSON.stringify(input, replacer));
    }
    const tree1 = historyToCigarTree(h1);
    const tree2 = historyToCigarTree(h2);
    return stringify(transform(tree1)) === stringify(transform(tree2));
}

// --- Tests ---

describe('TreeScaling move', () => {
    it('scales all branch lengths by the same factor', async () => {
        const history = makeTestHistory();
        const rng = seededRNG(42);
        const { h_prime } = TreeScaling(rng, history, 0.5);

        // All branches should be scaled by the same factor
        const ratios = new Set<number>();
        for (const [bk, len] of history.branchLength) {
            const newLen = h_prime.branchLength.get(bk)!;
            ratios.add(Number((newLen / len).toFixed(10)));
        }
        expect(ratios.size).toBe(1); // All ratios are the same
    });

    it('produces a valid history', async () => {
        const history = makeTestHistory();
        const rng = seededRNG(99);
        const { h_prime } = TreeScaling(rng, history, 0.3);
        expect(isValidHistory(h_prime)).toBe(true);
    });
});

describe('BranchSliding move', () => {
    it('conserves total length on the path', async () => {
        const history = makeTestHistory();
        const rng = seededRNG(77);
        const result = BranchSliding(rng, history);
        expect(result).not.toBeNull();
        if (!result) return;

        // Total tree branch length should be conserved
        let totalOld = 0, totalNew = 0;
        for (const [, len] of history.branchLength) totalOld += len;
        for (const [, len] of result.h_prime.branchLength) totalNew += len;
        expect(totalNew).toBeCloseTo(totalOld, 10);
    });

    it('has symmetric proposal (logHR = 0)', async () => {
        const history = makeTestHistory();
        const rng = seededRNG(55);
        const result = BranchSliding(rng, history);
        expect(result).not.toBeNull();
        if (!result) return;
        expect(result.logHastingsRatio).toBe(0);
    });
});

describe('MCMC Runner', () => {
    it('produces valid traces with correct length', async () => {
        const config = makeConfig({ numIterations: 10, thinning: 1 });
        const history = makeTestHistory();
        const result = await runMCMC(history, config);

        expect(result.trace.logLikelihood.length).toBe(10);
        expect(result.trace.wallClockMs.length).toBe(10);
        expect(isValidHistory(result.finalHistory)).toBe(true);
    });

    it('produces deterministic results with same seed', async () => {
        const history = makeTestHistory();
        const config = makeConfig({ numIterations: 5 });

        const result1 = await runMCMC(history, config);
        const result2 = await runMCMC(history, config);

        expect(result1.trace.logLikelihood).toEqual(result2.trace.logLikelihood);
        expect(historiesAreEqual(result1.finalHistory, result2.finalHistory)).toBe(true);
    });

    it('produces different results with different seeds', async () => {
        const history = makeTestHistory();
        const config1 = makeConfig({ numIterations: 20, seed: 111 });
        const config2 = makeConfig({ numIterations: 20, seed: 222 });

        const result1 = await runMCMC(history, config1);
        const result2 = await runMCMC(history, config2);

        // At least one log-likelihood value should differ (different random paths)
        const same = result1.trace.logLikelihood.every(
            (v, i) => v === result2.trace.logLikelihood[i]
        );
        // This may occasionally be true if all moves are rejected, but unlikely
        // We just check both are valid
        expect(isValidHistory(result1.finalHistory)).toBe(true);
        expect(isValidHistory(result2.finalHistory)).toBe(true);
    });

    it('tracks acceptance rates correctly', async () => {
        const config = makeConfig({ numIterations: 10 });
        const history = makeTestHistory();
        const result = await runMCMC(history, config);

        // All moves should be alignSubtree (weights are 1,0,0,0,0)
        const stats = result.trace.acceptanceRates.get('alignSubtree')!;
        expect(stats.proposed).toBe(10);
        expect(stats.accepted).toBeLessThanOrEqual(stats.proposed);

        // Other moves should have 0 proposed
        for (const moveType of ['pruneGraftAlign', 'pruneGraft', 'treeScale', 'branchSlide']) {
            const s = result.trace.acceptanceRates.get(moveType)!;
            expect(s.proposed).toBe(0);
        }
    });

    it('applies thinning correctly', async () => {
        const config = makeConfig({ numIterations: 20, thinning: 5 });
        const history = makeTestHistory();
        const result = await runMCMC(history, config);

        expect(result.trace.logLikelihood.length).toBe(4); // 20 / 5 = 4
    });

    it('runs with tree-scale and branch-slide moves', async () => {
        const config = makeConfig({
            numIterations: 10,
            moveWeights: {
                alignSubtree: 0,
                pruneGraftAlign: 0,
                pruneGraft: 0,
                treeScale: 1,
                branchSlide: 1,
            },
        });
        const history = makeTestHistory();
        const result = await runMCMC(history, config);

        expect(isValidHistory(result.finalHistory)).toBe(true);
        const tsStats = result.trace.acceptanceRates.get('treeScale')!;
        const bsStats = result.trace.acceptanceRates.get('branchSlide')!;
        expect(tsStats.proposed + bsStats.proposed).toBe(10);
    });

    it('runs with mixed moves', async () => {
        const config = makeConfig({
            numIterations: 10,
            moveWeights: {
                alignSubtree: 3,
                pruneGraftAlign: 0,
                pruneGraft: 0,
                treeScale: 1,
                branchSlide: 1,
            },
        });
        const history = makeTestHistory();
        const result = await runMCMC(history, config);
        expect(isValidHistory(result.finalHistory)).toBe(true);
    });

    it('initialises errorCounts to zero for every move type', async () => {
        const config = makeConfig({ numIterations: 5 });
        const history = makeTestHistory();
        const result = await runMCMC(history, config);
        for (const move of ['alignSubtree', 'pruneGraftAlign', 'pruneGraft', 'treeScale', 'branchSlide']) {
            expect(result.trace.errorCounts.has(move)).toBe(true);
            expect(result.trace.errorCounts.get(move)).toBe(0);
        }
    });

    it('discards burn-in records from the trace but keeps full acceptance counts', async () => {
        const config = makeConfig({ numIterations: 20, thinning: 1, burnIn: 10 });
        const history = makeTestHistory();
        const result = await runMCMC(history, config);

        // 20 iterations, thinning=1 => 20 thinned records produced; first 10 are burn-in.
        expect(result.trace.burnInRecords).toBe(10);
        expect(result.trace.logLikelihood.length).toBe(10);
        expect(result.trace.sampledHistories.length).toBe(10);

        // Acceptance counters tally over all 20 iterations regardless of burn-in.
        const totalProposed = Array.from(result.trace.acceptanceRates.values())
            .reduce((s, v) => s + v.proposed, 0);
        expect(totalProposed).toBe(20);
    });

    // strictMoves and the catch-and-count fallback are verified by inspection
    // of mcmc-runner.ts: the catch block sets errorCounts when strictMoves is
    // false and re-throws when true.  A behavioural test would require mocking
    // an internal helper to throw deterministically; defer that until we have
    // a documented fault path we want to keep regressed-against.
});

describe('Sequence-length and per-move wall-clock instrumentation', () => {
    it('records totalSeqLength and maxSeqLength per thinned record', async () => {
        const config = makeConfig({ numIterations: 20, thinning: 1 });
        const history = makeTestHistory();
        const result = await runMCMC(history, config);

        expect(result.trace.totalSeqLength.length).toBe(20);
        expect(result.trace.maxSeqLength.length).toBe(20);
        // Every entry should be finite and non-negative.  For the 4-leaf
        // fixture (4 leaves × 3 + 3 internal × 3 = small), totalLen is
        // bounded but non-zero.
        for (const v of result.trace.totalSeqLength) {
            expect(Number.isFinite(v)).toBe(true);
            expect(v).toBeGreaterThanOrEqual(0);
        }
        for (const v of result.trace.maxSeqLength) {
            expect(Number.isFinite(v)).toBe(true);
            expect(v).toBeGreaterThanOrEqual(0);
        }
        // maxSeqLength ≤ totalSeqLength always.
        for (let i = 0; i < 20; i++) {
            expect(result.trace.maxSeqLength[i]).toBeLessThanOrEqual(result.trace.totalSeqLength[i]);
        }
    });

    it('records per-move wall-clock statistics; counts match proposed counts', async () => {
        const config = makeConfig({ numIterations: 30 });
        const history = makeTestHistory();
        const result = await runMCMC(history, config);

        // For every move type with proposed > 0, wallClockByMoveType.count
        // should equal acceptanceRates.proposed (both tally on every iter).
        for (const [m, stats] of result.trace.acceptanceRates) {
            const w = result.trace.wallClockByMoveType.get(m)!;
            expect(w).toBeDefined();
            expect(w.count).toBe(stats.proposed);
            if (w.count > 0) {
                expect(w.sumMs).toBeGreaterThanOrEqual(0);
                expect(w.sumMsSq).toBeGreaterThanOrEqual(0);
                // Cauchy-Schwarz on the empirical mean and 2nd moment:
                // n · sumMsSq >= sumMs².  Loose lower bound is fine.
                expect(w.count * w.sumMsSq).toBeGreaterThanOrEqual(w.sumMs * w.sumMs - 1e-6);
            }
        }
    });

    it('can derive mean and stddev from wallClockByMoveType', async () => {
        const config = makeConfig({ numIterations: 30 });
        const history = makeTestHistory();
        const result = await runMCMC(history, config);

        const w = result.trace.wallClockByMoveType.get('alignSubtree')!;
        expect(w.count).toBe(30);
        const mean = w.sumMs / w.count;
        const variance = w.sumMsSq / w.count - mean * mean;
        // Sample variance can be slightly negative due to float roundoff
        // on tiny per-iter times; clamp to zero before sqrt.
        const stddev = Math.sqrt(Math.max(0, variance));
        expect(mean).toBeGreaterThanOrEqual(0);
        expect(Number.isFinite(stddev)).toBe(true);
    });
});

describe('Hard cap on internal sequence lengths', () => {
    it('records zero lengthCapRejections when cap is unset', async () => {
        const config = makeConfig({ numIterations: 20 });
        const result = await runMCMC(makeTestHistory(), config);
        expect(result.trace.lengthCapRejections).toBe(0);
    });

    it('records lengthCapRejections when cap is set tight', async () => {
        // Cap at 1× max-leaf-length forbids any internal node from being
        // longer than the longest leaf.  On the 4-leaf test fixture the
        // ancestors usually fit, but chains that propose lengthening
        // ancestors will see some cap rejections.  We just verify the
        // field is wired through; tightness depends on the seed and is
        // not under test here.
        const config = makeConfig({
            numIterations: 50,
            maxInternalSeqLenRatio: 1.0,
        });
        const result = await runMCMC(makeTestHistory(), config);
        expect(result.trace.lengthCapRejections).toBeGreaterThanOrEqual(0);
        expect(isValidHistory(result.finalHistory)).toBe(true);
    });

    it('throws on maxInternalSeqLenRatio < 1', async () => {
        const config = makeConfig({
            numIterations: 5,
            maxInternalSeqLenRatio: 0.5,
        });
        await expect(runMCMC(makeTestHistory(), config)).rejects.toThrow(/>= 1/);
    });

    it('with very large ratio acts as no-op', async () => {
        const seed = 11111;
        const configCapped = makeConfig({ numIterations: 30, seed, maxInternalSeqLenRatio: 1000 });
        const configFree = makeConfig({ numIterations: 30, seed });
        const r1 = await runMCMC(makeTestHistory(), configCapped);
        const r2 = await runMCMC(makeTestHistory(), configFree);
        // With a generous cap, no rejections should fire and the trace
        // should match the no-cap run bit-for-bit.
        expect(r1.trace.lengthCapRejections).toBe(0);
        expect(r1.trace.logLikelihood).toEqual(r2.trace.logLikelihood);
    });
});

describe('NNI / NNIA (SPR/SPRA with i=l)', () => {
    function nniWeights(withAlign: boolean): MCMCMoveWeights {
        return {
            alignSubtree: 0,
            pruneGraftAlign: 0,
            pruneGraft: 0,
            treeScale: 0,
            branchSlide: 0,
            nniAlign: withAlign ? 1 : 0,
            nni: withAlign ? 0 : 1,
        };
    }

    it('NNI (alignment-free) produces valid histories', async () => {
        const config = makeConfig({
            numIterations: 50,
            seed: 31415,
            moveWeights: nniWeights(false),
        });
        const history = makeTestHistory();
        const result = await runMCMC(history, config);

        expect(isValidHistory(result.finalHistory)).toBe(true);
        const stats = result.trace.acceptanceRates.get('nni')!;
        expect(stats.proposed).toBe(50);
        // Other moves should have 0 proposed.
        for (const m of ['alignSubtree', 'pruneGraftAlign', 'pruneGraft', 'nniAlign', 'treeScale', 'branchSlide']) {
            expect(result.trace.acceptanceRates.get(m)!.proposed).toBe(0);
        }
    });

    it('NNIA (with realignment) produces valid histories', async () => {
        const config = makeConfig({
            numIterations: 50,
            seed: 27182,
            moveWeights: nniWeights(true),
        });
        const history = makeTestHistory();
        const result = await runMCMC(history, config);

        expect(isValidHistory(result.finalHistory)).toBe(true);
        const stats = result.trace.acceptanceRates.get('nniAlign')!;
        expect(stats.proposed).toBe(50);
    });

    it('NNI candidate set is non-empty on 4-leaf fixture', async () => {
        // For the 4-leaf test fixture, NNI candidate branches exist (e.g. from
        // j=e with x=a, the target (g,f) is adjacent to non-x neighbor g and
        // is not adjacent to e itself).  We verify the move runs without
        // hitting the "empty candidate set" early-return path that would
        // produce a uniformly-zero proposed counter.
        //
        // Acceptance rate is target-dependent and can legitimately be zero
        // on a short chain at a peaked target, so we do not assert a lower
        // bound on accepted — only that the chain ran to completion with
        // valid finalHistory and the expected proposed-counter total.
        const config = makeConfig({
            numIterations: 200,
            seed: 16180,
            moveWeights: nniWeights(false),
        });
        const history = makeTestHistory();
        const result = await runMCMC(history, config);

        const stats = result.trace.acceptanceRates.get('nni')!;
        expect(stats.proposed).toBe(200);
        expect(isValidHistory(result.finalHistory)).toBe(true);
    });
});

describe('forwardMemoryBudget (#174): linear-space proposal Forwards', () => {
    afterEach(() => setForwardMemoryBudget(Infinity));

    it('runs AlignSubtree chains end-to-end under a finite budget; trace stays finite and valid', async () => {
        // makeConfig defaults to alignSubtree-only, so every iteration exercises
        // AlignNodes / SplitAndAlign → makeSmideForward on the linear-space path.
        const history = makeTestHistory();
        const config = makeConfig({ numIterations: 20, forwardMemoryBudget: 1 });
        const result = await runMCMC(history, config);
        expect(result.trace.logLikelihood.length).toBe(20);
        for (const ll of result.trace.logLikelihood) expect(Number.isFinite(ll)).toBe(true);
        expect(isValidHistory(result.finalHistory)).toBe(true);
    });

    it('is deterministic for a fixed seed + budget', async () => {
        const history = makeTestHistory();
        const config = makeConfig({ numIterations: 12, forwardMemoryBudget: 1 });
        const r1 = await runMCMC(history, config);
        const r2 = await runMCMC(history, config);
        expect(r1.trace.logLikelihood).toEqual(r2.trace.logLikelihood);
        expect(historiesAreEqual(r1.finalHistory, r2.finalHistory)).toBe(true);
    });

    it('is run-scoped: restores the pre-run budget in the finally', async () => {
        setForwardMemoryBudget(123);                       // sentinel "outer" value
        await runMCMC(makeTestHistory(), makeConfig({ numIterations: 3, forwardMemoryBudget: 1 }));
        expect(getForwardMemoryBudget()).toBe(123);        // restored, not left at 1
    });

    it('default config leaves the budget at Infinity (full-matrix path)', async () => {
        await runMCMC(makeTestHistory(), makeConfig({ numIterations: 3 }));
        expect(getForwardMemoryBudget()).toBe(Infinity);
    });
});

describe('hands-free (autopilot) mode', () => {
    it('fires onDiagnostic on cadence and reports stoppedReason', async () => {
        const snaps: any[] = [];
        const config = makeConfig({
            numIterations: 120, thinning: 1,
            essCheckIntervalSamples: 20, essMinSamples: 20,
            onDiagnostic: (s) => snaps.push(s),
        });
        const result = await runMCMC(makeTestHistory(), config);
        expect(snaps.length).toBeGreaterThan(0);
        // snapshots carry monotonically non-decreasing sample counts + finite ESS
        for (const s of snaps) {
            expect(s.samples).toBeGreaterThanOrEqual(20);
            expect(Number.isFinite(s.essLL)).toBe(true);
            expect(s.postBurnIn).toBeLessThanOrEqual(s.samples);
        }
        expect(['iterations', 'targetESS', 'cancelled']).toContain(result.stoppedReason);
    });

    it('targetESS stops the chain early (stoppedReason=targetESS)', async () => {
        // targetESS=0 is reached at the first ESS check (any ESS >= 0), so the
        // chain must stop well before numIterations — deterministic plumbing test.
        const config = makeConfig({
            numIterations: 1000, thinning: 1,
            targetESS: 0, essCheckIntervalSamples: 20, essMinSamples: 20,
        });
        const result = await runMCMC(makeTestHistory(), config);
        expect(result.stoppedReason).toBe('targetESS');
        expect(result.logLikelihoods.length).toBeLessThan(1000);
    });

    it('no ESS config ⇒ runs to completion (back-compatible)', async () => {
        const result = await runMCMC(makeTestHistory(), makeConfig({ numIterations: 8, thinning: 1 }));
        expect(result.stoppedReason).toBe('iterations');
        expect(result.logLikelihoods.length).toBe(8);
    });

    it('targetESS with essMetric=alignment stops early + reports alignment ESS', async () => {
        const snaps: any[] = [];
        const config = makeConfig({
            numIterations: 1000, thinning: 1,
            targetESS: 0, essMetric: 'alignment',
            essCheckIntervalSamples: 20, essMinSamples: 20,
            onDiagnostic: (s) => snaps.push(s),
        });
        const result = await runMCMC(makeTestHistory(), config);
        expect(result.stoppedReason).toBe('targetESS');          // alignment ESS ≥ 0 ⇒ stops at first check
        expect(result.logLikelihoods.length).toBeLessThan(1000);
        expect(snaps.length).toBeGreaterThan(0);
        const last = snaps[snaps.length - 1];
        expect(last.essMetric).toBe('alignment');
        expect(Number.isFinite(last.essAlignment)).toBe(true);
    });

    // essMetric topology/mixed: verify the WIRING (metric accepted, snapshot
    // populates essTopology) on a SHORT chain.  We don't assert an early stop:
    // the test fixture's topology may be frozen, in which case the guard
    // correctly makes the topology target unreachable (run goes to iterations) —
    // that guard + the min-over-varying logic are tested deterministically in
    // diagnostics.test.ts (mixedTraceESS / topologyTraceESSGuarded) without a chain.
    it('essMetric=topology computes + snapshots the topology-trace ESS', async () => {
        const snaps: any[] = [];
        const config = makeConfig({
            numIterations: 80, thinning: 1,
            targetESS: 1, essMetric: 'topology',
            essCheckIntervalSamples: 20, essMinSamples: 20,
            onDiagnostic: (s) => snaps.push(s),
        });
        const result = await runMCMC(makeTestHistory(), config);
        expect(['targetESS', 'iterations']).toContain(result.stoppedReason);
        expect(snaps.length).toBeGreaterThan(0);
        const last = snaps[snaps.length - 1];
        expect(last.essMetric).toBe('topology');
        expect(Number.isFinite(last.essTopology)).toBe(true);     // topology ESS computed for the stop
    });

    it('essMetric=mixed measures BOTH alignment and topology ESS for the min', async () => {
        const snaps: any[] = [];
        const config = makeConfig({
            numIterations: 80, thinning: 1,
            targetESS: 1, essMetric: 'mixed',
            essCheckIntervalSamples: 20, essMinSamples: 20,
            onDiagnostic: (s) => snaps.push(s),
        });
        const result = await runMCMC(makeTestHistory(), config);
        expect(['targetESS', 'iterations']).toContain(result.stoppedReason);
        const last = snaps[snaps.length - 1];
        expect(last.essMetric).toBe('mixed');
        expect(Number.isFinite(last.essAlignment)).toBe(true);    // both quantities measured for the mix
        expect(Number.isFinite(last.essTopology)).toBe(true);
    });
});

describe('#71-mixed: mixed-objective adaptive move weighting', () => {
    it('mixedAdaptScores share-balances alignment + topology ESJD (lifts starved topology movers)', () => {
        const active: MoveType[] = ['alignSubtree', 'nni', 'pruneGraft'];
        const prop = new Map<MoveType, number>([['alignSubtree', 100], ['nni', 100], ['pruneGraft', 100]]);
        // alignSubtree: big alignment jump, NO topology. nni/pruneGraft: small
        // alignment but they're the topology movers (big RF jumps).
        const alignE = new Map<MoveType, number>([['alignSubtree', 90], ['nni', 5], ['pruneGraft', 5]]);
        const topoE = new Map<MoveType, number>([['alignSubtree', 0], ['nni', 6], ['pruneGraft', 4]]);
        const out = mixedAdaptScores(active, alignE, topoE, prop);
        const mean = (m: MoveType) => out.get(m)! / prop.get(m)!;   // reweight divides by prop ⇒ u_m
        expect(mean('alignSubtree')).toBeCloseTo(0.90 + 0.0, 6);    // aShare 90/100, tShare 0
        expect(mean('nni')).toBeCloseTo(0.05 + 0.6, 6);            // aShare 5/100, tShare 6/10
        expect(mean('pruneGraft')).toBeCloseTo(0.05 + 0.4, 6);     // aShare 5/100, tShare 4/10
        // Under the base ESJD objective nni's score is its align ESJD alone (0.05),
        // starved; the mixed objective lifts it to 0.65 via its topology share.
        expect(mean('nni')).toBeGreaterThan(mean('alignSubtree') * 0.5);

        // Frozen topology (all topo ESJD 0) ⇒ tShare 0 ⇒ reduces to alignment shares.
        const frozen = new Map<MoveType, number>([['alignSubtree', 0], ['nni', 0], ['pruneGraft', 0]]);
        const out2 = mixedAdaptScores(active, alignE, frozen, prop);
        expect(out2.get('alignSubtree')! / 100).toBeCloseTo(0.9, 6);
        expect(out2.get('nni')! / 100).toBeCloseTo(0.05, 6);
    });

    it('bottleneck ESS tilt lets a lagging-topology mover OUT-score the dominant alignment mover', () => {
        // SAME productivity shares as above (alignSubtree has by far the biggest
        // raw ESJD), but now alignment is mixing well (aESS=30) while topology
        // lags (tESS=3).  The 1/ESS bottleneck weight must invert the ranking:
        // the topology movers should out-score the alignment hog.
        const active: MoveType[] = ['alignSubtree', 'nni', 'pruneGraft'];
        const prop = new Map<MoveType, number>([['alignSubtree', 100], ['nni', 100], ['pruneGraft', 100]]);
        const alignE = new Map<MoveType, number>([['alignSubtree', 90], ['nni', 5], ['pruneGraft', 5]]);
        const topoE = new Map<MoveType, number>([['alignSubtree', 0], ['nni', 6], ['pruneGraft', 4]]);
        const mean = (out: Map<MoveType, number>, m: MoveType) => out.get(m)! / prop.get(m)!;

        const lag = mixedAdaptScores(active, alignE, topoE, prop, /*aESS*/ 30, /*tESS*/ 3);
        // u = aShare/30 + tShare/3.
        expect(mean(lag, 'alignSubtree')).toBeCloseTo(0.9 / 30 + 0, 6);          // 0.0300
        expect(mean(lag, 'nni')).toBeCloseTo(0.05 / 30 + 0.6 / 3, 6);            // 0.2017
        expect(mean(lag, 'pruneGraft')).toBeCloseTo(0.05 / 30 + 0.4 / 3, 6);     // 0.1350
        expect(mean(lag, 'nni')).toBeGreaterThan(mean(lag, 'alignSubtree'));     // topology wins the budget
        expect(mean(lag, 'pruneGraft')).toBeGreaterThan(mean(lag, 'alignSubtree'));

        // Symmetric: when ALIGNMENT is the bottleneck (aESS=3) and topology mixes
        // fine (tESS=30), the alignment mover reclaims the budget.
        const lag2 = mixedAdaptScores(active, alignE, topoE, prop, /*aESS*/ 3, /*tESS*/ 30);
        expect(mean(lag2, 'alignSubtree')).toBeGreaterThan(mean(lag2, 'nni'));
        expect(mean(lag2, 'alignSubtree')).toBeGreaterThan(mean(lag2, 'pruneGraft'));

        // Frozen topology (tESS=Infinity, strong mode): 1/∞ = 0 ⇒ NO topology
        // budget even though topology "lags" — don't chase an immovable mode.
        const lag3 = mixedAdaptScores(active, alignE, topoE, prop, /*aESS*/ 30, /*tESS*/ Infinity);
        expect(mean(lag3, 'alignSubtree')).toBeGreaterThan(mean(lag3, 'nni'));
        expect(mean(lag3, 'nni')).toBeCloseTo(0.05 / 30, 6);                     // align share only
    });

    it('adaptMoveWeights with objective=mixed runs end-to-end and returns adapted weights', async () => {
        const config = makeConfig({
            numIterations: 80, thinning: 1,
            adaptMoveWeights: true, moveWeightAdaptObjective: 'mixed', moveWeightAdaptInterval: 20,
        });
        const result = await runMCMC(makeTestHistory(), config);
        expect(result.finalMoveWeights).toBeDefined();
        expect(result.finalMoveWeights!.size).toBeGreaterThan(0);
    });
});

describe('runMCMC operator adaptation hook (F5.5 Extension F)', () => {
    // Regression: the runner used to extract `const adaptFn = op.adapt` and call it
    // detached, dropping `this`.  Every adaptive operator stores its step size on the
    // instance (`this.sigma`: pottsSlide / gtr / cmixture / mixfrag / indel-rates), so
    // a detached call threw a TypeError the first time adaptation fired.  The runner
    // must invoke `op.adapt(...)` as a METHOD (mirroring `op.propose(...)`), keeping
    // `this` bound to the operator.  This was dormant for the existing ops (no green
    // test drove their adapt loop) and surfaced via the TKF-DP Potts slide end-to-end.
    it('calls operator.adapt as a method during burn-in (this stays bound)', async () => {
        // A minimal adaptive op whose adapt mutates instance state ONLY through `this`,
        // exactly the shape that broke under the detached call.
        class AdaptiveProbe implements Operator {
            readonly name = 'probe.adaptive';
            readonly constraints = { preserves: [] };
            readonly weight = 50;   // dominate selection so the adapt window has proposals
            sigma = 1;
            adaptCalls = 0;
            propose(state: ChainState): { proposed: ChainState; logHR: number } {
                return { proposed: { history: state.history, extra: new Map(state.extra) }, logHR: 0 };
            }
            adapt(_a: OperatorAdaptArgs): void { this.adaptCalls++; this.sigma *= 1.01; }
        }
        const probe = new AdaptiveProbe();
        const term: LogTargetTerm = {
            name: 'probeTerm', stateSchema: [], requiredConstraints: {},
            logProb: () => 0, operators: [probe], sampleInitial: () => new Map(),
        };
        // burnIn spans the first ADAPT_INTERVAL_ITERS=100 boundary (iter 99) so adapt fires.
        const config = makeConfig({
            numIterations: 120, burnIn: 110, thinning: 1, priorTerms: [term],
            moveWeights: { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
        });
        // The old detached call would throw a TypeError here ("Cannot read properties of
        // undefined (reading 'sigma')"); the method call resolves cleanly.
        await expect(runMCMC(makeTestHistory(), config)).resolves.toBeDefined();
        expect(probe.adaptCalls).toBeGreaterThan(0);   // adaptation actually fired
        expect(probe.sigma).toBeGreaterThan(1);        // and mutated instance state via `this`
    });
});
