/**
 * #145B Stage 3 / #157: the pluggable final-target path through
 * makeTargetLogLikelihood.
 *
 * Uses targets whose factors return KNOWN CONSTANTS so the log-target
 * composition is checkable bit-exactly, independent of the WASM/TS Felsenstein
 * path: at T=1 a constant override contributes exactly its constant.
 *   - sub+indel constant target  ⇒ logL == subConst + indelConst (base fully replaced)
 *   - substitution-only target   ⇒ indel term untouched (a sub-only delta is the
 *                                   whole logL delta), and equals base indel + sub.
 *   - indel-only target (#157)   ⇒ substitution term untouched (the independent
 *                                   other half — the case the old substitutionOnly
 *                                   flag could not express).
 */
import { makeTargetLogLikelihood, makeTKFLogLikelihoodComponents, makeTargetLogLikelihoodComponents, PluggableFinalTarget } from '../mcmc';
import { SimulateHistory } from '../simulator';
import { parseNewick } from '../tree';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { mersenneTwisterRNG } from '../rng';
import { TKF92Params } from '../tkf';
import { History, BuildMSA } from '../history';
import { resetColumnMemo, columnMemoStats } from '../cache/column-memo';
import { runMCMC } from '../mcmc-runner';
import { runReplicaMCMC } from '../replica-mcmc';

function dnaParams(): TKF92Params {
    const alphabet = ['A', 'C', 'G', 'T'];
    const rate = new DenseRateMatrix(createDummyAlphabetMapping(alphabet));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) rate.setRate(i, j, 0.25);
    rate.setNegativeDiagonal();
    return { sub: rate, indel: { lambda: 0.03, mu: 0.035, r: 0.4 } };
}

function smallHistory(params: TKF92Params): History {
    const { tree, branchLengths, nodeNames } = parseNewick('((A:0.3,B:0.3):0.2,(C:0.3,D:0.3):0.2)R:0;');
    const nameToNode = new Map<string, number>(), nodeToName = new Map<number, string>();
    nodeNames.forEach((nm, i) => { nameToNode.set(nm, i); nodeToName.set(i, nm); });
    return SimulateHistory(mersenneTwisterRNG(42), tree, branchLengths, nameToNode.get('R')!, { nameToNode, nodeToName }, params, 200);
}

describe('#145B pluggable final-target', () => {
    it('substitution+indel target with constant factors fully replaces base (T=1, bit-exact)', async () => {
        const params = dnaParams();
        const h = smallHistory(params);
        const target: PluggableFinalTarget = {
            name: 'const-both',
            substitutionLogL: async () => -100, indelLogL: async () => -50,
        };
        const ll = await makeTargetLogLikelihood(params, { finalTarget: target })(h);
        expect(ll).toBe(-150); // -50 (indel) + -100 (sub); no base contribution at T=1
    });

    it('substitution-only target (only substitutionLogL) leaves the indel term intact', async () => {
        const params = dnaParams();
        const h = smallHistory(params);
        const mk = (k: number): PluggableFinalTarget => ({
            name: 'subonly', substitutionLogL: async () => k,
        });
        const a = await makeTargetLogLikelihood(params, { finalTarget: mk(-7) })(h);
        const b = await makeTargetLogLikelihood(params, { finalTarget: mk(-8) })(h);
        expect(a - b).toBeCloseTo(1, 10); // indel identical ⇒ delta is the sub-constant delta (T_sub=1)
        const baseIndel = makeTKFLogLikelihoodComponents(params)(h).logIndel;
        expect(a).toBeCloseTo(baseIndel - 7, 8); // = (default indel) + sub-constant
    });

    it('#157: indel-only target (only indelLogL) leaves the substitution term intact', async () => {
        const params = dnaParams();
        const h = smallHistory(params);
        const mk = (k: number): PluggableFinalTarget => ({
            name: 'indelonly', indelLogL: async () => k,
        });
        const a = await makeTargetLogLikelihood(params, { finalTarget: mk(-7) })(h);
        const b = await makeTargetLogLikelihood(params, { finalTarget: mk(-8) })(h);
        expect(a - b).toBeCloseTo(1, 10);  // sub identical ⇒ delta is the indel-constant delta (T_indel=1)
        const baseSub = makeTKFLogLikelihoodComponents(params)(h).logSub;
        expect(a).toBeCloseTo(baseSub - 7, 6);  // = (default sub) + indel-constant
    });

    it('a target overriding NEITHER factor is rejected at construction', () => {
        const params = dnaParams();
        const bad = { name: 'bad-noop' } as unknown as PluggableFinalTarget;
        expect(() => makeTargetLogLikelihood(params, { finalTarget: bad })).toThrow(/at least one/i);
    });

    it('no finalTarget ⇒ base TKF92 (finite logL)', async () => {
        const params = dnaParams();
        const h = smallHistory(params);
        expect(Number.isFinite(await makeTargetLogLikelihood(params)(h))).toBe(true);
    });

    // ---- Stage 3b: per-column cache ----
    it('perColumnCacheable: the memoised path equals the wholesale fallback, and re-eval hits the cache', async () => {
        const params = dnaParams();
        const h = smallHistory(params);
        // columnLogProb returns −1 per column; the memo-off fallback now sums
        // columnLogProb directly (= −#columns), so the cache path and the memo-off
        // path must agree.
        const target: PluggableFinalTarget = {
            name: 'cached-const', perColumnCacheable: true,
            columnLogProb: () => -1,
        };
        process.env.EVOLMOVES_DISABLE_COLUMN_MEMO = '1';
        const off = await makeTargetLogLikelihood(params, { finalTarget: target })(h);
        delete process.env.EVOLMOVES_DISABLE_COLUMN_MEMO;
        // `off` = base TKF92 indel (this target overrides only substitution) +
        // Σ columnLogProb (= −#columns); the on/off agreement below is the invariant.

        resetColumnMemo();
        const on1 = await makeTargetLogLikelihood(params, { finalTarget: target })(h);
        const after1 = columnMemoStats();
        const on2 = await makeTargetLogLikelihood(params, { finalTarget: target })(h);
        const after2 = columnMemoStats();

        expect(on1).toBeCloseTo(off, 10);                  // cached path == wholesale fallback
        expect(on2).toBeCloseTo(off, 10);
        expect(after1.misses).toBeGreaterThan(0);          // first eval computes the columns
        expect(after2.hits).toBeGreaterThan(after1.hits);  // second eval reuses them
        resetColumnMemo();
    });

    it('perColumnCacheable without a columnLogProb is rejected at construction', () => {
        const params = dnaParams();
        const bad: PluggableFinalTarget = {
            name: 'cacheable-no-col', perColumnCacheable: true,
            substitutionLogL: async () => 0,
        };
        expect(() => makeTargetLogLikelihood(params, { finalTarget: bad })).toThrow(/columnLogProb/);
    });

    it('#157: perColumnCacheable substitution + an indel override now compose (independent halves)', async () => {
        const params = dnaParams();
        const h = smallHistory(params);
        // Previously this combination was REJECTED (perColumnCacheable required
        // substitutionOnly).  Now the halves are independent: a column-cached
        // substitution override and a wholesale indel override coexist.
        const target: PluggableFinalTarget = {
            name: 'cached-sub-plus-indel', perColumnCacheable: true,
            columnLogProb: () => -1, indelLogL: async () => -42,
        };
        const ll = await makeTargetLogLikelihood(params, { finalTarget: target })(h);
        expect(ll).toBeCloseTo(-BuildMSA(h).length - 42, 9);  // Σ columns (−#cols) + indel const
    });

    // ---- Stage 4: runner wiring ----
    it('config.finalTarget flows through runMCMC and reaches the moves (chain differs from base)', async () => {
        const params = dnaParams();
        const collectHR = async (finalTarget?: PluggableFinalTarget): Promise<number[]> => {
            const hr: number[] = [];
            await runMCMC(smallHistory(params), {
                seed: 7, numIterations: 30, params,
                moveWeights: { alignSubtree: 1, pruneGraft: 1, pruneGraftAlign: 1 } as any,
                subtreeExpansionProb: 0.5, bandWidth: Infinity, thinning: 1, burnIn: 0,
                skipSampledHistoriesStorage: true,
                finalTarget,
                onProposal: (_a: any, _b: any, _i: number, _m: string, _acc: boolean,
                    _bd: any, _rc: number, logHR?: number) => hr.push(logHR ?? -Infinity),
            } as any);
            return hr;
        };
        const base = await collectHR();
        // a substitution-only target that flattens the substitution factor to a
        // constant ⇒ different accept ratios ⇒ a divergent (same-seed) chain.  If
        // the target failed to reach the moves, the two chains would be identical.
        const flat: PluggableFinalTarget = {
            name: 'flat-sub', substitutionLogL: async () => 0,
        };
        const withTarget = await collectHR(flat);
        expect(withTarget.length).toBe(base.length);
        expect(withTarget).not.toEqual(base);
    });

    // ---- #147: pluggable target through the replica-MC³ swap criterion ----
    it('makeTargetLogLikelihoodComponents: default reproduces base components; a target replaces them', async () => {
        const params = dnaParams();
        const h = smallHistory(params);
        // No config ⇒ bit-exact equal to the base-TKF components (the old swap
        // criterion's source) — so an override-free replica run is unchanged.
        const base = makeTKFLogLikelihoodComponents(params)(h);
        const dflt = await makeTargetLogLikelihoodComponents(params)(h);
        expect(dflt.logIndel).toBe(base.logIndel);
        expect(dflt.logSub).toBe(base.logSub);
        // A sub+indel constant target ⇒ both swap energies become the constants
        // (this is what the swap criterion would score the rungs against).
        const both: PluggableFinalTarget = {
            name: 'comp-both',
            substitutionLogL: async () => -100, indelLogL: async () => -50,
        };
        const c = await makeTargetLogLikelihoodComponents(params, { finalTarget: both })(h);
        expect(c.logSub).toBe(-100);
        expect(c.logIndel).toBe(-50);
        // A substitution-only target ⇒ logSub from the target, logIndel stays base.
        const subonly: PluggableFinalTarget = {
            name: 'comp-subonly', substitutionLogL: async () => -7,
        };
        const s = await makeTargetLogLikelihoodComponents(params, { finalTarget: subonly })(h);
        expect(s.logSub).toBe(-7);
        expect(s.logIndel).toBe(base.logIndel);   // base indel untouched
    });

    it('runReplicaMCMC: a pluggable finalTarget threads to every rung and drives the swap criterion', async () => {
        const params = dnaParams();
        const both: PluggableFinalTarget = {
            name: 'replica-const',
            substitutionLogL: async () => -100, indelLogL: async () => -50,
        };
        const res = await runReplicaMCMC(smallHistory(params), {
            seed: 11, numIterations: 40, params,
            moveWeights: { alignSubtree: 1, pruneGraftAlign: 1 } as any,
            subtreeExpansionProb: 0.5, bandWidth: Infinity, thinning: 5, burnIn: 0,
            temperatures: { sub: [1, 2], indel: [1, 2] }, swapInterval: 10,
            finalTarget: both,
        } as any);
        // Cold (T=1) rung samples the target, so every recorded log-L is the
        // constant target value −150 (bit-exact).  If the finalTarget had failed
        // to thread to the rung, this would be the base TKF92 log-L (finite but
        // never exactly −150).
        expect(res.coldTrace.logLikelihood.length).toBeGreaterThan(0);
        for (const ll of res.coldTrace.logLikelihood) expect(ll).toBeCloseTo(-150, 9);
        // Swaps were attempted, and because the target's components are constant
        // across rungs the swap log-HR is exactly 0 ⇒ every swap accepts: proof
        // the criterion ran against the TARGET components, not base TKF92 (whose
        // components vary by rung, giving < 100% accept).
        expect(res.swapStats[0].proposed).toBeGreaterThan(0);
        expect(res.swapStats[0].accepted).toBe(res.swapStats[0].proposed);
    });

    it('runReplicaMCMC: a prior term carrying a likelihood-factor override now runs on the serial path', async () => {
        const params = dnaParams();
        const overrideTerm = {
            name: 'ft', stateSchema: [], operators: [], requiredConstraints: {},
            logProb: () => 0, sampleInitial: () => new Map(),
            likelihoodFactorOverrides: new Map([['substitution-felsenstein', async () => -3]]),
        };
        const res = await runReplicaMCMC(smallHistory(params), {
            seed: 5, numIterations: 20, params,
            moveWeights: { alignSubtree: 1 } as any,
            subtreeExpansionProb: 0.5, bandWidth: Infinity, thinning: 5, burnIn: 0,
            temperatures: { sub: [1, 2], indel: [1, 2] }, swapInterval: 10,
            priorTerms: [overrideTerm],
        } as any);
        // (Previously this threw `/replica exchange/`; the swap criterion is now
        // pluggable-aware, so the same override-carrying term is accepted.)
        expect(res.coldTrace.logLikelihood.length).toBeGreaterThan(0);
        for (const ll of res.coldTrace.logLikelihood) expect(Number.isFinite(ll)).toBe(true);
        expect(res.swapStats[0].proposed).toBeGreaterThan(0);
    });

    it('runReplicaMCMC: rungConcurrency > 1 still rejects a pluggable finalTarget (cannot cross worker boundary)', async () => {
        const params = dnaParams();
        const subonly: PluggableFinalTarget = {
            name: 'par-reject', substitutionLogL: async () => 0,
        };
        await expect(runReplicaMCMC(smallHistory(params), {
            seed: 1, numIterations: 20, params,
            moveWeights: { alignSubtree: 1 } as any,
            subtreeExpansionProb: 0.5, bandWidth: Infinity,
            temperatures: { sub: [1, 2], indel: [1, 2] }, swapInterval: 10,
            rungConcurrency: 2, alphabet: ['A', 'C', 'G', 'T'],
            finalTarget: subonly,
        } as any)).rejects.toThrow(/finalTarget/i);
    });
});
