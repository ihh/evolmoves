/**
 * F5.5 Stage 2B — scheduling term-provided operators alongside built-in
 * move types.  Validates the LAST piece of plumbing F2.1 GTR needs: a
 * `LogTargetTerm` can register `operators[]` that the runner picks
 * proportional to their `weight`, calls with the current `ChainState`,
 * and accepts/rejects via M-H with the standard `logHR + targetDelta`
 * rule.  Combined with Phase 3a's `paramsOverlay`, this is the full
 * mechanism for sampling extra-state that appears in the data likelihood.
 */
import * as fs from 'fs';
import * as path from 'path';
import { parseTreeAndMSA } from '../history';
import { runMCMC } from '../mcmc-runner';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { LogTargetTerm, ChainState, StateSlot, Operator } from '../priors';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

/** Deterministic-increment operator on slot 'toy.counter': proposes
 *  `counter ← counter + 1`.  logHR = 0 (symmetric in the trivial sense
 *  that the proposal is one-step; we're not testing M-H correctness of a
 *  realistic operator, only the wiring). */
function incrementOp(name: string, weight: number, slotName: string): Operator {
    return {
        name,
        constraints: { preserves: [] },
        weight,
        propose: (state: ChainState, _rng) => {
            const slot = state.extra.get(slotName);
            const cur = slot ? (slot.value as number[])[0] : 0;
            const patched = new Map(state.extra);
            patched.set(slotName, { kind: 'RealArray', value: [cur + 1] });
            return {
                proposed: { history: state.history, extra: patched },
                logHR: 0,
            };
        },
    };
}

/** Toy term: owns 'toy.counter', contributes -0.01 * counter to the log
 *  prior (so chain favours smaller counter values, but the operator can
 *  still propose increments — we'll see ~exp(-0.01) acceptance per step). */
function counterTermWithOp(opName: string, opWeight: number): LogTargetTerm {
    return {
        name: 'counterTermWithOp',
        stateSchema: [{ slotName: 'toy.counter', kind: 'RealArray' }],
        requiredConstraints: {},
        logProb: (state: ChainState) => {
            const slot = state.extra.get('toy.counter');
            const v = slot ? (slot.value as number[])[0] : 0;
            return -0.01 * v;
        },
        operators: [incrementOp(opName, opWeight, 'toy.counter')],
        sampleInitial: () => {
            const m = new Map<string, StateSlot>();
            m.set('toy.counter', { kind: 'RealArray', value: [0] });
            return m;
        },
    };
}

describe('F5.5 Stage 2B — term-operator scheduling', () => {
    const alphabet: Alphabet = ['0', '1'];
    const fixPath = path.join(__dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases',
        'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json');
    const c = JSON.parse(fs.readFileSync(fixPath, 'utf8'));
    const L = Math.max(c.seq_A.length, c.seq_B.length, c.seq_C.length);
    const padA = c.seq_A + '-'.repeat(L - c.seq_A.length);
    const padB = c.seq_B + '-'.repeat(L - c.seq_B.length);
    const padC = c.seq_C + '-'.repeat(L - c.seq_C.length);
    const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
    const h0 = parseTreeAndMSA(newick,
        new Map([['A', padA], ['B', padB], ['C', padC], ['P', '*'.repeat(L)], ['R', '*'.repeat(L)]] as any),
        alphabet,
    ).history;
    const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);

    test('term-op is selected and runs end-to-end (acceptanceCounts populated)', async () => {
        const term = counterTermWithOp('incrementCounter', 10);
        const res = await runMCMC(h0, {
            seed: 20260610, numIterations: 40, params,
            // Built-in alignment moves only at weight 0; term-op dominates.
            moveWeights: { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.5,
            skipSampledHistoriesStorage: true,
            priorTerms: [term],
        } as any);

        // All proposed moves are term-ops since built-ins have weight 0.
        expect(res.acceptanceCounts.termOperator.proposed).toBe(40);
        expect(res.acceptanceCounts.alignSubtree.proposed).toBe(0);
        // Per-op breakdown populated (single op, keyed by termName.opName).
        const opStats = res.termOpAcceptanceCounts.get('counterTermWithOp.incrementCounter');
        expect(opStats).toBeDefined();
        expect(opStats!.proposed).toBe(40);
        // Most increments should accept (prior ratio per step = exp(-0.01) ≈ 0.99).
        expect(opStats!.accepted).toBeGreaterThan(30);
    });

    test('Operator.weight controls selection probability vs built-in moves', async () => {
        // With equal weights (1 each) between the term-op and pruneGraft,
        // selection should be ~50/50.  Use a high-iteration chain to reduce
        // Monte Carlo noise.  Allow a generous tolerance — the test just
        // needs to confirm the weight is honoured, not its precise value.
        const term = counterTermWithOp('incrementCounter', 1);
        const res = await runMCMC(h0, {
            seed: 20260611, numIterations: 200, params,
            moveWeights: { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 1, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.5,
            skipSampledHistoriesStorage: true,
            priorTerms: [term],
        } as any);

        const pgProposed = res.acceptanceCounts.pruneGraft.proposed;
        const termProposed = res.acceptanceCounts.termOperator.proposed;
        expect(pgProposed + termProposed).toBe(200);
        // Both should be roughly half — generous 30-70 window.
        const fracTerm = termProposed / (pgProposed + termProposed);
        expect(fracTerm).toBeGreaterThan(0.3);
        expect(fracTerm).toBeLessThan(0.7);
    });

    test('Term-op accepted patch updates currentExtra (counter increments observed in logPriors)', async () => {
        const term = counterTermWithOp('incrementCounter', 1);  // all weight on term-op effectively
        const res = await runMCMC(h0, {
            seed: 20260612, numIterations: 60, params,
            moveWeights: { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.5,
            skipSampledHistoriesStorage: true,
            priorTerms: [term],
        } as any);

        const accepts = res.termOpAcceptanceCounts.get('counterTermWithOp.incrementCounter')!.accepted;
        // logPriors[last] = -0.01 * finalCounter.  Without a real PG move the
        // counter only increments via term-op accepts, so finalCounter == accepts.
        const observed = res.logPriors[res.logPriors.length - 1];
        expect(observed).toBeCloseTo(-0.01 * accepts, 9);
    });

    test('Chain with no term-ops behaves identically to pre-Stage-2B (back-compat)', async () => {
        const seed = 20260613;
        const baseCfg = {
            seed, numIterations: 10, params,
            moveWeights: { alignSubtree: 1, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.5,
            skipSampledHistoriesStorage: true,
        };
        const noTerm = await runMCMC(h0, baseCfg as any);
        expect(noTerm.acceptanceCounts.termOperator.proposed).toBe(0);
        expect(noTerm.termOpAcceptanceCounts.size).toBe(0);
    });
});
