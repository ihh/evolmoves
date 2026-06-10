/**
 * F5.5 Stage 2 — `ChainState.extra` tracking through the runner +
 * snapshot/resume.
 *
 * Validates the contract a relaxed-clock-style `LogTargetTerm` will rely
 * on: (a) extra-state slots are initialised from `term.sampleInitial`;
 * (b) `onHistoryProposed` patches survive accept; (c) `term.logProb`
 * reads the live patched state; (d) snapshot/resume round-trips extra
 * bit-identically.
 */
import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';
import { parseTreeAndMSA } from '../history';
import { runMCMC, resumeMCMC, MCMCSnapshot } from '../mcmc-runner';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import {
    LogTargetTerm, ChainState, StateSlot, exponentialBranchLengthPrior,
} from '../priors';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

/** Toy term: owns a single `RealArray` slot holding a counter that
 *  starts at 0 and increments by 1 each time `onHistoryProposed` is
 *  called.  `logProb` reads the slot.  No rng consumption (so the
 *  chain trajectory is determined solely by seed + history). */
function counterTerm(weight: number): LogTargetTerm {
    return {
        name: 'counterTerm',
        stateSchema: [{ slotName: 'toy.counter', kind: 'RealArray' }],
        requiredConstraints: {},
        logProb: (state: ChainState) => {
            const slot = state.extra.get('toy.counter');
            if (!slot) return 0;
            const arr = slot.value as number[];
            return weight * arr[0];
        },
        operators: [],
        sampleInitial: () => {
            const m = new Map<string, StateSlot>();
            m.set('toy.counter', { kind: 'RealArray', value: [0] });
            return m;
        },
        onHistoryProposed: (oldState, _proposed, _rng) => {
            const slot = oldState.extra.get('toy.counter')!;
            const arr = slot.value as number[];
            const patched = new Map<string, StateSlot>();
            patched.set('toy.counter', { kind: 'RealArray', value: [arr[0] + 1] });
            return { extraPatch: patched, logHR: 0 };
        },
    };
}

describe('F5.5 Stage 2 — extra-state tracking', () => {
    const fixPath = path.join(__dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases',
        'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json');
    const c = JSON.parse(fs.readFileSync(fixPath, 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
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

    test('sampleInitial populates extra at chain start; onHistoryProposed patches survive accept', async () => {
        const SEED = 20260610;
        const N_ITER = 60;
        // Tiny weight so the toy contribution doesn't dominate the M-H ratio
        // and we still get a sensible PG accept rate.
        const term = counterTerm(0.0001);
        const res = await runMCMC(h0, {
            seed: SEED, numIterations: N_ITER, params,
            moveWeights: {
                alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 1,
                treeScale: 0, branchSlide: 0,
            },
            subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0,
            logScaleBound: 0.5,
            skipSampledHistoriesStorage: true,
            priorTerms: [term],
        } as any);

        // Number of PG proposals that reached the accept-check.  Hook fires
        // on EVERY such proposal, but extra patch survives only on accept.
        const pgAccepted = res.acceptanceCounts.pruneGraft.accepted;
        expect(pgAccepted).toBeGreaterThan(0); // sanity: some PGs accepted

        // logPriors[last] reflects the FINAL counter via term.logProb at
        // the end of the chain.  counter should equal pgAccepted exactly
        // (each accept increments by 1; rejects don't change extra).
        const finalLogPrior = res.logPriors[res.logPriors.length - 1];
        // Each accept adds `weight * 1` to the counter contribution.
        // logProb = weight * counter; counter = pgAccepted after N_ITER iters.
        expect(finalLogPrior).toBeCloseTo(0.0001 * pgAccepted, 9);
    });

    test('snapshot persists extra; resume continues from it (counter survives the boundary)', async () => {
        const SEED = 20260611;
        const N_FIRST = 18;   // snapshot at iter N_FIRST-1
        const N_RESUME = 25;  // resume to total iter N_RESUME-1
        const WEIGHT = 0.0001;
        const term = counterTerm(WEIGHT);

        const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'extra-state-'));
        const snapPath = path.join(tmpDir, 'mid.snap');

        try {
            // Leg 1: run to N_FIRST iters with a snapshot at iter N_FIRST-1.
            const chunkedRes = await runMCMC(h0, {
                seed: SEED, numIterations: N_FIRST, params,
                moveWeights: {
                    alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 1,
                    treeScale: 0, branchSlide: 0,
                },
                subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0,
                logScaleBound: 0.5,
                skipSampledHistoriesStorage: true,
                priorTerms: [term],
                alphabet: [...alphabet],
                snapshotPath: snapPath,
                snapshotInterval: N_FIRST,
            } as any);

            // Snapshot has the expected `extra.toy.counter` value (= leg-1
            // accept count, since each accept increments by 1).
            expect(fs.existsSync(snapPath)).toBe(true);
            const snap: MCMCSnapshot = JSON.parse(fs.readFileSync(snapPath, 'utf-8'));
            expect(snap.extra).toBeDefined();
            const slot = snap.extra!['toy.counter'];
            expect(slot.kind).toBe('RealArray');
            const counterAtSnapshot = (slot.value as number[])[0];
            expect(counterAtSnapshot).toBe(chunkedRes.acceptanceCounts.pruneGraft.accepted);

            // Leg 2: resume from the snapshot for additional iters.
            const resumedRes = await resumeMCMC(snapPath, {
                seed: SEED, numIterations: N_RESUME, params,
                moveWeights: {
                    alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 1,
                    treeScale: 0, branchSlide: 0,
                },
                subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0,
                logScaleBound: 0.5,
                skipSampledHistoriesStorage: true,
                priorTerms: [term],
                alphabet: [...alphabet],
            } as any);

            // The resumed chain's final logPrior corresponds to a counter
            // value that equals counterAtSnapshot (carried over the resume
            // boundary) PLUS the resume leg's PG-accept count.  If extra
            // were re-initialised to 0 on resume, this assertion would fail
            // by a factor proportional to counterAtSnapshot.
            const finalLP = resumedRes.logPriors[resumedRes.logPriors.length - 1];
            const expectedCounter = counterAtSnapshot + resumedRes.acceptanceCounts.pruneGraft.accepted;
            expect(finalLP / WEIGHT).toBeCloseTo(expectedCounter, 9);
        } finally {
            fs.rmSync(tmpDir, { recursive: true, force: true });
        }
    });

    test('snapshot without extra field is back-compat (re-walks sampleInitial)', async () => {
        const SEED = 20260612;
        const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'extra-state-bc-'));
        const snapPath = path.join(tmpDir, 'noextra.snap');

        try {
            // First, run with NO priorTerms — snapshot will have no `extra` field.
            await runMCMC(h0, {
                seed: SEED, numIterations: 10, params,
                moveWeights: {
                    alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 1,
                    treeScale: 0, branchSlide: 0,
                },
                subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0,
                logScaleBound: 0.5,
                skipSampledHistoriesStorage: true,
                alphabet: [...alphabet],
                snapshotPath: snapPath,
                snapshotInterval: 10,
            } as any);

            const snap: MCMCSnapshot = JSON.parse(fs.readFileSync(snapPath, 'utf-8'));
            expect(snap.extra).toBeUndefined();  // legacy snapshot shape

            // Resume — runner must re-walk sampleInitial (which is a no-op
            // when no terms are configured) and not crash.
            const resumed = await resumeMCMC(snapPath, {
                seed: SEED, numIterations: 20, params,
                moveWeights: {
                    alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 1,
                    treeScale: 0, branchSlide: 0,
                },
                subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0,
                logScaleBound: 0.5,
                skipSampledHistoriesStorage: true,
                alphabet: [...alphabet],
            } as any);
            expect(resumed.acceptanceCounts.pruneGraft.proposed).toBeGreaterThan(0);
        } finally {
            fs.rmSync(tmpDir, { recursive: true, force: true });
        }
    });

    test('term without onHistoryProposed leaves extra unchanged (regression for Stage 1 backward compat)', async () => {
        // exponentialBranchLengthPrior has empty stateSchema and no
        // onHistoryProposed.  Pre-Stage-2 chains used this term — must
        // still behave identically: no extra slots, no patch overhead.
        const SEED = 20260613;
        const res = await runMCMC(h0, {
            seed: SEED, numIterations: 30, params,
            moveWeights: {
                alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 1,
                treeScale: 0, branchSlide: 0,
            },
            subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0,
            logScaleBound: 0.5,
            skipSampledHistoriesStorage: true,
            priorTerms: [exponentialBranchLengthPrior(1.0)],
        } as any);
        // The exp-BL term contributes via priorLogProb (sum of log p(b_ℓ))
        // but doesn't touch extra.  Just verify the chain runs successfully.
        expect(res.logPriors.length).toBe(30);
        for (const lp of res.logPriors) {
            expect(Number.isFinite(lp)).toBe(true);
        }
    });
});
