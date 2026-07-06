/**
 * Ledger determinism gate — the North-Star measurement for the WASM-everywhere program
 * (doc/plans/wasm-everywhere.md).
 *
 * A signed ledger block asserts "state X + manifest M + n iters + seed S → state X'".  For that to be
 * bit-PROVABLE (anyone re-runs and checks) rather than merely corroborated, `hashChainState(state)` must
 * be byte-identical across re-executions.  This file measures that with the shipped bit-exact digest
 * (ts/ledger/state-digest.ts, hex-f64, sorted keys).
 *
 * Two maturities (see the plan):
 *  - CONTROL (this file, Node/V8): the SAME engine, run twice at a fixed seed, must produce a byte-identical
 *    H(state) trajectory.  CI-BLOCKING — a cheap regression guard against hidden nondeterminism (Map
 *    iteration order, Date.now, Math.random leakage, unstable sort, chunk-duplicated module state).  This
 *    is the class of bug that bit us repeatedly this session (iOS "used before init", the perf/tier chunk
 *    duplication).
 *  - CROSS-ENGINE (a later Playwright dual-engine spec, V8 vs JSC): the North-Star metric — the first iter
 *    where H(state) diverges.  Today it's ~iter 9 (libm last-ULP flips a near-boundary Metropolis accept);
 *    each WASM-everywhere milestone pushes it later, and "never" (∞) is done.  The harness here
 *    (`runAndHashVector` + `firstDivergence`) is what that spec reuses.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseTreeAndMSA } from '../history';
import { runMCMC } from '../mcmc-runner';
import { hashChainState } from '../ledger/state-digest';

const ALPHABET: Alphabet = ['A', 'C', 'G', 'T'];

function dnaParams(lambda: number, mu: number, r: number): TKF92Params {
    const mapping = createDummyAlphabetMapping(ALPHABET);
    const k = ALPHABET.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

/**
 * Run a fixed MCMC and return the bit-exact H(state) hash every `hashEvery` iterations.  Deterministic
 * function of `(seed, numIter, hashEvery)` alone — the fixture, params and moves are pinned.  This is the
 * unit the cross-engine gate runs under two engines and diffs.
 */
async function runAndHashVector(seed: number, numIter: number, hashEvery: number): Promise<string[]> {
    // A small 3-leaf DNA fixture with real indels + substitutions — enough moves/transcendentals to be a
    // meaningful determinism probe, small enough to run in the fast suite.
    const L = 10;
    const newick = '((A:0.12,B:0.18)P:0.10,C:0.22)R;';
    const h0 = parseTreeAndMSA(newick, new Map([
        ['A', 'ACGTACGTAC'],
        ['B', 'ACG-ACGTAC'],
        ['C', 'ACGTAC-TAG'],
        ['P', '*'.repeat(L)],
        ['R', '*'.repeat(L)],
    ]), ALPHABET).history;

    const hashes: string[] = [];
    await runMCMC(h0, {
        seed,
        numIterations: numIter,
        params: dnaParams(0.03, 0.035, 0.4),
        moveWeights: {
            alignSubtree: 1.0,
            pruneGraftAlign: 0.5,
            pruneGraft: 0.5,
            treeScale: 0.5,
            branchSlide: 0.5,
        },
        subtreeExpansionProb: 0.6,
        bandWidth: Infinity,
        thinning: 1,
        burnIn: 0,
        onSampleState: (h, extra, iter) => {
            if (iter % hashEvery === 0) hashes.push(hashChainState({ history: h, extra }, ALPHABET));
        },
    });
    return hashes;
}

/** The first index where two hash vectors differ, or -1 if identical up to the shorter length.  The
 *  cross-engine gate reports this (× hashEvery = the first divergent iteration) as its metric. */
export function firstDivergence(a: string[], b: string[]): number {
    const n = Math.min(a.length, b.length);
    for (let i = 0; i < n; i++) if (a[i] !== b[i]) return i;
    return a.length === b.length ? -1 : n;
}

describe('ledger determinism gate — CONTROL (same engine, twice → byte-identical)', () => {
    it('two identical-seed runs produce a byte-identical H(state) trajectory', async () => {
        const HASH_EVERY = 25;
        const a = await runAndHashVector(42, 500, HASH_EVERY);
        const b = await runAndHashVector(42, 500, HASH_EVERY);
        expect(a.length).toBeGreaterThanOrEqual(10);   // the run actually produced a trajectory
        // CI-BLOCKING: any per-engine nondeterminism (Map order, Date.now, Math.random, chunk-dup state,
        // unstable sort) surfaces as a divergent hash here.
        expect(firstDivergence(a, b)).toBe(-1);
    }, 60000);

    it('the digest is state-sensitive: a different seed yields a different trajectory', async () => {
        // Guards against a degenerate/constant hash silently passing the control gate.
        const a = await runAndHashVector(42, 500, 25);
        const c = await runAndHashVector(7, 500, 25);
        expect(firstDivergence(a, c)).toBeGreaterThanOrEqual(0);
    }, 60000);
});
