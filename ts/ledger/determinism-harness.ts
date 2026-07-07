/**
 * Shared determinism harness for the ledger's cross-engine bit-identicality gate
 * (doc/plans/wasm-everywhere.md, milestone 0).
 *
 * `runDeterminismHashVector(seed, numIter, hashEvery)` runs a PINNED MCMC (fixed 3-leaf DNA fixture, fixed
 * params + move mix) and returns the bit-exact `hashChainState` digest every `hashEvery` iterations.  It is
 * a pure function of its args — so running it under two JS engines and diffing the vectors measures
 * cross-engine determinism, and running it twice under one engine measures per-engine determinism.
 *
 * Used by BOTH:
 *  - the Node control gate (ts/__tests__/ledger-determinism-gate.test.ts) — same engine twice, CI-blocking;
 *  - the browser cross-engine gate (web determinism page + Playwright V8-vs-JSC spec) — the North-Star metric.
 * Both run this EXACT code, so the only variable is the JS engine.  The caller is responsible for having the
 * WASM kernel ready (Node auto-loads it; the browser page calls initBrowserWasm() first).
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseTreeAndMSA } from '../history';
import { runMCMC } from '../mcmc-runner';
import { hashChainState } from './state-digest';

export const DETERMINISM_ALPHABET: Alphabet = ['A', 'C', 'G', 'T'];

function dnaParams(lambda: number, mu: number, r: number): TKF92Params {
    const mapping = createDummyAlphabetMapping(DETERMINISM_ALPHABET);
    const k = DETERMINISM_ALPHABET.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

/** Run the pinned MCMC and return H(state) every `hashEvery` iterations. */
export async function runDeterminismHashVector(seed: number, numIter: number, hashEvery: number): Promise<string[]> {
    const L = 10;
    const newick = '((A:0.12,B:0.18)P:0.10,C:0.22)R;';
    const h0 = parseTreeAndMSA(newick, new Map([
        ['A', 'ACGTACGTAC'],
        ['B', 'ACG-ACGTAC'],
        ['C', 'ACGTAC-TAG'],
        ['P', '*'.repeat(L)],
        ['R', '*'.repeat(L)],
    ]), DETERMINISM_ALPHABET).history;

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
            if (iter % hashEvery === 0) hashes.push(hashChainState({ history: h, extra }, DETERMINISM_ALPHABET));
        },
    });
    return hashes;
}

/** First index where two hash vectors differ, or -1 if identical up to the shorter length.  The
 *  cross-engine gate reports this × hashEvery as the first divergent iteration (∞ / -1 = fully identical). */
export function firstDivergence(a: string[], b: string[]): number {
    const n = Math.min(a.length, b.length);
    for (let i = 0; i < n; i++) if (a[i] !== b[i]) return i;
    return a.length === b.length ? -1 : n;
}
