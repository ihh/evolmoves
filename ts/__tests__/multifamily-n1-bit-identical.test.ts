/**
 * F2.8 Inc 2 — multi-family runner bit-identicality.
 *
 * Pins the spine invariant of the hierarchical-linkage work: a 1-family
 * collection with no shared (global) state runs EXACTLY the present
 * single-`History` chain.  Rather than a committed golden file, this compares
 * two live runs in-process: `runMCMC(h, config)` vs
 * `runMultiFamilyMCMC({ families: [{ history: h, extra: ∅ }], globalExtra: ∅ },
 * config)`.  Their full per-iteration traces (move type, hex-encoded f64 logHR,
 * accept decision) must be byte-for-byte identical.  Also checks the N>1
 * independent-families loop (family 0 keeps the seed ⇒ matches a standalone
 * chain; family 1 gets a decorrelated seed) and the global-not-yet-implemented
 * guard.
 *
 * Underscore-omitted per CLAUDE.md: a *fast*-suite regression, runs every commit.
 */
import { runMCMC } from '../mcmc-runner';
import { runMultiFamilyMCMC } from '../multifamily-mcmc';
import { emptyExtraState } from '../priors';
import { parseTreeAndMSA, History } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

function dnaTKFParams(): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) if (i !== j) matrix.setRate(i, j, 0.1);
    }
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
}

function makeTestHistory(): History {
    return parseTreeAndMSA(
        '((a:1,b:1)e:1,(c:1,d:1)f:1)g;',
        new Map([
            ['a', 'AC-'], ['b', 'AC-'], ['c', '-AC'], ['d', '-AC'],
            ['e', '**-'], ['f', '-**'], ['g', '***'],
        ]),
        dnaAlphabet,
    ).history;
}

function f64hex(x: number): string {
    const buf = new ArrayBuffer(8);
    new Float64Array(buf)[0] = x;
    const b = new Uint8Array(buf);
    let hex = '';
    for (let i = 0; i < 8; i++) hex += b[i].toString(16).padStart(2, '0');
    return hex;
}

const SEED = 20260629;
const NUM_ITER = 24;

// A fresh config whose onProposal pushes a per-iteration trace token into `sink`.
function captureConfig(sink: string[]): any {
    return {
        seed: SEED,
        numIterations: NUM_ITER,
        params: dnaTKFParams(),
        moveWeights: {
            alignSubtree: 1,
            pruneGraftAlign: 1,
            pruneGraft: 1,
            nniAlign: 1,
            nni: 1,
            treeScale: 1,
            branchSlide: 1,
        },
        subtreeExpansionProb: 0.5,
        bandWidth: Infinity,
        thinning: 1,
        burnIn: 0,
        logScaleBound: 0.1,
        skipSampledHistoriesStorage: true,
        onProposal: (
            _hPre: unknown, _hProp: unknown, iter: number, moveType: string,
            accepted: boolean, _bd: unknown, _rng?: number, logHR?: number,
        ) => {
            sink.push(`${iter}|${moveType}|${f64hex(logHR ?? -Infinity)}|${accepted ? 1 : 0}`);
        },
    };
}

describe('F2.8 Inc 2 — runMultiFamilyMCMC bit-identicality', () => {
    test('N=1, empty global ⇒ trace byte-for-byte identical to runMCMC', async () => {
        const direct: string[] = [];
        await runMCMC(makeTestHistory(), captureConfig(direct));

        const multi: string[] = [];
        await runMultiFamilyMCMC(
            { families: [{ history: makeTestHistory(), extra: emptyExtraState() }], globalExtra: emptyExtraState() },
            captureConfig(multi),
        );

        expect(multi.length).toBe(NUM_ITER);
        expect(direct.length).toBe(NUM_ITER);
        expect(multi).toEqual(direct);
    });

    test('N=2 independent families: family 0 matches a standalone chain; family 1 is decorrelated', async () => {
        const standalone0: string[] = [];
        await runMCMC(makeTestHistory(), captureConfig(standalone0));

        const both: string[] = [];
        const res = await runMultiFamilyMCMC(
            {
                families: [
                    { history: makeTestHistory(), extra: emptyExtraState() },
                    { history: makeTestHistory(), extra: emptyExtraState() },
                ],
                globalExtra: emptyExtraState(),
            },
            captureConfig(both),
        );

        expect(res.families.length).toBe(2);
        // The serial loop fires onProposal for family 0's NUM_ITER iters, then family 1's.
        expect(both.length).toBe(2 * NUM_ITER);
        const fam0 = both.slice(0, NUM_ITER);
        const fam1 = both.slice(NUM_ITER);
        // Family 0 keeps the original seed ⇒ bit-identical to a standalone chain.
        expect(fam0).toEqual(standalone0);
        // Family 1 gets a decorrelated seed ⇒ a different trajectory (same fixture).
        expect(fam1).not.toEqual(standalone0);
    });

    test('non-empty globalExtra with no owning global term throws (config error)', async () => {
        // Inc 3 implements cross-family coupling; a non-empty globalExtra is now
        // honoured WHEN a global-scoped term owns its slots.  Without one it is a
        // configuration error (an unowned shared slot), not silently ignored.
        const globalExtra = new Map([['gtr.exch', { kind: 'RealArray', value: [1, 2, 3] }]]);
        await expect(
            runMultiFamilyMCMC(
                { families: [{ history: makeTestHistory(), extra: emptyExtraState() }], globalExtra },
                captureConfig([]),
            ),
        ).rejects.toThrow(/no prior term declares a 'global'/i);
    });

    test('empty collection throws', async () => {
        await expect(
            runMultiFamilyMCMC({ families: [], globalExtra: emptyExtraState() }, captureConfig([])),
        ).rejects.toThrow(/empty family collection/);
    });
});
