/**
 * Regression guards for the "no exception/NaN ever silently rejects a move"
 * invariant (2026-06-21).  The triad NaN that the BB12029 diagnosis surfaced was
 * a NEGATIVE branch length (a derived l_mn = l_ln − l_lm < 0 from an out-of-support
 * offset) reaching ComputeTKFProbs and producing NaN that propagated into the triad
 * transition matrix (TriadRestoreNullState: logT[ID][ID]=NaN).  These tests pin:
 *   1. ComputeTKFProbs throws LOUDLY on a genuinely-negative branch length;
 *   2. roundoff-scale negatives clamp to t=0 (no spurious throw, exact value);
 *   3. the NaN never silently propagates through TriadHMM;
 *   4. the move-weight footgun is closed (NaN/omitted total weight throws, not
 *      silently mis-routes).
 */
import * as fs from 'fs';
import * as path from 'path';
import { ComputeTKFProbs, TriadHMM, TKF92Params } from '../tkf';
import { denseRateMatrixFromJSON } from '../submat';
import { runMCMC } from '../mcmc-runner';
import { parseTreeAndMSA } from '../history';
import { extendedObservedAlphabet, decodeResidue } from '../iupac';

const lg = JSON.parse(fs.readFileSync(path.join(__dirname, '__data__', 'lg.json'), 'utf8'));
const params: TKF92Params = { sub: denseRateMatrixFromJSON(lg), indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
const ext = extendedObservedAlphabet((lg.alphabet as string).split(''));
const decodeChar = (c: string) => decodeResidue(c, ext, 'lenient');
function smallHistory() {
    const { history } = parseTreeAndMSA(
        '((A:0.1,B:0.1):0.1,C:0.1);',
        new Map([['A', 'MKL'], ['B', 'MKL'], ['C', 'MRL']]),
        ext.alphabet, '-', decodeChar,
    );
    return history;
}

describe('ComputeTKFProbs negative-branch-length guard', () => {
    test('throws loudly on a genuinely negative branch length', () => {
        expect(() => ComputeTKFProbs(params, -0.05)).toThrow(/negative branch length/);
        expect(() => ComputeTKFProbs(params, -1e-3)).toThrow(/negative branch length/);
    });

    test('clamps roundoff-scale negatives to t=0 (no throw, exact value)', () => {
        const at0 = ComputeTKFProbs(params, 0);
        const atTiny = ComputeTKFProbs(params, -1e-12);
        expect(atTiny.logAlpha).toBe(at0.logAlpha);
        expect(atTiny.beta).toBe(at0.beta);
        expect(atTiny.gamma).toBe(at0.gamma);
    });

    test('no field is NaN at t=0 (the degenerate-but-valid branch)', () => {
        const p = ComputeTKFProbs(params, 0) as Record<string, unknown>;
        for (const k of ['logAlpha', 'log1mAlpha', 'logBeta', 'log1mBeta', 'logGamma', 'log1mGamma', 'alpha', 'beta', 'gamma']) {
            expect(Number.isNaN(p[k] as number)).toBe(false);
        }
    });
});

describe('TriadHMM does not silently produce a NaN transition matrix', () => {
    test('a negative branch length throws (clearly) instead of yielding NaN logT', () => {
        // Before the fix this returned a matrix with logT[ID][ID]=NaN, which then
        // threw a confusing TriadRestoreNullState error far downstream.
        expect(() => new TriadHMM(params, -0.05, 0.1)).toThrow(/negative branch length/);
        expect(() => new TriadHMM(params, 0.1, -0.05)).toThrow(/negative branch length/);
    });

    test('valid (incl. zero) branch lengths give an all-finite-or-(-inf) matrix', () => {
        for (const ellY of [0, 1e-4, 0.05, 0.1, 1, 5]) {
            for (const ellZ of [0, 1e-4, 0.05, 0.1, 1, 5]) {
                const T = new TriadHMM(params, ellY, ellZ).getLogTransitionMatrix();
                for (const row of T) for (const v of row) {
                    expect(Number.isNaN(v)).toBe(false);
                }
            }
        }
    });
});

describe('move-weight footgun is closed', () => {
    test('a NaN total move weight throws a clear error (not silent mis-routing)', async () => {
        await expect(runMCMC(smallHistory(), {
            seed: 1, numIterations: 1, params, bandWidth: Infinity,
            moveWeights: { alignSubtree: NaN } as any,
        } as any)).rejects.toThrow(/total move weight must be a positive finite number/);
    });

    test('all-omitted / all-zero weights throw the same clear error', async () => {
        await expect(runMCMC(smallHistory(), {
            seed: 1, numIterations: 1, params, bandWidth: Infinity,
            moveWeights: {} as any,
        } as any)).rejects.toThrow(/move weight must be a positive finite number|at least one move weight/);
    });

    test('omitting pruneGraft/pruneGraftAlign/alignSubtree does NOT poison the total to NaN', async () => {
        // The footgun: those three lacked `?? 0`, so omitting any made totalWeight
        // NaN and silently routed every proposal to the fallback.  With another
        // move positive, the chain must run (not throw, not mis-route).
        const res = await runMCMC(smallHistory(), {
            seed: 1, numIterations: 5, params, bandWidth: Infinity,
            moveWeights: { branchSlide: 1 } as any, // pruneGraft/PGA/alignSubtree omitted
        } as any);
        expect(res.logLikelihoods.length).toBeGreaterThan(0);
    });
});
