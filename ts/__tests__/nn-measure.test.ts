/**
 * NN-kernel P3 — smoke test for the go/no-go measurement harness (`ts/experiments/nn-measure.ts`).
 *
 * This is a PLUMBING gate, deliberately NOT a science gate: it runs a tiny 2-replicate self-mode A/B and
 * asserts only that both arms produce finite ESS + a well-formed report — NEVER that the trained residual
 * wins (whether it improves mixing is the uncertain experiment the harness itself answers, printed as a
 * verdict). Kept small so it lands well under the fast-suite budget; `gpuPolicy:'neither'` is baked into
 * the harness config so the test is env-independent.
 */
import { runNnMeasure } from '../experiments/nn-attach/measure';

describe('nn-measure — go/no-go harness plumbing', () => {
    test('both arms produce finite ESS + a well-formed report (self mode, 2 reps, tiny)', async () => {
        const { report, baseArms, trainedArms, weights } = await runNnMeasure({
            mode: 'self',
            nLeaves: 4, treeHeight: 0.7, protein: false,
            nReplicates: 2, trainIters: 100, abIters: 120, thinning: 2, burnIn: 0,
            window: 6, nDisplace: 2, seedBase: 4242, verdictThresholdPct: 10,
            maxSeqLength: 30, epochs: 40, warmupIters: 0, quiet: true,
        });

        expect(baseArms.length).toBe(2);
        expect(trainedArms.length).toBe(2);
        expect(Array.isArray(weights)).toBe(true);          // trained (or empty ⇒ base-equivalent) residual

        for (const a of [...baseArms, ...trainedArms]) {
            expect(a.nSamples).toBeGreaterThan(0);
            expect(a.wallSec).toBeGreaterThan(0);
            expect(Number.isFinite(a.logLESS)).toBe(true);
            expect(Number.isFinite(a.logLESSperSec)).toBe(true);
            // topoESS may be Infinity on a tiny frozen run — allow finite OR Infinity, but NEVER NaN.
            expect(Number.isNaN(a.topoESS)).toBe(false);
            expect(Number.isNaN(a.meanRfSq)).toBe(false);
        }
        // The verdict is well-formed (a boolean + a real/inf deltaPct) — NOT asserted to be GO.
        expect(typeof report.trainedWins).toBe('boolean');
        expect(['reattachAcceptRate', 'topoESSperSec', 'logLESSperSec']).toContain(report.verdictMetric);
        expect(Number.isNaN(report.deltaPct)).toBe(false);
    }, 120_000);
});
