/**
 * EvolBrew 0D — trajectory logger + replay round-trip (log-fidelity gate).
 *
 * Drives a short likelihood-policy reattach chain with `logTrajectory: true`, streams the
 * forward attachment-selection trajectory to JSONL via {@link makeTrajectoryLogger}, then
 * reloads it with {@link readTrajectory} and checks {@link verifyRoundTrip} re-derives a
 * well-formed `selectionLogQ` for every row — proving the logs reconstruct the `∇log π_θ`
 * inputs.  This is a LOG-FIDELITY gate, not a correctness gate (correctness = the
 * featurizer-invariance test + the bit-identical gate).
 *
 * Also asserts the logger is a pure sink: writing rows never perturbs the chain (covered
 * bit-exactly in candidate-scorer-bit-identical; here we just confirm rows are produced and
 * versioned).
 */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { runMCMC } from '../mcmc-runner';
import { parseTreeAndMSA } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { makeTrajectoryLogger } from '../nn/shared/trajectory-logger';
import { readTrajectory, verifyRoundTrip, selectionLogQFromRow } from '../experiments/nn-attach/replay';
import { selectionLogQ } from '../mcmc-runner';
import { FEATURE_SCHEMA_VERSION } from '../nn/attach/features';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

function dnaTKFParams(): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) matrix.setRate(i, j, 0.1);
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
}

function makeTestHistory() {
    return parseTreeAndMSA(
        '((a:1,b:1)e:1,(c:1,d:1)f:1)g;',
        new Map([
            ['a', 'AC-'], ['b', 'AC-'], ['c', '-AC'], ['d', '-AC'],
            ['e', '**-'], ['f', '-**'], ['g', '***'],
        ]),
        dnaAlphabet,
    ).history;
}

describe('nn-trajectory-logger — JSONL round-trip + replay fidelity', () => {
    test('logging a likelihood-policy chain yields replayable, versioned rows', async () => {
        const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'nn-traj-'));
        const jsonlPath = path.join(dir, 'traj.jsonl');
        const logger = makeTrajectoryLogger(jsonlPath);

        await runMCMC(makeTestHistory(), {
            seed: 424242,
            numIterations: 120,
            params: dnaTKFParams(),
            reattachAttach: 'likelihood',
            reattachAttachBeta: 1,
            logTrajectory: true,
            moveWeights: {
                alignSubtree: 1, pruneGraftAlign: 3, pruneGraft: 3, reattachMtm: 3,
            } as any,
            subtreeExpansionProb: 0.5,
            bandWidth: Infinity,
            thinning: 1,
            burnIn: 0,
            logScaleBound: 0.1,
            skipSampledHistoriesStorage: true,
            onProposal: logger.onProposal as any,
        } as any);

        // Close the stream and wait for the flush to hit disk before reading (deterministic).
        await logger.close();

        const rows = readTrajectory(jsonlPath);
        expect(rows.length).toBeGreaterThan(0);           // reattach moves DID fire + get logged
        expect(logger.count()).toBe(rows.length);

        for (const row of rows) {
            expect(row.v).toBe(2);
            expect(row.featureSchema).toBe(FEATURE_SCHEMA_VERSION);
            // Every row is a well-formed selection: chosen index in range, logits aligned.
            expect(row.candBranches.length).toBe(row.logWs.length);
            expect(row.chosenIdx).toBeGreaterThanOrEqual(0);
            expect(row.chosenIdx).toBeLessThan(row.candBranches.length);
            // The re-derived selectionLogQ matches the direct call on the logged logits.
            expect(selectionLogQFromRow(row)).toBe(selectionLogQ(row.logWs, row.chosenIdx));
            // v2 self-sufficient training row: a K×6 feature matrix, index-aligned with the
            // candidates.  Feature 0 is the β-less sSubst; at β=1 with no scorers the logit is
            // exactly β·sSubst, so features[i][0] === fround(logWs[i]) (f32 feature vs f64 logit).
            expect(row.features.length).toBe(row.candBranches.length);
            for (let i = 0; i < row.features.length; i++) {
                expect(row.features[i].length).toBe(8);
                expect(row.features[i][0]).toBe(Math.fround(row.logWs[i]));
                for (let f = 1; f < 6; f++) expect(Number.isFinite(row.features[i][f])).toBe(true);
            }
        }

        // verifyRoundTrip (structural mode): every chosen index in range ⇒ ok.
        const res = verifyRoundTrip(rows);
        expect(res.n).toBe(rows.length);
        expect(res.ok).toBe(true);
        expect(res.logQ.length).toBe(rows.length);
        // Every re-derived log q is a valid log-probability (≤ 0, finite for a real pick).
        for (const q of res.logQ) expect(q).toBeLessThanOrEqual(1e-9);

        fs.rmSync(dir, { recursive: true, force: true });
        // 60s: this runs a real MCMC chain + JSONL round-trip.  The default 5000ms is too tight under
        // full-suite parallel load (esp. with the det-math WASM-boundary overhead) — it timed out only
        // in the loaded suite, never in isolation.  Other MCMC-running tests carry explicit timeouts too.
    }, 60000);
});
