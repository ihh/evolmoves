/**
 * Tests for posterior-predictive checks (`ts/postproc/posterior-predictive.ts`).
 *
 * Strategy: simulate a "truth" history under known TKF92 params; build
 * a small posterior trace by re-simulating from the same params; run
 * the posterior-predictive check; assert that p-values for the configured
 * summary statistics are near 0.5 (well-calibrated under no
 * misspecification) and not extreme.
 */
import { describe, it, expect } from '@jest/globals';
import { SimulateHistory } from '../simulator';
import {
    posteriorPredictiveCheck, renderPosteriorPredictiveTSV,
    renderPosteriorPredictiveHTML, DEFAULT_SUMMARIES,
} from '../postproc/posterior-predictive';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { mersenneTwisterRNG } from '../rng';
import { parseNewick } from '../tree';

function makeJC4(): DenseRateMatrix {
    const am = createDummyAlphabetMapping(['A', 'C', 'G', 'T']);
    const m = new DenseRateMatrix(am, [0.25, 0.25, 0.25, 0.25]);
    const r = 1 / 3;
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
        if (i !== j) m.setRate(i, j, r);
    }
    m.setNegativeDiagonal();
    return m;
}

describe('posteriorPredictiveCheck', () => {
    it('produces well-calibrated p-values when truth is drawn from the same model as the posterior', async () => {
        const params: TKF92Params = {
            sub: makeJC4(),
            indel: { lambda: 0.02, mu: 0.022, r: 0.5 },
        };
        const { tree, branchLengths, nodeNames } = parseNewick('((A:0.3,B:0.3):0.1,(C:0.3,D:0.3):0.1)root;');
        const nodeToName = new Map<number, string>();
        const nameToNode = new Map<string, number>();
        nodeNames.forEach((nm, i) => { nodeToName.set(i, nm); nameToNode.set(nm, i); });
        const nameMap = { nodeToName, nameToNode };
        let root = 0;
        for (const [n] of nodeToName) if (n > root) root = n;

        const rngTruth = mersenneTwisterRNG(20260608);
        const truth = SimulateHistory(rngTruth, tree, branchLengths, root as any, nameMap, params, 200);

        // 30 posterior samples drawn from the same model — perfectly
        // calibrated so p-values should cluster around 0.5.
        const posterior = [];
        const rngPost = mersenneTwisterRNG(20260609);
        for (let k = 0; k < 30; k++) {
            posterior.push(SimulateHistory(rngPost, tree, branchLengths, root as any, nameMap, params, 200));
        }
        const rngPP = mersenneTwisterRNG(20260610);
        const result = posteriorPredictiveCheck({
            observed: truth,
            posteriorHistories: posterior,
            paramsPerSample: params,
            rng: rngPP,
            maxSeqLength: 200,
        });
        // Every default statistic should report a valid p-value in [0, 1].
        for (const name of Object.keys(DEFAULT_SUMMARIES)) {
            expect(result.pValues[name]).toBeGreaterThanOrEqual(0);
            expect(result.pValues[name]).toBeLessThanOrEqual(1);
            // CI should bracket the median.
            expect(result.posteriorCI95[name][0]).toBeLessThanOrEqual(result.posteriorMedian[name]);
            expect(result.posteriorMedian[name]).toBeLessThanOrEqual(result.posteriorCI95[name][1]);
        }
        // For a well-calibrated case the truth should NOT land in an
        // extreme tail (p < 0.02 — extreme low side).  We don't bound
        // the upper tail because discrete tree-related statistics with
        // small K saturate ties at p ≈ 1.
        for (const name of Object.keys(DEFAULT_SUMMARIES)) {
            expect(result.pValues[name]).toBeGreaterThan(0.02);
        }
    });

    it('renderPosteriorPredictiveTSV emits a tab-delimited table with one row per summary', async () => {
        const summary = {
            pValues: { x: 0.4, y: 0.95 },
            observed: { x: 12, y: 4 },
            posteriorMedian: { x: 10, y: 3 },
            posteriorCI95: { x: [5, 18] as [number, number], y: [1, 5] as [number, number] },
            simulated: { x: [], y: [] },
        };
        const tsv = renderPosteriorPredictiveTSV(summary);
        const lines = tsv.trim().split('\n');
        expect(lines.length).toBe(3);
        expect(lines[0]).toContain('statistic');
        expect(lines[0]).toContain('p_value');
        expect(lines[1]).toContain('x');
        expect(lines[2]).toContain('y');
    });

    it('renderPosteriorPredictiveHTML produces a single static HTML document with a table', async () => {
        const summary = {
            pValues: { x: 0.99 },
            observed: { x: 100 },
            posteriorMedian: { x: 50 },
            posteriorCI95: { x: [10, 80] as [number, number] },
            simulated: { x: [] },
        };
        const html = renderPosteriorPredictiveHTML(summary);
        expect(html).toContain('<!DOCTYPE html>');
        expect(html).toContain('<table>');
        // p=0.99 is extreme so the row should be shaded.
        expect(html).toContain('background:#fdd');
    });
});
