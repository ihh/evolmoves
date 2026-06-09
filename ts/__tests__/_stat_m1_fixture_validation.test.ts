/**
 * M1 fixture validation — convergence diagnostics on REAL MCMC traces.
 *
 * The synthetic suite (diagnostics-m1.test.ts) validates the estimators on
 * traces with KNOWN autocorrelation (white noise, AR(1), two-mode, sticky bits).
 * This file is the integration counterpart: it confirms the SAME estimators
 * behave sensibly on REAL runner output —
 *
 *   1. convergenceReport on real per-chain logL traces discriminates chains
 *      that sample the same target (R̂ ≈ 1, ESS finite) from chains trapped in
 *      different basins (R̂ clearly elevated, ESS collapses);
 *   2. geweke + autoBurnIn flag a within-chain transient (an un-burned-in chain
 *      relaxing toward equilibrium) and clear a near-stationary one;
 *   3. topologyTraceESS + alignmentTraceESS run on real History objects (the
 *      rfDistance / alignmentDistance plumbing the synthetics never exercise)
 *      and return finite values in [1, N].
 *
 * The "different basins" of (1) are produced deterministically: chains are
 * frozen at very different branch-length scales (divergence locked apart), a
 * reproducible stand-in for a multimodal target where chains get stuck.  R̂ is a
 * BETWEEN-chain statistic so it catches that; Geweke is WITHIN-chain so it does
 * NOT (each frozen chain is individually stationary) — (2) exercises Geweke
 * separately with a genuine within-chain trend.  _stat_ because it runs real
 * MCMC (several short CPU chains); the per-commit fast suite keeps the synthetic
 * estimator checks.
 */
import { runMCMC, MCMCConfig } from '../mcmc-runner';
import { parseTreeAndMSA, History } from '../history';
import { BranchKey } from '../tree';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import {
    convergenceReport, geweke, autoBurnIn, topologyTraceESS, alignmentTraceESS,
} from '../diagnostics';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

/** DNA TKF92 params at κ = λ/μ = 0.98 (the task's "converged DNA κ=0.98"). */
function dnaParamsK098(): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.1);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda: 0.0098, mu: 0.01, r: 0.5 } };
}

/**
 * Fresh 4-leaf, 12-column DNA history.  Internal nodes (e,f,g) are present in
 * every column, so every hand-written leaf gap is a well-formed deletion and the
 * MSA is guaranteed valid.  Built fresh per call so chains never share mutable
 * History state.
 */
function makeH0(): History {
    return parseTreeAndMSA(
        '((a:0.1,b:0.1)e:0.1,(c:0.1,d:0.1)f:0.1)g;',
        new Map([
            ['a', 'ACGTACG-TACG'],
            ['b', 'ACGTAC-TTACG'],
            ['c', 'A-GTACGT-ACG'],
            ['d', 'ACGT-CGTTACG'],
            ['e', '************'],
            ['f', '************'],
            ['g', '************'],
        ]),
        dnaAlphabet,
    ).history;
}

/** A copy of `h` with every branch length scaled by `f` (different divergence). */
function scaleBls(h: History, f: number): History {
    const bl = new Map([...h.branchLength].map(([k, v]): [BranchKey, number] => [k, v * f]));
    return { ...h, branchLength: bl };
}

function baseConfig(overrides: Partial<MCMCConfig> = {}): MCMCConfig {
    return {
        seed: 1,
        numIterations: 400,
        params: dnaParamsK098(),
        moveWeights: { alignSubtree: 4, pruneGraftAlign: 1, pruneGraft: 1, treeScale: 2, branchSlide: 2 },
        subtreeExpansionProb: 0.5,
        bandWidth: Infinity,
        thinning: 4,            // 400 / 4 = 100 thinned records per chain
        logScaleBound: 0.1,
        ...overrides,
    };
}

/** Run a chain and return its parallel (thinned logL, thinned History) traces. */
async function runChain(start: History, cfg: Partial<MCMCConfig>): Promise<{ logL: number[]; hist: History[] }> {
    const { trace } = await runMCMC(start, baseConfig(cfg));
    return { logL: trace.logLikelihood, hist: trace.sampledHistories };
}

describe('M1 fixture validation: diagnostics on real MCMC traces', () => {
    // Shared ensembles, materialised once in beforeAll (runChain is async now,
    // and a describe body cannot await).  `converged`: one ensemble (3 chains,
    // same start, all moves) reused for both the R̂ check and the real-History
    // distance-ESS check.  `disagree`: 3 chains frozen at very different
    // divergence levels (branch-length moves off; bl-scales 0.05× / 0.2× / 8×
    // span ~11 nats of logL).  Each chain still re-aligns (alignSubtree on), so
    // these are real autocorrelated traces — they just sit at grossly different
    // logL levels and cannot reconcile.  The wide spread matters: logL is
    // NON-monotone in divergence (a substitution-vs-indel trade-off peaks near
    // bl×1–5), so scales clustered there would land chains at the SAME logL and
    // look "converged".
    let converged: { logL: number[]; hist: History[] }[];
    let disagree: { logL: number[]; hist: History[] }[];
    beforeAll(async () => {
        converged = await Promise.all([1, 2, 3].map(seed => runChain(makeH0(), { seed })));
        const frozen = (scale: number, seed: number) =>
            runChain(scaleBls(makeH0(), scale), {
                seed,
                moveWeights: { alignSubtree: 4, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            });
        disagree = await Promise.all([[0.05, 11], [0.2, 12], [8.0, 13]].map(([s, seed]) => frozen(s, seed)));
    });

    it('convergenceReport: agreeing chains give R̂≈1; trapped chains give R̂≫1 + collapsed ESS', async () => {
        const cvg = convergenceReport({ logL: converged.map(c => c.logL) }).logL;
        const dis = convergenceReport({ logL: disagree.map(c => c.logL) }).logL;

        // Both reports are well-formed on real runner traces.
        for (const r of [cvg, dis]) {
            expect(Number.isFinite(r.rHatVK)).toBe(true);
            expect(Number.isFinite(r.rHatClassical)).toBe(true);
            expect(r.essLugsail).toBeGreaterThan(0);
            expect(r.essGeyer).toBeGreaterThan(0);
        }

        // Agreeing ensemble: the autocorrelation-aware R̂VK sits near 1.
        expect(cvg.rHatVK).toBeLessThan(1.3);

        // Trapped ensemble: clearly flagged by BOTH R̂s, and its lugsail ESS
        // collapses (chains pinned at different divergence levels barely inform a
        // common target).  NB R̂VK is the CONSERVATIVE instrument on short real
        // chains — it (correctly) departs from 1 only once chain MEANS are
        // genuinely separated (here ~11 nats), because the lugsail batch-means
        // variance dampens autocorrelated within-chain wandering that classical
        // R̂ would over-count.  That property is why this fixture check exists.
        expect(dis.rHatVK).toBeGreaterThan(1.5);
        expect(dis.rHatVK).toBeGreaterThan(cvg.rHatVK + 0.3);
        expect(dis.rHatClassical).toBeGreaterThan(cvg.rHatClassical);
        expect(dis.essLugsail).toBeLessThan(cvg.essLugsail);
    });

    it('topologyTraceESS + alignmentTraceESS run on real History traces (finite, in [1,N])', async () => {
        const hist = converged[0].hist;
        const N = hist.length;
        expect(N).toBeGreaterThanOrEqual(8);

        const topoESS = topologyTraceESS(hist);
        const alnESS = alignmentTraceESS(hist);
        for (const ess of [topoESS, alnESS]) {
            expect(Number.isFinite(ess)).toBe(true);
            expect(ess).toBeGreaterThanOrEqual(1);
            expect(ess).toBeLessThanOrEqual(N);
        }
    });

    it('geweke + autoBurnIn flag a within-chain transient and clear it after the suggested cut', async () => {
        // A chain started heavily over-diverged (bl ×10, branch-length moves ON)
        // relaxes toward equilibrium, so its logL trends upward across the run — a
        // genuine within-chain non-stationarity.  (Geweke is a WITHIN-chain test,
        // so unlike the between-chain R̂ above this needs a real per-chain trend.)
        // NOTE: the (scale, seed) pair is hand-picked to land a geweke-detectable
        // transient that still settles within 400 iters; it was re-tuned (×6 s21 →
        // ×10 s22, |z|≈13) when the canonical-sampler RNG order shifted the trace.
        const transient = (await runChain(scaleBls(makeH0(), 10.0), { seed: 22 })).logL;

        const gFull = geweke(transient);
        const ab = autoBurnIn(transient);
        const gCut = geweke(transient.slice(ab.burnIn));

        // Geweke flags the un-burned-in trace...
        expect(gFull.stationary).toBe(false);
        expect(Math.abs(gFull.z)).toBeGreaterThan(2);
        // ...autoBurnIn finds a non-trivial cut that restores stationarity...
        expect(ab.burnIn).toBeGreaterThan(0);
        expect(ab.stationary).toBe(true);
        expect(gCut.stationary).toBe(true);
        // ...and the post-cut |z| is much smaller than the full-trace |z|.
        expect(Math.abs(gCut.z)).toBeLessThan(Math.abs(gFull.z));
    });
});
