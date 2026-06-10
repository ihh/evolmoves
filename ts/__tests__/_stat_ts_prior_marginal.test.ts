/**
 * Diagnostic: pure-TS chain under (constant-likelihood × Exp prior) target.
 *
 * The chain should converge to the Exp(rate) marginal on each branch
 * length, AND the joint should be iid Exp(rate) per branch.  We test
 * the mean (analytic: 1/rate) and the per-branch-length quantile
 * (Kolmogorov-Smirnov-style L∞ on the empirical CDF vs Exp(rate) CDF).
 *
 * If TS's Hastings-ratio formula is correct under proper priors, this
 * test passes.  If TS's formula has a hidden "improper-uniform prior"
 * assumption, this test will show the chain converging to a shifted
 * distribution (not Exp(rate)).
 *
 * Lives in `_stat_*.test.ts` — EXCLUDED from the per-commit `npm test` and run
 * by `npm run test:stat` — because it is a statistical calibration check (KS /
 * mean of the branch-length marginal) that needs many samples: 100k (TS-only)
 * and 200k (TS+BS) MCMC iterations, ~8 min total.  Shrinking the iteration count
 * would weaken the KS bound, so it belongs in the slow suite rather than being
 * sized down.  (Previously named `_diag_*` with a header claiming it was excluded
 * by default + "~10s"; neither was true — jest.config only excludes
 * `_stat_`/`_ultrastat_`, and the counts had grown to 100k/200k — so it silently
 * stalled `npm test` for ~8 min.  Renamed to `_stat_` 2026-06-07 to fix that.)
 */
import { runMCMC, MCMCConfig } from '../mcmc-runner';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseNewick, BranchLengthMap } from '../tree';
import { History } from '../history';
import { PairwiseAlignment, PairwiseAlignmentMap } from '../pairalign';
import { exponentialBranchLengthPrior } from '../priors';
import { seededRNG } from '../rng';

function dnaParams(lambda: number, mu: number, r: number): TKF92Params {
    const mapping = createDummyAlphabetMapping(['A','C','G','T'] as Alphabet);
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
        if (i !== j) Q.setRate(i, j, 0.001);  // very low subs rate → likelihood ~ constant in bls
    }
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

// 4-leaf binary tree, no observed data (empty leaf seqs), so likelihood
// is constant in bls.  Then chain target = likelihood × Exp prior
// reduces to just the Exp prior — chain marginal should be exactly
// Exp(rate) iid per branch.
function build4LeafEmptyHistory(initialBLs: number[]): {
    history: History;
    rootNode: number;
} {
    const { tree, nodeNames } = parseNewick('((a:1.0,b:1.0)e:1.0,(c:1.0,d:1.0)f:0.0)g;');
    const nameToNode = new Map<string, number>();
    const nodeToName = new Map<number, string>();
    nodeNames.forEach((name, idx) => {
        nameToNode.set(name, idx);
        nodeToName.set(idx, name);
    });
    let rootNode = -1;
    for (const n of nameToNode.values()) if (n > rootNode) rootNode = n;

    // Build branchLength from initialBLs (deterministic order)
    const branchKeys = Array.from(tree).sort((a, b) => a - b);
    const branchLength: BranchLengthMap = new Map();
    for (let i = 0; i < branchKeys.length; i++) {
        branchLength.set(branchKeys[i], initialBLs[i % initialBLs.length]);
    }

    // Empty leaves, all sequences length 0
    const seqLen = new Map<number, number>();
    const seqs = new Map<number, number[]>();
    for (const [, n] of nameToNode) {
        seqLen.set(n, 0);
        seqs.set(n, []);
    }
    const pairwise = new PairwiseAlignmentMap();
    for (const bk of tree) {
        const i = bk >>> 26;
        const j = bk & ((1 << 26) - 1);
        pairwise.set(i, j, new PairwiseAlignment([], 0, 0));
    }

    return {
        history: {
            tree, branchLength, pairwise,
            nodeName: { nameToNode, nodeToName },
            seqs, seqLen,
        },
        rootNode,
    };
}

function empiricalCDF(values: number[]): (x: number) => number {
    const sorted = values.slice().sort((a, b) => a - b);
    return (x: number) => {
        let lo = 0, hi = sorted.length;
        while (lo < hi) {
            const mid = (lo + hi) >>> 1;
            if (sorted[mid] <= x) lo = mid + 1; else hi = mid;
        }
        return lo / sorted.length;
    };
}

function expCDF(rate: number, x: number): number {
    return x <= 0 ? 0 : 1 - Math.exp(-rate * x);
}

function ksDistance(samples: number[], rate: number): number {
    if (samples.length === 0) return Infinity;
    const sorted = samples.slice().sort((a, b) => a - b);
    let dMax = 0;
    for (let i = 0; i < sorted.length; i++) {
        const empAt = (i + 1) / sorted.length;
        const empBefore = i / sorted.length;
        const theo = expCDF(rate, sorted[i]);
        const d = Math.max(Math.abs(empAt - theo), Math.abs(empBefore - theo));
        if (d > dMax) dMax = d;
    }
    return dMax;
}

describe('TreeScaling + ExpPrior marginal calibration (diagnostic)', () => {
    /**
     * Pure-TS chain starting from equal branch lengths cannot leave the
     * diagonal ray (TS scales all bls by the same factor).  Under the
     * correct kernel HR = n · logα, the chain is DB w.r.t. an iid
     * Exp(rate)^n joint, whose marginal on `total` is Gamma(n, rate).
     * The chain visits total ~ Gamma(n, rate), so on the diagonal each
     * branch (= total/n) has mean = (n/rate)/n = 1/rate.
     */
    it('pure-TS, equal-bl init → chain mean(bl) ≈ 1/rate (target = iid Exp on full space)', async () => {
        const rate = 0.5;                  // per-branch prior rate
        const params = dnaParams(0.0001, 0.0002, 0.0);
        const expPrior = exponentialBranchLengthPrior(rate);
        const { history, rootNode } = build4LeafEmptyHistory([2.0, 2.0, 2.0, 2.0, 2.0, 2.0]);
        void rootNode;
        const expectedMean = 1 / rate;
        void history.tree.size; void rate;  // kept for trace-context comments

        const cfg: MCMCConfig = {
            seed: 42,
            numIterations: 100000,
            params,
            moveWeights: {
                alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 0,
                treeScale: 1.0, branchSlide: 0,
            },
            subtreeExpansionProb: 0.0,
            bandWidth: 0,
            thinning: 100,
            logScaleBound: 0.5,
            burnIn: 20000,
            priorTerms: [expPrior],
        };
        const result = await runMCMC(history, cfg);

        const branchKeys = Array.from(history.tree).sort((a, b) => a - b);
        const probeKey = branchKeys[0];
        const oneBl: number[] = [];
        for (const h of result.trace.sampledHistories) {
            oneBl.push(h.branchLength.get(probeKey)!);
        }

        const empMean = (xs: number[]) => xs.reduce((s, v) => s + v, 0) / xs.length;
        const meanBl = empMean(oneBl);

        console.log(`# pure-TS diagonal: empirical mean = ${meanBl.toFixed(4)} (expected 1/rate = ${expectedMean.toFixed(4)})`);
        console.log(`# TS acceptance: ${JSON.stringify(result.trace.acceptanceRates.get('treeScale'))}`);

        // Loose tolerance — diagnostic only.  At this fixture, std dev
        // of bl under Gamma(n, rate)/n is sqrt(n)/(n·rate) ≈ 0.82, so a
        // single-rep mean of ~1000 thinned samples is good to ±0.05.
        expect(Math.abs(meanBl - expectedMean)).toBeLessThan(0.2);
    }, 300000);

    /**
     * Combined TS + BS chain.  BS shifts mass between two sibling
     * branches while keeping their sum constant; combined with TS it
     * lets the chain escape the equal-bl diagonal.  The full chain
     * stationary on each branch length should then be Exp(rate).
     */
    it('TS + BS, equal-bl init → chain marginal ≈ Exp(rate) per branch', async () => {
        const rate = 0.5;
        const params = dnaParams(0.0001, 0.0002, 0.0);
        const expPrior = exponentialBranchLengthPrior(rate);
        const { history, rootNode } = build4LeafEmptyHistory([2.0, 2.0, 2.0, 2.0, 2.0, 2.0]);
        void rootNode;

        const cfg: MCMCConfig = {
            seed: 42,
            numIterations: 200000,
            params,
            moveWeights: {
                alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 0,
                treeScale: 0.5, branchSlide: 0.5,
            },
            subtreeExpansionProb: 0.0,
            bandWidth: 0,
            thinning: 100,
            logScaleBound: 0.5,
            burnIn: 40000,
            priorTerms: [expPrior],
        };
        const result = await runMCMC(history, cfg);

        const branchKeys = Array.from(history.tree).sort((a, b) => a - b);
        const probeKey = branchKeys[0];
        const oneBl: number[] = [];
        for (const h of result.trace.sampledHistories) {
            oneBl.push(h.branchLength.get(probeKey)!);
        }

        const empMean = (xs: number[]) => xs.reduce((s, v) => s + v, 0) / xs.length;
        const meanBl = empMean(oneBl);
        const ksOneBl = ksDistance(oneBl, rate);

        console.log(`# TS+BS: empirical mean = ${meanBl.toFixed(4)} (expected 1/rate = ${(1/rate).toFixed(4)})`);
        console.log(`# KS distance from Exp(${rate}) = ${ksOneBl.toFixed(4)}`);
        console.log(`# TS accept: ${JSON.stringify(result.trace.acceptanceRates.get('treeScale'))}`);
        console.log(`# BS accept: ${JSON.stringify(result.trace.acceptanceRates.get('branchSlide'))}`);

        expect(Math.abs(meanBl - 1/rate)).toBeLessThan(0.2);
        expect(ksOneBl).toBeLessThan(0.1);
    }, 600000);
});
