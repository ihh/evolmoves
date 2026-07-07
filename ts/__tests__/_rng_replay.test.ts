/**
 * RNG-replay infrastructure verification (task #54).
 *
 * Captures (iter, rngCallCount, h_pre, breakdown) for the first 5 AlignSubtree
 * proposals of a seeded chain, then fast-forwards a fresh RNG to each captured
 * callCount and re-executes ONLY that one proposal in isolation.  The replayed
 * AlignSubtree must return a bit-identical logHR — otherwise the RNG-replay
 * infrastructure (`withCallCount` + `fastForwardRNG`) is broken.
 *
 * This is the smoke test that task #54 (per-proposal RNG replay for fast
 * iteration on rare-event debugging) is wired up correctly.  Underscore
 * prefix excludes it from the default fast suite per CLAUDE.md convention.
 */
import * as fs from 'fs';
import * as path from 'path';
import { parseTreeAndMSA } from '../history';
import { runMCMC } from '../mcmc-runner';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { withCallCount, fastForwardRNG, forkRng } from '../rng';
import { AlignSubtree, SampleSubtree } from '../mcmc';
import { GetTreeNodes } from '../tree';
import type { RandomNumberGenerator } from '../mathutil';

type MoveType = 'alignSubtree' | 'pruneGraftAlign' | 'pruneGraft' | 'treeScale' | 'branchSlide';
type Weights = { alignSubtree: number; pruneGraftAlign: number; pruneGraft: number; treeScale: number; branchSlide: number };

// Inline copy of the runner's `selectMove` (not exported).  Must stay in sync
// with `mcmc-runner.ts:selectMove`; if that drifts, replay diverges.
function selectMove(rng: RandomNumberGenerator, w: Weights): MoveType {
    const total = w.alignSubtree + w.pruneGraftAlign + w.pruneGraft + w.treeScale + w.branchSlide;
    const r = rng() * total;
    let cum = 0;
    cum += w.alignSubtree;    if (r < cum) return 'alignSubtree';
    cum += w.pruneGraftAlign; if (r < cum) return 'pruneGraftAlign';
    cum += w.pruneGraft;      if (r < cum) return 'pruneGraft';
    cum += w.treeScale;       if (r < cum) return 'treeScale';
    return 'branchSlide';
}

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function computeLogHRFromBreakdown(bd: any): number {
    return bd.rewindLogHR + bd.logSampledPathsProbRev_usingPostRebuild
         - bd.logProbSampledPathsFwd + bd.logTargetHistoryPrime - bd.logTargetHistory;
}

describe('RNG-replay infrastructure (task #54)', () => {
    test('fast-forwarded fresh RNG reproduces bit-identical logHR for each AS proposal', async () => {
        const fixPath = path.join(__dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases',
            'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json');
        const c = JSON.parse(fs.readFileSync(fixPath, 'utf8'));
        const alphabet: Alphabet = ['0', '1'];
        const L = Math.max(c.seq_A.length, c.seq_B.length, c.seq_C.length);
        const padA = c.seq_A + '-'.repeat(L - c.seq_A.length);
        const padB = c.seq_B + '-'.repeat(L - c.seq_B.length);
        const padC = c.seq_C + '-'.repeat(L - c.seq_C.length);
        const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
        const h0 = parseTreeAndMSA(newick, new Map([['A', padA], ['B', padB], ['C', padC], ['P', '*'.repeat(L)], ['R', '*'.repeat(L)]] as any), alphabet).history;
        const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);

        const SEED = 20260524;
        const N_CAPTURE = 5;
        const moveWeights: Weights = { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 };

        // Pass 1: capture.
        type Capture = { iter: number; rngCallCountBefore: number; h_pre: any; logHR: number; accepted: boolean };
        const captures: Capture[] = [];
        await runMCMC(h0, {
            seed: SEED, numIterations: 30, params,
            moveWeights, subtreeExpansionProb: 0.6, bandWidth: Infinity,
            thinning: 1, burnIn: 0, logScaleBound: 0.5,
            skipSampledHistoriesStorage: true,
            onProposal: (h_pre: any, _h_proposed: any, iter: number, moveType: string, accepted: boolean, breakdown: any, rngCallCountBefore?: number) => {
                if (moveType !== 'alignSubtree' || !breakdown) return;
                if (captures.length >= N_CAPTURE) return;
                expect(rngCallCountBefore).toBeDefined();
                const logHR = computeLogHRFromBreakdown(breakdown);
                captures.push({ iter, rngCallCountBefore: rngCallCountBefore!, h_pre, logHR, accepted });
            },
        } as any);

        expect(captures.length).toBe(N_CAPTURE);

        // Pass 2: replay each capture from a fresh RNG fast-forwarded to its
        // recorded callCount.  selectMove + SampleSubtree + AlignSubtree must
        // produce the same logHR bit-for-bit.
        for (let i = 0; i < captures.length; i++) {
            const target = captures[i];
            const rng2 = withCallCount(fastForwardRNG(SEED, target.rngCallCountBefore));
            const replayedMove = selectMove(rng2, moveWeights);
            expect(replayedMove).toBe('alignSubtree');
            // Mirror the runner: it forks the master ONCE (after selectMove's single
            // draw) and the fork drives SampleSubtree + AlignSubtree together.
            const child = forkRng(rng2);
            const [subtree, rootNode, leaves] = SampleSubtree(child, target.h_pre.tree, 0.6);
            const filteredLeaves = leaves.filter((l: number) => l !== rootNode);
            // Skip structural-reject captures; the original wouldn't have produced a breakdown there.
            expect(filteredLeaves.length).toBeGreaterThanOrEqual(2);
            const nodes = new Set(GetTreeNodes(subtree)); nodes.add(rootNode);
            const [, logHR_replay] = await AlignSubtree(child, nodes, rootNode, filteredLeaves, target.h_pre, Infinity, params);
            const diff = Math.abs(logHR_replay - target.logHR);
            expect(diff).toBeLessThan(1e-12);
        }
    });
});
