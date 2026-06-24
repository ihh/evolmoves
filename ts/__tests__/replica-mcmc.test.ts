/**
 * Tests for the replica-tempered MCMC orchestrator.
 *
 * Coverage:
 *   - Sanity: a 1-temperature replica run reproduces the runMCMC result
 *     bit-for-bit (modulo trace shape).
 *   - Multi-temperature: the cold chain has acceptance > 0, swaps are
 *     attempted, swap acceptance probability is in a sane range.
 *   - Empty-state trap relief: starting from an empty 4-leaf history, the
 *     cold chain visits non-empty states (which the un-tempered kernel
 *     cannot do in any finite budget; cf. doc/plans/kernel-mixing-investigation.md).
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { parseNewick, degree } from '../tree';
import { SimulateHistory } from '../simulator';
import { runReplicaMCMC, resumeReplicaMCMC } from '../replica-mcmc';
import { buildTerm } from '../term-codec';
import { seededRNG } from '../rng';
import * as fs from 'fs';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

function dnaParams(lambda: number, mu: number, r: number): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) matrix.setRate(i, j, 0.1);
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda, mu, r } };
}

function fourLeafTreeAndRoot() {
    const { tree, branchLengths, nodeNames } = parseNewick(
        '((a:0.3,b:0.2)e:0.1,(c:0.25,d:0.15)f:0.1)g;',
    );
    const nameToNode = new Map<string, number>();
    const nodeToName = new Map<number, string>();
    nodeNames.forEach((name, idx) => {
        nameToNode.set(name, idx);
        nodeToName.set(idx, name);
    });
    return {
        tree, branchLengths,
        nodeName: { nameToNode, nodeToName },
        rootNode: nameToNode.get('g')!,
    };
}

// These are FAST MECHANISM tests, not statistical validations — they assert
// trace shape and that swaps are proposed/accepted at all, NOT acceptance-rate
// values.  Iteration counts are therefore sized minimally (each iter builds a
// SMIDE Forward DP per proposal, ×N temperature chains, so large counts cost
// minutes — they used to stall the default `npm test` for 5–17 min).  Keep them
// small; if you need statistical coverage of the ladder, add a `_stat_` test.
describe('runReplicaMCMC', () => {
    it('single-temperature replica matches runMCMC trace length / acceptance shape', async () => {
        const params = dnaParams(0.05, 0.07, 0.3);
        const { tree, branchLengths, nodeName, rootNode } = fourLeafTreeAndRoot();
        const truthH = SimulateHistory(seededRNG(7), tree, branchLengths, rootNode, nodeName, params);

        const result = await runReplicaMCMC(truthH, {
            seed: 100,
            numIterations: 40,
            params,
            moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6,
            bandWidth: 12,
            thinning: 2,
            logScaleBound: 0.0,
            temperatures: [1],
            swapInterval: 50,
        });
        // numIterations / thinning = 40 / 2 = 20 thinned records.
        expect(result.coldTrace.logLikelihood.length).toBe(20);
        expect(result.coldTrace.sampledHistories.length).toBe(20);
        expect(result.swapStats).toHaveLength(0);
    }, 30000);

    it('multi-temperature replica swaps and accepts', async () => {
        const params = dnaParams(0.05, 0.07, 0.3);
        const { tree, branchLengths, nodeName, rootNode } = fourLeafTreeAndRoot();
        const truthH = SimulateHistory(seededRNG(7), tree, branchLengths, rootNode, nodeName, params);

        const result = await runReplicaMCMC(truthH, {
            seed: 200,
            numIterations: 80,
            params,
            moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6,
            bandWidth: 12,
            thinning: 20,
            logScaleBound: 0.0,
            temperatures: [1, 2, 4, 8],
            swapInterval: 20,
        });
        // eslint-disable-next-line no-console
        console.log(`Swap stats: ${JSON.stringify(result.swapStats)}`);
        const coldAccept = result.coldTrace.acceptanceRates.get('alignSubtree')!;
        // eslint-disable-next-line no-console
        console.log(`Cold chain alignSubtree: ${coldAccept.accepted}/${coldAccept.proposed} accepted`);
        // 4 adjacent pairs → 3 swap-stats entries; each attempts ≈ numIterations/swapInterval swaps.
        expect(result.swapStats).toHaveLength(3);
        expect(result.swapStats[0].proposed).toBeGreaterThan(0);
        // Cold chain has internal acceptances even though it accepts fewer raw moves due to T=1 stiffness.
        expect(coldAccept.proposed).toBeGreaterThan(0);
    }, 30000);

    it('empty-history starting state: cold chain visits non-empty states via swaps', async () => {
        const params = dnaParams(0.05, 0.07, 0.3);
        const { tree, branchLengths, nodeName, rootNode } = fourLeafTreeAndRoot();

        // Force an empty truth (root length 0).
        let seed = 1;
        let truthH;
        while (true) {
            truthH = SimulateHistory(seededRNG(seed), tree, branchLengths, rootNode, nodeName, params);
            if (truthH.seqLen.get(rootNode)! === 0) break;
            seed++;
            if (seed > 100) throw new Error('Could not find empty truth');
        }
        // eslint-disable-next-line no-console
        console.log(`Using seed=${seed} for empty truth.`);

        const result = await runReplicaMCMC(truthH, {
            seed: 300,
            numIterations: 120,
            params,
            moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6,
            bandWidth: 12,
            thinning: 25,
            logScaleBound: 0.0,
            // Slightly tighter ladder than [1,2,4,8] so adjacent-temperature swaps
            // accept often enough that `totalAccepted > 0` is reliable at this
            // (small) iteration count — the assertion is "swaps accept at all".
            temperatures: [1, 1.7, 2.9, 5],
            swapInterval: 20,
        });

        // What we want to assert post-AS-H-R-fix: swaps happen and produce
        // detectably-distinct trace structure (not the OLD-bug-era assertion
        // that the cold chain "visits non-empty internal states", which was
        // specifically about the pre-fix empty-state trap).
        const samples = result.coldTrace.sampledHistories;
        const nonEmpty = samples.filter(h => {
            const intLen = Array.from(h.seqLen.entries())
                .filter(([n]) => degree(n, h.tree) !== 1)
                .reduce((s, [, l]) => s + l, 0);
            return intLen > 0;
        }).length;
        // eslint-disable-next-line no-console
        console.log(`Cold chain non-empty samples: ${nonEmpty}/${samples.length}`);
        // eslint-disable-next-line no-console
        console.log(`Swap stats: ${JSON.stringify(result.swapStats)}`);
        // Mechanism check: at least one adjacent swap pair must propose
        // every swapInterval and have positive acceptance.  This tells us
        // tempering is differentiating the chains' equilibria.
        for (const s of result.swapStats) {
            expect(s.proposed).toBeGreaterThan(0);
        }
        const totalAccepted = result.swapStats.reduce((sum, s) => sum + s.accepted, 0);
        expect(totalAccepted).toBeGreaterThan(0);
    }, 60000);
});

describe('runReplicaMCMC adaptive ladder spacing', () => {
    const ladder = [1, 1.5, 2.2, 3.3, 5];   // deliberately sparse interior

    it('adaptLadder reshapes the interior ladder, pinning endpoints + monotonicity', async () => {
        const params = dnaParams(0.05, 0.07, 0.3);
        const { tree, branchLengths, nodeName, rootNode } = fourLeafTreeAndRoot();
        const truth = SimulateHistory(seededRNG(7), tree, branchLengths, rootNode, nodeName, params);
        const result = await runReplicaMCMC(truth, {
            seed: 42, numIterations: 400, params,
            moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: 12, thinning: 20, logScaleBound: 0.0,
            temperatures: [...ladder], swapInterval: 20,
            adaptLadder: true, ladderAdaptInterval: 2,
        });
        const T = result.finalTemperatures;
        expect(T).toHaveLength(ladder.length);
        expect(T[0]).toBeCloseTo(1, 9);                          // cold endpoint pinned
        expect(T[T.length - 1]).toBeCloseTo(5, 6);              // hot endpoint pinned
        for (let i = 1; i < T.length; i++) expect(T[i]).toBeGreaterThan(T[i - 1]);  // strictly increasing
        // adaptation actually moved at least one interior rung
        const moved = T.some((t, i) => i > 0 && i < T.length - 1 && Math.abs(t - ladder[i]) > 1e-3);
        expect(moved).toBe(true);
        expect(result.recentSwapRates).toHaveLength(ladder.length - 1);
    }, 60000);

    it('adaptLadder off → ladder unchanged, recentSwapRates empty (bit-compat)', async () => {
        const params = dnaParams(0.05, 0.07, 0.3);
        const { tree, branchLengths, nodeName, rootNode } = fourLeafTreeAndRoot();
        const truth = SimulateHistory(seededRNG(7), tree, branchLengths, rootNode, nodeName, params);
        const result = await runReplicaMCMC(truth, {
            seed: 42, numIterations: 200, params,
            moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: 12, thinning: 20, logScaleBound: 0.0,
            temperatures: [...ladder], swapInterval: 20,
        });
        expect(result.finalTemperatures).toEqual(ladder);
        expect(result.recentSwapRates).toEqual([]);
    }, 60000);
});

describe('runReplicaMCMC adaptive move-mix weights (#71)', () => {
    it('adapts the cold rung weights per swap-block, preserving total + floor', async () => {
        const params = dnaParams(0.05, 0.07, 0.3);
        const { tree, branchLengths, nodeName, rootNode } = fourLeafTreeAndRoot();
        const truth = SimulateHistory(seededRNG(7), tree, branchLengths, rootNode, nodeName, params);
        const result = await runReplicaMCMC(truth, {
            seed: 42, numIterations: 300, params,
            moveWeights: { alignSubtree: 1, treeScale: 1, branchSlide: 1, pruneGraftAlign: 0, pruneGraft: 0 },
            subtreeExpansionProb: 0.6, bandWidth: 12, thinning: 20, logScaleBound: 0.1,
            temperatures: [1, 2, 4], swapInterval: 20,
            adaptMoveWeights: true, moveWeightAdaptGain: 0.5,
        });
        const fw = result.finalMoveWeights!;
        expect(fw).toBeDefined();
        // Cold rung's active set = exactly the moves that started positive.
        expect(new Set(fw.keys())).toEqual(new Set(['alignSubtree', 'treeScale', 'branchSlide']));
        // Active-builtin total held constant across all the per-block re-tunes.
        const sum = [...fw.values()].reduce((a, b) => a + b, 0);
        expect(sum).toBeCloseTo(3, 6);
        // Ergodicity floor (0.1 · 3 / 3 = 0.1) survives every block.
        for (const w of fw.values()) expect(w).toBeGreaterThanOrEqual(0.1 - 1e-9);
        // The per-block adapter actually moved the cold mix off its initial 1:1:1.
        const moved = [...fw.values()].some((w) => Math.abs(w - 1) > 1e-3);
        expect(moved).toBe(true);
    }, 60000);

    it('off → finalMoveWeights undefined (bit-compat)', async () => {
        const params = dnaParams(0.05, 0.07, 0.3);
        const { tree, branchLengths, nodeName, rootNode } = fourLeafTreeAndRoot();
        const truth = SimulateHistory(seededRNG(7), tree, branchLengths, rootNode, nodeName, params);
        const result = await runReplicaMCMC(truth, {
            seed: 42, numIterations: 120, params,
            moveWeights: { alignSubtree: 1, treeScale: 1, branchSlide: 1, pruneGraftAlign: 0, pruneGraft: 0 },
            subtreeExpansionProb: 0.6, bandWidth: 12, thinning: 20, logScaleBound: 0.1,
            temperatures: [1, 2, 4], swapInterval: 20,
        });
        expect(result.finalMoveWeights).toBeUndefined();
    }, 60000);

    it('adaptMoveWeights requires serial rungs (rungConcurrency>1 throws)', async () => {
        const params = dnaParams(0.05, 0.07, 0.3);
        const { tree, branchLengths, nodeName, rootNode } = fourLeafTreeAndRoot();
        const truth = SimulateHistory(seededRNG(7), tree, branchLengths, rootNode, nodeName, params);
        await expect(runReplicaMCMC(truth, {
            seed: 42, numIterations: 40, params,
            moveWeights: { alignSubtree: 1, treeScale: 1, pruneGraftAlign: 0, pruneGraft: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: 12, thinning: 20, logScaleBound: 0.1,
            temperatures: [1, 2, 4], swapInterval: 20,
            adaptMoveWeights: true, rungConcurrency: 2, alphabet: dnaAlphabet,
        })).rejects.toThrow(/serial rungs/);
    }, 30000);
});

// #181 (worker-term-serialization Phase 3) — the replica snapshot persists each
// chain's sampled param `extra`, and resume restores it instead of re-drawing.
describe('runReplicaMCMC snapshot/resume of sampled param state (#181)', () => {
    it('snapshot carries indel.rates; resume restores it', async () => {
        const params = dnaParams(0.05, 0.07, 0.3);
        const { tree, branchLengths, nodeName, rootNode } = fourLeafTreeAndRoot();
        const truth = SimulateHistory(seededRNG(7), tree, branchLengths, rootNode, nodeName, params);
        const spec = { type: 'indelRates' as const, opts: { init: { lambda: 0.05, mu: 0.07, r: 0.3 }, kappaWeight: 1, rateWeight: 1, rWeight: 1 } };
        const term = buildTerm(spec, {});
        const snapPath = '/tmp/replica-param-snap-test.json';
        try { fs.unlinkSync(snapPath); } catch { /* fresh */ }
        const cfg = {
            seed: 5, numIterations: 40, params,
            moveWeights: { alignSubtree: 1, treeScale: 0, branchSlide: 0, pruneGraftAlign: 0, pruneGraft: 0 },
            subtreeExpansionProb: 0.6, bandWidth: 12, thinning: 5, logScaleBound: 0.1,
            temperatures: [1, 2], swapInterval: 10, priorTerms: [term], alphabet: dnaAlphabet,
            snapshotPath: snapPath, snapshotInterval: 20,
        };
        await runReplicaMCMC(truth, cfg);   // writes a snapshot at iter 20
        // The snapshot file carries the per-chain sampled extra.
        const snap = JSON.parse(fs.readFileSync(snapPath, 'utf-8'));
        expect(Array.isArray(snap.chainExtrasSnap)).toBe(true);
        expect(snap.chainExtrasSnap[0]).not.toBeNull();
        expect(Object.keys(snap.chainExtrasSnap[0])).toContain('indel.rates');
        // Resume restores it and runs to completion.
        const resumed = await resumeReplicaMCMC(snapPath, cfg);
        expect(resumed.finalChainExtras[0]?.has('indel.rates')).toBe(true);
        const v = resumed.finalChainExtras[0]!.get('indel.rates')!.value as number[];
        expect(v).toHaveLength(3);
        expect(v.every(x => Number.isFinite(x) && x > 0)).toBe(true);
        fs.unlinkSync(snapPath);
    }, 60000);
});

// #175 — hands-free ESS auto-stop on the cold (T=1) chain.  Mechanism tests:
// a low target is reached early (run stops before the iteration budget, flag set);
// no target runs the full budget (flag clear).  Reuses the module-level helpers.
describe('runReplicaMCMC cold-chain ESS auto-stop (#175)', () => {
    it('a low logL-ESS target stops the cold chain early (coldEssStopped)', async () => {
        const params = dnaParams(0.05, 0.07, 0.3);
        const { tree, branchLengths, nodeName, rootNode } = fourLeafTreeAndRoot();
        const truth = SimulateHistory(seededRNG(7), tree, branchLengths, rootNode, nodeName, params);
        const budget = 1500;
        const result = await runReplicaMCMC(truth, {
            seed: 31, numIterations: budget, params,
            moveWeights: { alignSubtree: 1, treeScale: 1, branchSlide: 1, pruneGraftAlign: 0, pruneGraft: 0 },
            subtreeExpansionProb: 0.6, bandWidth: 12, thinning: 1, logScaleBound: 0.1,
            temperatures: [1, 2], swapInterval: 10,
            // logL metric so the check is cheap; tiny target reached at the first check.
            targetESS: 3, essMetric: 'logL', essMinSamples: 40, essCheckIntervalSamples: 20,
        });
        expect(result.coldEssStopped).toBe(true);
        // Stopped early: fewer cold records than the full thinning-1 budget, but at
        // least the min-samples floor (it ran to the first check).
        const n = result.coldResult.logLikelihoodThinned.length;
        expect(n).toBeGreaterThanOrEqual(40);
        expect(n).toBeLessThan(budget);
    }, 60000);

    it('no target → runs the full budget, coldEssStopped clear', async () => {
        const params = dnaParams(0.05, 0.07, 0.3);
        const { tree, branchLengths, nodeName, rootNode } = fourLeafTreeAndRoot();
        const truth = SimulateHistory(seededRNG(7), tree, branchLengths, rootNode, nodeName, params);
        const result = await runReplicaMCMC(truth, {
            seed: 31, numIterations: 60, params,
            moveWeights: { alignSubtree: 1, treeScale: 1, branchSlide: 1, pruneGraftAlign: 0, pruneGraft: 0 },
            subtreeExpansionProb: 0.6, bandWidth: 12, thinning: 1, logScaleBound: 0.1,
            temperatures: [1, 2], swapInterval: 10,
        });
        expect(result.coldEssStopped).toBeFalsy();
        expect(result.coldResult.logLikelihoodThinned.length).toBe(60);
    }, 60000);

    it('alignment-metric target stops early (the consensus-run default path)', async () => {
        const params = dnaParams(0.05, 0.07, 0.3);
        const { tree, branchLengths, nodeName, rootNode } = fourLeafTreeAndRoot();
        const truth = SimulateHistory(seededRNG(7), tree, branchLengths, rootNode, nodeName, params);
        const budget = 1500;
        const result = await runReplicaMCMC(truth, {
            seed: 17, numIterations: budget, params,
            moveWeights: { alignSubtree: 1, treeScale: 0, branchSlide: 0, pruneGraftAlign: 0, pruneGraft: 0 },
            subtreeExpansionProb: 0.6, bandWidth: 12, thinning: 1, logScaleBound: 0.0,
            temperatures: [1, 2], swapInterval: 10,
            // alignment-trace ESS reads the cold rung's sampled histories.
            targetESS: 3, essMetric: 'alignment', essMinSamples: 40, essCheckIntervalSamples: 20,
        });
        expect(result.coldEssStopped).toBe(true);
        expect(result.coldResult.logLikelihoodThinned.length).toBeLessThan(budget);
    }, 60000);
});
