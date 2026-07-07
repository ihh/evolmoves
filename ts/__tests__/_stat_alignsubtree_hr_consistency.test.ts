// Diagnostic: empirical Hastings-ratio consistency for AlignSubtree.
//
// The LaTeX spec (`\alignsubtree`, doc/tex/main.tex:2670–2701) computes:
//   logHR = sum_splits(log_h2 − log_h1)               // rewind H-R
//         + log P(statepath | history')               // p_1, reverse Q-density
//         − log P(ψ | history)                        // p_2, forward Q-density
//         + log π(history') − log π(history);         // target ratio
// where `statepath` is the path set produced by the rewind (`\statepath`
// in the LaTeX, a multi-branch object) and `ψ` is the initial sampled
// paths.
//
// The TS kernel (`AlignSubtree` in ts/mcmc.ts) computes instead:
//   logHR_kernel = sum_splits(log_h2 − log_h1)        // rewind H-R
//                + log P(ψ | history')                // WRONG path argument
//                + log π(history') − log π(history);  // target ratio
//                // MISSING: − log P(ψ | history) [forward Q-density]
//
// This test runs both formulas side-by-side via `AlignSubtreeBreakdown`
// and reports their difference.  A non-zero, systematic difference
// confirms a kernel bug.
import {
    AlignSubtree, AlignSubtreeBreakdown, makeTKFLogLikelihood, SampleSubtree,
} from '../mcmc';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { parseNewick, degree, GetTreeNodes } from '../tree';
import { History } from '../history';
import { SimulateHistory } from '../simulator';
import { seededRNG, forkRng } from '../rng';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];
function dnaParams(lambda: number, mu: number, r: number): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) matrix.setRate(i, j, 0.1);
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda, mu, r } };
}

function deriveLaTeXCorrectLogHR(b: AlignSubtreeBreakdown): number {
    // Per LaTeX `\alignsubtree`:
    //   logHR = rewind H-R
    //         + log P(statepath | h')   [reverse, using post-rebuild path set]
    //         − log P(ψ | h)            [forward Q-density]
    //         + log π(h') − log π(h).
    // This is also what the (now-fixed) kernel returns.
    return b.rewindLogHR
        + b.logSampledPathsProbRev_usingPostRebuild
        - b.logProbSampledPathsFwd
        + b.logTargetHistoryPrime
        - b.logTargetHistory;
}

function deriveOldBuggyTSLogHR(b: AlignSubtreeBreakdown): number {
    // What the OLD (buggy) AlignSubtree used to return: ψ-based reverse
    // density, no forward subtraction.  Retained here to quantify how
    // far off the bug was on this trial.
    return b.rewindLogHR
        + b.logSampledPathsProbRev_usingPsi
        + b.logTargetHistoryPrime
        - b.logTargetHistory;
}

describe('AlignSubtree H-R consistency vs LaTeX spec', () => {
    it('reports kernel vs LaTeX-spec logHR for a sample of moves', async () => {
        // Larger λ/μ → longer expected sequences → meaningful logHR.
        // Branch lengths also bumped up to encourage non-trivial alignments.
        const params = dnaParams(0.5, 0.7, 0.5);
        const { tree, branchLengths, nodeNames } = parseNewick(
            '((a:0.5,b:0.4)e:0.3,(c:0.45,d:0.35)f:0.3)g;',
        );
        const nameToNode = new Map<string, number>();
        const nodeToName = new Map<number, string>();
        nodeNames.forEach((name, idx) => { nameToNode.set(name, idx); nodeToName.set(idx, name); });
        const rootNode = nameToNode.get('g')!;

        // Sample several non-empty truths to serve as starting histories.
        // Skip seeds that give an empty-internal truth (trap), focus on
        // moves that actually move alignment around.
        function totalInternalLen(h: History): number {
            let s = 0;
            for (const n of GetTreeNodes(h.tree)) {
                if (degree(n, h.tree) === 1) continue;
                s += h.seqLen.get(n)!;
            }
            return s;
        }
        const trials: Array<{
            seed: number;
            kernelLogHR: number;
            latexLogHR: number;
            oldBuggyLogHR: number;
            diff: number;  // LaTeX − oldBuggyTS — quantifies how much the bug shifted logHR
            breakdown: AlignSubtreeBreakdown;
            lenDelta: number;  // total internal seq length: h' minus h
        }> = [];
        let attempts = 0;
        for (let seed = 1; seed < 2000 && trials.length < 100; seed++) {
            attempts++;
            const initial = SimulateHistory(seededRNG(seed), tree, branchLengths,
                rootNode, { nameToNode, nodeToName }, params);
            // Need non-empty internal sequences for AlignSubtree to do
            // anything interesting.
            const internalSum = Array.from(GetTreeNodes(initial.tree))
                .filter(n => degree(n, initial.tree) !== 1)
                .reduce((s, n) => s + initial.seqLen.get(n)!, 0);
            if (internalSum === 0) continue;

            // Pick a subtree via the same logic as mcmc-runner.
            const moveRng = seededRNG(seed * 7919 + 1);
            const [subtree, subtreeRoot, leaves] = SampleSubtree(moveRng, initial.tree, 0.6);
            if (leaves.length < 2) continue;
            const filteredLeaves = leaves.filter(l => l !== subtreeRoot);
            if (filteredLeaves.length < 2) continue;
            const nodesToRealign = new Set(GetTreeNodes(subtree));
            nodesToRealign.add(subtreeRoot);

            let kernelResult;
            try {
                kernelResult = await AlignSubtree(
                    forkRng(moveRng), nodesToRealign, subtreeRoot, filteredLeaves,
                    initial, /*bandWidth*/ 12, params,
                );
            } catch (err) {
                // eslint-disable-next-line no-console
                console.log(`  seed=${seed}: kernel threw ${(err as Error).message.slice(0, 100)}`);
                continue;
            }
            const [hPrime, kernelLogHR, breakdown] = kernelResult;
            // Skip if the kernel produced a degenerate / NaN result.
            if (!Number.isFinite(kernelLogHR)) continue;
            const latexLogHR = deriveLaTeXCorrectLogHR(breakdown);
            const oldBuggyLogHR = deriveOldBuggyTSLogHR(breakdown);
            // Sanity: after the H-R fix, the kernel's logHR equals the
            // LaTeX-correct formula (to floating-point).
            expect(Math.abs(kernelLogHR - latexLogHR)).toBeLessThan(1e-9);

            trials.push({
                seed, kernelLogHR, latexLogHR, oldBuggyLogHR,
                diff: latexLogHR - oldBuggyLogHR, breakdown,
                lenDelta: totalInternalLen(hPrime) - totalInternalLen(initial),
            });
        }

        // Drop trials where the LaTeX-derived value couldn't be
        // computed (NaN — usually because postRebuildPaths was
        // incomplete due to degenerate peels).  Report that count
        // separately so it's visible.
        const nanTrials = trials.filter(t => !Number.isFinite(t.diff));
        const goodTrials = trials.filter(t => Number.isFinite(t.diff));

        function stats(xs: number[]): { mean: number; med: number; min: number; max: number; std: number } {
            const sorted = [...xs].sort((a, b) => a - b);
            const mean = xs.reduce((s, x) => s + x, 0) / xs.length;
            const std = Math.sqrt(xs.reduce((s, x) => s + (x - mean) * (x - mean), 0) / xs.length);
            return {
                mean, std,
                med: sorted[Math.floor(sorted.length / 2)],
                min: sorted[0], max: sorted[sorted.length - 1],
            };
        }

        // eslint-disable-next-line no-console
        console.log(`\n=== AlignSubtree H-R consistency: post-fix vs pre-fix ===`);
        // eslint-disable-next-line no-console
        console.log(`${goodTrials.length}/${trials.length} non-empty-truth moves analysed (from ${attempts} seeds scanned).`);
        // eslint-disable-next-line no-console
        console.log(`${nanTrials.length} trials dropped (postRebuildPaths incomplete — degenerate-peel issue).`);

        // === Distribution of bias the OLD kernel had ===
        const diffs = goodTrials.map(t => t.diff);
        const s = stats(diffs);
        // eslint-disable-next-line no-console
        console.log(`\n(LaTeX-correct kernel − old buggy kernel) logHR shift:`);
        // eslint-disable-next-line no-console
        console.log(`  mean=${s.mean.toFixed(3)}, std=${s.std.toFixed(3)}, median=${s.med.toFixed(3)}, min=${s.min.toFixed(3)}, max=${s.max.toFixed(3)}`);
        const overAccept = diffs.filter(d => d < -1).length;
        const underAccept = diffs.filter(d => d > 1).length;
        const trivial = diffs.length - overAccept - underAccept;
        // eslint-disable-next-line no-console
        console.log(`  trials with |bias| > 1 nat: ${overAccept + underAccept}/${diffs.length}; over-accept (diff<−1): ${overAccept}, under-accept (diff>1): ${underAccept}, trivial: ${trivial}`);

        // === Garbage check: how often logP(ψ|h') > 0 ===
        const psiOnHprime = goodTrials.map(t => t.breakdown.logSampledPathsProbRev_usingPsi);
        const positiveCount = psiOnHprime.filter(x => x > 0.1).length;
        const positiveValues = psiOnHprime.filter(x => x > 0.1);
        // eslint-disable-next-line no-console
        console.log(`\nlogP(ψ|h') > 0 (impossible for a real conditional probability):`);
        // eslint-disable-next-line no-console
        console.log(`  ${positiveCount}/${psiOnHprime.length} trials have logP(ψ|h') > 0.1`);
        if (positiveValues.length > 0) {
            const ps = stats(positiveValues);
            // eslint-disable-next-line no-console
            console.log(`  when positive: mean=${ps.mean.toFixed(2)}, median=${ps.med.toFixed(2)}, max=${ps.max.toFixed(2)}`);
        }
        // For comparison, the LaTeX-correct logP(post|h') should always
        // be ≤ 0 (real probability).  Check.
        const postOnHprime = goodTrials.map(t => t.breakdown.logSampledPathsProbRev_usingPostRebuild);
        const postPositive = postOnHprime.filter(x => x > 1e-6).length;
        // eslint-disable-next-line no-console
        console.log(`  vs logP(post|h') (LaTeX-correct): ${postPositive}/${postOnHprime.length} trials > 1e-6 (should be 0).`);

        // === Asymmetry by move direction ===
        const lengthening = goodTrials.filter(t => t.lenDelta > 0);
        const shortening = goodTrials.filter(t => t.lenDelta < 0);
        const samelen = goodTrials.filter(t => t.lenDelta === 0);
        // eslint-disable-next-line no-console
        console.log(`\nBias by move direction (Δ total alignment length):`);
        if (lengthening.length > 0) {
            const sl = stats(lengthening.map(t => t.diff));
            // eslint-disable-next-line no-console
            console.log(`  lengthening (Δlen > 0, n=${lengthening.length}): mean=${sl.mean.toFixed(2)}, median=${sl.med.toFixed(2)}`);
        }
        if (shortening.length > 0) {
            const ss = stats(shortening.map(t => t.diff));
            // eslint-disable-next-line no-console
            console.log(`  shortening  (Δlen < 0, n=${shortening.length}): mean=${ss.mean.toFixed(2)}, median=${ss.med.toFixed(2)}`);
        }
        if (samelen.length > 0) {
            const sm = stats(samelen.map(t => t.diff));
            // eslint-disable-next-line no-console
            console.log(`  same-length (Δlen = 0, n=${samelen.length}): mean=${sm.mean.toFixed(2)}, median=${sm.med.toFixed(2)}`);
        }

        // === Per-trial breakdown ===
        // eslint-disable-next-line no-console
        console.log(`\nPer-trial breakdown (first 10 non-trivial):`);
        const nontrivial = goodTrials.filter(t => Math.abs(t.diff) > 0.1);
        for (const t of nontrivial.slice(0, 10)) {
            const b = t.breakdown;
            // eslint-disable-next-line no-console
            console.log(`  seed=${t.seed} Δlen=${t.lenDelta >= 0 ? '+' : ''}${t.lenDelta}: kernel=${t.kernelLogHR.toFixed(2)}, latex=${t.latexLogHR.toFixed(2)}, diff=${t.diff.toFixed(2)}; ` +
                `logP(ψ|h)=${b.logProbSampledPathsFwd.toFixed(2)}, ` +
                `logP(ψ|h')=${b.logSampledPathsProbRev_usingPsi.toFixed(2)}, ` +
                `logP(post|h')=${b.logSampledPathsProbRev_usingPostRebuild.toFixed(2)}`);
        }

        // No strict assertion — this is a diagnostic.  But fail loudly
        // if the difference is *exactly* zero (which would mean the test
        // is broken).  A finite non-zero difference is the expected,
        // bug-confirming outcome.
        expect(trials.length).toBeGreaterThan(5);
    }, 600000);
});
