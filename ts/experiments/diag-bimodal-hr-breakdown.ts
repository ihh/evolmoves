/**
 * Diagnostic: drill into the bimodal-fixture AlignSubtree bias by
 * inspecting H-R components per (source_mode, target_mode) pair.
 *
 * Hypothesis from the bimodal-fixture run: chain over-samples
 * "split-per-leaf" alignments (exact mass 0.017 each) at the expense
 * of "fully-aligned" modes (exact mass 0.355 each).  TV = 0.565,
 * stable from iter 60k.  Mode-1/Mode-2 symmetry preserved.
 *
 * The chain has converged to a wrong stationary, so DB must be
 * violated at some (s, s') pair.  This driver uses the new `onProposal`
 * callback to log, for each proposed move:
 *   - source state key (= multiLeafMatchKey of current MSA),
 *   - proposed state key (= multiLeafMatchKey of h_prime's MSA),
 *   - H-R components from AlignSubtreeBreakdown:
 *       logProbSampledPathsFwd  (forward Q on SamplePaths step)
 *       rewindLogHR             (rewind proposal Q-ratio)
 *       logSampledPathsProbRev_usingPostRebuild (reverse Q)
 *       logTargetHistory        (log π(h))
 *       logTargetHistoryPrime   (log π(h'))
 *   - whether accepted.
 *
 * Aggregation: per (source_bucket, target_bucket) pair, compute:
 *   - N_proposed:    count of times this proposal was made.
 *   - N_accepted:    count of accepted moves of this kind.
 *   - mean of each H-R component (used as a "what the sampler claims"
 *     for that direction).
 *
 * Buckets are coarsened to the top-N cells of the exact posterior +
 * "other" so output is interpretable.  For each pair we can then check:
 *   - Does empirical N_proposed(s → s') match sampler's claim of Q?
 *     (Need to invert: empirical Q = N_proposed(s → s') / N_visits(s).
 *     Sampler-claimed Q is implicit in logSampledPathsProbRev_usingPostRebuild
 *     vs logProbSampledPathsFwd — but those are SAMPLES of Q from the
 *     particular state path, not the marginal-over-paths Q the chain
 *     is using.)
 *   - Does acceptance rate match `min(1, exp(logHR))` averaged over the
 *     pair's proposals?
 *   - Does target-likelihood ratio π(s')/π(s) match the exact-posterior
 *     ratio (cross-check against boss-baked log_p values)?
 *
 * The user-facing question: what's the asymmetry between
 * matched-mode → split-mode and split-mode → matched-mode that lets
 * the chain settle on a wrong stationary?
 *
 * Emits JSON on stdout: `---DIAG-RESULT--- {...}`.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { runMCMC, MoveType } from '../mcmc-runner';
import { tokensToMultiLeafPartialOrder, multiLeafMatchKey, TreeShape } from '../../experiments/oracle/boss-dp';

const FIXTURE_ROOT = path.join(process.cwd(), 'experiments', 'oracle', 'fixtures', 'cases');

const ABC_TREE_SHAPE: TreeShape = {
    kind: 'pair',
    left: { kind: 'pair', left: { kind: 'leaf', leaf: 0 }, right: { kind: 'leaf', leaf: 1 } },
    right: { kind: 'leaf', leaf: 2 },
};

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) {
        if (i !== j) Q.setRate(i, j, 1 / k);
    }
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function logSumExp(xs: number[]): number {
    const finite = xs.filter(x => Number.isFinite(x));
    if (finite.length === 0) return -Infinity;
    const m = Math.max(...finite);
    return m + Math.log(finite.reduce((s, x) => s + Math.exp(x - m), 0));
}

function historyToKey(h: History, leafMap: Map<string, number>): string {
    const msa = BuildMSA(h);
    const cursor = new Array(leafMap.size).fill(0);
    const matches: { leaves: number[]; positions: number[] }[] = [];
    for (const col of msa) {
        const subset: number[] = [];
        for (const [name, idx] of leafMap.entries()) {
            const node = h.nodeName.nameToNode.get(name);
            if (node === undefined) continue;
            if (col.has(node)) subset.push(idx);
        }
        subset.sort((a, b) => a - b);
        if (subset.length >= 2) {
            matches.push({ leaves: subset, positions: subset.map(d => cursor[d]) });
        }
        for (const d of subset) cursor[d] += 1;
    }
    return multiLeafMatchKey(matches);
}

interface BreakdownLike {
    logProbSampledPathsFwd: number;
    rewindLogHR: number;
    logSampledPathsProbRev_usingPostRebuild: number;
    logSampledPathsProbRev_usingPsi: number;
    logTargetHistory: number;
    logTargetHistoryPrime: number;
}

interface PairAgg {
    nProposed: number;
    nAccepted: number;
    // Component running sums (for means).
    sumLogQfwd: number;
    sumRewindHR: number;
    sumLogQrev: number;
    sumLogTarget: number;
    sumLogTargetPrime: number;
    sumLogHRtotal: number;  // recomputed: rewind + revPost - fwd + target_prime - target
}

function newPairAgg(): PairAgg {
    return { nProposed: 0, nAccepted: 0,
             sumLogQfwd: 0, sumRewindHR: 0, sumLogQrev: 0,
             sumLogTarget: 0, sumLogTargetPrime: 0, sumLogHRtotal: 0 };
}

async function main() {
    const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '50000', 10);
    const BURN_IN = parseInt(process.env.STAT_BURN_IN ?? '2000', 10);
    const SEED = parseInt(process.env.STAT_SEED ?? '20260524', 10);
    const TOP_BUCKETS = parseInt(process.env.STAT_TOP_BUCKETS ?? '5', 10);
    const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';

    const cTarget = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(cTarget.params['insRate'], cTarget.params['delRate'], cTarget.params['r'], alphabet);

    // Exact posterior, for bucketing.
    const refBuckets = new Map<string, number[]>();
    for (const entry of cTarget.per_alignment) {
        const matches = tokensToMultiLeafPartialOrder(entry.alignment, ABC_TREE_SHAPE);
        const key = multiLeafMatchKey(matches);
        if (!refBuckets.has(key)) refBuckets.set(key, []);
        refBuckets.get(key)!.push(entry.log_p);
    }
    const logZTarget = cTarget.log_z_exact ?? cTarget.log_z;
    const targetRef = new Map<string, number>();
    for (const [k, lps] of refBuckets) {
        targetRef.set(k, Math.exp(logSumExp(lps) - logZTarget));
    }
    const topRef = [...targetRef.entries()].sort((a, b) => b[1] - a[1]).slice(0, TOP_BUCKETS);
    const bucketKeys = new Map<string, string>();
    for (let i = 0; i < topRef.length; i++) bucketKeys.set(topRef[i][0], `M${i+1}`);
    const bucketOf = (key: string): string => bucketKeys.get(key) ?? 'OTHER';

    process.stderr.write(`Bimodal H-R drill-down: ${NUM_ITER} iter, top-${TOP_BUCKETS} buckets + OTHER\n`);
    process.stderr.write(`Buckets:\n`);
    for (let i = 0; i < topRef.length; i++) {
        process.stderr.write(`  M${i+1}: exact=${topRef[i][1].toFixed(4)}  key=${topRef[i][0].slice(0, 50)}\n`);
    }

    // Initial history.
    const L = Math.max(cTarget.seq_A.length, cTarget.seq_B.length, cTarget.seq_C.length);
    const padA = cTarget.seq_A + '-'.repeat(L - cTarget.seq_A.length);
    const padB = cTarget.seq_B + '-'.repeat(L - cTarget.seq_B.length);
    const padC = cTarget.seq_C + '-'.repeat(L - cTarget.seq_C.length);
    const newick = `((A:${cTarget.params['t[A]']},B:${cTarget.params['t[B]']})P:${cTarget.params['t[P]']},C:${cTarget.params['t[C]']})R;`;
    const h0 = parseTreeAndMSA(newick, new Map([
        ['A', padA], ['B', padB], ['C', padC],
        ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet).history;
    const leafMap = new Map([['A', 0], ['B', 1], ['C', 2]]);

    // Per-pair aggregator: (sourceBucket, targetBucket) → stats.
    const pairAggs = new Map<string, PairAgg>();
    const visitCounts = new Map<string, number>();  // sourceBucket → count

    const onProposal = (
        h_pre: History, h_proposed: History,
        iter: number, moveType: MoveType, accepted: boolean, breakdown: unknown,
    ) => {
        if (iter < BURN_IN) return;
        if (moveType !== 'alignSubtree') return;
        if (breakdown === undefined) return;
        const b = breakdown as BreakdownLike;
        const srcKey = historyToKey(h_pre, leafMap);
        const tgtKey = historyToKey(h_proposed, leafMap);
        const srcBucket = bucketOf(srcKey);
        const tgtBucket = bucketOf(tgtKey);
        visitCounts.set(srcBucket, (visitCounts.get(srcBucket) ?? 0) + 1);
        const pairKey = `${srcBucket}->${tgtBucket}`;
        let agg = pairAggs.get(pairKey);
        if (!agg) { agg = newPairAgg(); pairAggs.set(pairKey, agg); }
        agg.nProposed++;
        if (accepted) agg.nAccepted++;
        agg.sumLogQfwd += b.logProbSampledPathsFwd;
        agg.sumRewindHR += b.rewindLogHR;
        agg.sumLogQrev += b.logSampledPathsProbRev_usingPostRebuild;
        agg.sumLogTarget += b.logTargetHistory;
        agg.sumLogTargetPrime += b.logTargetHistoryPrime;
        agg.sumLogHRtotal += b.rewindLogHR + b.logSampledPathsProbRev_usingPostRebuild
                          - b.logProbSampledPathsFwd
                          + b.logTargetHistoryPrime - b.logTargetHistory;
    };

    await runMCMC(h0, {
        seed: SEED,
        numIterations: NUM_ITER,
        params,
        moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
        subtreeExpansionProb: 0.6,
        bandWidth: Infinity,
        thinning: 1,
        burnIn: 0,
        logScaleBound: 0.5,
        onProposal,
        skipSampledHistoriesStorage: true,
    });

    // Explicit per-pair breakdown.  Each transition has these named
    // quantities from the LaTeX `\alignsubtree` formula; we average
    // them over the proposed-this-pair sample.
    //
    //   log π(h)           — source target log-likelihood
    //   log π(h')          — target target log-likelihood
    //   log Q_fwd(ψ | h)   — source-side SamplePaths Q (forward)
    //   log Q_rev(ψ̃ | h')  — target-side SamplePaths Q (reverse, post-rebuild paths)
    //   logRewind(h→h')    — proposal-density product across rewind splits
    //   logHR_total        — sum of the above with H-R sign convention
    //
    // For DB to give the boss-exact marginal, we'd need
    //   mean[logHR_total(s→s')] − mean[logHR_total(s'→s)]
    //     == 2 · log(π_boss(s')/π_boss(s))
    // Equivalently:
    //   mean[logπ(h')] − mean[logπ(h)]   (chain's target ratio for this pair)
    //     "should be" log(π_boss(s')/π_boss(s))
    // (modulo bucket-cardinality / ancestral-multiplicity effects).
    process.stderr.write(`\nPair aggregates (mean over N_proposed per pair):\n`);
    process.stderr.write(`  pair             N_prop  N_acc  accept    logπ(h)  logπ(h')    Δlogπ   logQ_fwd  logQ_rev  logRewind   logHR_total  log(π_boss')/π_boss\n`);
    const pairs = [...pairAggs.entries()].sort((a, b) => b[1].nProposed - a[1].nProposed);
    const results: Array<Record<string, unknown>> = [];
    for (const [pairKey, agg] of pairs) {
        const acceptRate = agg.nProposed === 0 ? 0 : agg.nAccepted / agg.nProposed;
        const n = agg.nProposed;
        const mLogQfwd = n === 0 ? 0 : agg.sumLogQfwd / n;
        const mRewind = n === 0 ? 0 : agg.sumRewindHR / n;
        const mLogQrev = n === 0 ? 0 : agg.sumLogQrev / n;
        const mLogTarget = n === 0 ? 0 : agg.sumLogTarget / n;
        const mLogTargetPrime = n === 0 ? 0 : agg.sumLogTargetPrime / n;
        const meanLogHR = n === 0 ? 0 : agg.sumLogHRtotal / n;
        const dLogTarget = mLogTargetPrime - mLogTarget;
        // Boss-exact bucket ratio for src→tgt (if both buckets are M*-named):
        const [srcB, tgtB] = pairKey.split('->');
        let logBossRatio = NaN;
        if (srcB.startsWith('M') && tgtB.startsWith('M')) {
            const srcExact = topRef[parseInt(srcB.substring(1)) - 1]?.[1];
            const tgtExact = topRef[parseInt(tgtB.substring(1)) - 1]?.[1];
            if (srcExact !== undefined && tgtExact !== undefined && srcExact > 0)
                logBossRatio = Math.log(tgtExact / srcExact);
        }
        process.stderr.write(
            `  ${pairKey.padEnd(15)}` +
            ` ${String(n).padStart(6)}` +
            ` ${String(agg.nAccepted).padStart(6)}` +
            ` ${acceptRate.toFixed(3).padStart(8)}` +
            ` ${mLogTarget.toFixed(3).padStart(10)}` +
            ` ${mLogTargetPrime.toFixed(3).padStart(10)}` +
            ` ${dLogTarget.toFixed(3).padStart(8)}` +
            ` ${mLogQfwd.toFixed(3).padStart(10)}` +
            ` ${mLogQrev.toFixed(3).padStart(10)}` +
            ` ${mRewind.toFixed(3).padStart(10)}` +
            ` ${meanLogHR.toFixed(3).padStart(12)}` +
            ` ${Number.isFinite(logBossRatio) ? logBossRatio.toFixed(3) : '   -   '}\n`
        );
        results.push({
            pair: pairKey,
            nProposed: n,
            nAccepted: agg.nAccepted,
            acceptRate,
            meanLogTarget: mLogTarget,
            meanLogTargetPrime: mLogTargetPrime,
            meanDeltaLogTarget: dLogTarget,
            meanLogQfwd: mLogQfwd,
            meanLogQrev: mLogQrev,
            meanRewindLogHR: mRewind,
            meanLogHRtotal: meanLogHR,
            logBossRatio: Number.isFinite(logBossRatio) ? logBossRatio : null,
            chainTargetVsBossRatioGap: Number.isFinite(logBossRatio) ? dLogTarget - logBossRatio : null,
        });
    }

    // Empirical proposal rates per source.
    process.stderr.write(`\nPer-source proposal distributions:\n`);
    const sources = [...new Set(pairs.map(([k]) => k.split('->')[0]))];
    for (const src of sources) {
        const total = visitCounts.get(src) ?? 0;
        if (total === 0) continue;
        process.stderr.write(`  ${src} (n=${total}):  `);
        const fromSrc = pairs.filter(([k]) => k.startsWith(src + '->'));
        const parts = fromSrc.map(([k, agg]) => `${k.split('->')[1]}=${(agg.nProposed/total).toFixed(3)}`).join('  ');
        process.stderr.write(`${parts}\n`);
    }

    // Exact-posterior ratios (target ratio expected from boss):
    process.stderr.write(`\nExact-posterior ratios (for reference):\n`);
    for (let i = 0; i < topRef.length; i++) {
        for (let j = i + 1; j < topRef.length; j++) {
            const ri = topRef[i][1], rj = topRef[j][1];
            process.stderr.write(`  M${i+1}/M${j+1} = ${(ri/rj).toFixed(4)}  log = ${Math.log(ri/rj).toFixed(4)}\n`);
        }
    }

    const result = {
        numIter: NUM_ITER,
        burnIn: BURN_IN,
        seed: SEED,
        buckets: Object.fromEntries(topRef.map(([k, v], i) => [`M${i+1}`, { exact: v, key: k }])),
        pairAggs: results,
        sourceVisits: Object.fromEntries(visitCounts),
    };
    process.stdout.write('---DIAG-RESULT--- ' + JSON.stringify(result) + '\n');
}

await main();
