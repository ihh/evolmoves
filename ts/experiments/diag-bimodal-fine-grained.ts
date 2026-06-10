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

/** Fully-specified history key: serializes the fields makeTKFLogLikelihood
 *  actually reads — `pairwise` (per branch), `seqs` (per node), `seqLen` (per
 *  node).  Tree topology and branchLength are constant in AS-only chains, so
 *  omitted.  Verified injective vs logπ in `diag-check-key-uniqueness.ts`.
 *
 *  Note: a key based on `BuildMSA()` column serialization is NOT injective —
 *  distinct histories with different logπ can collide on the same MSA.  See
 *  doc/mcmc-diagnostic-protocol.md Phase 1a. */
function fullHistoryKey(h: History): string {
    const nodes = [...h.nodeName.nodeToName.keys()].sort((a, b) => a - b);
    const parts: string[] = [];
    const treeBranches = [...h.tree].sort();
    const pwKeys: string[] = [];
    for (const bk of treeBranches) {
        const [a, b] = bk.split(',').map(Number);
        const pw = h.pairwise.get(a, b);
        if (!pw) continue;
        const pairs = pw.getPairs();
        pwKeys.push(`${bk}:${pairs.map(p => `${p[0]}-${p[1]}`).join(';')}`);
    }
    parts.push('PW=' + pwKeys.join('|'));
    const seqEntries: string[] = [];
    for (const n of nodes) {
        const s = h.seqs.get(n);
        seqEntries.push(`${n}=${s ?? '?'}`);
    }
    parts.push('SEQS=' + seqEntries.join(','));
    const lenEntries: string[] = [];
    for (const n of nodes) {
        const l = h.seqLen.get(n);
        lenEntries.push(`${n}=${l ?? '?'}`);
    }
    parts.push('LENS=' + lenEntries.join(','));
    return parts.join('||');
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

    // FINE-GRAINED: per-(fullHistoryKey src → fullHistoryKey tgt) aggregates.
    const fineAggs = new Map<string, { srcKey: string; tgtKey: string; srcBucket: string; tgtBucket: string; nProposed: number; nAccepted: number; sumLogHR: number; sumAlphaPred: number; sumLogRewind: number; sumLogSPfwd: number; sumLogSPrev: number; sumLogTarget: number; sumLogTargetPrime: number; }>();
    const fineVisits = new Map<string, { bucket: string; count: number; logPi: number }>();  // srcFullKey → count, bucket, logπ

    const onProposal = (
        h_pre: History, h_proposed: History,
        iter: number, moveType: MoveType, accepted: boolean, breakdown: unknown,
    ) => {
        if (iter < BURN_IN) return;
        if (moveType !== 'alignSubtree') return;
        if (breakdown === undefined) return;
        const b = breakdown as BreakdownLike;
        const srcFullKey = fullHistoryKey(h_pre);
        const tgtFullKey = fullHistoryKey(h_proposed);
        const srcMatchKey = historyToKey(h_pre, leafMap);
        const tgtMatchKey = historyToKey(h_proposed, leafMap);
        const srcBucket = bucketOf(srcMatchKey);
        const tgtBucket = bucketOf(tgtMatchKey);

        const cur = fineVisits.get(srcFullKey);
        if (!cur) fineVisits.set(srcFullKey, { bucket: srcBucket, count: 1, logPi: b.logTargetHistory });
        else cur.count++;
        // Also record logπ for the TARGET history (different histories appear as both src and tgt over the chain).
        const cur2 = fineVisits.get(tgtFullKey);
        if (!cur2) fineVisits.set(tgtFullKey, { bucket: tgtBucket, count: 0, logPi: b.logTargetHistoryPrime });

        const pairKey = `${srcFullKey}->${tgtFullKey}`;
        let agg = fineAggs.get(pairKey);
        if (!agg) { agg = { srcKey: srcFullKey, tgtKey: tgtFullKey, srcBucket, tgtBucket, nProposed: 0, nAccepted: 0, sumLogHR: 0, sumAlphaPred: 0, sumLogRewind: 0, sumLogSPfwd: 0, sumLogSPrev: 0, sumLogTarget: 0, sumLogTargetPrime: 0 }; fineAggs.set(pairKey, agg); }
        agg.nProposed++;
        if (accepted) agg.nAccepted++;
        const logHR = b.rewindLogHR + b.logSampledPathsProbRev_usingPostRebuild - b.logProbSampledPathsFwd + b.logTargetHistoryPrime - b.logTargetHistory;
        agg.sumLogHR += logHR;
        agg.sumAlphaPred += Math.min(1, Math.exp(logHR));
        agg.sumLogRewind += b.rewindLogHR;
        agg.sumLogSPfwd += b.logProbSampledPathsFwd;
        agg.sumLogSPrev += b.logSampledPathsProbRev_usingPostRebuild;
        agg.sumLogTarget += b.logTargetHistory;
        agg.sumLogTargetPrime += b.logTargetHistoryPrime;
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

    // === Fine-grained DB asymmetry analysis ===
    // For each unordered pair {h, h'}, compute:
    //   N_acc(h → h'), N_acc(h' → h)
    //   asymmetry: Δ = N_acc(h→h') − N_acc(h'→h)
    //   z = Δ / sqrt(Δsum)  (variance under DB = N_total / 2 for each direction)
    //
    // DB holds at fine level iff E[N_acc(h→h')] = E[N_acc(h'→h)] for ALL pairs.

    // First report per-source visit distribution (fine-grained) with logπ.
    process.stderr.write(`\nTop visited individual histories (with bucket + logπ):\n`);
    const topVisits = [...fineVisits.entries()].sort((a, b) => b[1].count - a[1].count).slice(0, 30);
    process.stderr.write(`  bucket   visits   logπ        fullHistoryKey\n`);
    for (const [k, info] of topVisits) {
        process.stderr.write(`  ${info.bucket.padEnd(7)}  ${String(info.count).padStart(6)}   ${info.logPi.toFixed(3).padStart(8)}   ${k.slice(0, 80)}\n`);
    }

    // Within-bucket logπ comparison: for each bucket, list ALL distinct histories
    // and their (visits, logπ).  If chain target gives them equal logπ, visits
    // should be equal; if logπ varies, visits should be proportional to exp(logπ).
    process.stderr.write(`\nPer-bucket history breakdown (top 8 per bucket by visits):\n`);
    const byBucket = new Map<string, Array<{ key: string; count: number; logPi: number }>>();
    for (const [k, info] of fineVisits) {
        if (info.count === 0) continue;
        if (!byBucket.has(info.bucket)) byBucket.set(info.bucket, []);
        byBucket.get(info.bucket)!.push({ key: k, count: info.count, logPi: info.logPi });
    }
    for (const [bucket, hists] of byBucket) {
        hists.sort((a, b) => b.count - a.count);
        const sum = hists.reduce((s, h) => s + h.count, 0);
        process.stderr.write(`  ${bucket}  (${hists.length} histories, ${sum} total visits):\n`);
        for (const h of hists.slice(0, 8)) {
            const expectedFromLogPi = Math.exp(h.logPi);
            process.stderr.write(`    visits=${String(h.count).padStart(6)}  logπ=${h.logPi.toFixed(3).padStart(8)}  visit/exp(logπ)=${(h.count / expectedFromLogPi / 1e7).toFixed(3)}e7  ${h.key.slice(0, 60)}\n`);
        }
        if (hists.length > 8) process.stderr.write(`    ... ${hists.length - 8} more\n`);
        // Within-bucket: if all logπ equal, visits should match; report variance.
        if (hists.length >= 2) {
            const logPis = hists.map(h => h.logPi);
            const minLP = Math.min(...logPis), maxLP = Math.max(...logPis);
            const ranges = hists.filter(h => h.count >= 50).map(h => h.logPi);
            const rangeMin = ranges.length ? Math.min(...ranges) : NaN;
            const rangeMax = ranges.length ? Math.max(...ranges) : NaN;
            process.stderr.write(`    bucket logπ range: [${minLP.toFixed(3)}, ${maxLP.toFixed(3)}]   (top-visit range: [${rangeMin.toFixed(3)}, ${rangeMax.toFixed(3)}])\n`);
        }
    }

    // For each unordered pair, compute fine asymmetry.
    const pairKeys = new Map<string, { srcKey: string; tgtKey: string; srcBucket: string; tgtBucket: string; nAccFwd: number; nAccRev: number; nPropFwd: number; nPropRev: number; }>();
    for (const [pairKey, agg] of fineAggs.entries()) {
        const unorderedKey = agg.srcKey < agg.tgtKey
            ? `${agg.srcKey}<>${agg.tgtKey}`
            : `${agg.tgtKey}<>${agg.srcKey}`;
        let entry = pairKeys.get(unorderedKey);
        if (!entry) {
            const [a, b] = agg.srcKey < agg.tgtKey
                ? [agg.srcKey, agg.tgtKey]
                : [agg.tgtKey, agg.srcKey];
            const [ba, bb] = agg.srcKey < agg.tgtKey
                ? [agg.srcBucket, agg.tgtBucket]
                : [agg.tgtBucket, agg.srcBucket];
            entry = { srcKey: a, tgtKey: b, srcBucket: ba, tgtBucket: bb, nAccFwd: 0, nAccRev: 0, nPropFwd: 0, nPropRev: 0 };
            pairKeys.set(unorderedKey, entry);
        }
        if (agg.srcKey === entry.srcKey) {
            entry.nAccFwd += agg.nAccepted;
            entry.nPropFwd += agg.nProposed;
        } else {
            entry.nAccRev += agg.nAccepted;
            entry.nPropRev += agg.nProposed;
        }
    }

    // Sort by asymmetry magnitude (filtered: both directions visited and total >= 30).
    const asymPairs = [...pairKeys.entries()]
        .filter(([, e]) => e.nAccFwd + e.nAccRev >= 30 && e.srcKey !== e.tgtKey)
        .map(([k, e]) => {
            const delta = e.nAccFwd - e.nAccRev;
            const total = e.nAccFwd + e.nAccRev;
            const z = total === 0 ? 0 : delta / Math.sqrt(total);
            return { k, e, delta, total, z };
        })
        .sort((a, b) => Math.abs(b.z) - Math.abs(a.z));

    // === Drilldown: specific high-bias pair ===
    // Find each top-visit history's TRANSITIONS to the highest-bias minor in its bucket.
    // For each high-bias minor M, find all sources that transition TO it, and report:
    //   N_prop, N_acc, mean logHR, mean αPred, αEmp, ratio
    process.stderr.write(`\nHigh-bias-target drilldown:\n`);
    // First identify high-bias targets (visit/exp(logπ) >> dominant in bucket).
    const dominantBucketRatio = new Map<string, number>();
    for (const [, info] of fineVisits) {
        const ratio = info.count / Math.exp(info.logPi);
        const cur = dominantBucketRatio.get(info.bucket);
        if (cur === undefined || ratio < cur) dominantBucketRatio.set(info.bucket, ratio);
    }
    const highBiasTargets: Array<{ key: string; bucket: string; logPi: number; count: number; bias: number }> = [];
    for (const [k, info] of fineVisits) {
        const ratio = info.count / Math.exp(info.logPi);
        const dominant = dominantBucketRatio.get(info.bucket) ?? ratio;
        const bias = ratio / dominant;
        if (bias > 3 && info.count >= 5) {
            highBiasTargets.push({ key: k, bucket: info.bucket, logPi: info.logPi, count: info.count, bias });
        }
    }
    highBiasTargets.sort((a, b) => b.bias - a.bias);
    process.stderr.write(`  ${highBiasTargets.length} high-bias targets (visit/exp(logπ) > 3× bucket dominant)\n`);

    for (const tgt of highBiasTargets.slice(0, 5)) {
        process.stderr.write(`\n  === Target: bucket=${tgt.bucket}, count=${tgt.count}, logπ=${tgt.logPi.toFixed(3)}, bias=${tgt.bias.toFixed(2)}× ===\n`);
        process.stderr.write(`     key: ${tgt.key.slice(0, 80)}\n`);
        // List incoming transitions to tgt.
        const incoming: Array<{ srcKey: string; bucket: string; nProp: number; nAcc: number; meanLogHR: number; meanAlphaPred: number; alphaEmp: number; nVisits_src: number; logPi_src: number }> = [];
        for (const [, agg] of fineAggs) {
            if (agg.tgtKey !== tgt.key) continue;
            if (agg.nProposed < 3) continue;
            const srcInfo = fineVisits.get(agg.srcKey);
            incoming.push({
                srcKey: agg.srcKey, bucket: agg.srcBucket, nProp: agg.nProposed, nAcc: agg.nAccepted,
                meanLogHR: agg.sumLogHR / agg.nProposed, meanAlphaPred: agg.sumAlphaPred / agg.nProposed,
                alphaEmp: agg.nAccepted / agg.nProposed,
                nVisits_src: srcInfo?.count ?? 0, logPi_src: srcInfo?.logPi ?? 0,
            });
        }
        incoming.sort((a, b) => b.nAcc - a.nAcc);
        process.stderr.write(`     Incoming (top by N_acc):\n`);
        process.stderr.write(`       src_bucket  N_prop  N_acc  α_emp  α_pred  emp/pred  meanLogHR  src_logπ  src_visits  src_key\n`);
        for (const i of incoming.slice(0, 5)) {
            const ratio = i.alphaEmp / Math.max(i.meanAlphaPred, 1e-12);
            process.stderr.write(
                `       ${i.bucket.padEnd(7)}  ${String(i.nProp).padStart(6)}  ${String(i.nAcc).padStart(5)}  ${i.alphaEmp.toFixed(3)}  ${i.meanAlphaPred.toFixed(3)}  ${ratio.toFixed(2).padStart(8)}  ${i.meanLogHR.toFixed(3).padStart(9)}  ${i.logPi_src.toFixed(2).padStart(8)}  ${String(i.nVisits_src).padStart(8)}  ${i.srcKey.slice(0, 50)}\n`
            );
        }
        // Also list OUTGOING transitions from tgt (treating tgt as src).
        const outgoing: Array<{ tgtKey: string; bucket: string; nProp: number; nAcc: number; meanLogHR: number; meanAlphaPred: number; alphaEmp: number; logPi_tgt: number; nVisits_tgt: number }> = [];
        for (const [, agg] of fineAggs) {
            if (agg.srcKey !== tgt.key) continue;
            if (agg.nProposed < 3) continue;
            const tgtInfo = fineVisits.get(agg.tgtKey);
            outgoing.push({
                tgtKey: agg.tgtKey, bucket: agg.tgtBucket, nProp: agg.nProposed, nAcc: agg.nAccepted,
                meanLogHR: agg.sumLogHR / agg.nProposed, meanAlphaPred: agg.sumAlphaPred / agg.nProposed,
                alphaEmp: agg.nAccepted / agg.nProposed,
                logPi_tgt: tgtInfo?.logPi ?? 0, nVisits_tgt: tgtInfo?.count ?? 0,
            });
        }
        outgoing.sort((a, b) => b.nAcc - a.nAcc);
        process.stderr.write(`     Outgoing (top by N_acc):\n`);
        process.stderr.write(`       tgt_bucket  N_prop  N_acc  α_emp  α_pred  emp/pred  meanLogHR  tgt_logπ  tgt_visits  tgt_key\n`);
        for (const o of outgoing.slice(0, 5)) {
            const ratio = o.alphaEmp / Math.max(o.meanAlphaPred, 1e-12);
            process.stderr.write(
                `       ${o.bucket.padEnd(7)}  ${String(o.nProp).padStart(6)}  ${String(o.nAcc).padStart(5)}  ${o.alphaEmp.toFixed(3)}  ${o.meanAlphaPred.toFixed(3)}  ${ratio.toFixed(2).padStart(8)}  ${o.meanLogHR.toFixed(3).padStart(9)}  ${o.logPi_tgt.toFixed(2).padStart(8)}  ${String(o.nVisits_tgt).padStart(8)}  ${o.tgtKey.slice(0, 50)}\n`
            );
        }
    }

    // === Per-source accept rates and outgoing-mean-logHR ===
    // For each src history, compute total N_prop, N_acc, mean(logHR) of OUTGOING proposals.
    // If MH-at-chain-target holds:  accept rate(src) ≈ E[min(1, exp(logHR))] where the
    // expectation is over proposed tgts (weighted by Q).  If empirical accept rate is too
    // low, the chain "gets stuck" at this src — that's a kernel bug.
    process.stderr.write(`\nPer-source outgoing accept stats (sorted by visit count, ALL with visits>=15):\n`);
    process.stderr.write(`  bucket   visits   logπ      N_prop_out  N_acc_out  acceptRate  mean_logHR_out  predicted_α_from_meanlogHR  emp/predicted\n`);
    const perSrc = new Map<string, { bucket: string; logPi: number; nPropOut: number; nAccOut: number; sumLogHR: number }>();
    for (const [, agg] of fineAggs.entries()) {
        if (!perSrc.has(agg.srcKey)) {
            const info = fineVisits.get(agg.srcKey);
            perSrc.set(agg.srcKey, { bucket: agg.srcBucket, logPi: info ? info.logPi : 0, nPropOut: 0, nAccOut: 0, sumLogHR: 0 });
        }
        const s = perSrc.get(agg.srcKey)!;
        s.nPropOut += agg.nProposed;
        s.nAccOut += agg.nAccepted;
        s.sumLogHR += agg.sumLogHR;
    }
    const sortedSrc = [...perSrc.entries()].sort((a, b) => b[1].nPropOut - a[1].nPropOut);
    for (const [key, s] of sortedSrc) {
        if (s.nPropOut < 15) continue;
        const accRate = s.nAccOut / s.nPropOut;
        const meanLogHR = s.sumLogHR / s.nPropOut;
        const predictedAlpha = Math.min(1, Math.exp(meanLogHR));
        const ratio = accRate / predictedAlpha;
        process.stderr.write(
            `  ${s.bucket.padEnd(7)} ${String(s.nPropOut).padStart(7)} ${s.logPi.toFixed(2).padStart(7)} ` +
            `${String(s.nPropOut).padStart(11)} ${String(s.nAccOut).padStart(10)} ${accRate.toFixed(3).padStart(11)} ` +
            `${meanLogHR.toFixed(3).padStart(15)} ${predictedAlpha.toFixed(3).padStart(28)} ${ratio.toFixed(3).padStart(15)}` +
            `  ${key.slice(0, 50)}\n`
        );
    }

    // === Per-pair Q & α drilldown for high-traffic reciprocal pairs ===
    // For each unordered pair of high-visit histories, dump empirical vs claimed
    // Q-density and α.  If chain has DB at chain target:
    //   π_chain(h)/π_chain(h') = exp(logπ(h) - logπ(h'))   should match
    //   N_visits(h)/N_visits(h')                          [chain converged]
    // And per-direction kernel logHR should match -ΔlogPi(reverse direction) for symmetric Q.
    process.stderr.write(`\nPer-pair Q & α drilldown (top-visited histories' reciprocal pairs):\n`);
    process.stderr.write(`  src→tgt  N_prop_fwd N_prop_rev  N_acc_fwd N_acc_rev | Q_emp_fwd Q_emp_rev | mean_logHR_fwd mean_logHR_rev sum_logHR | logPi_src logPi_tgt ΔlogPi | visit_src visit_tgt visit_ratio  target_ratio  bias\n`);
    const topVisitsForPairs = [...fineVisits.entries()].sort((a, b) => b[1].count - a[1].count).slice(0, 12);
    const topKeys = new Set(topVisitsForPairs.map(([k]) => k));
    for (let i = 0; i < topVisitsForPairs.length; i++) {
        for (let j = i + 1; j < topVisitsForPairs.length; j++) {
            const [srcKey, srcInfo] = topVisitsForPairs[i];
            const [tgtKey, tgtInfo] = topVisitsForPairs[j];
            const fwdKey = `${srcKey}->${tgtKey}`;
            const revKey = `${tgtKey}->${srcKey}`;
            const fwd = fineAggs.get(fwdKey);
            const rev = fineAggs.get(revKey);
            if (!fwd || fwd.nProposed < 10) continue;
            if (!rev || rev.nProposed < 10) continue;
            const Q_emp_fwd = fwd.nProposed / srcInfo.count;
            const Q_emp_rev = rev.nProposed / tgtInfo.count;
            const mLogHR_fwd = fwd.sumLogHR / fwd.nProposed;
            const mLogHR_rev = rev.sumLogHR / rev.nProposed;
            const ΔlogPi = tgtInfo.logPi - srcInfo.logPi;
            const visitRatio = srcInfo.count / tgtInfo.count;
            const targetRatio = Math.exp(srcInfo.logPi - tgtInfo.logPi);
            const bias = visitRatio / targetRatio;
            process.stderr.write(
                `  ${srcInfo.bucket}→${tgtInfo.bucket} ` +
                `${String(fwd.nProposed).padStart(6)} ${String(rev.nProposed).padStart(6)} ` +
                `${String(fwd.nAccepted).padStart(6)} ${String(rev.nAccepted).padStart(6)} | ` +
                `${Q_emp_fwd.toExponential(2)} ${Q_emp_rev.toExponential(2)} | ` +
                `${mLogHR_fwd.toFixed(3).padStart(8)} ${mLogHR_rev.toFixed(3).padStart(8)} ${(mLogHR_fwd + mLogHR_rev).toFixed(3).padStart(7)} | ` +
                `${srcInfo.logPi.toFixed(3)} ${tgtInfo.logPi.toFixed(3)} ${ΔlogPi.toFixed(3).padStart(8)} | ` +
                `${srcInfo.count.toString().padStart(5)} ${tgtInfo.count.toString().padStart(5)} ${visitRatio.toFixed(2).padStart(7)}  ${targetRatio.toFixed(2).padStart(7)}  ${bias.toFixed(2).padStart(6)}\n`
            );
        }
    }

    process.stderr.write(`\nTop fine-grained DB violations (|z|-sorted):\n`);
    process.stderr.write(`  rank  srcBucket→tgtBucket   N_acc(s→t)  N_acc(t→s)  Δ      z         srcKey ↔ tgtKey\n`);
    for (let i = 0; i < Math.min(30, asymPairs.length); i++) {
        const { e, delta, z } = asymPairs[i];
        process.stderr.write(
            `  ${String(i+1).padStart(4)}  ${e.srcBucket}→${e.tgtBucket}`.padEnd(28) +
            `  ${String(e.nAccFwd).padStart(8)}` +
            `  ${String(e.nAccRev).padStart(8)}` +
            `  ${String(delta).padStart(6)}` +
            `  ${z.toFixed(2).padStart(7)}` +
            `   ${e.srcKey.slice(0, 30)} ↔ ${e.tgtKey.slice(0, 30)}\n`
        );
    }

    // Bucket-level asymmetry by AGGREGATING fine-grained pair counts.
    process.stderr.write(`\nBucket→bucket from FINE aggregation (sanity, should match coarse):\n`);
    const bucketPair = new Map<string, { srcBucket: string; tgtBucket: string; nAccFwd: number; nAccRev: number }>();
    for (const { e } of asymPairs) {
        const sb = e.srcBucket, tb = e.tgtBucket;
        if (sb === tb) continue;
        const bk = sb < tb ? `${sb}↔${tb}` : `${tb}↔${sb}`;
        let bp = bucketPair.get(bk);
        if (!bp) {
            const [a, b] = sb < tb ? [sb, tb] : [tb, sb];
            bp = { srcBucket: a, tgtBucket: b, nAccFwd: 0, nAccRev: 0 };
            bucketPair.set(bk, bp);
        }
        if (sb === bp.srcBucket) { bp.nAccFwd += e.nAccFwd; bp.nAccRev += e.nAccRev; }
        else { bp.nAccFwd += e.nAccRev; bp.nAccRev += e.nAccFwd; }
    }
    for (const [bk, bp] of bucketPair) {
        const delta = bp.nAccFwd - bp.nAccRev;
        const total = bp.nAccFwd + bp.nAccRev;
        const z = total === 0 ? 0 : delta / Math.sqrt(total);
        process.stderr.write(`  ${bk}: ${bp.nAccFwd} vs ${bp.nAccRev}  Δ=${delta}  z=${z.toFixed(2)}\n`);
    }

    const result = {
        numIter: NUM_ITER,
        burnIn: BURN_IN,
        seed: SEED,
        buckets: Object.fromEntries(topRef.map(([k, v], i) => [`M${i+1}`, { exact: v, key: k }])),
        nDistinctHistories: fineVisits.size,
        nDistinctOrderedPairs: fineAggs.size,
        topAsymmetries: asymPairs.slice(0, 50).map(({ e, delta, z }) => ({
            srcBucket: e.srcBucket,
            tgtBucket: e.tgtBucket,
            srcKey: e.srcKey,
            tgtKey: e.tgtKey,
            nAccFwd: e.nAccFwd,
            nAccRev: e.nAccRev,
            delta, z,
        })),
    };
    process.stdout.write('---DIAG-RESULT--- ' + JSON.stringify(result) + '\n');
}

await main();
