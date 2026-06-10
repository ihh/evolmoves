/**
 * Within-bucket mixing diagnostic for the bimodal fixture.
 *
 * Hypothesis: the chain's bucket-level bias (M1 empirical 0.150 vs
 * target 0.355) could arise from poor mixing WITHIN buckets at the
 * per-history level.  E.g., if M1 has 23 distinct histories but the
 * chain visits only a few of them, the bucket frequency is depressed.
 *
 * Test: during a bimodal chain run, record (bucket, full-history-hash)
 * frequencies.  Compute distribution of visit counts across histories
 * within each bucket.  If well-mixed: roughly uniform.  If poorly
 * mixed: heavy-tailed (most visits concentrated on a few histories).
 *
 * Also compute the chain's per-history log π for each visited history
 * (just makeTKFLogLikelihood at the time of visit), to see if some
 * histories have systematically lower log π (i.e., the chain selects
 * suboptimal histories within a bucket).
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { runMCMC, MoveType } from '../mcmc-runner';
import { tokensToMultiLeafPartialOrder, multiLeafMatchKey, TreeShape } from '../../experiments/oracle/boss-dp';
import { makeTKFLogLikelihoodComponents } from '../mcmc';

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

function bucketOfHistory(h: History, leafMap: Map<string, number>): string {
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

function fullHistoryHash(h: History): string {
    // Use seqLens + per-branch pairwise alignments as canonical history key
    const parts: string[] = [];
    const seqLenEntries: [number, number][] = [];
    for (const [node, len] of h.seqLen) seqLenEntries.push([node, len]);
    seqLenEntries.sort((a, b) => a[0] - b[0]);
    parts.push('seqLen=' + seqLenEntries.map(([n, l]) => `${n}:${l}`).join(','));
    const branchEntries: string[] = [];
    for (const [branch, alignment] of h.pairwise) {
        const pairs = alignment.getPairs().map(([i, j]) => `${i}-${j}`).sort().join(',');
        branchEntries.push(`${branch}:${pairs}`);
    }
    branchEntries.sort();
    parts.push('pairwise=[' + branchEntries.join(';') + ']');
    return parts.join('|');
}

async function main() {
    const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '100000', 10);
    const BURN_IN = parseInt(process.env.STAT_BURN_IN ?? '5000', 10);
    const SEED = parseInt(process.env.STAT_SEED ?? '20260524', 10);
    const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';

    const cTarget = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(cTarget.params['insRate'], cTarget.params['delRate'], cTarget.params['r'], alphabet);

    // Top-5 buckets by exact target
    const refBuckets = new Map<string, number[]>();
    for (const entry of cTarget.per_alignment) {
        const matches = tokensToMultiLeafPartialOrder(entry.alignment, ABC_TREE_SHAPE);
        const key = multiLeafMatchKey(matches);
        if (!refBuckets.has(key)) refBuckets.set(key, []);
        refBuckets.get(key)!.push(entry.log_p);
    }
    const logZTarget = cTarget.log_z_exact ?? cTarget.log_z;
    const targetRef = new Map<string, number>();
    for (const [k, lps] of refBuckets) targetRef.set(k, Math.exp(logSumExp(lps) - logZTarget));
    const topRef = [...targetRef.entries()].sort((a, b) => b[1] - a[1]).slice(0, 5);
    const bucketKeys = new Map<string, string>();
    for (let i = 0; i < topRef.length; i++) bucketKeys.set(topRef[i][0], `M${i+1}`);
    const labelOf = (key: string): string => bucketKeys.get(key) ?? 'OTHER';

    const L = Math.max(cTarget.seq_A.length, cTarget.seq_B.length, cTarget.seq_C.length);
    const newick = `((A:${cTarget.params['t[A]']},B:${cTarget.params['t[B]']})P:${cTarget.params['t[P]']},C:${cTarget.params['t[C]']})R;`;
    const h0 = parseTreeAndMSA(newick, new Map([
        ['A', cTarget.seq_A + '-'.repeat(L - cTarget.seq_A.length)],
        ['B', cTarget.seq_B + '-'.repeat(L - cTarget.seq_B.length)],
        ['C', cTarget.seq_C + '-'.repeat(L - cTarget.seq_C.length)],
        ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet).history;
    const leafMap = new Map([['A', 0], ['B', 1], ['C', 2]]);

    // Sync log-pi companion: onSample is a synchronous (=> void) runner callback,
    // so it must NOT be async (an awaited async likelihood would float a promise
    // past the runner).  At temperature 1, logIndel+logSub == makeTKFLogLikelihood.
    const logPi = makeTKFLogLikelihoodComponents(params);

    // Per-bucket: full-history-hash → visit count
    const bucketHistVisits = new Map<string, Map<string, number>>();
    const bucketHistLogPi = new Map<string, Map<string, number>>();
    process.stderr.write(`Within-bucket mixing diagnostic on bimodal fixture\n`);
    process.stderr.write(`Buckets: `);
    for (let i = 0; i < topRef.length; i++)
        process.stderr.write(`M${i+1}(p=${topRef[i][1].toFixed(3)}) `);
    process.stderr.write(`\n`);

    let samples = 0;
    const onSample = (h: History, iter: number, _moveType: MoveType, _accepted: boolean) => {
        if (iter < BURN_IN) return;
        const bucket = labelOf(bucketOfHistory(h, leafMap));
        if (!bucketHistVisits.has(bucket)) bucketHistVisits.set(bucket, new Map());
        if (!bucketHistLogPi.has(bucket)) bucketHistLogPi.set(bucket, new Map());
        const histKey = fullHistoryHash(h);
        const bm = bucketHistVisits.get(bucket)!;
        bm.set(histKey, (bm.get(histKey) ?? 0) + 1);
        const lm = bucketHistLogPi.get(bucket)!;
        if (!lm.has(histKey)) { const c = logPi(h); lm.set(histKey, c.logIndel + c.logSub); }
        samples++;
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
        onSample,
        skipSampledHistoriesStorage: true,
    });

    process.stderr.write(`\nSamples: ${samples}\n`);

    // Per-bucket stats: # unique histories, top-N visit counts, log π distribution.
    process.stderr.write(`\nPer-bucket distribution of histories:\n`);
    for (const label of ['M1', 'M2', 'M3', 'M4', 'M5']) {
        const visits = bucketHistVisits.get(label);
        const logPis = bucketHistLogPi.get(label);
        if (!visits) { process.stderr.write(`  ${label}: not visited\n`); continue; }
        const totalVisits = [...visits.values()].reduce((a, b) => a + b, 0);
        const empMass = totalVisits / samples;
        const nUniq = visits.size;
        const sortedCounts = [...visits.entries()].sort((a, b) => b[1] - a[1]);
        const top5sum = sortedCounts.slice(0, 5).reduce((s, [, v]) => s + v, 0);
        const top1 = sortedCounts[0];
        const lps = sortedCounts.map(([k]) => logPis!.get(k)!);
        const minLogPi = Math.min(...lps);
        const maxLogPi = Math.max(...lps);
        const mean = lps.reduce((a, b) => a + b, 0) / lps.length;
        process.stderr.write(
            `  ${label}: emp=${empMass.toFixed(4)}  exact=${topRef.find(([k]) => bucketKeys.get(k) === label)![1].toFixed(4)}  ` +
            `n_uniq=${nUniq}  top5/total=${(top5sum/totalVisits).toFixed(3)}  ` +
            `top1=(${(top1[1]/totalVisits).toFixed(3)}, logπ=${(logPis!.get(top1[0])!).toFixed(3)})  ` +
            `logπ range=[${minLogPi.toFixed(3)}, ${maxLogPi.toFixed(3)}]  mean=${mean.toFixed(3)}\n`
        );
    }
}

main();
