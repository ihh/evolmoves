/**
 * Initialize the bimodal chain at the COMPACT M1 history (P,R length 2)
 * — the truly-dominant M1 history (logπ=-12.4264).  Run chain and see
 * if it stays near M1 (correct) or wanders away to long-internal states
 * (confirming AlignSubtree can't maintain compact internals).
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

function seqLensSig(h: History): string {
    const entries = Array.from(h.seqLen.entries()).sort((a, b) => a[0] - b[0]);
    return entries.map(([n, l]) => `${n}:${l}`).join(',');
}

async function main() {
    const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '100000', 10);
    const BURN_IN = parseInt(process.env.STAT_BURN_IN ?? '0', 10);
    const SEED = parseInt(process.env.STAT_SEED ?? '20260524', 10);
    const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';

    const cTarget = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(cTarget.params['insRate'], cTarget.params['delRate'], cTarget.params['r'], alphabet);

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

    // Build the COMPACT M1 history explicitly.
    // Bimodal: X=0101, Y=01, Z=01 (named A, B, C in our test).  Newick: ((A,B)P,C)R.
    // Dominant M1 history (from brute-force enum):
    //   A:0101 B:--01 C:--01 P:--** R:--**
    //   seqLens: A=4, B=2, C=2, P=2, R=2
    //   logπ = -12.4264, ~94% of M1 mass.
    const newick = `((A:${cTarget.params['t[A]']},B:${cTarget.params['t[B]']})P:${cTarget.params['t[P]']},C:${cTarget.params['t[C]']})R;`;
    const compactM1 = parseTreeAndMSA(newick, new Map([
        ['A', '0101'],
        ['B', '--01'],
        ['C', '--01'],
        ['P', '--**'],
        ['R', '--**'],
    ]), alphabet).history;
    const leafMap = new Map([['A', 0], ['B', 1], ['C', 2]]);
    const compactKey = historyToKey(compactM1, leafMap);
    process.stderr.write(`Compact M1 history bucket key: ${compactKey.slice(0,60)} → ${labelOf(compactKey)}\n`);
    process.stderr.write(`Seqlen signature: ${seqLensSig(compactM1)}\n`);

    // Track seqLens over time + bucket frequency.
    const bucketCounts = new Map<string, number>();
    const seqLenCounts = new Map<string, number>();
    let samples = 0;
    let initBucketHits = 0;

    const onSample = (h: History, iter: number, _moveType: MoveType, _accepted: boolean) => {
        if (iter < BURN_IN) return;
        const b = labelOf(historyToKey(h, leafMap));
        bucketCounts.set(b, (bucketCounts.get(b) ?? 0) + 1);
        const sl = seqLensSig(h);
        seqLenCounts.set(sl, (seqLenCounts.get(sl) ?? 0) + 1);
        if (sl === seqLensSig(compactM1)) initBucketHits++;
        samples++;
        if ((iter + 1) % 10000 === 0) {
            const m1 = (bucketCounts.get('M1') ?? 0) / samples;
            const m4 = (bucketCounts.get('M4') ?? 0) / samples;
            const compactFrac = initBucketHits / samples;
            process.stderr.write(`  iter ${iter+1}: M1=${m1.toFixed(3)} M4=${m4.toFixed(3)} compact-seqLen=${compactFrac.toFixed(3)}\n`);
        }
    };

    await runMCMC(compactM1, {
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

    process.stderr.write(`\nFinal:  samples=${samples}\n`);
    process.stderr.write(`\nTop-mass bucket frequencies (init=compact M1):\n`);
    for (const [bucket, count] of [...bucketCounts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 8)) {
        const exact = topRef.find(([k]) => bucketKeys.get(k) === bucket)?.[1] ?? 0;
        process.stderr.write(`  ${bucket}: emp=${(count/samples).toFixed(4)}  exact=${exact > 0 ? exact.toFixed(4) : '-'}\n`);
    }
    process.stderr.write(`\nTop-mass seqLen signatures:\n`);
    for (const [sl, count] of [...seqLenCounts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 10)) {
        process.stderr.write(`  ${sl}: emp=${(count/samples).toFixed(4)}\n`);
    }
}

await main();
