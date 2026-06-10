/**
 * Sweep over (AS weight, PGA weight) on bimodal fixture to characterise
 * the anomalously-bad AS=0.5+PGA=0.5 case (TV=0.89, worse than either alone).
 *
 * If the bad TV is a smooth interpolation issue (slow mixing), we'd
 * expect TV to vary monotonically with the weights.  If there's a sharp
 * pathology, we'd see TV spike at intermediate mixes.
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

async function main() {
    const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '40000', 10);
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

    const L = Math.max(cTarget.seq_A.length, cTarget.seq_B.length, cTarget.seq_C.length);
    const newick = `((A:${cTarget.params['t[A]']},B:${cTarget.params['t[B]']})P:${cTarget.params['t[P]']},C:${cTarget.params['t[C]']})R;`;
    const h0 = parseTreeAndMSA(newick, new Map([
        ['A', cTarget.seq_A + '-'.repeat(L - cTarget.seq_A.length)],
        ['B', cTarget.seq_B + '-'.repeat(L - cTarget.seq_B.length)],
        ['C', cTarget.seq_C + '-'.repeat(L - cTarget.seq_C.length)],
        ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet).history;
    const leafMap = new Map([['A', 0], ['B', 1], ['C', 2]]);

    const weights: Array<[number, number]> = [
        [1.0, 0.0],
        [0.9, 0.1],
        [0.7, 0.3],
        [0.5, 0.5],
        [0.3, 0.7],
        [0.1, 0.9],
        [0.0, 1.0],
    ];

    process.stderr.write(`Sweep over (AS, PGA) weights at ${NUM_ITER} iter, seed=${SEED}\n`);
    process.stderr.write(`Target: M1=${(topRef[0][1]).toFixed(3)} M2=${(topRef[1][1]).toFixed(3)} M3=${(topRef[2][1]).toFixed(3)} M4=${(topRef[3][1]).toFixed(3)} M5=${(topRef[4][1]).toFixed(3)}\n`);
    process.stderr.write(`\nweights         M1     M2     M3     M4     M5     OTHER     TV\n`);

    for (const [asW, pgaW] of weights) {
        const bucketCounts = new Map<string, number>();
        let samples = 0;
        const onSample = (h: History, iter: number) => {
            if (iter < 2000) return;
            const b = labelOf(historyToKey(h, leafMap));
            bucketCounts.set(b, (bucketCounts.get(b) ?? 0) + 1);
            samples++;
        };
        await runMCMC(h0, {
            seed: SEED,
            numIterations: NUM_ITER,
            params,
            moveWeights: { alignSubtree: asW, pruneGraftAlign: pgaW, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6,
            bandWidth: Infinity,
            thinning: 1,
            burnIn: 0,
            logScaleBound: 0.5,
            onSample,
            skipSampledHistoriesStorage: true,
        });
        let tv = 0;
        const empVals: number[] = [];
        for (const [bucket, exact] of topRef.map(([k, v]) => [bucketKeys.get(k), v] as const)) {
            const emp = (bucketCounts.get(bucket!) ?? 0) / samples;
            empVals.push(emp);
            tv += Math.abs(emp - exact);
        }
        const otherEmp = (bucketCounts.get('OTHER') ?? 0) / samples;
        const otherExact = 1 - topRef.reduce((s, [, v]) => s + v, 0);
        tv += Math.abs(otherEmp - otherExact);
        empVals.push(otherEmp);
        const tag = `AS=${asW.toFixed(1)},PGA=${pgaW.toFixed(1)}`;
        process.stderr.write(`${tag.padEnd(16)} ` + empVals.map(v => v.toFixed(3)).join('  ') + `  ${(tv/2).toFixed(3)}\n`);
    }
}

await main();
