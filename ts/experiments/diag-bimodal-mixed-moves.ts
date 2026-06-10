/**
 * Verify: AlignSubtree + PruneGraftAlign mixed kernel restores
 * ergodicity on the bimodal fixture.  Use original h0 (long-internal
 * init) and run.  If mixed-move chain converges to correct stationary,
 * it confirms the bimodal failure is specific to alignSubtree-only.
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

    // ORIGINAL initialization: P, R = full-length (= long-internal)
    const L = Math.max(cTarget.seq_A.length, cTarget.seq_B.length, cTarget.seq_C.length);
    const newick = `((A:${cTarget.params['t[A]']},B:${cTarget.params['t[B]']})P:${cTarget.params['t[P]']},C:${cTarget.params['t[C]']})R;`;
    const h0 = parseTreeAndMSA(newick, new Map([
        ['A', cTarget.seq_A + '-'.repeat(L - cTarget.seq_A.length)],
        ['B', cTarget.seq_B + '-'.repeat(L - cTarget.seq_B.length)],
        ['C', cTarget.seq_C + '-'.repeat(L - cTarget.seq_C.length)],
        ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet).history;
    const leafMap = new Map([['A', 0], ['B', 1], ['C', 2]]);
    process.stderr.write(`Init seqLens: ${seqLensSig(h0)}\n`);

    const configs: Array<{ name: string; weights: any }> = [
        { name: 'alignSubtree=1', weights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0 } },
        { name: 'AS=0.5 + PGA=0.5', weights: { alignSubtree: 0.5, pruneGraftAlign: 0.5, pruneGraft: 0 } },
        { name: 'PGA=1', weights: { alignSubtree: 0, pruneGraftAlign: 1.0, pruneGraft: 0 } },
    ];

    for (const cfg of configs) {
        process.stderr.write(`\n=== Config: ${cfg.name} ===\n`);
        const bucketCounts = new Map<string, number>();
        const seqLenCounts = new Map<string, number>();
        let samples = 0;

        const onSample = (h: History, iter: number, _moveType: MoveType, _accepted: boolean) => {
            if (iter < 5000) return;
            const b = labelOf(historyToKey(h, leafMap));
            bucketCounts.set(b, (bucketCounts.get(b) ?? 0) + 1);
            const sl = seqLensSig(h);
            seqLenCounts.set(sl, (seqLenCounts.get(sl) ?? 0) + 1);
            samples++;
            if ((iter + 1) % 20000 === 0) {
                const m1 = (bucketCounts.get('M1') ?? 0) / samples;
                const m4 = (bucketCounts.get('M4') ?? 0) / samples;
                process.stderr.write(`  iter ${iter+1}: M1=${m1.toFixed(3)} M4=${m4.toFixed(3)} |seqLens|=${seqLenCounts.size}\n`);
            }
        };

        await runMCMC(h0, {
            seed: SEED,
            numIterations: NUM_ITER,
            params,
            moveWeights: { ...cfg.weights, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6,
            bandWidth: Infinity,
            thinning: 1,
            burnIn: 0,
            logScaleBound: 0.5,
            onSample,
            skipSampledHistoriesStorage: true,
        });

        let tv = 0;
        process.stderr.write(`\nBucket frequencies:\n`);
        for (const [bucket, exact] of topRef.map(([k, v]) => [bucketKeys.get(k), v] as const)) {
            const emp = (bucketCounts.get(bucket!) ?? 0) / samples;
            tv += Math.abs(emp - exact);
            process.stderr.write(`  ${bucket}: emp=${emp.toFixed(4)}  exact=${exact.toFixed(4)}  Δ=${(emp-exact).toFixed(4)}\n`);
        }
        // remaining mass
        const otherEmp = (bucketCounts.get('OTHER') ?? 0) / samples;
        const otherExact = 1 - topRef.reduce((s, [, v]) => s + v, 0);
        tv += Math.abs(otherEmp - otherExact);
        process.stderr.write(`  OTHER: emp=${otherEmp.toFixed(4)}  exact≈${otherExact.toFixed(4)}  Δ=${(otherEmp-otherExact).toFixed(4)}\n`);
        process.stderr.write(`  TV ≈ ${(tv/2).toFixed(4)}\n`);
        process.stderr.write(`Distinct seqLen sigs visited: ${seqLenCounts.size}\n`);
    }
}

await main();
