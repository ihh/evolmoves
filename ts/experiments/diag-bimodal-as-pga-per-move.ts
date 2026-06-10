/**
 * Track per-move-type per-bucket-pair proposal+accept rates during the
 * AS=0.5+PGA=0.5 chain on the bimodal fixture.  Goal: identify which
 * move's behavior is responsible for the "bad-middle" pathology
 * (chain drifts to OTHER bucket with mass 0.80).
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
    const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '50000', 10);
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

    // Per-(move, src, dst) stats.
    const stats = new Map<string, { nProp: number; nAcc: number }>();
    const visitsBySource = new Map<string, Map<string, number>>();  // move → src bucket → count
    const bucketCounts = new Map<string, number>();
    let samples = 0;

    const onProposal = (h_pre: History, h_proposed: History, iter: number, moveType: MoveType, accepted: boolean) => {
        if (iter < 2000) return;
        const src = labelOf(historyToKey(h_pre, leafMap));
        const dst = labelOf(historyToKey(h_proposed, leafMap));
        const key = `${moveType}: ${src}→${dst}`;
        let s = stats.get(key);
        if (!s) { s = { nProp: 0, nAcc: 0 }; stats.set(key, s); }
        s.nProp++;
        if (accepted) s.nAcc++;
        if (!visitsBySource.has(moveType)) visitsBySource.set(moveType, new Map());
        const vbs = visitsBySource.get(moveType)!;
        vbs.set(src, (vbs.get(src) ?? 0) + 1);
    };

    const onSample = (h: History, iter: number, _moveType: MoveType, _accepted: boolean) => {
        if (iter < 2000) return;
        const b = labelOf(historyToKey(h, leafMap));
        bucketCounts.set(b, (bucketCounts.get(b) ?? 0) + 1);
        samples++;
    };

    await runMCMC(h0, {
        seed: SEED,
        numIterations: NUM_ITER,
        params,
        moveWeights: { alignSubtree: 0.5, pruneGraftAlign: 0.5, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
        subtreeExpansionProb: 0.6,
        bandWidth: Infinity,
        thinning: 1,
        burnIn: 0,
        logScaleBound: 0.5,
        onProposal,
        onSample,
        skipSampledHistoriesStorage: true,
    });

    process.stderr.write(`\nBucket frequencies:\n`);
    for (const [bucket, exact] of topRef.map(([k, v]) => [bucketKeys.get(k), v] as const)) {
        const emp = (bucketCounts.get(bucket!) ?? 0) / samples;
        process.stderr.write(`  ${bucket}: emp=${emp.toFixed(4)}  exact=${exact.toFixed(4)}\n`);
    }
    const otherEmp = (bucketCounts.get('OTHER') ?? 0) / samples;
    process.stderr.write(`  OTHER: emp=${otherEmp.toFixed(4)}\n`);

    // Per-move per-direction stats, sorted by #proposals
    process.stderr.write(`\nPer-move per-bucket proposal/accept:\n`);
    const rows = [...stats.entries()].sort((a, b) => b[1].nProp - a[1].nProp);
    process.stderr.write(`  move,direction         N_prop  N_acc  rate\n`);
    for (const [k, s] of rows.slice(0, 40)) {
        const rate = s.nAcc / s.nProp;
        process.stderr.write(`  ${k.padEnd(35)} ${String(s.nProp).padStart(6)}  ${String(s.nAcc).padStart(5)}  ${rate.toFixed(3)}\n`);
    }

    // Per-move outflow summary
    process.stderr.write(`\nPer-move proposal flow (src → all):\n`);
    for (const [move, vbs] of visitsBySource) {
        process.stderr.write(`  ${move}:\n`);
        for (const [src, nVisits] of [...vbs.entries()].sort((a, b) => b[1] - a[1])) {
            process.stderr.write(`    src=${src}: ${nVisits} proposals\n`);
        }
    }
}

await main();
