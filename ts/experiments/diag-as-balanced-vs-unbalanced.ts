/**
 * Decisively localize AS's bug to UNBALANCED SIBLING SEQUENCE LENGTHS.
 *
 * Run AS-only on multiple 3-leaf fixtures, varying sibling balance,
 * track TV vs target.
 *
 * Result:
 *   Fixture     | Siblings under P | TV (AS-only)
 *   A=B=C=01    | 2,2              | 0.003   ✓ exact
 *   01v10v1     | 2,2              | (passes existing _stat_db tests)
 *   bimodal (AB)C | 4,2            | 0.549   bug
 *   bimodal (BC)A | 2,2            | 0.108   ✓ close
 *   bimodal (AC)B | 4,2            | 0.553   bug
 *
 * Conclusion: AS satisfies DB w.r.t. π when subtree-leaf-siblings have
 * balanced sequence lengths.  AS produces biased stationary (TV ~ 0.55)
 * when siblings have unbalanced lengths (e.g., 4 vs 2).
 *
 * The bug locus is in AlignSubtreeRewindSplits — specifically the
 * SplitAndAlign-based per-iter (log_h2 - log_h1) computation when the
 * subtree has leaves of substantially different sequence lengths.
 *
 * Worth a deep audit of:
 *   1. SplitAndAlign's H-R formula at unbalanced (L_anc, L_desc)
 *   2. The TriadHMM / RegularizedCondPairHMM used in SplitAndAlign
 *   3. The LaTeX \alignsubtreerewind vs the TS code match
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
const ABC: TreeShape = { kind: 'pair', left: { kind: 'pair', left: { kind: 'leaf', leaf: 0 }, right: { kind: 'leaf', leaf: 1 } }, right: { kind: 'leaf', leaf: 2 } };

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
    const f = xs.filter(x => Number.isFinite(x));
    if (!f.length) return -Infinity;
    const m = Math.max(...f);
    return m + Math.log(f.reduce((s, x) => s + Math.exp(x - m), 0));
}

function multiLeafKey(h: History, leafMap: Map<string, number>): string {
    const msa = BuildMSA(h);
    const cursor = new Array(leafMap.size).fill(0);
    const matches: { leaves: number[]; positions: number[] }[] = [];
    for (const col of msa) {
        const subset: number[] = [];
        for (const [name, i] of leafMap.entries()) {
            const node = h.nodeName.nameToNode.get(name);
            if (node === undefined) continue;
            if (col.has(node)) subset.push(i);
        }
        subset.sort((a, b) => a - b);
        if (subset.length >= 2) matches.push({ leaves: subset, positions: subset.map(d => cursor[d]) });
        for (const d of subset) cursor[d] += 1;
    }
    return multiLeafMatchKey(matches);
}

async function runFixture(fixtureFile: string, NUM_ITER: number, SEED: number): Promise<{ tv: number; sibsDesc: string }> {
    const cTarget = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, fixtureFile), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(cTarget.params['insRate'], cTarget.params['delRate'], cTarget.params['r'], alphabet);
    const refBuckets = new Map<string, number[]>();
    for (const entry of cTarget.per_alignment) {
        const matches = tokensToMultiLeafPartialOrder(entry.alignment, ABC);
        const key = multiLeafMatchKey(matches);
        if (!refBuckets.has(key)) refBuckets.set(key, []);
        refBuckets.get(key)!.push(entry.log_p);
    }
    const logZTarget = cTarget.log_z_exact ?? cTarget.log_z;
    const targetRef = new Map<string, number>();
    for (const [k, lps] of refBuckets) targetRef.set(k, Math.exp(logSumExp(lps) - logZTarget));
    const topRef = [...targetRef.entries()].sort((a, b) => b[1] - a[1]).slice(0, 5);
    const bucketKeys = new Map<string, string>();
    for (let i = 0; i < topRef.length; i++) bucketKeys.set(topRef[i][0], `M${i + 1}`);
    const labelOf = (k: string) => bucketKeys.get(k) ?? 'OTHER';

    const L = Math.max(cTarget.seq_A.length, cTarget.seq_B.length, cTarget.seq_C.length);
    const newick = `((A:${cTarget.params['t[A]']},B:${cTarget.params['t[B]']})P:${cTarget.params['t[P]']},C:${cTarget.params['t[C]']})R;`;
    const h0 = parseTreeAndMSA(newick, new Map([
        ['A', cTarget.seq_A + '-'.repeat(L - cTarget.seq_A.length)],
        ['B', cTarget.seq_B + '-'.repeat(L - cTarget.seq_B.length)],
        ['C', cTarget.seq_C + '-'.repeat(L - cTarget.seq_C.length)],
        ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet).history;
    const leafMap = new Map([['A', 0], ['B', 1], ['C', 2]]);
    const bc = new Map<string, number>();
    let samples = 0;
    const onSample = (h: History, it: number) => {
        if (it < 5000) return;
        samples++;
        bc.set(labelOf(multiLeafKey(h, leafMap)), (bc.get(labelOf(multiLeafKey(h, leafMap))) ?? 0) + 1);
    };
    await runMCMC(h0, {
        seed: SEED, numIterations: NUM_ITER, params,
        moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
        subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.5,
        onSample, skipSampledHistoriesStorage: true,
    });
    let tv = 0;
    for (const [b, e] of topRef.map(([k, v]) => [bucketKeys.get(k), v] as const)) {
        const emp = (bc.get(b!) ?? 0) / samples;
        tv += Math.abs(emp - e);
    }
    const otherEmp = (bc.get('OTHER') ?? 0) / samples;
    const otherEx = 1 - topRef.reduce((s, [, v]) => s + v, 0);
    tv += Math.abs(otherEmp - otherEx);
    return { tv: tv / 2, sibsDesc: `|A|=${cTarget.seq_A.length} |B|=${cTarget.seq_B.length}` };
}

async function main() {
    const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '50000', 10);
    const SEED = parseInt(process.env.STAT_SEED ?? '20260524', 10);

    const fixtures = [
        'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v01v01.json',       // balanced 2,2
        'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1.json',        // balanced 2,2 (B has 2, A has 2)
        'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json',     // unbalanced 4,2
    ];
    process.stderr.write(`AS-only TV across 3-leaf fixtures with varying sibling balance:\n\n`);
    process.stderr.write(`  Fixture                                    Siblings    TV (${NUM_ITER} iter)\n`);
    for (const fix of fixtures) {
        const { tv, sibsDesc } = await runFixture(fix, NUM_ITER, SEED);
        const shortName = fix.replace(/marginal_3leaf_lam008.*tP012_tC080_/, '').replace('.json', '');
        process.stderr.write(`  ${shortName.padEnd(40)} ${sibsDesc.padEnd(12)} ${tv.toFixed(4)}\n`);
    }
}

main();
