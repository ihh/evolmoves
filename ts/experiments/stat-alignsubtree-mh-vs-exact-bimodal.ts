/**
 * Stage 3 of the broader Tier-2 test chain: chain finds bimodal modes
 * in a direct-repeat fixture.
 *
 * Builds on `stat-alignsubtree-mh-vs-exact.ts` (which used a
 * unimodal-ish 3-leaf 01v10v1 fixture, checking chain → exact-posterior
 * convergence).  This driver uses the same M-H vs exact comparison
 * but on a fixture explicitly designed to have two top modes of equal
 * mass: X = "0101" (motif "01" repeated), Y = "01", Z = "01".  The
 * exact posterior has two cells at p ≈ 0.3547 each, corresponding to
 * whether X's first or second copy of the motif matches the
 * unanchored singleton-leaves' "01"; one third cell at p ≈ 0.187
 * corresponds to a split mode (each X-copy partially matches a
 * different leaf).
 *
 * The chain should:
 *   - Visit BOTH top modes.
 *   - Distribute time ≈ proportional to the exact-posterior weights.
 *   - Pass the overall TV-vs-exact check, just like the unimodal test.
 *
 * A failure mode this catches that the unimodal mh_vs_exact would
 * NOT: a chain that gets stuck in one mode (initialised near it,
 * never crosses the energy barrier).  If the AlignSubtree kernel's
 * mixing is bad enough to lose ergodicity on bimodal posteriors,
 * this test fails.
 *
 * Emits the final result on stdout: `---STAT-RESULT--- {...json...}`.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { runMCMC, MoveType } from '../mcmc-runner';
import { tokensToMultiLeafPartialOrder, multiLeafMatchKey, TreeShape } from '../../experiments/oracle/boss-dp';

const FIXTURE_ROOT = path.join(
    process.cwd(), 'experiments', 'oracle', 'fixtures', 'cases',
);

const ABC_TREE_SHAPE: TreeShape = {
    kind: 'pair',
    left: {
        kind: 'pair',
        left: { kind: 'leaf', leaf: 0 },
        right: { kind: 'leaf', leaf: 1 },
    },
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
    const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '100000', 10);
    const BURN_IN = parseInt(process.env.STAT_BURN_IN ?? '5000', 10);
    const THINNING = parseInt(process.env.STAT_THINNING ?? '1', 10);
    const SEED = parseInt(process.env.STAT_SEED ?? '20260524', 10);
    const FIXTURE_NAME = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';

    const cTarget = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE_NAME), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(cTarget.params['insRate'], cTarget.params['delRate'], cTarget.params['r'], alphabet);

    // Exact target posterior from baked per_alignment + log_z_exact.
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

    // Identify the top-2 modes for bimodal-specific assertions.
    const topRef = [...targetRef.entries()].sort((a, b) => b[1] - a[1]);
    const topMode1Key = topRef[0][0];
    const topMode1Mass = topRef[0][1];
    const topMode2Key = topRef[1][0];
    const topMode2Mass = topRef[1][1];

    process.stderr.write(`Direct-repeat bimodal mh-vs-exact:\n`);
    process.stderr.write(`  fixture: ${FIXTURE_NAME}\n`);
    process.stderr.write(`  ${NUM_ITER} iter, burnIn=${BURN_IN}, thin=${THINNING}, seed=${SEED}\n`);
    process.stderr.write(`  Top mode exact masses: ${topMode1Mass.toFixed(4)} / ${topMode2Mass.toFixed(4)} (ratio ${(topMode1Mass/topMode2Mass).toFixed(4)})\n`);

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

    const empirical = new Map<string, number>();
    let acceptedCount = 0;
    let samples = 0;
    const startMs = Date.now();
    let lastReport = startMs;

    const onSample = (h: History, iter: number, _moveType: MoveType, accepted: boolean) => {
        if (accepted) acceptedCount++;
        if (iter < BURN_IN) return;
        if ((iter - BURN_IN) % THINNING !== 0) return;
        const key = historyToKey(h, leafMap);
        empirical.set(key, (empirical.get(key) ?? 0) + 1);
        samples++;
        if ((iter + 1) % 10000 === 0) {
            const now = Date.now();
            const since = now - lastReport;
            lastReport = now;
            const ips = 10000 / (since / 1000);
            const mass1 = (empirical.get(topMode1Key) ?? 0) / samples;
            const mass2 = (empirical.get(topMode2Key) ?? 0) / samples;
            process.stderr.write(`  iter ${iter+1}/${NUM_ITER}: ${ips.toFixed(0)} iter/s, |cells|=${empirical.size}, mode1=${mass1.toFixed(3)} mode2=${mass2.toFixed(3)}, elapsed ${((now-startMs)/1000).toFixed(0)}s\n`);
        }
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

    const totalMs = Date.now() - startMs;

    const empNorm = new Map<string, number>();
    for (const [k, n] of empirical) empNorm.set(k, n / samples);

    const allKeys = new Set<string>();
    for (const k of targetRef.keys()) allKeys.add(k);
    for (const k of empNorm.keys()) allKeys.add(k);

    let tv = 0;
    const devs: Array<{ key: string; emp: number; ref: number; diff: number }> = [];
    for (const k of allKeys) {
        const rv = targetRef.get(k) ?? 0;
        const ev = empNorm.get(k) ?? 0;
        tv += Math.abs(ev - rv);
        devs.push({ key: k, emp: ev, ref: rv, diff: ev - rv });
    }
    tv /= 2;
    devs.sort((a, b) => Math.abs(b.diff) - Math.abs(a.diff));
    const maxDevOnReliable = Math.max(0, ...devs.filter(d => d.ref >= 0.01).map(d => Math.abs(d.diff)));

    const emp1 = empNorm.get(topMode1Key) ?? 0;
    const emp2 = empNorm.get(topMode2Key) ?? 0;
    const empRatio = emp2 === 0 ? Infinity : emp1 / emp2;
    const refRatio = topMode2Mass === 0 ? Infinity : topMode1Mass / topMode2Mass;

    process.stderr.write(`\nDone: ${totalMs} ms total, ${samples} samples, accept rate ${(acceptedCount*100/NUM_ITER).toFixed(1)}%\n`);
    process.stderr.write(`Top mode 1: exact=${topMode1Mass.toFixed(4)}, empirical=${emp1.toFixed(4)}, Δ=${(emp1-topMode1Mass).toFixed(4)}\n`);
    process.stderr.write(`Top mode 2: exact=${topMode2Mass.toFixed(4)}, empirical=${emp2.toFixed(4)}, Δ=${(emp2-topMode2Mass).toFixed(4)}\n`);
    process.stderr.write(`Mode ratio exact=${refRatio.toFixed(3)}, empirical=${empRatio.toFixed(3)}\n`);
    process.stderr.write(`TV(empirical, exact) = ${tv.toFixed(4)}\n`);
    process.stderr.write(`max |emp − exact| on reliable cells = ${maxDevOnReliable.toFixed(4)}\n`);
    process.stderr.write(`\nTop 10 cells by exact mass:\n`);
    for (const [k, v] of topRef.slice(0, 10)) {
        const ev = empNorm.get(k) ?? 0;
        process.stderr.write(`  ${k.slice(0,60).padEnd(60)}  exact=${v.toFixed(4)}  emp=${ev.toFixed(4)}  Δ=${(ev-v).toFixed(4)}\n`);
    }

    const result = {
        fixture: FIXTURE_NAME,
        numIter: NUM_ITER,
        burnIn: BURN_IN,
        thinning: THINNING,
        seed: SEED,
        samples,
        acceptedCount,
        acceptRate: acceptedCount / NUM_ITER,
        cellsVisited: empNorm.size,
        cellsTargetReliable: [...targetRef.values()].filter(v => v >= 0.01).length,
        tv,
        maxDevOnReliable,
        topMode1Mass,
        topMode2Mass,
        empMode1Mass: emp1,
        empMode2Mass: emp2,
        modeRatioRef: refRatio,
        modeRatioEmp: empRatio,
        totalMs,
    };
    process.stdout.write('---STAT-RESULT--- ' + JSON.stringify(result) + '\n');
}

void main();
