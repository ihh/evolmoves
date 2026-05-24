/**
 * Tier 1.5 — AlignSubtree-only chain vs. exact alignment posterior.
 *
 * Strongest correctness check we have: tests the full MH kernel
 * (proposal density × M-H acceptance) against the exact target
 * posterior, not just the proposal density (which `_stat_empirical_hr`
 * already verifies) nor just reversibility (which the DB diagnostics
 * verify).  A kernel could pass per-move H-R AND DB and still target
 * the wrong distribution; this test would catch that.
 *
 * Design:
 *   - Fix a small 3-leaf binary fixture (same as
 *     `_stat_alignsubtree_always_accept.test.ts`).
 *   - Build the exact alignment-marginal posterior from the baked
 *     `_target.json` fixture (per-alignment log_p from the boss
 *     compiled phylo HMM, summed over alignments that share a
 *     canonical MSA column-signature, normalised by log_z).
 *   - Run AlignSubtree-only MCMC with the standard runner (proper
 *     M-H accept/reject).  Branch lengths and topology stay fixed
 *     because no continuous-aux or topology moves are enabled.
 *   - Hash each post-burn-in sample by `multiLeafMatchKey` to build
 *     the empirical histogram.
 *   - Compare empirical to exact via total-variation distance.
 *
 * Companion to `_stat_alignsubtree_always_accept.test.ts`: that one
 * forces logHR=0 to isolate the proposal kernel's stationary
 * distribution; this one keeps the M-H step so the chain should
 * converge to the exact target.
 *
 * Seed: 20260524.  Iters: 100k with thinning 10 → 10k samples.
 * Threshold: max-cell |emp − exact| < 0.03 on cells with exact ≥ 0.01;
 * total TV < 0.10.  Both calibrated from N_eff at this setup; tighten
 * with longer chains if needed.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { runMCMC, MoveType } from '../mcmc-runner';
import {
    tokensToMultiLeafPartialOrder, multiLeafMatchKey, TreeShape,
} from '../../experiments/oracle/boss-dp';

const FIXTURE_ROOT = path.join(
    __dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases',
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

describe('AlignSubtree M-H chain converges to exact alignment posterior', () => {
    it('TV distance from exact target on 3-leaf 01v10v1 fixture is within MC-noise tolerance', () => {
        const cTarget = JSON.parse(fs.readFileSync(
            path.join(FIXTURE_ROOT,
                'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1_target.json'),
            'utf8',
        ));
        const alphabet: Alphabet = ['0', '1'];
        const params = dnaParams(cTarget.params['insRate'], cTarget.params['delRate'], cTarget.params['r'], alphabet);

        // Exact target posterior: bucket per_alignment by canonical MSA
        // key (sums alignment combinatorics within a key), normalise by
        // log_z.
        const refBuckets = new Map<string, number[]>();
        for (const entry of cTarget.per_alignment) {
            const matches = tokensToMultiLeafPartialOrder(entry.alignment, ABC_TREE_SHAPE);
            const key = multiLeafMatchKey(matches);
            if (!refBuckets.has(key)) refBuckets.set(key, []);
            refBuckets.get(key)!.push(entry.log_p);
        }
        const logZTarget = cTarget.log_z;
        const targetRef = new Map<string, number>();
        for (const [k, lps] of refBuckets) {
            targetRef.set(k, Math.exp(logSumExp(lps) - logZTarget));
        }

        // Initial history at the fixture's tree + branch lengths.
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

        const seed = 20260524;
        const numIter = 100000;
        const burnIn = 5000;
        const thinning = 10;

        const empirical = new Map<string, number>();
        let acceptedCount = 0;
        let samples = 0;

        const onSample = (h: History, iter: number, moveType: MoveType, accepted: boolean) => {
            if (accepted) acceptedCount++;
            if (iter < burnIn) return;
            if ((iter - burnIn) % thinning !== 0) return;
            const key = historyToKey(h, leafMap);
            empirical.set(key, (empirical.get(key) ?? 0) + 1);
            samples++;
        };

        runMCMC(h0, {
            seed,
            numIterations: numIter,
            params,
            moveWeights: {
                alignSubtree:    1.0,
                pruneGraftAlign: 0,
                pruneGraft:      0,
                treeScale:       0,
                branchSlide:     0,
            },
            subtreeExpansionProb: 0.6,
            bandWidth: Infinity,
            thinning: 1,
            burnIn: 0,
            logScaleBound: 0.5,
            onSample,
            skipSampledHistoriesStorage: true,
        });

        const empNorm = new Map<string, number>();
        for (const [k, n] of empirical) empNorm.set(k, n / samples);

        // TV distance over the union of cells.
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

        // Max single-cell deviation on cells with non-trivial exact mass.
        const maxDevOnReliable = Math.max(0, ...devs.filter(d => d.ref >= 0.01).map(d => Math.abs(d.diff)));

        /* eslint-disable no-console */
        console.log(`\n=== AlignSubtree M-H chain vs exact posterior (3-leaf 01v10v1) ===`);
        console.log(`Iters: ${numIter}, burnIn: ${burnIn}, thinning: ${thinning}, samples: ${samples}.`);
        console.log(`Accept rate: ${(acceptedCount * 100 / numIter).toFixed(1)}%.`);
        console.log(`Cells visited by chain:    ${empNorm.size}`);
        console.log(`Cells with target ≥ 0.01:  ${[...targetRef.values()].filter(v => v >= 0.01).length}`);
        console.log(`TV(empirical, exact): ${tv.toFixed(4)}`);
        console.log(`max |emp − exact| on cells with exact ≥ 0.01: ${maxDevOnReliable.toFixed(4)}`);
        console.log(`\nTop 10 cells by exact mass:`);
        const topByExact = [...targetRef.entries()].sort((a, b) => b[1] - a[1]).slice(0, 10);
        for (const [k, v] of topByExact) {
            const ev = empNorm.get(k) ?? 0;
            console.log(`  ${k.slice(0, 60).padEnd(60)}  exact=${v.toFixed(4)}  emp=${ev.toFixed(4)}  Δ=${(ev - v).toFixed(4)}`);
        }
        /* eslint-enable no-console */

        expect(tv).toBeLessThan(0.10);
        expect(maxDevOnReliable).toBeLessThan(0.03);
    }, 1800000);
});
