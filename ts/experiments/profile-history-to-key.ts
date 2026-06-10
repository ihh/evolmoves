/**
 * Micro-benchmark for the `historyToKey` function used in
 * `_stat_alignsubtree_mh_vs_exact.test.ts`.  Splits the cost between
 * `BuildMSA` and the per-column accumulation, and reports per-iter
 * rates vs the chain's per-iter cost.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { runMCMC, MoveType } from '../mcmc-runner';
import { multiLeafMatchKey } from '../../experiments/oracle/boss-dp';

const FIXTURE_ROOT = path.join(
    process.cwd(), 'experiments', 'oracle', 'fixtures', 'cases',
);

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
    const cTarget = JSON.parse(fs.readFileSync(
        path.join(FIXTURE_ROOT,
            'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1_target.json'),
        'utf8',
    ));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(cTarget.params['insRate'], cTarget.params['delRate'], cTarget.params['r'], alphabet);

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

    const NUM_ITER = parseInt(process.env.NUM_ITER ?? '10000', 10);
    const THINNING = 10;

    // Phase 1: bare chain, count iters only.
    let bareIterCount = 0;
    const onSampleBare = (_h: History, _i: number, _m: MoveType, _a: boolean) => {
        bareIterCount++;
    };
    const t0 = Date.now();
    await runMCMC(h0, {
        seed: 20260524,
        numIterations: NUM_ITER,
        params,
        moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
        subtreeExpansionProb: 0.6,
        bandWidth: Infinity,
        thinning: 1,
        burnIn: 0,
        logScaleBound: 0.5,
        onSample: onSampleBare,
        skipSampledHistoriesStorage: true,
    });
    const tBare = Date.now() - t0;

    // Phase 2: chain + historyToKey at thinning intervals.
    let keyCallCount = 0;
    let buildMSATotalMs = 0;
    let keyAccumTotalMs = 0;
    const onSampleKey = (h: History, iter: number, _m: MoveType, _a: boolean) => {
        if (iter % THINNING !== 0) return;
        keyCallCount++;
        const t = Date.now();
        const msa = BuildMSA(h);
        buildMSATotalMs += Date.now() - t;
        const t2 = Date.now();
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
        void multiLeafMatchKey(matches);
        keyAccumTotalMs += Date.now() - t2;
    };
    const t3 = Date.now();
    await runMCMC(h0, {
        seed: 20260524,
        numIterations: NUM_ITER,
        params,
        moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
        subtreeExpansionProb: 0.6,
        bandWidth: Infinity,
        thinning: 1,
        burnIn: 0,
        logScaleBound: 0.5,
        onSample: onSampleKey,
        skipSampledHistoriesStorage: true,
    });
    const tKey = Date.now() - t3;

    // Phase 3: standalone historyToKey on the initial h0 — pure call cost.
    const calls = 10000;
    const t4 = Date.now();
    for (let i = 0; i < calls; i++) {
        historyToKey(h0, leafMap);
    }
    const tStandalone = Date.now() - t4;

    console.log(`\nProfile of historyToKey, ${NUM_ITER} iter chain (thinning ${THINNING})\n`);
    console.log(`Phase 1: bare chain (counter only):`);
    console.log(`  ${tBare} ms total, ${(NUM_ITER / (tBare/1000)).toFixed(0)} iter/s`);
    console.log(`\nPhase 2: chain + historyToKey at thinning intervals:`);
    console.log(`  ${tKey} ms total, ${(NUM_ITER / (tKey/1000)).toFixed(0)} iter/s`);
    console.log(`  ${keyCallCount} historyToKey calls`);
    console.log(`  BuildMSA total: ${buildMSATotalMs} ms (${(buildMSATotalMs/keyCallCount*1000).toFixed(0)} µs/call)`);
    console.log(`  per-column accum total: ${keyAccumTotalMs} ms (${(keyAccumTotalMs/keyCallCount*1000).toFixed(0)} µs/call)`);
    console.log(`  Phase2 − Phase1 overhead: ${tKey - tBare} ms (= total cost of all callbacks)`);
    console.log(`\nPhase 3: standalone historyToKey on h0:`);
    console.log(`  ${tStandalone} ms over ${calls} calls = ${(tStandalone/calls*1000).toFixed(1)} µs/call`);
}

void main();
