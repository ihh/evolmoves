/**
 * Long-iter version of the labeled mixed-move DB test.
 *
 * Same as `_stat_db_mixed_labeled.test.ts` but at 1M iter, to test
 * whether the per-move-type DB ratios tighten with more iterations
 * (= slow mixing) or remain stuck (= real bug).
 *
 * Reports DB ratios at intermediate checkpoints (100k, 300k, 500k,
 * 1M) so we can see the convergence rate directly.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { parseBranch } from '../tree';
import { runMCMC } from '../mcmc-runner';
import { exponentialBranchLengthPrior } from '../priors';
import { statCheckpointConfig, runOrResumeMCMC } from './__test_helpers__/stat-checkpoint';
import { multiLeafMatchKey, TreeShape } from '../../experiments/oracle/boss-dp';

const FIXTURE_ROOT = path.join(
    __dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases',
);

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

function topologyKey(h: History, leafSet: Set<number>): string {
    const bipartitions: string[] = [];
    for (const bk of h.tree) {
        const [a, b] = parseBranch(bk);
        const leavesA = collectLeavesViaDFS(h, a, b, leafSet);
        const leavesB = collectLeavesViaDFS(h, b, a, leafSet);
        const sA = [...leavesA].sort().join(',');
        const sB = [...leavesB].sort().join(',');
        const bip = sA < sB ? `${sA}|${sB}` : `${sB}|${sA}`;
        bipartitions.push(bip);
    }
    bipartitions.sort();
    return bipartitions.join(';');
}

function collectLeavesViaDFS(h: History, start: number, blocked: number, leafSet: Set<number>): Set<number> {
    const result = new Set<number>();
    const visited = new Set<number>([blocked]);
    const stack = [start];
    while (stack.length > 0) {
        const node = stack.pop()!;
        if (visited.has(node)) continue;
        visited.add(node);
        if (leafSet.has(node)) result.add(node);
        for (const bk of h.tree) {
            const [a, b] = parseBranch(bk);
            if (a === node && !visited.has(b)) stack.push(b);
            if (b === node && !visited.has(a)) stack.push(a);
        }
    }
    return result;
}

function alignmentKey(h: History, leafMap: Map<string, number>): string {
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

function stateKey(h: History, leafMap: Map<string, number>, leafSet: Set<number>): string {
    return `${topologyKey(h, leafSet)}::${alignmentKey(h, leafMap)}`;
}

describe('LONG-ITER labeled DB: does mixed-move DB tighten with iters?', () => {
    it('runs production config at 1M iter; reports DB at checkpoints', async () => {
        const c = JSON.parse(fs.readFileSync(
            path.join(FIXTURE_ROOT,
                'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1_target.json'),
            'utf8',
        ));
        const alphabet: Alphabet = ['0', '1'];
        const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);

        const L = Math.max(c.seq_A.length, c.seq_B.length, c.seq_C.length);
        const padA = c.seq_A + '-'.repeat(L - c.seq_A.length);
        const padB = c.seq_B + '-'.repeat(L - c.seq_B.length);
        const padC = c.seq_C + '-'.repeat(L - c.seq_C.length);
        const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
        const h0 = parseTreeAndMSA(newick, new Map([
            ['A', padA], ['B', padB], ['C', padC],
            ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
        ]), alphabet).history;
        const leafMap = new Map([['A', 0], ['B', 1], ['C', 2]]);
        const leafSet = new Set<number>();
        for (const name of ['A', 'B', 'C']) {
            leafSet.add(h0.nodeName.nameToNode.get(name)!);
        }

        const seed = 20260523;
        const numIter = 1_000_000;

        const result = await runOrResumeMCMC(h0, {
            seed,
            numIterations: numIter,
            params,
            moveWeights: {
                alignSubtree:    1.0,
                pruneGraftAlign: 0.5,
                pruneGraft:      0.5,
                treeScale:       0.5,
                branchSlide:     0.5,
            },
            subtreeExpansionProb: 0.6,
            bandWidth: Infinity,
            thinning: 1,
            burnIn: 5000,
            logScaleBound: 0.5,
            maxBranchLength: 100,
            priorTerms: [exponentialBranchLengthPrior(1)],
            recordPerIter: true,
            progressInterval: 10000,
            ...statCheckpointConfig('_stat_db_mixed_labeled_long', alphabet, numIter),
        });

        const samples = result.trace.sampledHistories;
        const moveTypes = result.trace.perIterMoveType!;
        const accepts = result.trace.perIterAccepted!;
        const moveTypeNames = ['alignSubtree', 'pruneGraftAlign', 'pruneGraft', 'treeScale', 'branchSlide'];

        // Process incrementally, recording DB ratios at checkpoints
        const checkpoints = [100_000, 300_000, 500_000, 1_000_000];

        // We'll process samples; sample i corresponds to perIter index (burnIn + i).
        const burnIn = result.trace.burnInRecords;

        // For each checkpoint, freeze the per-move DB tables.
        // Track running counts incrementally so we can snapshot at any point.
        const timeInState = new Map<string, number>();
        const acceptedByMove = new Map<string, Map<string, number>>();
        for (const m of moveTypeNames) acceptedByMove.set(m, new Map());

        // Cache state keys for samples to avoid recomputing
        const sampleKeys: string[] = new Array(samples.length);
        sampleKeys[0] = stateKey(samples[0], leafMap, leafSet);
        timeInState.set(sampleKeys[0], 1);

        const cpSnapshots: Array<{
            iter: number;
            distinctStates: number;
            top: Array<[string, number]>;
            perPair: Array<{ i: string; j: string; nij: number; nji: number; ratio: number; perMove: Record<string, [number, number]> }>;
        }> = [];

        // Map state key -> short label, assigned as we encounter states (consistent across snapshots)
        const stateNames = new Map<string, string>();
        function nameOf(key: string): string {
            if (!stateNames.has(key)) {
                stateNames.set(key, `state_${String.fromCharCode(65 + stateNames.size)}`);
            }
            return stateNames.get(key)!;
        }

        let nextCpIdx = 0;
        for (let i = 1; i < samples.length; i++) {
            sampleKeys[i] = stateKey(samples[i], leafMap, leafSet);
            timeInState.set(sampleKeys[i], (timeInState.get(sampleKeys[i]) ?? 0) + 1);
            const iterIdx = burnIn + i;
            const moveType = moveTypes[iterIdx];
            const accepted = accepts[iterIdx];
            if (accepted && sampleKeys[i - 1] !== sampleKeys[i]) {
                const tk = `${sampleKeys[i - 1]}→${sampleKeys[i]}`;
                const map = acceptedByMove.get(moveType)!;
                map.set(tk, (map.get(tk) ?? 0) + 1);
            }

            // Snapshot at checkpoint?
            if (nextCpIdx < checkpoints.length && iterIdx + 1 === checkpoints[nextCpIdx]) {
                const top = [...timeInState.entries()].sort((a, b) => b[1] - a[1]).slice(0, 8);
                for (const [key,] of top) nameOf(key);
                const totalAcc = new Map<string, number>();
                for (const m of moveTypeNames) {
                    for (const [tk, n] of acceptedByMove.get(m)!) {
                        totalAcc.set(tk, (totalAcc.get(tk) ?? 0) + n);
                    }
                }
                const perPair: typeof cpSnapshots[number]['perPair'] = [];
                const topKeys = top.map(([k,]) => k);
                for (let ii = 0; ii < topKeys.length; ii++) {
                    for (let jj = ii + 1; jj < topKeys.length; jj++) {
                        const ki = topKeys[ii], kj = topKeys[jj];
                        const nij = totalAcc.get(`${ki}→${kj}`) ?? 0;
                        const nji = totalAcc.get(`${kj}→${ki}`) ?? 0;
                        if (nij + nji < 30) continue;
                        const perMove: Record<string, [number, number]> = {};
                        for (const m of moveTypeNames) {
                            const map = acceptedByMove.get(m)!;
                            const nij_m = map.get(`${ki}→${kj}`) ?? 0;
                            const nji_m = map.get(`${kj}→${ki}`) ?? 0;
                            if (nij_m + nji_m > 0) perMove[m] = [nij_m, nji_m];
                        }
                        perPair.push({
                            i: nameOf(ki),
                            j: nameOf(kj),
                            nij, nji,
                            ratio: nij / Math.max(nji, 1),
                            perMove,
                        });
                    }
                }
                cpSnapshots.push({
                    iter: checkpoints[nextCpIdx],
                    distinctStates: timeInState.size,
                    top: top.map(([k, n]) => [nameOf(k), n] as [string, number]),
                    perPair,
                });
                nextCpIdx++;
            }
        }

        // ---- Report ----
        // eslint-disable-next-line no-console
        console.log(`\n=== LONG-ITER labeled DB, ${numIter} iter, seed=${seed} ===`);
        // eslint-disable-next-line no-console
        console.log(`Per-move acceptance:`);
        for (const [m, stats] of result.trace.acceptanceRates) {
            // eslint-disable-next-line no-console
            console.log(`  ${m.padEnd(20)}: ${stats.accepted}/${stats.proposed} = ${(stats.accepted*100/Math.max(stats.proposed,1)).toFixed(1)}%`);
        }

        for (const cp of cpSnapshots) {
            // eslint-disable-next-line no-console
            console.log(`\n--- Checkpoint @ iter ${cp.iter.toLocaleString()} (distinct states: ${cp.distinctStates}) ---`);
            // eslint-disable-next-line no-console
            console.log(`  Top 8 visits: ${cp.top.map(([n, v]) => `${n}=${v}`).join(', ')}`);
            // eslint-disable-next-line no-console
            console.log(`  DB pairs (≥30 trans each direction):`);
            const sortedPairs = cp.perPair.slice().sort((a, b) =>
                Math.abs(Math.log(Math.max(b.ratio, 1e-9))) - Math.abs(Math.log(Math.max(a.ratio, 1e-9)))
            );
            for (const p of sortedPairs) {
                // eslint-disable-next-line no-console
                console.log(`    ${p.i} ↔ ${p.j}: TOTAL ${p.nij}/${p.nji} ratio=${p.ratio.toFixed(3)} |log|=${Math.abs(Math.log(Math.max(p.ratio,1e-9))).toFixed(3)}`);
                for (const [m, [nij_m, nji_m]] of Object.entries(p.perMove)) {
                    const ratio_m = nij_m / Math.max(nji_m, 1);
                    // eslint-disable-next-line no-console
                    console.log(`      ${m.padEnd(20)}: ${nij_m}/${nji_m} ratio=${ratio_m.toFixed(3)}`);
                }
            }
            const maxDev = cp.perPair.reduce((m, p) =>
                Math.max(m, Math.abs(Math.log(Math.max(p.ratio, 1e-9)))), 0
            );
            // eslint-disable-next-line no-console
            console.log(`  Max |log DB-ratio|: ${maxDev.toFixed(3)}`);
        }

        expect(samples.length).toBeGreaterThan(100);
    }, 36000000);  // 10 hours
});
