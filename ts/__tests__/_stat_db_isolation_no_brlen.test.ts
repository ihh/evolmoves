/**
 * Isolation experiment: mixed-move DB with treeScale and branchSlide
 * DISABLED.  Compare to `_stat_db_mixed_moves.test.ts` which has all
 * moves; if THIS test's DB is clean but mixed is broken, the issue
 * is in TreeScaling / BranchSliding (or in their interaction with
 * the discrete-state moves).
 *
 * Move weights: alignSubtree + pruneGraftAlign + pruneGraft only.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { parseBranch } from '../tree';
import { runMCMC } from '../mcmc-runner';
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

describe('DB isolation: mixed DISCRETE-state moves only (no treeScale/branchSlide)', () => {
    it('runs alignSubtree + pruneGraftAlign + pruneGraft chain, checks DB', async () => {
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
            const n = h0.nodeName.nameToNode.get(name)!;
            leafSet.add(n);
        }

        const seed = 20260523;
        const numIter = 100000;
        const result = await runMCMC(h0, {
            seed,
            numIterations: numIter,
            params,
            moveWeights: {
                alignSubtree:    1.0,
                pruneGraftAlign: 0.5,
                pruneGraft:      0.5,
                treeScale:       0.0,  // DISABLED
                branchSlide:     0.0,  // DISABLED
            },
            subtreeExpansionProb: 0.6,
            bandWidth: Infinity,
            thinning: 1,
            burnIn: 5000,
            logScaleBound: 0.0,
        });

        const samples = result.trace.sampledHistories;
        const timeInState = new Map<string, number>();
        const accepted = new Map<string, number>();
        let prevKey: string | null = null;
        for (const h of samples) {
            const key = stateKey(h, leafMap, leafSet);
            timeInState.set(key, (timeInState.get(key) ?? 0) + 1);
            if (prevKey !== null && prevKey !== key) {
                const transKey = `${prevKey}→${key}`;
                accepted.set(transKey, (accepted.get(transKey) ?? 0) + 1);
            }
            prevKey = key;
        }

        const accStats = result.trace.acceptanceRates;

        // eslint-disable-next-line no-console
        console.log(`\n=== DB isolation, DISCRETE-state moves only, ${numIter} iter, seed=${seed} ===`);
        // eslint-disable-next-line no-console
        console.log(`Per-move acceptance:`);
        for (const [moveType, stats] of accStats) {
            // eslint-disable-next-line no-console
            console.log(`  ${moveType.padEnd(20)}: ${stats.accepted}/${stats.proposed} = ${(stats.accepted*100/Math.max(stats.proposed,1)).toFixed(1)}%`);
        }
        // eslint-disable-next-line no-console
        console.log(`Distinct states visited: ${timeInState.size}`);

        const top = [...timeInState.entries()].sort((a, b) => b[1] - a[1]).slice(0, 10);
        // eslint-disable-next-line no-console
        console.log(`\nTop 10 visited states:`);
        let stateIdx = 0;
        const stateNames = new Map<string, string>();
        for (const [key, n] of top) {
            const name = `state_${String.fromCharCode(65 + stateIdx)}`;
            stateNames.set(key, name);
            stateIdx++;
            // eslint-disable-next-line no-console
            console.log(`  ${name} (visit ${n}, π_emp=${(n/samples.length).toFixed(4)}): ${key.slice(0,80)}`);
        }

        const dbRatios: Array<{ i: string; j: string; nij: number; nji: number; ratio: number }> = [];
        const minCount = 30;
        const topKeys = top.map(([k,]) => k);
        for (let ii = 0; ii < topKeys.length; ii++) {
            for (let jj = ii + 1; jj < topKeys.length; jj++) {
                const ki = topKeys[ii], kj = topKeys[jj];
                const nij = accepted.get(`${ki}→${kj}`) ?? 0;
                const nji = accepted.get(`${kj}→${ki}`) ?? 0;
                if (nij >= minCount && nji >= minCount) {
                    dbRatios.push({
                        i: stateNames.get(ki)!,
                        j: stateNames.get(kj)!,
                        nij, nji,
                        ratio: nij / Math.max(nji, 1),
                    });
                }
            }
        }
        // eslint-disable-next-line no-console
        console.log(`\nDB pairs with ≥30 transitions each direction: ${dbRatios.length}`);
        for (const d of dbRatios.sort((a, b) => (b.nij + b.nji) - (a.nij + a.nji))) {
            // eslint-disable-next-line no-console
            console.log(`  ${d.i} ↔ ${d.j}: N(i→j)=${d.nij}, N(j→i)=${d.nji}, ratio=${d.ratio.toFixed(3)}, |log|=${Math.abs(Math.log(d.ratio)).toFixed(3)}`);
        }
        const maxDev = dbRatios.reduce((m, x) => Math.max(m, Math.abs(Math.log(x.ratio))), 0);
        // eslint-disable-next-line no-console
        console.log(`  Max |log DB-ratio| across reliable pairs: ${maxDev.toFixed(3)}`);

        // Soft assertion: report only.  This is a diagnostic test.
        expect(samples.length).toBeGreaterThan(100);
    }, 3600000);
});
