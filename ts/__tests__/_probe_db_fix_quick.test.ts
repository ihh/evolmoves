/**
 * Quick verification that the rootNode-as-Math.max fix in
 * `tryPruneGraftMove` eliminates the mixed-move DB violation.
 *
 * Same setup as `_stat_db_mixed_labeled.test.ts` but at 20k iter
 * (~2-3 min instead of ~13).  Reports per-move-type DB ratios on
 * top pairs; if the fix works, PGA's E↔F and A↔B ratios should
 * drop from 5.147 / 2.477 toward 1.0.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { parseBranch } from '../tree';
import { runMCMC } from '../mcmc-runner';
import { multiLeafMatchKey } from '../../experiments/oracle/boss-dp';

const FIXTURE_ROOT = path.join(
    __dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases',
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

describe('Quick DB-fix verification (20k iter mixed-move with fix)', () => {
    it('runs production config, breaks accepted-flux down by move type', () => {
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
        const numIter = 20_000;
        const result = runMCMC(h0, {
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
            burnIn: 2000,
            logScaleBound: 0.5,
            recordPerIter: true,
        });

        const samples = result.trace.sampledHistories;
        const moveTypes = result.trace.perIterMoveType!;
        const accepts = result.trace.perIterAccepted!;
        const moveTypeNames = ['alignSubtree', 'pruneGraftAlign', 'pruneGraft', 'treeScale', 'branchSlide'];

        const timeInState = new Map<string, number>();
        const acceptedByMove = new Map<string, Map<string, number>>();
        for (const m of moveTypeNames) acceptedByMove.set(m, new Map());

        let prevKey: string | null = stateKey(samples[0], leafMap, leafSet);
        timeInState.set(prevKey, 1);

        for (let i = 1; i < samples.length; i++) {
            const key = stateKey(samples[i], leafMap, leafSet);
            timeInState.set(key, (timeInState.get(key) ?? 0) + 1);
            const iterIdx = result.trace.burnInRecords + i;
            const moveType = moveTypes[iterIdx];
            const accepted = accepts[iterIdx];
            if (accepted && prevKey !== key) {
                const map = acceptedByMove.get(moveType)!;
                const tk = `${prevKey}→${key}`;
                map.set(tk, (map.get(tk) ?? 0) + 1);
            }
            prevKey = key;
        }

        // eslint-disable-next-line no-console
        console.log(`\n=== Quick DB-fix verification, ${numIter} iter, seed=${seed} ===`);
        for (const [m, stats] of result.trace.acceptanceRates) {
            // eslint-disable-next-line no-console
            console.log(`  ${m.padEnd(20)}: ${stats.accepted}/${stats.proposed} = ${(stats.accepted*100/Math.max(stats.proposed,1)).toFixed(1)}%`);
        }

        const top = [...timeInState.entries()].sort((a, b) => b[1] - a[1]).slice(0, 8);
        const stateNames = new Map<string, string>();
        for (let i = 0; i < top.length; i++) {
            stateNames.set(top[i][0], `state_${String.fromCharCode(65 + i)}`);
        }

        const totalAccepted = new Map<string, number>();
        for (const m of moveTypeNames) {
            const map = acceptedByMove.get(m)!;
            for (const [tk, n] of map) {
                totalAccepted.set(tk, (totalAccepted.get(tk) ?? 0) + n);
            }
        }

        // eslint-disable-next-line no-console
        console.log(`\nPer-pair DB ratios (TOTAL and per-move):`);
        const topKeys = top.map(([k,]) => k);
        let maxDev = 0;
        let pairCount = 0;
        for (let ii = 0; ii < topKeys.length; ii++) {
            for (let jj = ii + 1; jj < topKeys.length; jj++) {
                const ki = topKeys[ii], kj = topKeys[jj];
                const nij = totalAccepted.get(`${ki}→${kj}`) ?? 0;
                const nji = totalAccepted.get(`${kj}→${ki}`) ?? 0;
                if (nij + nji < 20) continue;
                pairCount++;
                const totRatio = nij / Math.max(nji, 1);
                const dev = Math.abs(Math.log(Math.max(totRatio, 1e-9)));
                maxDev = Math.max(maxDev, dev);
                const iName = stateNames.get(ki)!;
                const jName = stateNames.get(kj)!;
                // eslint-disable-next-line no-console
                console.log(`\n  ${iName} ↔ ${jName}: TOTAL ${nij}/${nji} ratio=${totRatio.toFixed(3)} |log|=${dev.toFixed(3)}`);
                for (const m of moveTypeNames) {
                    const map = acceptedByMove.get(m)!;
                    const nij_m = map.get(`${ki}→${kj}`) ?? 0;
                    const nji_m = map.get(`${kj}→${ki}`) ?? 0;
                    if (nij_m + nji_m === 0) continue;
                    const ratio_m = nij_m / Math.max(nji_m, 1);
                    // eslint-disable-next-line no-console
                    console.log(`    ${m.padEnd(20)} ${nij_m.toString().padStart(5)} / ${nji_m.toString().padStart(5)}   ratio=${ratio_m.toFixed(3)}`);
                }
            }
        }
        // eslint-disable-next-line no-console
        console.log(`\nMax |log DB-ratio| (TOTAL) across ${pairCount} reliable pairs: ${maxDev.toFixed(3)}`);

        expect(samples.length).toBeGreaterThan(100);
    }, 600000);
});
