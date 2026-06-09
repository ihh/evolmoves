/**
 * Multi-chain convergence diagnostic for the mixed-move chain.
 *
 * Runs K=4 independent chains from different seeds, each at 50k iter.
 * For each top state, reports π_emp per chain.  If chains agree, the
 * chains have converged; if they disagree, mixing is slow (per-state
 * convergence is heterogeneous).
 *
 * Also computes per-chain DB ratios on top pairs and reports
 * coefficient-of-variation (CV) of those ratios across chains: high
 * CV means the empirical DB depends on the chain (= slow mixing),
 * low CV means it's the same across chains (= structural).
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

describe('Multi-chain convergence: 4 chains × 50k iter, mixed-move', () => {
    it('compares per-state π_emp + per-pair DB across chains', async () => {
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

        const seeds = [20260523, 12345, 99001, 77777];
        const numIter = 50_000;
        const moveTypeNames = ['alignSubtree', 'pruneGraftAlign', 'pruneGraft', 'treeScale', 'branchSlide'];

        const chains: Array<{
            seed: number;
            timeInState: Map<string, number>;
            acceptedByMove: Map<string, Map<string, number>>;
            samplesLen: number;
        }> = [];

        for (const seed of seeds) {
            const result = await runMCMC(h0, {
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
                recordPerIter: true,
            });

            const samples = result.trace.sampledHistories;
            const moveTypes = result.trace.perIterMoveType!;
            const accepts = result.trace.perIterAccepted!;
            const burnIn = result.trace.burnInRecords;

            const timeInState = new Map<string, number>();
            const acceptedByMove = new Map<string, Map<string, number>>();
            for (const m of moveTypeNames) acceptedByMove.set(m, new Map());

            let prevKey: string | null = null;
            for (let i = 0; i < samples.length; i++) {
                const key = stateKey(samples[i], leafMap, leafSet);
                timeInState.set(key, (timeInState.get(key) ?? 0) + 1);
                if (i > 0 && prevKey !== null && prevKey !== key) {
                    const iterIdx = burnIn + i;
                    const moveType = moveTypes[iterIdx];
                    const accepted = accepts[iterIdx];
                    if (accepted) {
                        const tk = `${prevKey}→${key}`;
                        const map = acceptedByMove.get(moveType)!;
                        map.set(tk, (map.get(tk) ?? 0) + 1);
                    }
                }
                prevKey = key;
            }

            chains.push({ seed, timeInState, acceptedByMove, samplesLen: samples.length });
        }

        // ---- Collect union of top states across chains ----
        const allStateVisits = new Map<string, number>();
        for (const c of chains) {
            for (const [k, n] of c.timeInState) {
                allStateVisits.set(k, (allStateVisits.get(k) ?? 0) + n);
            }
        }
        const top = [...allStateVisits.entries()].sort((a, b) => b[1] - a[1]).slice(0, 8);
        const stateNames = new Map<string, string>();
        for (let i = 0; i < top.length; i++) {
            stateNames.set(top[i][0], `state_${String.fromCharCode(65 + i)}`);
        }

        // ---- Per-chain π_emp per state ----
        // eslint-disable-next-line no-console
        console.log(`\n=== Multi-chain convergence (${seeds.length} chains × ${numIter} iter) ===`);
        // eslint-disable-next-line no-console
        console.log(`\nPer-chain π_emp per state:`);
        // eslint-disable-next-line no-console
        console.log(`  state    ${seeds.map(s => `seed=${s}`.padEnd(14)).join('  ')}  mean    CV`);
        for (const [key,] of top) {
            const name = stateNames.get(key)!;
            const pis = chains.map(c => (c.timeInState.get(key) ?? 0) / c.samplesLen);
            const mean = pis.reduce((a, b) => a + b, 0) / pis.length;
            const variance = pis.reduce((s, p) => s + (p - mean) ** 2, 0) / pis.length;
            const sd = Math.sqrt(variance);
            const cv = mean > 0 ? sd / mean : 0;
            // eslint-disable-next-line no-console
            console.log(`  ${name}  ${pis.map(p => p.toFixed(4).padEnd(14)).join('  ')}  ${mean.toFixed(4)}  ${cv.toFixed(3)}`);
        }

        // ---- Per-chain DB ratios on top pairs ----
        // eslint-disable-next-line no-console
        console.log(`\nPer-chain DB ratios (TOTAL across move types) for top pairs:`);
        // eslint-disable-next-line no-console
        console.log(`  pair          ${seeds.map(s => `seed=${s}`.padEnd(20)).join('  ')}`);
        const topKeys = top.map(([k,]) => k);
        for (let ii = 0; ii < topKeys.length; ii++) {
            for (let jj = ii + 1; jj < topKeys.length; jj++) {
                const ki = topKeys[ii], kj = topKeys[jj];
                const perChainData = chains.map(c => {
                    let nij = 0, nji = 0;
                    for (const m of moveTypeNames) {
                        const map = c.acceptedByMove.get(m)!;
                        nij += map.get(`${ki}→${kj}`) ?? 0;
                        nji += map.get(`${kj}→${ki}`) ?? 0;
                    }
                    return { nij, nji, ratio: nij / Math.max(nji, 1) };
                });
                const totalN = perChainData.reduce((s, d) => s + d.nij + d.nji, 0);
                if (totalN < 100) continue;
                const iName = stateNames.get(ki)!;
                const jName = stateNames.get(kj)!;
                const ratios = perChainData.map(d => d.ratio);
                const meanRatio = ratios.reduce((a, b) => a + b, 0) / ratios.length;
                const sdRatio = Math.sqrt(ratios.reduce((s, r) => s + (r - meanRatio) ** 2, 0) / ratios.length);
                const cv = meanRatio > 0 ? sdRatio / meanRatio : 0;
                const cells = perChainData.map(d => `${d.nij}/${d.nji}=${d.ratio.toFixed(2)}`.padEnd(20));
                // eslint-disable-next-line no-console
                console.log(`  ${iName} ↔ ${jName}   ${cells.join('  ')}  CV=${cv.toFixed(3)}`);
            }
        }

        // ---- Summary: per-pair PER-MOVE DB across chains ----
        // eslint-disable-next-line no-console
        console.log(`\nPer-move DB ratios across chains for worst-imbalance pairs:`);
        const pairRatios: Array<{ ki: string; kj: string; iName: string; jName: string; perChainTotal: Array<{ nij: number; nji: number; ratio: number }> }> = [];
        for (let ii = 0; ii < topKeys.length; ii++) {
            for (let jj = ii + 1; jj < topKeys.length; jj++) {
                const ki = topKeys[ii], kj = topKeys[jj];
                const data = chains.map(c => {
                    let nij = 0, nji = 0;
                    for (const m of moveTypeNames) {
                        const map = c.acceptedByMove.get(m)!;
                        nij += map.get(`${ki}→${kj}`) ?? 0;
                        nji += map.get(`${kj}→${ki}`) ?? 0;
                    }
                    return { nij, nji, ratio: nij / Math.max(nji, 1) };
                });
                const totalN = data.reduce((s, d) => s + d.nij + d.nji, 0);
                if (totalN < 100) continue;
                pairRatios.push({ ki, kj, iName: stateNames.get(ki)!, jName: stateNames.get(kj)!, perChainTotal: data });
            }
        }

        // Sort by max |log ratio| across chains
        pairRatios.sort((a, b) => {
            const am = Math.max(...a.perChainTotal.map(d => Math.abs(Math.log(Math.max(d.ratio, 1e-9)))));
            const bm = Math.max(...b.perChainTotal.map(d => Math.abs(Math.log(Math.max(d.ratio, 1e-9)))));
            return bm - am;
        });

        for (const pr of pairRatios.slice(0, 5)) {
            // eslint-disable-next-line no-console
            console.log(`\n  ${pr.iName} ↔ ${pr.jName}:`);
            for (const m of moveTypeNames) {
                const perChain = chains.map(c => {
                    const map = c.acceptedByMove.get(m)!;
                    const nij = map.get(`${pr.ki}→${pr.kj}`) ?? 0;
                    const nji = map.get(`${pr.kj}→${pr.ki}`) ?? 0;
                    return { nij, nji, ratio: nij / Math.max(nji, 1) };
                });
                const totalN = perChain.reduce((s, d) => s + d.nij + d.nji, 0);
                if (totalN === 0) continue;
                const cells = perChain.map(d => `${d.nij}/${d.nji}=${d.ratio.toFixed(2)}`.padEnd(20));
                // eslint-disable-next-line no-console
                console.log(`    ${m.padEnd(20)} ${cells.join('  ')}`);
            }
        }

        expect(chains.length).toBe(seeds.length);
    }, 3600000 * 2);  // up to 2 hours
});
