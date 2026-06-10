/**
 * Mixed-move DB diagnostic with branch-length-binned state.
 *
 * Companion to `_stat_db_mixed_labeled.test.ts`.  That test labels
 * states by (topology, leaf-alignment matches) only.  The working
 * hypothesis (user, 2026-05) is that the apparent DB violation it
 * exhibits is a slow-mixing artefact on the unobserved branch-length
 * coordinate, not a probability bug.
 *
 * This test extends the state key with binned branch lengths.  Two
 * outcomes distinguish the hypotheses:
 *
 *   1. Slow-mixing on branch lengths.  The (topology, alignment)-
 *      projected DB still shows violations (matching the older test),
 *      but the (topology, alignment, blbin)-joint DB shows balanced
 *      flux at the finer granularity — the apparent imbalance was a
 *      finite-sample relaxation, not a bug.  As bin width shrinks the
 *      violation should keep shrinking.
 *
 *   2. Real DB-violating bug.  The violation persists at the finer
 *      granularity and is invariant to bin width and chain length.
 *      Then the per-move breakdown localises the culprit move.
 *
 * The test reports both projections side-by-side in the same chain
 * output so they can be compared directly without re-running.
 *
 * Branches are identified by the bipartition they induce on leaf set,
 * giving a topology-relative canonical identifier (stable across
 * re-rootings within a topology, but distinct across topologies).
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
import { statCheckpointConfig } from './__test_helpers__/stat-checkpoint';
import { multiLeafMatchKey } from '../../experiments/oracle/boss-dp';

const FIXTURE_ROOT = path.join(
    __dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases',
);

// Geometric bin edges, in nat units of branch length.  Spans ~0.025 to
// ~3.2 in factor-of-2 steps; outside the extreme edges falls in bin 0
// or bin (edges.length).  Chosen so the fixture's t[A]=0.25, t[B]=0.55,
// t[P]=0.12, t[C]=0.80 each land in a distinct bin at the prior, and
// branch-sliding (logScaleBound=0.5 ⇒ factor up to e^0.5≈1.65 per step)
// can step between adjacent bins easily.
const BL_BIN_EDGES = [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0];

function blbin(len: number): number {
    let i = 0;
    while (i < BL_BIN_EDGES.length && len >= BL_BIN_EDGES[i]) i++;
    return i;
}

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

function bipartitionOfBranch(h: History, a: number, b: number, leafSet: Set<number>): string {
    const leavesA = collectLeavesViaDFS(h, a, b, leafSet);
    const leavesB = collectLeavesViaDFS(h, b, a, leafSet);
    const sA = [...leavesA].sort().join(',');
    const sB = [...leavesB].sort().join(',');
    return sA < sB ? `${sA}|${sB}` : `${sB}|${sA}`;
}

function topologyKey(h: History, leafSet: Set<number>): string {
    const bipartitions: string[] = [];
    for (const bk of h.tree) {
        const [a, b] = parseBranch(bk);
        bipartitions.push(bipartitionOfBranch(h, a, b, leafSet));
    }
    bipartitions.sort();
    return bipartitions.join(';');
}

function branchLengthBinKey(h: History, leafSet: Set<number>): string {
    // For each branch, emit "(bipartition):bin" so the result is a
    // topology-relative canonical fingerprint of the binned branch
    // lengths.
    const entries: string[] = [];
    for (const bk of h.tree) {
        const [a, b] = parseBranch(bk);
        const bip = bipartitionOfBranch(h, a, b, leafSet);
        const len = h.branchLength.get(bk)!;
        entries.push(`${bip}:${blbin(len)}`);
    }
    entries.sort();
    return entries.join(';');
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

function stateKeyTA(h: History, leafMap: Map<string, number>, leafSet: Set<number>): string {
    // (topology, alignment) — matches the existing labeled test.
    return `${topologyKey(h, leafSet)}::${alignmentKey(h, leafMap)}`;
}

function stateKeyTAB(h: History, leafMap: Map<string, number>, leafSet: Set<number>): string {
    // (topology, alignment, branch-length-bin) — the extended state.
    return `${topologyKey(h, leafSet)}::${alignmentKey(h, leafMap)}::${branchLengthBinKey(h, leafSet)}`;
}

function reportDB(
    label: string,
    timeInState: Map<string, number>,
    acceptedByMove: Map<string, Map<string, number>>,
    moveTypeNames: string[],
    samplesLen: number,
    topN: number,
    minFluxToShow: number,
): void {
    /* eslint-disable no-console */
    const top = [...timeInState.entries()].sort((a, b) => b[1] - a[1]).slice(0, topN);
    const stateNames = new Map<string, string>();
    for (let i = 0; i < top.length; i++) {
        stateNames.set(top[i][0], `${label}_${String.fromCharCode(65 + i)}`);
    }
    console.log(`\n--- ${label}: top ${top.length} states (out of ${timeInState.size}) ---`);
    for (const [key, n] of top) {
        console.log(`  ${stateNames.get(key)} (visit ${n}, π_emp=${(n/samplesLen).toFixed(4)}): ${key.slice(0,140)}`);
    }

    const totalAccepted = new Map<string, number>();
    for (const m of moveTypeNames) {
        const map = acceptedByMove.get(m)!;
        for (const [tk, n] of map) {
            totalAccepted.set(tk, (totalAccepted.get(tk) ?? 0) + n);
        }
    }

    console.log(`\n--- ${label}: DB at top state pairs (TOTAL and per move type) ---`);
    const topKeys = top.map(([k,]) => k);
    let logRatios: number[] = [];
    for (let ii = 0; ii < topKeys.length; ii++) {
        for (let jj = ii + 1; jj < topKeys.length; jj++) {
            const ki = topKeys[ii], kj = topKeys[jj];
            const nij = totalAccepted.get(`${ki}→${kj}`) ?? 0;
            const nji = totalAccepted.get(`${kj}→${ki}`) ?? 0;
            if (nij + nji < minFluxToShow) continue;
            const totRatio = nij / Math.max(nji, 1);
            const absLog = Math.abs(Math.log(Math.max(totRatio, 1e-9)));
            logRatios.push(absLog);
            const iName = stateNames.get(ki)!;
            const jName = stateNames.get(kj)!;
            console.log(`\n  ${iName} ↔ ${jName}: TOTAL ${nij}/${nji} ratio=${totRatio.toFixed(3)} |log|=${absLog.toFixed(3)}`);
            for (const m of moveTypeNames) {
                const map = acceptedByMove.get(m)!;
                const nij_m = map.get(`${ki}→${kj}`) ?? 0;
                const nji_m = map.get(`${kj}→${ki}`) ?? 0;
                if (nij_m + nji_m === 0) continue;
                const ratio_m = nij_m / Math.max(nji_m, 1);
                const m_label = `${m}:`;
                console.log(`    ${m_label.padEnd(21)} ${nij_m.toString().padStart(5)} / ${nji_m.toString().padStart(5)}   ratio=${ratio_m.toFixed(3)}`);
            }
        }
    }
    if (logRatios.length > 0) {
        const mean = logRatios.reduce((a,b)=>a+b,0) / logRatios.length;
        const max = Math.max(...logRatios);
        console.log(`\n--- ${label}: |log ratio| summary over ${logRatios.length} pairs: mean=${mean.toFixed(3)}, max=${max.toFixed(3)} ---`);
    } else {
        console.log(`\n--- ${label}: no state pairs with flux ≥ ${minFluxToShow} ---`);
    }
    /* eslint-enable no-console */
}

describe('Mixed-move DB with per-move-type labeling AND branch-length binning', () => {
    it('reports both (topo,align) and (topo,align,blbin) projections', async () => {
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
        const numIter = 100000;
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
            maxBranchLength: 100,
            priorTerms: [exponentialBranchLengthPrior(1)],
            recordPerIter: true,
            progressInterval: 5000,
            ...statCheckpointConfig('_stat_db_mixed_labeled_brlen', alphabet, numIter),
        });

        const samples = result.trace.sampledHistories;
        const moveTypes = result.trace.perIterMoveType!;
        const accepts = result.trace.perIterAccepted!;
        const moveTypeNames = ['alignSubtree', 'pruneGraftAlign', 'pruneGraft', 'treeScale', 'branchSlide'];

        // Two parallel accumulations: one keyed on (topo, align), one on
        // (topo, align, blbin).  They use the same chain output so any
        // difference is purely a function of the projection.
        const timeTA = new Map<string, number>();
        const timeTAB = new Map<string, number>();
        const acceptedByMoveTA = new Map<string, Map<string, number>>();
        const acceptedByMoveTAB = new Map<string, Map<string, number>>();
        for (const m of moveTypeNames) {
            acceptedByMoveTA.set(m, new Map());
            acceptedByMoveTAB.set(m, new Map());
        }

        let prevTA = stateKeyTA(samples[0], leafMap, leafSet);
        let prevTAB = stateKeyTAB(samples[0], leafMap, leafSet);
        timeTA.set(prevTA, 1);
        timeTAB.set(prevTAB, 1);

        for (let i = 1; i < samples.length; i++) {
            const keyTA = stateKeyTA(samples[i], leafMap, leafSet);
            const keyTAB = stateKeyTAB(samples[i], leafMap, leafSet);
            timeTA.set(keyTA, (timeTA.get(keyTA) ?? 0) + 1);
            timeTAB.set(keyTAB, (timeTAB.get(keyTAB) ?? 0) + 1);
            const iterIdx = result.trace.burnInRecords + i;
            const moveType = moveTypes[iterIdx];
            const accepted = accepts[iterIdx];
            if (accepted) {
                if (prevTA !== keyTA) {
                    const map = acceptedByMoveTA.get(moveType)!;
                    const tk = `${prevTA}→${keyTA}`;
                    map.set(tk, (map.get(tk) ?? 0) + 1);
                }
                if (prevTAB !== keyTAB) {
                    const map = acceptedByMoveTAB.get(moveType)!;
                    const tk = `${prevTAB}→${keyTAB}`;
                    map.set(tk, (map.get(tk) ?? 0) + 1);
                }
            }
            prevTA = keyTA;
            prevTAB = keyTAB;
        }

        /* eslint-disable no-console */
        console.log(`\n=== Mixed-move DB with brlen binning, ${numIter} iter, seed=${seed} ===`);
        console.log(`Bin edges: [${BL_BIN_EDGES.join(', ')}] → ${BL_BIN_EDGES.length + 1} bins`);
        console.log(`Per-move acceptance:`);
        for (const [m, stats] of result.trace.acceptanceRates) {
            console.log(`  ${m.padEnd(20)}: ${stats.accepted}/${stats.proposed} = ${(stats.accepted*100/Math.max(stats.proposed,1)).toFixed(1)}%`);
        }
        console.log(`Distinct states under (topo,align):       ${timeTA.size}`);
        console.log(`Distinct states under (topo,align,blbin):  ${timeTAB.size}`);
        /* eslint-enable no-console */

        reportDB('topo,align',       timeTA,  acceptedByMoveTA,  moveTypeNames, samples.length, 8,  30);
        reportDB('topo,align,blbin', timeTAB, acceptedByMoveTAB, moveTypeNames, samples.length, 12, 20);

        expect(samples.length).toBeGreaterThan(100);
    }, 3600000);
});
