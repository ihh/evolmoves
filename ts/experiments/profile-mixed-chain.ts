/**
 * Streaming DB diagnostic for the mixed-move MCMC chain.
 *
 * Replicates the chain config of `_stat_db_mixed_labeled_brlen` but
 * uses the `onSample` callback on `runMCMC` to compute the state keys
 * on-the-fly and discard the History reference, avoiding the
 * O(N × |H|) memory footprint that triggers GC thrash for large N.
 *
 * Reports DB ratios at TWO projections side-by-side:
 *   - `(topo, align)`            — matches `_stat_db_mixed_labeled`.
 *   - `(topo, align, blbin)`     — adds binned branch lengths.
 *
 * If the apparent violation in the marginal projection is slow mixing
 * on the unobserved branch-length coordinate, the joint projection
 * should be balanced even when the marginal projection looks
 * unbalanced.  If both projections show violations, the imbalance is
 * a real DB-violating bug and per-move breakdown localises it.
 *
 * Usage:
 *   NUM_ITER=100000 npx tsx ts/experiments/profile-mixed-chain.ts
 *   NUM_ITER=100000 SEED=20260524 npx tsx ts/experiments/profile-mixed-chain.ts
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { parseBranch } from '../tree';
import { runMCMC, MoveType } from '../mcmc-runner';
import { multiLeafMatchKey } from '../../experiments/oracle/boss-dp';

// Run from repo root: `npx tsx ts/experiments/profile-mixed-chain.ts`.
const FIXTURE_ROOT = path.join(
    process.cwd(), 'experiments', 'oracle', 'fixtures', 'cases',
);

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

async function main() {
    const NUM_ITER = parseInt(process.env.NUM_ITER ?? '100000', 10);
    const SEED = parseInt(process.env.SEED ?? '20260523', 10);
    const BURN_IN = Math.min(5000, Math.floor(NUM_ITER / 20));

    console.log(`Streaming-mixed-chain: ${NUM_ITER} iter, seed=${SEED}, burnIn=${BURN_IN}`);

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

    const moveTypeNames: MoveType[] = ['alignSubtree', 'pruneGraftAlign', 'pruneGraft', 'treeScale', 'branchSlide'];

    // ---- Streaming DB accumulators ----
    const timeTA = new Map<string, number>();
    const timeTAB = new Map<string, number>();
    const acceptedByMoveTA = new Map<MoveType, Map<string, number>>();
    const acceptedByMoveTAB = new Map<MoveType, Map<string, number>>();
    for (const m of moveTypeNames) {
        acceptedByMoveTA.set(m, new Map());
        acceptedByMoveTAB.set(m, new Map());
    }

    let prevTA: string | null = null;
    let prevTAB: string | null = null;
    let postBurnIterCount = 0;
    let lastReportMs = Date.now();
    const startMs = Date.now();

    // Direct-write log file to bypass `| tee | tail` pipe buffering.
    const PROGRESS_LOG = process.env.PROGRESS_LOG ?? '/tmp/diag-progress.log';
    fs.writeFileSync(PROGRESS_LOG, `Started ${new Date().toISOString()}: ${NUM_ITER} iter, seed=${SEED}\n`);
    const appendProgress = (line: string) => {
        fs.appendFileSync(PROGRESS_LOG, line + '\n');
    };

    const onSample = (h: History, iter: number, moveType: MoveType, accepted: boolean) => {
        if (iter < BURN_IN) return;
        postBurnIterCount++;
        const keyTA = `${topologyKey(h, leafSet)}::${alignmentKey(h, leafMap)}`;
        const keyTAB = `${keyTA}::${branchLengthBinKey(h, leafSet)}`;
        timeTA.set(keyTA, (timeTA.get(keyTA) ?? 0) + 1);
        timeTAB.set(keyTAB, (timeTAB.get(keyTAB) ?? 0) + 1);
        if (prevTA !== null && accepted) {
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

        // Progress heartbeat every 2k iter (small enough to flush more
        // often, and we get a tighter rate-curve to see scaling).
        if ((iter + 1) % 2000 === 0) {
            const now = Date.now();
            const elapsedMs = now - startMs;
            const sinceLast = now - lastReportMs;
            lastReportMs = now;
            const iterPerSec = 2000 / (sinceLast / 1000);
            const remainingIter = NUM_ITER - iter - 1;
            const remainingSec = remainingIter / iterPerSec;
            // Compute current sequence length (sum of leaf seq lengths).
            let totalSeqLen = 0;
            for (const [name] of leafMap) {
                const node = h.nodeName.nameToNode.get(name);
                if (node !== undefined) {
                    totalSeqLen += h.seqLen.get(node) ?? 0;
                }
            }
            const line = `  iter ${iter+1}/${NUM_ITER}: ${iterPerSec.toFixed(0)} iter/s, ETA ${remainingSec.toFixed(0)}s, elapsed ${(elapsedMs/1000).toFixed(0)}s, |TA|=${timeTA.size}, |TAB|=${timeTAB.size}, ΣseqLen=${totalSeqLen}`;
            console.log(line);
            appendProgress(line);
        }
    };

    // ---- Run chain ----
    const t0 = Date.now();
    const result = await runMCMC(h0, {
        seed: SEED,
        numIterations: NUM_ITER,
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
        burnIn: BURN_IN,
        logScaleBound: 0.5,
        onSample,
        skipSampledHistoriesStorage: true,
    });
    const t1 = Date.now();
    console.log(`\nChain complete: ${t1 - t0} ms total, ${postBurnIterCount} post-burn samples`);

    // ---- Report ----
    console.log(`\nPer-move acceptance:`);
    for (const [m, stats] of result.trace.acceptanceRates) {
        console.log(`  ${m.padEnd(20)}: ${stats.accepted}/${stats.proposed} = ${(stats.accepted*100/Math.max(stats.proposed,1)).toFixed(1)}%`);
    }
    console.log(`Distinct (topo,align):       ${timeTA.size}`);
    console.log(`Distinct (topo,align,blbin): ${timeTAB.size}`);

    reportDB('topo,align',       timeTA,  acceptedByMoveTA,  moveTypeNames, postBurnIterCount, 8,  30);
    reportDB('topo,align,blbin', timeTAB, acceptedByMoveTAB, moveTypeNames, postBurnIterCount, 12, 20);
}

function reportDB(
    label: string,
    timeInState: Map<string, number>,
    acceptedByMove: Map<MoveType, Map<string, number>>,
    moveTypeNames: MoveType[],
    samplesLen: number,
    topN: number,
    minFluxToShow: number,
): void {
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
}

void main();
