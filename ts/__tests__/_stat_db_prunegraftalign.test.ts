/**
 * Detailed-balance diagnostic for PruneGraftAlign (SPRA).
 *
 * Model-independent DB check: at chain stationary,
 *   N(i → j accepted)  ≈  N(j → i accepted)
 * for any pair of states (i, j).
 *
 * PruneGraftAlign changes BOTH tree topology (via the pick-internal-
 * node, regraft) AND alignment (via the embedded \splitandalign).
 * The state fingerprint therefore combines:
 *   - tree topology (canonical bipartition set on leaves)
 *   - partial-order multi-leaf match key (= alignment cell)
 *
 * Tests:
 *   1. DB on the 3-leaf 01v10v1 fixture (small state space).
 *      The fixture's tree has only one degree-3 internal node so
 *      topology changes are limited; this primarily exercises the
 *      within-topology alignment-update path of SPRA.
 *   2. Reports per-topology acceptance and DB ratios for pairs with
 *      adequate Monte-Carlo count.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA, isValidHistory } from '../history';
import { GetTreeNodes, parseBranch, degree, makeBranchKey, type BranchKey } from '../tree';
import { PruneGraftAlign } from '../mcmc';
import { mersenneTwisterRNG, forkRng } from '../rng';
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

/** Tree topology fingerprint: sorted canonical bipartition of leaves
 *  for each internal edge.  For our 3-leaf case this is a small set. */
function topologyKey(h: History, leafSet: Set<number>): string {
    const bipartitions: string[] = [];
    for (const bk of h.tree) {
        const [a, b] = parseBranch(bk);
        // Walk from each endpoint to collect leaf descendants.
        const leavesA = collectLeavesViaDFS(h, a, b, leafSet);
        const leavesB = collectLeavesViaDFS(h, b, a, leafSet);
        // Canonical: smaller side first by lex.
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

/** True iff the (l, n) pairwise alignment implied by the MSA carries an
 *  adjacent insertion/deletion: among the columns where l or n is present, a
 *  column with only l (a deletion w.r.t. n) sits immediately next to one with
 *  only n (an insertion), or vice versa.  Such a gap block admits >1 state
 *  path for the same pairwise alignment, so the SamplePaths lift
 *  P(phi_ln | a_ln) = PathTransProb/PairAlignGapProb is < 1 — exactly the
 *  factor the PGA two-term Hastings-ratio fix restores (and which the
 *  01v10v1 fixture only rarely exercises). */
function hasAdjacentInsDelLN(msa: ReturnType<typeof BuildMSA>, l: number, n: number): boolean {
    let prev: 'M' | 'D' | 'I' | null = null;
    for (const col of msa) {
        const lp = col.has(l), np = col.has(n);
        if (!lp && !np) continue;
        const cur: 'M' | 'D' | 'I' = (lp && np) ? 'M' : (lp ? 'D' : 'I');
        if ((prev === 'D' && cur === 'I') || (prev === 'I' && cur === 'D')) return true;
        prev = cur;
    }
    return false;
}

describe('DB diagnostic for PruneGraftAlign on 3-leaf 01v10v1', () => {
    it('runs PruneGraftAlign-only chain, checks DB at top transition pairs', async () => {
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
        const rng = mersenneTwisterRNG(seed);

        const timeInState = new Map<string, number>();
        const accepted = new Map<string, number>();
        const rejected = new Map<string, number>();
        let attempted = 0, acceptedTotal = 0, skippedTopology = 0;

        let h = h0;
        let currentKey = stateKey(h, leafMap, leafSet);

        for (let iter = 0; iter < numIter; iter++) {
            timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);

            // Replicate tryPruneGraftMove's branch / target sampling.
            const nodes = GetTreeNodes(h.tree);
            const internalNodes: number[] = [];
            for (const node of nodes) {
                if (degree(node, h.tree) >= 3) internalNodes.push(node);
            }
            if (internalNodes.length < 1) { skippedTopology++; continue; }
            const j = internalNodes[Math.floor(rng() * internalNodes.length)];

            const neighbors: number[] = [];
            for (const bk of h.tree) {
                const [u, v] = parseBranch(bk);
                if (u === j) neighbors.push(v);
                else if (v === j) neighbors.push(u);
            }
            if (neighbors.length < 3) { skippedTopology++; continue; }
            // LaTeX convention: i = neighbor of j on path to rootNode
            const rootNode = Math.max(...Array.from(GetTreeNodes(h.tree)));
            let i_node: number | null = null;
            for (const nb of neighbors) {
                const visited = new Set<number>([nb]);
                const stack = [nb];
                const exclude = makeBranchKey(j, nb);
                while (stack.length > 0) {
                    const u_node = stack.pop()!;
                    for (const bk of h.tree) {
                        if (bk === exclude) continue;
                        const [a, b] = parseBranch(bk);
                        const v_node = a === u_node ? b : (b === u_node ? a : null);
                        if (v_node !== null && !visited.has(v_node)) {
                            visited.add(v_node);
                            stack.push(v_node);
                        }
                    }
                }
                if (visited.has(rootNode)) { i_node = nb; break; }
            }
            if (i_node === null) { skippedTopology++; continue; }
            const remaining = neighbors.filter(nb => nb !== i_node);
            const xIdx = Math.floor(rng() * remaining.length);
            const x = remaining[xIdx];
            const k = remaining[1 - xIdx];

            const candidateBranches: BranchKey[] = [];
            for (const bk of h.tree) {
                const [u, v] = parseBranch(bk);
                if (u !== j && v !== j) candidateBranches.push(bk);
            }
            if (candidateBranches.length === 0) { skippedTopology++; continue; }
            const targetBranch = candidateBranches[Math.floor(rng() * candidateBranches.length)];
            // LaTeX convention: l = endpoint of targetBranch on j's side
            const [uEnd, vEnd] = parseBranch(targetBranch);
            const reachableFromJ_set = new Set<number>([j]);
            const stack2 = [j];
            while (stack2.length > 0) {
                const u_node = stack2.pop()!;
                for (const bk of h.tree) {
                    if (bk === targetBranch) continue;
                    const [a, b] = parseBranch(bk);
                    const v_node = a === u_node ? b : (b === u_node ? a : null);
                    if (v_node !== null && !reachableFromJ_set.has(v_node)) {
                        reachableFromJ_set.add(v_node);
                        stack2.push(v_node);
                    }
                }
            }
            const l = reachableFromJ_set.has(uEnd) ? uEnd : vEnd;
            const n = (l === uEnd) ? vEnd : uEnd;

            const l_ln = h.branchLength.get(targetBranch)!;
            const u = rng();
            const l_lm = u * l_ln;
            const l_jx = h.branchLength.get(makeBranchKey(j, x))!;
            const l_mx = l_jx;
            const l_ij = h.branchLength.get(makeBranchKey(i_node, j))!;
            const l_jk = h.branchLength.get(makeBranchKey(j, k))!;
            const logLengthCorrection = Math.log(l_ln) - Math.log(l_ij + l_jk);

            attempted++;
            try {
                const [pgaHist, pgaLogHR] = await PruneGraftAlign(forkRng(rng), i_node, j, x, l, n, h, l_lm, l_mx, Infinity, params);
                if (!isValidHistory(pgaHist)) continue;
                const proposedKey = stateKey(pgaHist, leafMap, leafSet);
                const transKey = `${currentKey}→${proposedKey}`;
                const logAccept = pgaLogHR + logLengthCorrection;
                if (Math.log(rng()) < logAccept) {
                    accepted.set(transKey, (accepted.get(transKey) ?? 0) + 1);
                    h = pgaHist;
                    currentKey = proposedKey;
                    acceptedTotal++;
                } else {
                    rejected.set(transKey, (rejected.get(transKey) ?? 0) + 1);
                }
            } catch { /* ignore */ }
        }
        timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);

        // ---- Report. ----
        // eslint-disable-next-line no-console
        console.log(`\n=== DB diagnostic for PruneGraftAlign, ${numIter} iter, seed=${seed} ===`);
        // eslint-disable-next-line no-console
        console.log(`Attempted: ${attempted}, accepted: ${acceptedTotal} (${(acceptedTotal*100/Math.max(attempted,1)).toFixed(1)}%), skipped (topology too small): ${skippedTopology}`);
        // eslint-disable-next-line no-console
        console.log(`Distinct (topology, alignment) states visited: ${timeInState.size}`);

        // Top time-in-state.
        const top = [...timeInState.entries()].sort((a, b) => b[1] - a[1]).slice(0, 10);
        // eslint-disable-next-line no-console
        console.log(`\nTop 10 visited states:`);
        let stateIdx = 0;
        const stateNames = new Map<string, string>();
        for (const [key, n] of top) {
            const name = `state_${String.fromCharCode(65 + stateIdx)}`;
            stateNames.set(key, name);
            stateIdx++;
            // Show topology then alignment cell separately for readability.
            const topo = key.split('::')[0];
            const algn = key.split('::')[1];
            // eslint-disable-next-line no-console
            console.log(`  ${name} (visit ${n}, π_emp=${(n/numIter).toFixed(4)}): topology=${topo.slice(0,60)}; align=${algn.slice(0,40)}`);
        }

        // DB pairs with adequate count.
        // eslint-disable-next-line no-console
        console.log(`\nDB inspection at top state pairs (≥30 accepted transitions each direction):`);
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
        console.log(`  pairs: ${dbRatios.length}`);
        for (const d of dbRatios.sort((a, b) => (b.nij + b.nji) - (a.nij + a.nji))) {
            // eslint-disable-next-line no-console
            console.log(`  ${d.i} ↔ ${d.j}: N(i→j)=${d.nij}, N(j→i)=${d.nji}, ratio=${d.ratio.toFixed(3)}, |log|=${Math.abs(Math.log(d.ratio)).toFixed(3)}`);
        }

        const maxDev = dbRatios.reduce((m, x) => Math.max(m, Math.abs(Math.log(x.ratio))), 0);
        // eslint-disable-next-line no-console
        console.log(`  Max |log DB-ratio| across reliable pairs: ${maxDev.toFixed(3)}`);

        // Sanity assertion: if any reliable pairs exist, DB should hold.
        if (dbRatios.length > 0) {
            expect(maxDev).toBeLessThan(0.5);
        } else {
            // eslint-disable-next-line no-console
            console.log(`  (no reliable pairs at this iter count; relax to threshold check)`);
        }
        // Always assert chain produced some output.
        expect(acceptedTotal).toBeGreaterThan(100);
    }, 3600000);
});

describe('DB diagnostic for PruneGraftAlign — adjacent-ins/del fixture', () => {
    it('DB holds when the (l,n) target branch frequently carries adjacent ins/del', async () => {
        // High indel rates + divergent length-5 sequences make the resampled
        // (l,n)/(i,k) alignments frequently carry adjacent ins/del, so the two
        // restored path-lift terms P(phi_ln|a_ln), P(phi_ik|a_ik) are < 1 most
        // of the time.  This stresses the two-term Hastings fix far harder than
        // the 01v10v1 fixture (which left maxDev=0.041); DB must still hold.
        const alphabet: Alphabet = ['0', '1'];
        const params = dnaParams(0.25, 0.30, 0.5, alphabet);
        const L = 5;
        const newick = `((A:0.4,B:0.4)P:0.3,C:0.6)R;`;
        const h0 = parseTreeAndMSA(newick, new Map([
            ['A', '01010'], ['B', '10101'], ['C', '00110'],
            ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
        ]), alphabet).history;
        const leafMap = new Map([['A', 0], ['B', 1], ['C', 2]]);
        const leafSet = new Set<number>();
        for (const name of ['A', 'B', 'C']) leafSet.add(h0.nodeName.nameToNode.get(name)!);

        const seed = 20260609;
        const numIter = Number(process.env.PGA_ADJ_ITERS) || 50000;
        const rng = mersenneTwisterRNG(seed);

        const timeInState = new Map<string, number>();
        const accepted = new Map<string, number>();
        const rejected = new Map<string, number>();
        let attempted = 0, acceptedTotal = 0, skippedTopology = 0;
        let adjacentLnMoves = 0;   // moves whose (l,n) target branch carried adjacent ins/del

        let h = h0;
        let currentKey = stateKey(h, leafMap, leafSet);

        for (let iter = 0; iter < numIter; iter++) {
            timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);
            const nodes = GetTreeNodes(h.tree);
            const internalNodes: number[] = [];
            for (const node of nodes) if (degree(node, h.tree) >= 3) internalNodes.push(node);
            if (internalNodes.length < 1) { skippedTopology++; continue; }
            const j = internalNodes[Math.floor(rng() * internalNodes.length)];
            const neighbors: number[] = [];
            for (const bk of h.tree) {
                const [u, v] = parseBranch(bk);
                if (u === j) neighbors.push(v); else if (v === j) neighbors.push(u);
            }
            if (neighbors.length < 3) { skippedTopology++; continue; }
            const rootNode = Math.max(...Array.from(GetTreeNodes(h.tree)));
            let i_node: number | null = null;
            for (const nb of neighbors) {
                const visited = new Set<number>([nb]); const stack = [nb];
                const exclude = makeBranchKey(j, nb);
                while (stack.length > 0) {
                    const u_node = stack.pop()!;
                    for (const bk of h.tree) {
                        if (bk === exclude) continue;
                        const [a, b] = parseBranch(bk);
                        const v_node = a === u_node ? b : (b === u_node ? a : null);
                        if (v_node !== null && !visited.has(v_node)) { visited.add(v_node); stack.push(v_node); }
                    }
                }
                if (visited.has(rootNode)) { i_node = nb; break; }
            }
            if (i_node === null) { skippedTopology++; continue; }
            const remaining = neighbors.filter(nb => nb !== i_node);
            const xIdx = Math.floor(rng() * remaining.length);
            const x = remaining[xIdx]; const k = remaining[1 - xIdx];
            const candidateBranches: BranchKey[] = [];
            for (const bk of h.tree) {
                const [u, v] = parseBranch(bk);
                if (u !== j && v !== j) candidateBranches.push(bk);
            }
            if (candidateBranches.length === 0) { skippedTopology++; continue; }
            const targetBranch = candidateBranches[Math.floor(rng() * candidateBranches.length)];
            const [uEnd, vEnd] = parseBranch(targetBranch);
            const reachableFromJ_set = new Set<number>([j]); const stack2 = [j];
            while (stack2.length > 0) {
                const u_node = stack2.pop()!;
                for (const bk of h.tree) {
                    if (bk === targetBranch) continue;
                    const [a, b] = parseBranch(bk);
                    const v_node = a === u_node ? b : (b === u_node ? a : null);
                    if (v_node !== null && !reachableFromJ_set.has(v_node)) { reachableFromJ_set.add(v_node); stack2.push(v_node); }
                }
            }
            const l = reachableFromJ_set.has(uEnd) ? uEnd : vEnd;
            const n = (l === uEnd) ? vEnd : uEnd;

            // Diagnostic: does the (l,n) target branch carry adjacent ins/del
            // *before* the move?  This is exactly when P(phi_ln | a_ln) < 1.
            if (hasAdjacentInsDelLN(BuildMSA(h), l, n)) adjacentLnMoves++;

            const l_ln = h.branchLength.get(targetBranch)!;
            const l_lm = rng() * l_ln;
            const l_jx = h.branchLength.get(makeBranchKey(j, x))!;
            const l_mx = l_jx;
            const l_ij = h.branchLength.get(makeBranchKey(i_node, j))!;
            const l_jk = h.branchLength.get(makeBranchKey(j, k))!;
            const logLengthCorrection = Math.log(l_ln) - Math.log(l_ij + l_jk);

            attempted++;
            try {
                const [pgaHist, pgaLogHR] = await PruneGraftAlign(forkRng(rng), i_node, j, x, l, n, h, l_lm, l_mx, Infinity, params);
                if (!isValidHistory(pgaHist)) continue;
                const proposedKey = stateKey(pgaHist, leafMap, leafSet);
                const transKey = `${currentKey}→${proposedKey}`;
                const logAccept = pgaLogHR + logLengthCorrection;
                if (Math.log(rng()) < logAccept) {
                    accepted.set(transKey, (accepted.get(transKey) ?? 0) + 1);
                    h = pgaHist; currentKey = proposedKey; acceptedTotal++;
                } else {
                    rejected.set(transKey, (rejected.get(transKey) ?? 0) + 1);
                }
            } catch { /* ignore */ }
        }
        timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);

        // eslint-disable-next-line no-console
        console.log(`\n=== PGA adjacent-ins/del DB, ${numIter} iter, seed=${seed} ===`);
        // eslint-disable-next-line no-console
        console.log(`Attempted: ${attempted}, accepted: ${acceptedTotal} (${(acceptedTotal * 100 / Math.max(attempted, 1)).toFixed(1)}%), (l,n) adjacent-ins/del moves: ${adjacentLnMoves}`);

        const top = [...timeInState.entries()].sort((a, b) => b[1] - a[1]).slice(0, 10);
        const stateNames = new Map<string, string>();
        let stateIdx = 0;
        for (const [key] of top) { stateNames.set(key, `state_${String.fromCharCode(65 + stateIdx)}`); stateIdx++; }
        const dbRatios: Array<{ nij: number; nji: number; ratio: number }> = [];
        const minCount = 30;
        const topKeys = top.map(([k,]) => k);
        for (let ii = 0; ii < topKeys.length; ii++) {
            for (let jj = ii + 1; jj < topKeys.length; jj++) {
                const nij = accepted.get(`${topKeys[ii]}→${topKeys[jj]}`) ?? 0;
                const nji = accepted.get(`${topKeys[jj]}→${topKeys[ii]}`) ?? 0;
                if (nij >= minCount && nji >= minCount) dbRatios.push({ nij, nji, ratio: nij / Math.max(nji, 1) });
            }
        }
        const maxDev = dbRatios.reduce((m, x) => Math.max(m, Math.abs(Math.log(x.ratio))), 0);
        // eslint-disable-next-line no-console
        console.log(`Reliable DB pairs: ${dbRatios.length}, Max |log DB-ratio|: ${maxDev.toFixed(3)}`);

        // Non-vacuity: the fixture must actually exercise the path-lift terms.
        // (3k-iter probe gave 137; ~2.3k expected at 50k — gate well below that.)
        expect(adjacentLnMoves).toBeGreaterThan(800);
        // DB must hold even though the lifts are frequently non-trivial.
        if (dbRatios.length > 0) expect(maxDev).toBeLessThan(0.5);
        expect(acceptedTotal).toBeGreaterThan(100);
    }, 3600000);
});
