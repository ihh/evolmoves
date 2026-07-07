/**
 * Direct DB-violation diagnostic.
 *
 * Idea (user, 2026-05-22): for a small state space, record time
 * spent in each state and counts of transitions i→j (with auxiliary
 * labels), then inspect detailed balance directly.
 *
 * DB at the marginal level:
 *   π(i) × P_kernel(i → j) = π(j) × P_kernel(j → i).
 *
 * If we observe N(i→j accepted) ≈ N(j→i accepted) for the
 * RECORDED chain, the chain satisfies DB at the empirical level.
 *
 * If N(i→j_acc) ≠ N(j→i_acc) significantly, DB is violated → kernel
 * bug.  Compare to target: if chain satisfies DB AND ratios match,
 * kernel is correct.  If DB violated, bug.  If DB holds but ratios
 * are wrong, mixing is the issue (kernel correct but slow).
 *
 * To make the test even sharper, record:
 *   - For each transition i→j, what AlignSubtree move structure
 *     produced it (rootNode, leaves).
 *   - Whether accepted/rejected.
 *
 * Then split N(i→j_acc) by move structure.  Look for asymmetries.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA, isValidHistory } from '../history';
import { GetTreeNodes } from '../tree';
import { AlignSubtree, SampleSubtree } from '../mcmc';
import { mersenneTwisterRNG, forkRng } from '../rng';
import {
    tokensToMultiLeafPartialOrder, multiLeafMatchKey, TreeShape,
} from '../../experiments/oracle/boss-dp';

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

describe('Direct DB-violation diagnostic on AlignSubtree chain', () => {
    it('records transition counts i→j, inspects DB at finite-N', async () => {
        const cTarget = JSON.parse(fs.readFileSync(
            path.join(FIXTURE_ROOT,
                'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1_target.json'),
            'utf8',
        ));
        const alphabet: Alphabet = ['0', '1'];
        const params = dnaParams(cTarget.params['insRate'], cTarget.params['delRate'], cTarget.params['r'], alphabet);

        const refBuckets = new Map<string, number[]>();
        for (const entry of cTarget.per_alignment) {
            const matches = tokensToMultiLeafPartialOrder(entry.alignment, ABC_TREE_SHAPE);
            const key = multiLeafMatchKey(matches);
            if (!refBuckets.has(key)) refBuckets.set(key, []);
            refBuckets.get(key)!.push(entry.log_p);
        }
        const targetRef = new Map<string, number>();
        for (const [k, lps] of refBuckets) {
            targetRef.set(k, Math.exp(logSumExp(lps) - cTarget.log_z));
        }
        const topCells = [...targetRef.entries()].sort((a, b) => b[1] - a[1]).slice(0, 8);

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

        const numIter = 200_000;
        const seed = 20260522;
        const rng = mersenneTwisterRNG(seed);

        // Records
        const timeInState = new Map<string, number>();
        const proposed = new Map<string, number>();  // key = "i→j"
        const accepted = new Map<string, number>();
        const rejected = new Map<string, number>();
        // Move-structure-conditioned counts: "rootNode|leaves_sorted|i→j" → count
        const moveStructAccepted = new Map<string, number>();
        const moveStructRejected = new Map<string, number>();

        let h = h0;
        let currentState = historyToKey(h, leafMap);

        for (let i = 0; i < numIter; i++) {
            timeInState.set(currentState, (timeInState.get(currentState) ?? 0) + 1);

            const [subtree, rootNode, leaves] = SampleSubtree(rng, h.tree, 0.6);
            if (leaves.length < 2) continue;
            const filtered = leaves.filter(l => l !== rootNode);
            if (filtered.length < 2) continue;
            const nodes = new Set(GetTreeNodes(subtree));
            nodes.add(rootNode);
            try {
                const [h_prime, logHR] = await AlignSubtree(forkRng(rng), nodes, rootNode, filtered, h, Infinity, params);
                if (isValidHistory(h_prime)) {
                    const proposedState = historyToKey(h_prime, leafMap);
                    const transitionKey = `${currentState}→${proposedState}`;
                    proposed.set(transitionKey, (proposed.get(transitionKey) ?? 0) + 1);
                    const rootName = h.nodeName.nodeToName.get(rootNode) ?? `n${rootNode}`;
                    const leavesNames = filtered.map(l => h.nodeName.nodeToName.get(l) ?? `n${l}`).sort();
                    const moveTag = `root=${rootName}|leaves=${leavesNames.join(',')}|${transitionKey}`;
                    if (Math.log(rng()) < logHR) {
                        h = h_prime;
                        accepted.set(transitionKey, (accepted.get(transitionKey) ?? 0) + 1);
                        moveStructAccepted.set(moveTag, (moveStructAccepted.get(moveTag) ?? 0) + 1);
                        currentState = proposedState;
                    } else {
                        rejected.set(transitionKey, (rejected.get(transitionKey) ?? 0) + 1);
                        moveStructRejected.set(moveTag, (moveStructRejected.get(moveTag) ?? 0) + 1);
                    }
                }
            } catch { /* ignore */ }
        }

        // Final record
        timeInState.set(currentState, (timeInState.get(currentState) ?? 0) + 1);

        // -----------------------------------------------------------------
        // Summary: state visit counts
        // -----------------------------------------------------------------
        // eslint-disable-next-line no-console
        console.log(`\n=== Direct DB diagnostic, ${numIter} iter, seed=${seed}, K=∞ ===`);
        // eslint-disable-next-line no-console
        console.log(`Top cells (by target π):`);
        const stateNames = new Map<string, string>();
        let abIdx = 0;
        for (const [key, pi] of topCells) {
            const name = `cell_${String.fromCharCode(65 + abIdx)}`; // A, B, C, ...
            stateNames.set(key, name);
            const emp = (timeInState.get(key) ?? 0) / numIter;
            // eslint-disable-next-line no-console
            console.log(`  ${name}: target π=${pi.toFixed(4)}, empirical=${emp.toFixed(4)}, Δ=${(emp-pi).toFixed(4)}, key="${key.slice(0, 40)}"`);
            abIdx++;
        }

        // -----------------------------------------------------------------
        // DB inspection: for top-cell pairs (cell_A ↔ cell_B), compare
        // accepted transitions in both directions.
        // -----------------------------------------------------------------
        // eslint-disable-next-line no-console
        console.log(`\nAccepted transition counts (top-cell pairs):`);
        // eslint-disable-next-line no-console
        console.log(`  i → j           N(prop)   N(acc)    accept_rate`);
        for (const [iKey, iName] of stateNames) {
            for (const [jKey, jName] of stateNames) {
                if (iKey === jKey) continue;
                const transKey = `${iKey}→${jKey}`;
                const np = proposed.get(transKey) ?? 0;
                const na = accepted.get(transKey) ?? 0;
                if (np === 0 && na === 0) continue;
                // eslint-disable-next-line no-console
                console.log(`  ${iName} → ${jName}   ${np.toString().padStart(7)}    ${na.toString().padStart(7)}     ${np > 0 ? (na/np*100).toFixed(1) : 'N/A'}%`);
            }
        }

        // DB check at marginal level: N(i→j_acc) vs N(j→i_acc).
        // eslint-disable-next-line no-console
        console.log(`\nDB inspection at marginal:`);
        // eslint-disable-next-line no-console
        console.log(`  i ↔ j           N(i→j)   N(j→i)   ratio    expected_ratio   target_ratio`);
        for (let iI = 0; iI < topCells.length; iI++) {
            for (let jI = iI + 1; jI < topCells.length; jI++) {
                const [iKey, iPi] = topCells[iI];
                const [jKey, jPi] = topCells[jI];
                const iName = stateNames.get(iKey)!;
                const jName = stateNames.get(jKey)!;
                const nij = accepted.get(`${iKey}→${jKey}`) ?? 0;
                const nji = accepted.get(`${jKey}→${iKey}`) ?? 0;
                if (nij + nji < 10) continue;
                const target_ratio = jPi / iPi;
                // eslint-disable-next-line no-console
                console.log(`  ${iName} ↔ ${jName}   ${nij.toString().padStart(6)}   ${nji.toString().padStart(6)}   ${(nij/Math.max(nji,1)).toFixed(3)}    (DB: 1.000)      ${target_ratio.toFixed(3)}`);
            }
        }

        // -----------------------------------------------------------------
        // Move-structure breakdown: for top-cell i↔j pairs, show
        // both accepted and rejected counts per move-structure label.
        // -----------------------------------------------------------------
        // eslint-disable-next-line no-console
        console.log(`\nMove-structure breakdown for top-cell pairs (accepted | rejected):`);
        const allMoveTags = new Set([...moveStructAccepted.keys(), ...moveStructRejected.keys()]);
        const moveStructRows: Array<{ tag: string; acc: number; rej: number; total: number }> = [];
        for (const tag of allMoveTags) {
            const acc = moveStructAccepted.get(tag) ?? 0;
            const rej = moveStructRejected.get(tag) ?? 0;
            // Filter to transitions involving top 2 cells (cell_A or cell_B).
            const topKeys = [topCells[0][0], topCells[1][0]];
            let involvesTop = false;
            for (const k of topKeys) {
                if (tag.includes(k)) { involvesTop = true; break; }
            }
            if (!involvesTop) continue;
            moveStructRows.push({ tag, acc, rej, total: acc + rej });
        }
        moveStructRows.sort((a, b) => b.total - a.total);
        // eslint-disable-next-line no-console
        console.log(`  acc | rej   tag`);
        for (const r of moveStructRows.slice(0, 30)) {
            // Shorten the transition keys in the tag using stateNames.
            let displayTag = r.tag;
            for (const [key, name] of stateNames) {
                displayTag = displayTag.split(key).join(name);
            }
            // eslint-disable-next-line no-console
            console.log(`  ${r.acc.toString().padStart(5)} | ${r.rej.toString().padStart(5)}   ${displayTag}`);
        }

        expect(true).toBe(true);
    }, 1800000);
});
