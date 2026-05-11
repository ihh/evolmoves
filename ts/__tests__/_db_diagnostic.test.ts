/**
 * Detailed-balance diagnostic on the 3-leaf bias case.
 *
 * For each accepted move in a long MCMC run, record the
 * (before-key, after-key) transition.  Test whether
 *   N(A→B) × π(A) = N(B→A) × π(B)
 * holds for the top cells.
 *
 * If yes: chain is correctly detailed-balanced but proposal Q's
 *   stationary distribution doesn't match the target — the kernel
 *   is sampling from the wrong target.
 * If no: detailed balance is violated → H-R bug for specific
 *   transitions.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA, isValidHistory } from '../history';
import { degree, GetTreeNodes } from '../tree';
import { seededRNG } from '../rng';
import {
    AlignSubtree, SampleSubtree, makeTKFLogLikelihood,
} from '../mcmc';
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
    const off = 1 / k;
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) {
        if (i !== j) Q.setRate(i, j, off);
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
    const N = leafMap.size;
    const cursor = new Array(N).fill(0);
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

interface ThreeLeafCase {
    params: Record<string, number>;
    seq_A: string; seq_B: string; seq_C: string;
    log_z: number; log_z_exact?: number;
    per_alignment: Array<{ alignment: string[]; log_p: number }>;
}

describe('Detailed-balance diagnostic on 3-leaf bias case', () => {
    it('logs transitions and tests A↔B detailed balance', () => {
        const c = JSON.parse(fs.readFileSync(
            path.join(FIXTURE_ROOT,
                'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1.json'),
            'utf8',
        )) as ThreeLeafCase;

        const alphabet: Alphabet = ['0', '1'];
        const params = dnaParams(
            c.params['insRate'], c.params['delRate'], c.params['r'], alphabet,
        );
        const L = Math.max(c.seq_A.length, c.seq_B.length, c.seq_C.length);
        const padA = c.seq_A + '-'.repeat(L - c.seq_A.length);
        const padB = c.seq_B + '-'.repeat(L - c.seq_B.length);
        const padC = c.seq_C + '-'.repeat(L - c.seq_C.length);
        const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
        let h = parseTreeAndMSA(newick, new Map([
            ['A', padA], ['B', padB], ['C', padC],
            ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
        ]), alphabet).history;
        const leafMap = new Map([['A', 0], ['B', 1], ['C', 2]]);

        // Reference posterior (for top-cells identification).
        const refBuckets = new Map<string, number[]>();
        for (const entry of c.per_alignment) {
            const matches = tokensToMultiLeafPartialOrder(entry.alignment, ABC_TREE_SHAPE);
            const key = multiLeafMatchKey(matches);
            if (!refBuckets.has(key)) refBuckets.set(key, []);
            refBuckets.get(key)!.push(entry.log_p);
        }
        const logZ = c.log_z_exact ?? c.log_z;
        const reference = new Map<string, number>();
        for (const [k, lps] of refBuckets) reference.set(k, Math.exp(logSumExp(lps) - logZ));
        // Top two cells.
        const topCells = [...reference.entries()].sort((a, b) => b[1] - a[1]).slice(0, 4);
        // eslint-disable-next-line no-console
        console.log(`\nTop reference cells (target π):`);
        for (const [k, p] of topCells) {
            // eslint-disable-next-line no-console
            console.log(`  π=${p.toFixed(4)}  key="${k}"`);
        }
        const cellA = topCells[0][0];
        const cellB = topCells[1][0];
        const piA = topCells[0][1];
        const piB = topCells[1][1];

        // ---- Run MCMC, log every accepted move's transition. ----
        const rng = seededRNG(20260520);
        const logTarget = makeTKFLogLikelihood(params);
        let currentLL = logTarget(h);
        let currentKey = historyToKey(h, leafMap);
        const transitions = new Map<string, number>();  // "from->to" → count
        const proposals = new Map<string, number>();    // "from->to" → count over proposals (not just accept)
        // Also log logHR per from→to.
        const logHRs = new Map<string, number[]>();
        const numIter = 30000;
        const burnIn = 3000;
        const visits = new Map<string, number>();
        let nAccepted = 0;
        for (let i = 0; i < numIter; i++) {
            const [subtree, subtreeRoot, leaves] = SampleSubtree(rng, h.tree, 0.6);
            if (leaves.length < 2) continue;
            const filteredLeaves = leaves.filter(l => l !== subtreeRoot);
            if (filteredLeaves.length < 2) continue;
            const nodesToRealign = new Set(GetTreeNodes(subtree));
            nodesToRealign.add(subtreeRoot);
            let proposed: History;
            let logHR: number;
            try {
                [proposed, logHR] = AlignSubtree(
                    rng, nodesToRealign, subtreeRoot, filteredLeaves, h, 12, params,
                );
            } catch {
                continue;
            }
            if (!isValidHistory(proposed) || !Number.isFinite(logHR)) continue;
            const proposedKey = historyToKey(proposed, leafMap);
            const transKey = `${currentKey}→${proposedKey}`;
            proposals.set(transKey, (proposals.get(transKey) ?? 0) + 1);
            if (!logHRs.has(transKey)) logHRs.set(transKey, []);
            logHRs.get(transKey)!.push(logHR);

            const accept = Math.log(rng()) < logHR;
            if (accept) {
                nAccepted++;
                if (currentKey !== proposedKey) {
                    transitions.set(transKey,
                        (transitions.get(transKey) ?? 0) + 1);
                }
                h = proposed;
                currentLL = logTarget(h);
                currentKey = proposedKey;
            }
            if (i >= burnIn) {
                visits.set(currentKey, (visits.get(currentKey) ?? 0) + 1);
            }
        }
        const visitedTotal = numIter - burnIn;
        // eslint-disable-next-line no-console
        console.log(`\nRun: ${numIter} iter, ${nAccepted} accepted (${(nAccepted*100/numIter).toFixed(1)}%).`);

        // Empirical π and detailed balance for the top cells.
        function emp(k: string): number {
            return (visits.get(k) ?? 0) / visitedTotal;
        }
        // eslint-disable-next-line no-console
        console.log(`\nTop cells: empirical π vs reference π:`);
        for (const [k, pref] of topCells) {
            // eslint-disable-next-line no-console
            console.log(`  ref=${pref.toFixed(4)} emp=${emp(k).toFixed(4)} Δ=${(emp(k) - pref).toFixed(4)}  key="${k.slice(0, 60)}"`);
        }
        // Detailed balance test: N(A→B) × π(A) = N(B→A) × π(B).
        const nAB = transitions.get(`${cellA}→${cellB}`) ?? 0;
        const nBA = transitions.get(`${cellB}→${cellA}`) ?? 0;
        // eslint-disable-next-line no-console
        console.log(`\nDetailed balance test for top two cells A (π=${piA.toFixed(3)}) and B (π=${piB.toFixed(3)}):`);
        // eslint-disable-next-line no-console
        console.log(`  N(A→B) = ${nAB}, N(B→A) = ${nBA}`);
        // eslint-disable-next-line no-console
        console.log(`  Empirical π_A × Q(A→B) vs π_B × Q(B→A):`);
        // eslint-disable-next-line no-console
        console.log(`    N(A→B) / N_total ≈ π_A × Q(A→B), so N(A→B) × π_B / (N(B→A) × π_A) should ≈ 1 under DB`);
        const dbRatio = (nAB > 0 && nBA > 0) ? (nAB * piB) / (nBA * piA) : NaN;
        // eslint-disable-next-line no-console
        console.log(`    Empirical ratio (should ≈ 1): ${dbRatio.toFixed(3)}`);
        // eslint-disable-next-line no-console
        console.log(`  N(A→B)/(N(A→B)+N(B→A)) = ${(nAB/(nAB+nBA)).toFixed(3)} (under DB, should be π_B/(π_A+π_B) = ${(piB/(piA+piB)).toFixed(3)})`);

        // Print logHR distribution for the A↔B and B↔A transitions.
        function statsArr(xs: number[]) {
            if (xs.length === 0) return null;
            const sorted = [...xs].sort((a, b) => a - b);
            const mean = xs.reduce((s, x) => s + x, 0) / xs.length;
            return {
                mean, median: sorted[Math.floor(sorted.length/2)],
                min: sorted[0], max: sorted[sorted.length-1], n: xs.length,
            };
        }
        const ab = logHRs.get(`${cellA}→${cellB}`) ?? [];
        const ba = logHRs.get(`${cellB}→${cellA}`) ?? [];
        const sAB = statsArr(ab), sBA = statsArr(ba);
        // eslint-disable-next-line no-console
        console.log(`\nlogHR distributions for cross-cell proposals:`);
        if (sAB) {
            // eslint-disable-next-line no-console
            console.log(`  A→B logHR (n=${sAB.n}): mean=${sAB.mean.toFixed(2)} median=${sAB.median.toFixed(2)} range=[${sAB.min.toFixed(2)}, ${sAB.max.toFixed(2)}]`);
        }
        if (sBA) {
            // eslint-disable-next-line no-console
            console.log(`  B→A logHR (n=${sBA.n}): mean=${sBA.mean.toFixed(2)} median=${sBA.median.toFixed(2)} range=[${sBA.min.toFixed(2)}, ${sBA.max.toFixed(2)}]`);
        }
        // Under DB the mean of logHR(A→B) should equal log(π_B/π_A) + log(Q(B→A)/Q(A→B)).
        // If Q is symmetric in the proposal, mean logHR(A→B) ≈ log(π_B/π_A) = ${log(piB/piA)}.
        // eslint-disable-next-line no-console
        console.log(`  Note: target log(π_B/π_A) = ${Math.log(piB/piA).toFixed(2)}`);

        expect(true).toBe(true);
    }, 600000);
});
