/**
 * Per-component logHR breakdown for cross-cell transitions.
 *
 * For each accepted move that goes from cell A to cell B (or vice
 * versa), record the four components of logHR:
 *   - rewindLogHR (the per-step splitandalign forward/reverse density
 *     ratio sum from AlignSubtreeRewindSplits)
 *   - logSampledPathsProbRev_usingPostRebuild = logP(\statepath | h')
 *   - logProbSampledPathsFwd = logP(ψ | h)
 *   - target ratio logπ(h') − logπ(h)
 *
 * If only one component is asymmetric, that's where the bug lives.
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
    AlignSubtreeBreakdown,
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

interface ThreeLeafCase {
    params: Record<string, number>;
    seq_A: string; seq_B: string; seq_C: string;
    log_z: number; log_z_exact?: number;
    per_alignment: Array<{ alignment: string[]; log_p: number }>;
}

describe('AlignSubtree per-component logHR breakdown across cells', () => {
    it('records component-level logHR for A↔B transitions', () => {
        const c = JSON.parse(fs.readFileSync(
            path.join(FIXTURE_ROOT,
                'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1.json'),
            'utf8',
        )) as ThreeLeafCase;
        const alphabet: Alphabet = ['0', '1'];
        const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);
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

        // Identify top cells by reference.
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
        const topCells = [...reference.entries()].sort((a, b) => b[1] - a[1]).slice(0, 2);
        const cellA = topCells[0][0], cellB = topCells[1][0];
        const piA = topCells[0][1], piB = topCells[1][1];

        const rng = seededRNG(20260520);
        let currentKey = historyToKey(h, leafMap);
        const breakdowns = new Map<string, {
            rewind: number[]; revPP: number[]; fwdP: number[]; target: number[]; logHR: number[];
        }>();
        const numIter = 40000;
        for (let i = 0; i < numIter; i++) {
            const [subtree, subtreeRoot, leaves] = SampleSubtree(rng, h.tree, 0.6);
            if (leaves.length < 2) continue;
            const filtered = leaves.filter(l => l !== subtreeRoot);
            if (filtered.length < 2) continue;
            const nodesToRealign = new Set(GetTreeNodes(subtree));
            nodesToRealign.add(subtreeRoot);
            let proposed: History, logHR: number, breakdown: AlignSubtreeBreakdown;
            try {
                [proposed, logHR, breakdown] = AlignSubtree(
                    rng, nodesToRealign, subtreeRoot, filtered, h, 12, params,
                );
            } catch { continue; }
            if (!isValidHistory(proposed) || !Number.isFinite(logHR)) continue;
            const proposedKey = historyToKey(proposed, leafMap);
            const transKey = `${currentKey}→${proposedKey}`;
            if (!breakdowns.has(transKey)) {
                breakdowns.set(transKey, { rewind: [], revPP: [], fwdP: [], target: [], logHR: [] });
            }
            const bd = breakdowns.get(transKey)!;
            bd.rewind.push(breakdown.rewindLogHR);
            bd.revPP.push(breakdown.logSampledPathsProbRev_usingPostRebuild);
            bd.fwdP.push(breakdown.logProbSampledPathsFwd);
            bd.target.push(breakdown.logTargetHistoryPrime - breakdown.logTargetHistory);
            bd.logHR.push(logHR);
            if (Math.log(rng()) < logHR) {
                h = proposed;
                currentKey = proposedKey;
            }
        }
        function summary(name: string, xs: number[]) {
            if (xs.length === 0) return `${name}: (no samples)`;
            const sorted = [...xs].sort((a, b) => a - b);
            const mean = xs.reduce((s, x) => s + x, 0) / xs.length;
            return `${name}: n=${xs.length}, mean=${mean.toFixed(3)}, median=${sorted[Math.floor(sorted.length/2)].toFixed(3)}, range=[${sorted[0].toFixed(2)}, ${sorted[sorted.length-1].toFixed(2)}]`;
        }
        const bdAB = breakdowns.get(`${cellA}→${cellB}`);
        const bdBA = breakdowns.get(`${cellB}→${cellA}`);
        // eslint-disable-next-line no-console
        console.log(`\nTop cells: A π=${piA.toFixed(3)} key="${cellA.slice(0,50)}", B π=${piB.toFixed(3)} key="${cellB.slice(0,50)}"`);
        // eslint-disable-next-line no-console
        console.log(`Target: log(π_B/π_A) = ${Math.log(piB/piA).toFixed(3)}; expected A→B target ratio mean.`);
        // eslint-disable-next-line no-console
        console.log(`        log(π_A/π_B) = ${Math.log(piA/piB).toFixed(3)}; expected B→A target ratio mean.`);
        if (bdAB) {
            // eslint-disable-next-line no-console
            console.log(`\nA→B component logHR breakdown:`);
            // eslint-disable-next-line no-console
            console.log(`  ${summary('rewindLogHR    (proposal Q-ratio per-step)', bdAB.rewind)}`);
            // eslint-disable-next-line no-console
            console.log(`  ${summary('logP(post|h\')  (outer reverse Q-density)', bdAB.revPP)}`);
            // eslint-disable-next-line no-console
            console.log(`  ${summary('logP(ψ|h)     (outer forward Q-density)', bdAB.fwdP)}`);
            // eslint-disable-next-line no-console
            console.log(`  ${summary('Δlogπ          (target ratio)', bdAB.target)}`);
            // eslint-disable-next-line no-console
            console.log(`  ${summary('TOTAL logHR', bdAB.logHR)}`);
        }
        if (bdBA) {
            // eslint-disable-next-line no-console
            console.log(`\nB→A component logHR breakdown:`);
            // eslint-disable-next-line no-console
            console.log(`  ${summary('rewindLogHR    (proposal Q-ratio per-step)', bdBA.rewind)}`);
            // eslint-disable-next-line no-console
            console.log(`  ${summary('logP(post|h\')  (outer reverse Q-density)', bdBA.revPP)}`);
            // eslint-disable-next-line no-console
            console.log(`  ${summary('logP(ψ|h)     (outer forward Q-density)', bdBA.fwdP)}`);
            // eslint-disable-next-line no-console
            console.log(`  ${summary('Δlogπ          (target ratio)', bdBA.target)}`);
            // eslint-disable-next-line no-console
            console.log(`  ${summary('TOTAL logHR', bdBA.logHR)}`);
        }
        expect(true).toBe(true);
    }, 600000);
});
