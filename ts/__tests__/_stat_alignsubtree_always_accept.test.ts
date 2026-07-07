/**
 * AlignSubtree chain with logHR forced to 0 (always accept).
 *
 * This isolates the question: where does AlignSubtree's stochastic
 * proposal kernel target?  If it converges to the ν-singlet proposal
 * oracle (= what atomic AlignNodes Gibbs targets), the H-R formula is
 * a candidate for the bug.  If it converges to neither oracle, the
 * stochastic kernel itself (SamplePaths + peel + rewind) has a bug.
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

describe('AlignSubtree chain with logHR=0 (always accept)', () => {
    it('shows where the AlignSubtree stochastic kernel converges to', async () => {
        const fixturePath = path.join(FIXTURE_ROOT,
            'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1.json');
        const c = JSON.parse(fs.readFileSync(fixturePath, 'utf8'));
        const alphabet: Alphabet = ['0', '1'];
        const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);

        // Build proposal reference (ν-singlet, evolmoves preset).
        const refBuckets = new Map<string, number[]>();
        for (const entry of c.per_alignment) {
            const matches = tokensToMultiLeafPartialOrder(entry.alignment, ABC_TREE_SHAPE);
            const key = multiLeafMatchKey(matches);
            if (!refBuckets.has(key)) refBuckets.set(key, []);
            refBuckets.get(key)!.push(entry.log_p);
        }
        const logZProposal = c.log_z_exact;
        const proposalRef = new Map<string, number>();
        for (const [k, lps] of refBuckets) {
            proposalRef.set(k, Math.exp(logSumExp(lps) - logZProposal));
        }

        // Build target reference from baked target fixture.
        const cTarget = JSON.parse(fs.readFileSync(
            path.join(FIXTURE_ROOT,
                'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1_target.json'),
            'utf8',
        ));
        const refBucketsTarget = new Map<string, number[]>();
        for (const entry of cTarget.per_alignment) {
            const matches = tokensToMultiLeafPartialOrder(entry.alignment, ABC_TREE_SHAPE);
            const key = multiLeafMatchKey(matches);
            if (!refBucketsTarget.has(key)) refBucketsTarget.set(key, []);
            refBucketsTarget.get(key)!.push(entry.log_p);
        }
        const logZTarget = cTarget.log_z;
        const targetRef = new Map<string, number>();
        for (const [k, lps] of refBucketsTarget) {
            targetRef.set(k, Math.exp(logSumExp(lps) - logZTarget));
        }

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
        const rng = mersenneTwisterRNG(20260522);

        const numIter = 100000;
        const burnIn = 5000;
        const thinning = 10;

        const empirical = new Map<string, number>();
        let validSamples = 0;
        let attempted = 0;
        let invalid = 0;

        for (let i = 0; i < numIter; i++) {
            const [subtree, rootNode, leaves] = SampleSubtree(rng, h.tree, 0.6);
            if (leaves.length < 2) continue;
            const filtered = leaves.filter(l => l !== rootNode);
            if (filtered.length < 2) continue;
            const nodes = new Set(GetTreeNodes(subtree));
            nodes.add(rootNode);
            attempted++;
            let proposed: History;
            try {
                [proposed] = await AlignSubtree(forkRng(rng), nodes, rootNode, filtered, h, Infinity, params);
            } catch { invalid++; continue; }
            if (!isValidHistory(proposed)) { invalid++; continue; }
            // ALWAYS ACCEPT (force logHR = 0).
            h = proposed;

            if (i >= burnIn && (i - burnIn) % thinning === 0) {
                const key = historyToKey(h, leafMap);
                empirical.set(key, (empirical.get(key) ?? 0) + 1);
                validSamples++;
            }
        }

        // Normalise empirical.
        const empNorm = new Map<string, number>();
        for (const [k, n] of empirical) empNorm.set(k, n / validSamples);

        function computeTV(ref: Map<string, number>): { tv: number; topDevs: Array<{ key: string; emp: number; ref: number; diff: number }> } {
            const allKeys = new Set<string>();
            for (const k of ref.keys()) allKeys.add(k);
            for (const k of empNorm.keys()) allKeys.add(k);
            let tv = 0;
            const devs: Array<{ key: string; emp: number; ref: number; diff: number }> = [];
            for (const k of allKeys) {
                const rv = ref.get(k) ?? 0;
                const ev = empNorm.get(k) ?? 0;
                tv += Math.abs(ev - rv);
                devs.push({ key: k, emp: ev, ref: rv, diff: ev - rv });
            }
            tv /= 2;
            devs.sort((a, b) => Math.abs(b.diff) - Math.abs(a.diff));
            return { tv, topDevs: devs };
        }

        const { tv: tvProposal, topDevs: devsProp } = computeTV(proposalRef);
        const { tv: tvTarget } = computeTV(targetRef);

        // eslint-disable-next-line no-console
        console.log(`\n=== AlignSubtree chain, logHR=0 forced (always accept) ===`);
        // eslint-disable-next-line no-console
        console.log(`Iters: ${numIter}, attempted: ${attempted}, invalid: ${invalid}, samples: ${validSamples}.`);
        // eslint-disable-next-line no-console
        console.log(`Cells visited: ${empNorm.size}.`);
        // eslint-disable-next-line no-console
        console.log(`TV vs PROPOSAL (ν-singlet): ${tvProposal.toFixed(4)}`);
        // eslint-disable-next-line no-console
        console.log(`TV vs TARGET (standard TKF92): ${tvTarget.toFixed(4)}`);

        const topCellsP = [...proposalRef.entries()].sort((a, b) => b[1] - a[1]).slice(0, 2);
        const cellA = topCellsP[0][0], cellB = topCellsP[1][0];
        const ref_A_prop = proposalRef.get(cellA) ?? 0;
        const ref_B_prop = proposalRef.get(cellB) ?? 0;
        const ref_A_tgt  = targetRef.get(cellA) ?? 0;
        const ref_B_tgt  = targetRef.get(cellB) ?? 0;
        const emp_A = empNorm.get(cellA) ?? 0;
        const emp_B = empNorm.get(cellB) ?? 0;
        // eslint-disable-next-line no-console
        console.log(`\nTop-2 cell ratios:`);
        // eslint-disable-next-line no-console
        console.log(`  proposal:   π_A=${ref_A_prop.toFixed(4)}  π_B=${ref_B_prop.toFixed(4)}  ratio=${(ref_A_prop/ref_B_prop).toFixed(4)}`);
        // eslint-disable-next-line no-console
        console.log(`  target:     π_A=${ref_A_tgt.toFixed(4)}   π_B=${ref_B_tgt.toFixed(4)}   ratio=${(ref_A_tgt/ref_B_tgt).toFixed(4)}`);
        // eslint-disable-next-line no-console
        console.log(`  empirical:  π_A=${emp_A.toFixed(4)}        π_B=${emp_B.toFixed(4)}       ratio=${(emp_A/emp_B).toFixed(4)}`);

        // eslint-disable-next-line no-console
        console.log(`\nTop 5 deviations vs proposal:`);
        for (const d of devsProp.slice(0, 5)) {
            // eslint-disable-next-line no-console
            console.log(`  "${d.key.slice(0, 40).padEnd(40)}"  ref=${d.ref.toFixed(4)}  emp=${d.emp.toFixed(4)}  Δ=${d.diff.toFixed(4)}`);
        }

        expect(true).toBe(true);
    }, 1800000);
});
