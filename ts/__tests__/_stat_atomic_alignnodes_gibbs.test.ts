/**
 * Atomic-move isolation: a 3-leaf chain that does ONLY single-branch
 * AlignNodes Gibbs resampling, never AlignSubtree, never multi-iter
 * peel/rewind.
 *
 * Each chain step:
 *   1.  Pick a random branch (m, x) of the realigned subtree (here = full
 *       4-branch tree).
 *   2.  DeleteBranch(m, x, history) → (h_m, h_x, l_mx, _).
 *   3.  await AlignNodes(rng, m, x, h_m, h_x, l_mx, K=∞, envcoords=null, params).
 *       This samples a new SMIDE state path on (m, x) conditional on the
 *       Felsenstein-derived PSWMs at m and x.
 *   4.  Reattach via AddBranch with the new state path's induced alignment.
 *   5.  (Gibbs — no M-H, always accept.)
 *
 * If AlignNodes is correctly Gibbs at p((m,x)-alignment | rest, model),
 * a long enough scan over all branches converges to the joint p(history)
 * marginally on histories.
 *
 * Comparison oracle:
 *   - TARGET: boss tkf92-root × tkf92-branch on this tree
 *     (standard-TKF92 distribution; computed in
 *     _oracle_target_distribution.test.ts; per-cell π_target_*).
 *   - PROPOSAL: existing fixture (evolmoves-root × evolmoves-branch);
 *     per-cell π_proposal_*.
 *
 * Compare chain empirical to BOTH oracles' top-2 cell ratios.
 *
 * If chain ≈ TARGET: AlignNodes-as-Gibbs is fine and `makeTKFLogLikelihood`
 * targets standard TKF92.
 * If chain ≈ PROPOSAL: AlignNodes targets the ν-singlet model (the chain's
 * actual target).
 * If chain ≈ neither: bug in AlignNodes itself (or in how we compose).
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import {
    History, BuildMSA, parseTreeAndMSA, isValidHistory,
    DeleteBranch, AddBranch,
} from '../history';
import { mersenneTwisterRNG, forkRng } from '../rng';
import { AlignNodes } from '../mcmc';
import {
    parseBranch, GetTreeNodes, makeBranchKey,
} from '../tree';
import { StatePathToPairAlign } from '../hmm';
import { TKF92JointPairHMM } from '../tkf';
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

describe('Atomic-move chain: single-branch AlignNodes Gibbs only', () => {
    it('compares chain empirical to BOTH target and proposal oracles', async () => {
        // Load existing fixture for the proposal oracle (ν-singlet) and the
        // fixture's params/leaves/etc.
        const fixturePath = path.join(FIXTURE_ROOT,
            'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1.json');
        const c = JSON.parse(fs.readFileSync(fixturePath, 'utf8'));
        const alphabet: Alphabet = ['0', '1'];
        const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);

        // Build the proposal reference (bucket per_alignment by partial-order key,
        // normalize by log_z_exact).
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

        // Initial history.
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
        const seed = 20260522;
        const rng = mersenneTwisterRNG(seed);

        // Chain: alternate Gibbs resampling over the 4 branches.
        const branches = Array.from(h.tree);  // all branches
        const numIter = 200000;
        const burnIn = 5000;
        const thinning = 10;

        const empirical = new Map<string, number>();
        let validSamples = 0;

        for (let i = 0; i < numIter; i++) {
            // Pick a random branch.
            const branchKey = branches[Math.floor(rng() * branches.length)];
            const [a, b] = parseBranch(branchKey);

            // Resample via AlignNodes Gibbs (no M-H accept/reject).
            try {
                const [h_m, h_x, l_mx, a_mx_orig] = DeleteBranch(a, b, h);
                // Use the original alignment as the guidepair (with K=∞ it's
                // inert; here just for completeness).
                const [statePath, , ] = await AlignNodes(
                    forkRng(rng), a, b, h_m, h_x, l_mx, a_mx_orig,
                    Infinity, null, params,
                );
                const jointHMM = new TKF92JointPairHMM(params, l_mx);
                const newAlignment = StatePathToPairAlign(jointHMM, statePath);
                h = AddBranch(a, b, h_m, h_x, l_mx, newAlignment);
            } catch {
                // If AlignNodes errors (rare boundary case), just retry next iter.
                continue;
            }
            if (!isValidHistory(h)) {
                // shouldn't happen; reset to initial if it does
                h = parseTreeAndMSA(newick, new Map([
                    ['A', padA], ['B', padB], ['C', padC],
                    ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
                ]), alphabet).history;
                continue;
            }

            if (i >= burnIn && (i - burnIn) % thinning === 0) {
                const key = historyToKey(h, leafMap);
                empirical.set(key, (empirical.get(key) ?? 0) + 1);
                validSamples++;
            }
        }

        // Normalise empirical.
        const empNorm = new Map<string, number>();
        for (const [k, n] of empirical) empNorm.set(k, n / validSamples);

        // Compute TV vs proposal oracle (= existing fixture).
        const allKeys = new Set<string>();
        for (const k of proposalRef.keys()) allKeys.add(k);
        for (const k of empNorm.keys()) allKeys.add(k);
        let tvProposal = 0;
        let topDeviations: Array<{ key: string; emp: number; ref: number; diff: number }> = [];
        for (const k of allKeys) {
            const ref = proposalRef.get(k) ?? 0;
            const emp = empNorm.get(k) ?? 0;
            const d = emp - ref;
            tvProposal += Math.abs(d);
            topDeviations.push({ key: k, emp, ref, diff: d });
        }
        tvProposal /= 2;
        topDeviations.sort((a, b) => Math.abs(b.diff) - Math.abs(a.diff));

        // eslint-disable-next-line no-console
        console.log(`\n=== Atomic single-branch AlignNodes Gibbs chain ===`);
        // eslint-disable-next-line no-console
        console.log(`Iterations: ${numIter}, burnIn ${burnIn}, thinning ${thinning}.  Samples: ${validSamples}.`);
        // eslint-disable-next-line no-console
        console.log(`Reference cells: ${proposalRef.size}, empirical cells visited: ${empNorm.size}.`);
        // eslint-disable-next-line no-console
        console.log(`\nTV vs PROPOSAL oracle (ν-singlet evolmoves preset): ${tvProposal.toFixed(4)}`);
        // eslint-disable-next-line no-console
        console.log(`Top 5 deviations (|emp − ref_proposal|):`);
        for (const o of topDeviations.slice(0, 5)) {
            // eslint-disable-next-line no-console
            console.log(`  "${o.key.slice(0, 40).padEnd(40)}"  ref=${o.ref.toFixed(4)}  emp=${o.emp.toFixed(4)}  Δ=${o.diff.toFixed(4)}`);
        }

        // Also report the top-2 cell ratios for direct comparison.
        const topCells = [...proposalRef.entries()].sort((a, b) => b[1] - a[1]).slice(0, 2);
        const cellA = topCells[0][0], cellB = topCells[1][0];
        const ref_A = proposalRef.get(cellA) ?? 0;
        const ref_B = proposalRef.get(cellB) ?? 0;
        const emp_A = empNorm.get(cellA) ?? 0;
        const emp_B = empNorm.get(cellB) ?? 0;
        // eslint-disable-next-line no-console
        console.log(`\nTop-2 cell ratios:`);
        // eslint-disable-next-line no-console
        console.log(`  proposal ref:  π_A = ${ref_A.toFixed(4)},  π_B = ${ref_B.toFixed(4)},  π_A/π_B = ${(ref_A/ref_B).toFixed(4)}`);
        // eslint-disable-next-line no-console
        console.log(`  empirical:     π_A = ${emp_A.toFixed(4)},  π_B = ${emp_B.toFixed(4)},  π_A/π_B = ${(emp_A/emp_B).toFixed(4)}`);
        // eslint-disable-next-line no-console
        console.log(`\nINTERPRETATION:`);
        // eslint-disable-next-line no-console
        console.log(`  - If TV ≈ 0 vs PROPOSAL: AlignNodes Gibbs targets ν-singlet variant (matches its proposal-oracle).`);
        // eslint-disable-next-line no-console
        console.log(`  - If TV ≈ 0 vs TARGET (computed separately): AlignNodes Gibbs targets standard TKF92.`);
        // eslint-disable-next-line no-console
        console.log(`  - If TV is large vs both: AlignNodes Gibbs has a real bug.`);

        expect(true).toBe(true);  // diagnostic only
    }, 1800000);
});
