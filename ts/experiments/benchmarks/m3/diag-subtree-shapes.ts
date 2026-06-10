/**
 * What shapes does SampleSubtree actually draw?  Specifically: what fraction
 * are single-branch vs the 3-branch star around one internal node (the
 * BAli-Phy sample_node configuration)?  Fast — no likelihood evals.
 *
 *   npx tsx diag-subtree-shapes.ts [nLeaves]
 */
import { sampleUniformSimplex } from '../../../mathutil';
import { BranchLengthMap, BranchKey, parseBranch, Node, GetTreeNodes } from '../../../tree';
import { SimulateHistory } from '../../../simulator';
import { seededRNG } from '../../../rng';
import { SampleSubtree } from '../../../mcmc';

function classify(subtree: Set<BranchKey>): string {
    const n = subtree.size;
    if (n === 0) return 'empty';
    if (n === 1) return 'single-branch';
    // count incidences per node
    const inc = new Map<Node, number>();
    for (const bk of subtree) { const [u, v] = parseBranch(bk); inc.set(u, (inc.get(u) ?? 0) + 1); inc.set(v, (inc.get(v) ?? 0) + 1); }
    const maxInc = Math.max(...inc.values());
    if (n === 3 && maxInc === 3) return '3-star (sample_node)';   // 3 branches share one center
    if (n === 2) return '2-branch (path)';
    return `other(${n}br,maxInc${maxInc})`;
}

async function main() {
    const nLeaves = Number(process.argv[2] ?? 12);
    const truthSeed = 20260611;
    const { buildProteinTkfParams, randomBifurcatingTree } = await import('../recovery');
    const params = buildProteinTkfParams(0.475, 0.5, 0.90);
    const truthRng = seededRNG(truthSeed);
    const { tree, nodeName, rootNode } = randomBifurcatingTree(truthRng, nLeaves);
    const bkk = Array.from(tree); const bl: BranchLengthMap = new Map();
    const dd = sampleUniformSimplex(truthRng, bkk.length, 1.0); bkk.forEach((k, i) => bl.set(k, dd[i]));
    const truth = SimulateHistory(truthRng, tree, bl, rootNode, nodeName, params);

    const nInternal = Array.from(GetTreeNodes(truth.tree)).filter(n => {
        let d = 0; for (const bk of truth.tree) { const [u, v] = parseBranch(bk); if (u === n || v === n) d++; } return d === 3;
    }).length;
    console.log(`# ${nLeaves}-leaf: ${truth.tree.size} branches, ${nInternal} degree-3 internal nodes`);

    const N = 5000;
    for (const subExp of [0.2, 0.5, 0.7, 0.9]) {
        const rng = seededRNG(31);
        const counts = new Map<string, number>();
        for (let i = 0; i < N; i++) {
            const [subtree] = SampleSubtree(rng, truth.tree, subExp);
            const c = classify(subtree);
            counts.set(c, (counts.get(c) ?? 0) + 1);
        }
        const sorted = Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
        const star = (counts.get('3-star (sample_node)') ?? 0) / N;
        console.log(`subExp=${subExp}: 3-star=${(100 * star).toFixed(1)}%  | ${sorted.map(([k, v]) => `${k}:${(100 * v / N).toFixed(0)}%`).join('  ')}`);
    }
}

main().then(() => process.exit(0)).catch(e => { console.error(e); process.exit(1); });
