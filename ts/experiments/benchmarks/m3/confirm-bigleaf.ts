/**
 * Quick pre-Stage-2 confirmation that F-big (8-leaf) and F-holdout (12-leaf) at
 * the F-std length regime (r=0.90) have mean leaf L ≈ F-std's ~174 (length is
 * per-leaf under TKF92, so ~independent of tree size).  Lengths only — no
 * pairwise-identity — so it runs in seconds.
 *
 *   npx tsx ts/experiments/benchmarks/m3/confirm-bigleaf.ts
 */
import { sampleUniformSimplex } from '../../../mathutil';
import { BranchLengthMap, parseBranch } from '../../../tree';
import { SimulateHistory } from '../../../simulator';
import { seededRNG } from '../../../rng';
import { randomBifurcatingTree, buildProteinTkfParams } from '../recovery';

for (const nL of [4, 8, 12]) {
    const params = buildProteinTkfParams(0.475, 0.5, 0.90);
    const lens: number[] = [];
    for (let rep = 0; rep < 12; rep++) {
        const rng = seededRNG(20260608 + 100 * rep);
        const { tree, nodeName, rootNode } = randomBifurcatingTree(rng, nL);
        const bk = Array.from(tree);
        const bl: BranchLengthMap = new Map();
        const d = sampleUniformSimplex(rng, bk.length, 1.0);
        bk.forEach((k, i) => bl.set(k, d[i]));
        const h = SimulateHistory(rng, tree, bl, rootNode, nodeName, params);
        const deg = new Map<number, number>();
        for (const k of tree) { const [a, b] = parseBranch(k); deg.set(a, (deg.get(a) ?? 0) + 1); deg.set(b, (deg.get(b) ?? 0) + 1); }
        for (const [n, dg] of deg) if (dg === 1) lens.push(h.seqLen.get(n) ?? 0);
    }
    lens.sort((a, b) => a - b);
    const mean = lens.reduce((s, v) => s + v, 0) / lens.length;
    console.log(`nLeaves=${nL} r=0.90 TH=1.0: meanL=${mean.toFixed(0)} med=${lens[lens.length >> 1]} min=${lens[0]} max=${lens[lens.length - 1]} (n=${lens.length})`);
}
