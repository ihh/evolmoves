/**
 * M3a — fixture-regime calibration probe.
 *
 * The M3 hyperparameter screen (doc/archive/post-webgpu-experimental-plan.md §M3) needs
 * five simulated-control fixtures whose mean leaf sequence length hits a
 * target:
 *
 *   F-easy   ~80   leaf L, treeHeight 0.5,  4-leaf   (sanity baseline)
 *   F-std    ~150  leaf L, treeHeight 1.0,  4-leaf   (main fixture = V3 regime)
 *   F-hard   ~250  leaf L, treeHeight 2.0,  4-leaf   (stress: heavy indels)
 *   F-big    ~150  leaf L, treeHeight 1.0,  8-leaf   (tree-size interaction)
 *   F-holdout~150  leaf L, treeHeight 1.0, 12-leaf   (Stage-3 universality)
 *
 * Under TKF92 the equilibrium sequence-length distribution is set by
 * (lambda, mu, r) and is (to first order) INDEPENDENT of branch length, so
 * treeHeight controls divergence/saturation, not length.  We therefore tune
 * the fragment-extension r (smoother than lambda near mu) to move mean leaf L,
 * holding lambda=0.475, mu=0.5 (the V3 protein regime) fixed.
 *
 * This probe reuses the recovery harness's EXACT truth-generation path
 * (randomBifurcatingTree + sampleUniformSimplex + buildProteinTkfParams +
 * SimulateHistory) so the L it reports is precisely the L the M3 chains see.
 * For each regime it reports, over R truths: mean/min/max leaf length, mean
 * alignment length (BuildMSA columns), gap fraction, and mean pairwise leaf
 * identity (a divergence proxy; lower = more diverged = harder topology).
 *
 * Run:
 *   npx tsx ts/experiments/benchmarks/m3/calibrate-fixtures.ts
 */
import { sampleUniformSimplex } from '../../../mathutil';
import { BranchLengthMap, parseBranch } from '../../../tree';
import { History, BuildMSA } from '../../../history';
import { SimulateHistory } from '../../../simulator';
import { seededRNG } from '../../../rng';
import { randomBifurcatingTree, buildProteinTkfParams } from '../recovery';

interface Regime {
    label: string;
    lambda: number;
    mu: number;
    r: number;
    treeHeight: number;
    nLeaves: number;
}

/** Leaf nodes = degree-1 nodes (one incident branch). */
function leafNodes(h: History): number[] {
    const deg = new Map<number, number>();
    for (const bk of h.tree) {
        const [i, j] = parseBranch(bk);
        deg.set(i, (deg.get(i) ?? 0) + 1);
        deg.set(j, (deg.get(j) ?? 0) + 1);
    }
    return [...deg.entries()].filter(([, d]) => d === 1).map(([n]) => n);
}

/** Mean pairwise leaf identity over the true MSA: for each leaf pair, the
 *  fraction of columns where BOTH leaves have a residue and the residues are
 *  equal, out of columns where both are present.  Averaged over all pairs.
 *  A coarse divergence proxy. */
function meanPairwiseIdentity(h: History): number {
    const leaves = leafNodes(h);
    const msa = BuildMSA(h);
    let pairSum = 0, pairCount = 0;
    for (let a = 0; a < leaves.length; a++) {
        for (let b = a + 1; b < leaves.length; b++) {
            const la = leaves[a], lb = leaves[b];
            let both = 0, same = 0;
            for (const col of msa) {
                const ra = col.get(la);
                const rb = col.get(lb);
                if (ra === undefined || rb === undefined) continue;
                both++;
                if (ra === rb) same++;
            }
            if (both > 0) { pairSum += same / both; pairCount++; }
        }
    }
    return pairCount > 0 ? pairSum / pairCount : NaN;
}

function probe(regime: Regime, R: number, seedBase: number) {
    const params = buildProteinTkfParams(regime.lambda, regime.mu, regime.r);
    const leafLens: number[] = [];
    const alnLens: number[] = [];
    const gapFracs: number[] = [];
    const pids: number[] = [];
    for (let rep = 0; rep < R; rep++) {
        const rng = seededRNG(seedBase + 100 * rep);
        const { tree, nodeName, rootNode } = randomBifurcatingTree(rng, regime.nLeaves);
        const branchKeys = Array.from(tree);
        const blDraw = sampleUniformSimplex(rng, branchKeys.length, regime.treeHeight);
        const branchLength: BranchLengthMap = new Map();
        for (let i = 0; i < branchKeys.length; i++) branchLength.set(branchKeys[i], blDraw[i]);
        const h = SimulateHistory(rng, tree, branchLength, rootNode, nodeName, params);
        const leaves = leafNodes(h);
        const lens = leaves.map(n => h.seqLen.get(n) ?? 0);
        for (const L of lens) leafLens.push(L);
        const msa = BuildMSA(h);
        alnLens.push(msa.length);
        // gap fraction = fraction of (leaf, column) cells that are gaps.
        let cells = 0, gaps = 0;
        for (const col of msa) for (const n of leaves) { cells++; if (col.get(n) === undefined) gaps++; }
        gapFracs.push(cells > 0 ? gaps / cells : NaN);
        pids.push(meanPairwiseIdentity(h));
    }
    const mean = (xs: number[]) => xs.reduce((s, v) => s + v, 0) / xs.length;
    const sorted = [...leafLens].sort((a, b) => a - b);
    return {
        label: regime.label,
        regime,
        nTruths: R,
        meanLeafLen: mean(leafLens),
        minLeafLen: sorted[0],
        maxLeafLen: sorted[sorted.length - 1],
        medLeafLen: sorted[Math.floor(sorted.length / 2)],
        meanAlnLen: mean(alnLens),
        meanGapFrac: mean(gapFracs),
        meanPairID: mean(pids),
    };
}

function main() {
    const R = Number(process.env.M3_PROBE_R ?? 20);
    const seedBase = 20260608;

    // Pass 1: r-sweep at TH=1.0, 4-leaf to map L(r); lambda/mu fixed at V3.
    const rSweep: Regime[] = [0.80, 0.85, 0.88, 0.90, 0.92, 0.94].map(r => ({
        label: `rsweep r=${r}`, lambda: 0.475, mu: 0.5, r, treeHeight: 1.0, nLeaves: 4,
    }));

    // Pass 2: candidate final fixtures at their REAL (treeHeight, nLeaves).
    // r values are first guesses; adjust after seeing Pass 1.
    const candidates: Regime[] = [
        { label: 'F-easy?   ', lambda: 0.475, mu: 0.5, r: 0.83, treeHeight: 0.5, nLeaves: 4 },
        { label: 'F-std     ', lambda: 0.475, mu: 0.5, r: 0.90, treeHeight: 1.0, nLeaves: 4 },
        { label: 'F-hard?   ', lambda: 0.475, mu: 0.5, r: 0.94, treeHeight: 2.0, nLeaves: 4 },
        { label: 'F-big     ', lambda: 0.475, mu: 0.5, r: 0.90, treeHeight: 1.0, nLeaves: 8 },
        { label: 'F-holdout ', lambda: 0.475, mu: 0.5, r: 0.90, treeHeight: 1.0, nLeaves: 12 },
    ];

    const hdr = 'label        | lam   mu   r    TH   nL | meanL  med  min  max | alnLen gapF  pid';
    const sep = '-------------|------------------------|---------------------|----------------';
    console.log(`# M3 fixture calibration probe (R=${R} truths/regime, seedBase=${seedBase})`);
    console.log(`# protein LG; mean leaf L target: F-easy~80 F-std~150 F-hard~250`);
    console.log('');
    console.log('## Pass 1 — r-sweep (lambda=0.475 mu=0.5 TH=1.0 4-leaf): map L(r)');
    console.log(hdr); console.log(sep);
    for (const reg of rSweep) {
        const s = probe(reg, R, seedBase);
        printRow(s);
    }
    console.log('');
    console.log('## Pass 2 — candidate final fixtures at real (TH, nLeaves)');
    console.log(hdr); console.log(sep);
    for (const reg of candidates) {
        const s = probe(reg, R, seedBase);
        printRow(s);
    }
}

function printRow(s: ReturnType<typeof probe>) {
    const g = s.regime;
    console.log(
        `${s.label.padEnd(12)} | ` +
        `${g.lambda.toFixed(3)} ${g.mu.toFixed(2)} ${g.r.toFixed(2)} ${g.treeHeight.toFixed(1)}  ${String(g.nLeaves).padStart(2)} | ` +
        `${s.meanLeafLen.toFixed(0).padStart(5)} ${s.medLeafLen.toFixed(0).padStart(4)} ${s.minLeafLen.toFixed(0).padStart(4)} ${s.maxLeafLen.toFixed(0).padStart(4)} | ` +
        `${s.meanAlnLen.toFixed(0).padStart(6)} ${s.meanGapFrac.toFixed(2)} ${s.meanPairID.toFixed(3)}`,
    );
}

main();
