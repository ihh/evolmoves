/**
 * Seed selection for the M3 Stage-2/3 sweeps.
 *
 * The recovery harness draws each replicate's truth deterministically from
 * `seedBase + 100*r`.  Stage 2/3 use R=1 (rep 0 only), so the single truth per
 * fixture is `seed = seedBase`.  The TKF92 length distribution is heavy-tailed,
 * so a careless seedBase can draw a DEGENERATE truth (mean leaf L ≈ 10, no
 * phylogenetic signal — pTopo recovery becomes about un-identifiability, not
 * mixing).  This probe scans candidate seedBases and reports the rep-0 truth
 * mean leaf L for every fixture, so we pick a seedBase whose truths are all
 * solidly non-degenerate (and near their length targets).
 *
 *   npx tsx ts/experiments/benchmarks/m3/pick-seed.ts [startSeed] [count]
 */
import { sampleUniformSimplex } from '../../../mathutil';
import { BranchLengthMap, parseBranch } from '../../../tree';
import { SimulateHistory } from '../../../simulator';
import { seededRNG } from '../../../rng';
import { randomBifurcatingTree, buildProteinTkfParams } from '../recovery';
import { FIXTURES, Fixture } from './design';

/** mean leaf length of the rep-0 truth for `fixture` at `seedBase`. */
function rep0MeanLeafLen(fixture: Fixture, seedBase: number): number {
    const params = buildProteinTkfParams(fixture.lambda, fixture.mu, fixture.r);
    const rng = seededRNG(seedBase); // rep 0 ⇒ seedBase + 100*0
    const { tree, nodeName, rootNode } = randomBifurcatingTree(rng, fixture.nLeaves);
    const bk = Array.from(tree);
    const bl: BranchLengthMap = new Map();
    const d = sampleUniformSimplex(rng, bk.length, fixture.treeHeight);
    bk.forEach((k, i) => bl.set(k, d[i]));
    const h = SimulateHistory(rng, tree, bl, rootNode, nodeName, params);
    const deg = new Map<number, number>();
    for (const k of tree) { const [a, b] = parseBranch(k); deg.set(a, (deg.get(a) ?? 0) + 1); deg.set(b, (deg.get(b) ?? 0) + 1); }
    const lens: number[] = [];
    for (const [n, dg] of deg) if (dg === 1) lens.push(h.seqLen.get(n) ?? 0);
    return lens.reduce((s, v) => s + v, 0) / lens.length;
}

// Per-fixture non-degeneracy floors (well above the L≈15 signal threshold; a
// fraction of each target so a "representative" draw clears it).
const FLOOR: Record<string, number> = { 'F-easy': 55, 'F-std': 100, 'F-hard': 150, 'F-big': 100, 'F-holdout': 100 };

function main() {
    const start = Number(process.argv[2] ?? 20260610);
    const count = Number(process.argv[3] ?? 30);
    const names = ['F-easy', 'F-std', 'F-hard', 'F-big', 'F-holdout'];
    console.log(`# rep-0 truth mean leaf L by seedBase (floors: ${JSON.stringify(FLOOR)})`);
    console.log(`seedBase   | ${names.map(n => n.padStart(9)).join(' ')} | stage2_ok | holdout_ok`);
    const stage2Ok: number[] = [], holdoutOk: number[] = [];
    for (let s = start; s < start + count; s++) {
        const lens = names.map(n => rep0MeanLeafLen(FIXTURES[n], s));
        const s2ok = ['F-easy', 'F-std', 'F-hard', 'F-big'].every(n => lens[names.indexOf(n)] >= FLOOR[n]);
        const hok = lens[names.indexOf('F-holdout')] >= FLOOR['F-holdout'];
        if (s2ok) stage2Ok.push(s);
        if (hok) holdoutOk.push(s);
        console.log(`${s} | ${lens.map(l => l.toFixed(0).padStart(9)).join(' ')} | ${s2ok ? 'YES' : '   '}       | ${hok ? 'YES' : ''}`);
    }
    console.log('');
    console.log(`# stage2-ok seedBases (all of easy/std/hard/big ≥ floor): ${stage2Ok.join(', ') || '(none in range)'}`);
    console.log(`# holdout-ok seedBases: ${holdoutOk.join(', ') || '(none)'}`);
}

main();
