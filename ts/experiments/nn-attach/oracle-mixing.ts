/**
 * E1 — the ORACLE-FEATURE mixing control (doc/plans/tree-mp-framework.md experimental roadmap; the pivotal
 * cheap test: does a STRICTLY-BETTER attachment scorer improve topology MIXING, or is scorer accuracy NOT the
 * bottleneck?).
 *
 * On a small SIMULATED fixture with KNOWN truth, displaced N SPR moves off truth, we compare two arms over
 * paired seeds:
 *   BASE    — the shipped reattach proposal (no residual).
 *   ORACLE  — an attachment residual that favours candidates whose GRAFTED topology is closer to the true tree
 *             (residual_c = −λ·RF(graftedTree_c, truth)).  This is the "perfect topology guide" — DB-safe by the
 *             Extension-I firewall (any residual only shapes the proposal), but it uses the (deployment-
 *             unavailable) truth, so it is an ORACLE control, not a deployable scorer.
 * Metric: recovery — mean RF-to-truth of the sampled trees + P(hit truth) + the reattach acceptance rate.
 *
 * Hypothesis: a perfect toward-truth guide recovers faster / mixes better than base.  NULL-meaning (quite
 * possible given the carried-CLV likelihood is near-optimal locally + the branch-length split lottery dominates
 * acceptance): scorer accuracy is NOT the mixing bottleneck ⇒ the reattach-TARGET axis is a dead end for
 * mixing, and effort pivots to the move-DISTRIBUTION axis (vs adaptive kernel weights).  Either result forks
 * the plan, which is the point.
 *
 * Run: EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/nn-oracle-mixing.ts [--leaves 6 --displace 5 --reps 4 --iters 12000 --lambda-oracle 3]
 */
import { Tree, BranchKey, Node, makeBranchKey, parseBranch, degree } from '../../tree';
import { History } from '../../history';
import { Real } from '../../mathutil';
import { runMCMC, MCMCConfig } from '../../mcmc-runner';
import { AttachScorerCtx } from '../../priors';
import { buildOracleFixture, NnMeasureOpts } from './measure';

// ---------------------------------------------------------------------------
// Topology helpers: X-subtree, the SPR grafted topology, leaf bipartitions, RF distance.
// ---------------------------------------------------------------------------
function leavesOf(tree: Tree): Set<Node> {
    const s = new Set<Node>();
    for (const bk of tree) { const [a, b] = parseBranch(bk); if (degree(a, tree) === 1) s.add(a); if (degree(b, tree) === 1) s.add(b); }
    return s;
}
function reachableFrom(tree: Tree, start: Node, blocked: Node): Set<Node> {
    const seen = new Set<Node>([blocked]); const stack = [start]; const out = new Set<Node>();
    while (stack.length) {
        const u = stack.pop()!;
        if (seen.has(u)) continue;
        seen.add(u); out.add(u);
        for (const bk of tree) { const [a, b] = parseBranch(bk); if (a === u && !seen.has(b)) stack.push(b); if (b === u && !seen.has(a)) stack.push(a); }
    }
    return out;
}
function maxNode(tree: Tree): Node { let m = 0; for (const bk of tree) { const [a, b] = parseBranch(bk); if (a > m) m = a; if (b > m) m = b; } return m; }
function neighbours(node: Node, tree: Tree): Node[] {
    const out: Node[] = [];
    for (const bk of tree) { const [a, b] = parseBranch(bk); if (a === node) out.push(b); else if (b === node) out.push(a); }
    return out;
}

/** The SPR grafted topology: detach X's subtree from degree-3 node `j`, contract `j` (merge its other two
 *  neighbours i,k), then split candidate edge (l,n) of the contracted tree with a fresh node m and attach X. */
export function graftedTree(base: Tree, j: Node, x: Node, l: Node, n: Node): Tree {
    const xNodes = reachableFrom(base, x, j);                 // X's subtree (incl. x)
    const jNbrs = neighbours(j, base).filter(v => v !== x);
    if (jNbrs.length !== 2) throw new Error(`graftedTree: j=${j} is not degree-3 (nbrs ${neighbours(j, base)})`);
    const [i, k] = jNbrs;
    // contracted T' = base minus X-subtree minus j, with i-k merged.
    const Tp = new Set<BranchKey>();
    for (const bk of base) {
        const [a, b] = parseBranch(bk);
        if (xNodes.has(a) || xNodes.has(b)) continue;        // drop X-subtree edges (incl. (j,x))
        if (a === j || b === j) continue;                    // drop (j,i),(j,k)
        Tp.add(bk);
    }
    Tp.add(makeBranchKey(i, k));
    // graft: split (l,n) with a fresh m, attach x; re-add X's internal subtree edges unchanged.
    const g = new Set<BranchKey>(Tp);
    const ln = makeBranchKey(l, n);
    if (!g.has(ln)) throw new Error(`graftedTree: candidate edge (${l},${n}) not in the contracted tree`);
    g.delete(ln);
    const m = maxNode(base) + 1;
    g.add(makeBranchKey(l, m)); g.add(makeBranchKey(m, n)); g.add(makeBranchKey(m, x));
    for (const bk of base) { const [a, b] = parseBranch(bk); if (xNodes.has(a) && xNodes.has(b)) g.add(bk); }
    return g;
}

/** Canonical leaf-bipartition set (one string per internal split; leaf ids are consistent between the chain
 *  tree and the truth, both descending from the simulated tree). */
export function bipartitions(tree: Tree, leafSet: Set<Node>): Set<string> {
    const bips = new Set<string>();
    for (const bk of tree) {
        const [a, b] = parseBranch(bk);
        const sideA = [...reachableFrom(tree, a, b)].filter(v => leafSet.has(v)).sort((p, q) => p - q);
        if (sideA.length < 2 || sideA.length > leafSet.size - 2) continue;   // trivial/pendant split
        const sideB = [...leafSet].filter(v => !sideA.includes(v)).sort((p, q) => p - q);
        const ka = sideA.join(','), kb = sideB.join(',');
        bips.add(ka < kb ? ka : kb);
    }
    return bips;
}
function rf(a: Set<string>, b: Set<string>): number {
    let d = 0;
    for (const k of a) if (!b.has(k)) d++;
    for (const k of b) if (!a.has(k)) d++;
    return d / 2;
}

// ---------------------------------------------------------------------------
// Self-test: grafting X back onto its OWN current edge must reproduce the base topology (RF = 0).
// ---------------------------------------------------------------------------
function selfTest(base: Tree): void {
    // pick a degree-3 internal node j with a neighbour x; graft x back at the (i,k) merged edge = its own spot.
    for (const bk of base) {
        const [a, b] = parseBranch(bk);
        for (const [j, x] of [[a, b], [b, a]] as [Node, Node][]) {
            if (degree(j, base) !== 3) continue;
            const nbrs = neighbours(j, base).filter(v => v !== x);
            if (nbrs.length !== 2) continue;
            const [i, k] = nbrs;
            const g = graftedTree(base, j, x, i, k);           // graft back onto the contracted (i,k) edge = original
            const baseBips = bipartitions(base, leavesOf(base));
            const gBips = bipartitions(g, leavesOf(g));
            if (rf(baseBips, gBips) !== 0) throw new Error(`selfTest: graft-back RF=${rf(baseBips, gBips)} (expected 0) for j=${j},x=${x}`);
            return;   // one successful check is enough
        }
    }
    throw new Error('selfTest: no degree-3 node found');
}

// ---------------------------------------------------------------------------
// The oracle residual + the arms.
// ---------------------------------------------------------------------------
function makeTowardTruthResidual(truthBips: Set<string>, leafSet: Set<Node>, lambda: number): (ctx: AttachScorerCtx) => Real {
    return (ctx: AttachScorerCtx): Real => {
        try {
            const g = graftedTree(ctx.history.tree, ctx.j, ctx.x, ctx.edge.l, ctx.edge.n);
            return -lambda * rf(bipartitions(g, leafSet), truthBips);
        } catch { return 0; }   // a malformed candidate ⇒ neutral (never throw inside a proposal)
    };
}

interface ArmResult { meanRf: number; pHit: number; reattachAccept: number; }

async function runArm(fx: { startH: History; params: any }, truthBips: Set<string>, leafSet: Set<Node>, seed: number, iters: number, residual?: (ctx: AttachScorerCtx) => Real): Promise<ArmResult> {
    const rfs: number[] = [];
    const res = await runMCMC(fx.startH, {
        seed, numIterations: iters, thinning: 5, burnIn: Math.floor(iters / 10), params: fx.params,
        reattachAttach: 'likelihood', reattachAttachBeta: 1, bandWidth: Infinity, subtreeExpansionProb: 0.5,
        reattachRealign: process.env.REATTACH_REALIGN === '0' ? false : true,   // diagnostic: 0 ⇒ PG (topology-only), isolates the offset from the alignment resample
        moveWeights: { alignSubtree: 1, pruneGraftAlign: 0, pruneGraft: 0, reattachMtm: 4 } as any,
        skipSampledHistoriesStorage: true, attachmentResidual: residual,
        onSample: (h: History) => { rfs.push(rf(bipartitions(h.tree, leafSet), truthBips)); },
    } as MCMCConfig);
    const ac = res.acceptanceCounts as any;
    const rm = ac?.reattachMtm ?? ac?.['reattachMtm'] ?? { accepted: 0, proposed: 0 };
    const meanRf = rfs.reduce((s, v) => s + v, 0) / Math.max(1, rfs.length);
    const pHit = rfs.filter(v => v === 0).length / Math.max(1, rfs.length);
    return { meanRf, pHit, reattachAccept: (rm.accepted ?? 0) / Math.max(1, rm.proposed ?? 0) };
}

async function main(): Promise<void> {
    const flag = (k: string, d: string) => { const i = process.argv.indexOf('--' + k); return i >= 0 ? process.argv[i + 1] : d; };
    const nLeaves = Number(flag('leaves', '6')), nDisplace = Number(flag('displace', '5'));
    const reps = Number(flag('reps', '4')), iters = Number(flag('iters', '12000')), lambda = Number(flag('lambda-oracle', '3'));
    const seedBase = Number(flag('seed', '4100'));
    const opts = { mode: 'oracle', nLeaves, treeHeight: 1.0, protein: false, seedBase, nDisplace, maxSeqLength: 200, lambda: 0.03, mu: 0.035, r: 0.5 } as unknown as NnMeasureOpts;
    const fx = await buildOracleFixture(opts);
    const leafSet = leavesOf(fx.startH.tree);
    const truthBips = bipartitions(fx.truth!.tree, leafSet);
    selfTest(fx.startH.tree);
    // eslint-disable-next-line no-console
    console.log(`[E1] ${nLeaves}-leaf oracle fixture, displaced ${nDisplace}; start RF-to-truth=${rf(bipartitions(fx.startH.tree, leafSet), truthBips)}; ${reps} reps × ${iters} iters; λ_oracle=${lambda}`);

    const base: ArmResult[] = [], oracle: ArmResult[] = [];
    const residual = makeTowardTruthResidual(truthBips, leafSet, lambda);
    for (let r = 0; r < reps; r++) {
        const seed = seedBase + 1 + r;
        base.push(await runArm(fx, truthBips, leafSet, seed, iters));                 // paired seed, no residual
        oracle.push(await runArm(fx, truthBips, leafSet, seed, iters, residual));     // same seed, oracle residual
    }
    const mean = (xs: number[]) => xs.reduce((s, v) => s + v, 0) / xs.length;
    const bRf = mean(base.map(a => a.meanRf)), oRf = mean(oracle.map(a => a.meanRf));
    const bHit = mean(base.map(a => a.pHit)), oHit = mean(oracle.map(a => a.pHit));
    const bAcc = mean(base.map(a => a.reattachAccept)), oAcc = mean(oracle.map(a => a.reattachAccept));
    // eslint-disable-next-line no-console
    console.log(`\n           meanRF-to-truth   P(hit truth)   reattach-accept`);
    // eslint-disable-next-line no-console
    console.log(`  BASE     ${bRf.toFixed(3)}             ${(100 * bHit).toFixed(1)}%          ${(100 * bAcc).toFixed(1)}%`);
    // eslint-disable-next-line no-console
    console.log(`  ORACLE   ${oRf.toFixed(3)}             ${(100 * oHit).toFixed(1)}%          ${(100 * oAcc).toFixed(1)}%`);
    const rfDrop = bRf > 0 ? (100 * (bRf - oRf) / bRf) : 0;
    // eslint-disable-next-line no-console
    console.log(`\nVERDICT: oracle vs base — meanRF ${rfDrop >= 0 ? '−' : '+'}${Math.abs(rfDrop).toFixed(1)}% (lower=better recovery), ` +
        `P(hit) ${bHit > 0 || oHit > 0 ? `${(100 * bHit).toFixed(1)}%→${(100 * oHit).toFixed(1)}%` : 'n/a'}.  ` +
        `${oRf < bRf - 0.05 ? 'Oracle RECOVERS BETTER ⇒ scorer/selection IS a mixing lever.' : 'Oracle ≈ base ⇒ selection is NOT the recovery bottleneck (pivot to move-distribution / acceptance).'}`);
}

main().then(() => process.exit(0)).catch((e) => { console.error(e); process.exit(1); });
