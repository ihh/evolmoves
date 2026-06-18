/**
 * BB12029 topology-mixing benchmark: the Mode-2 time-valid subtree-slide MTM
 * (#111, `tryTimeValidSlideMtm`) vs the Mode-1 topology-move baseline, on the
 * REAL divergent protein family where our Mode-1 topology moves froze at ~0%
 * acceptance ([[baliphy-topology-mixing]]).  The bali-phy bar on the same family
 * is lag-1 normalised RF ≈ 0.455 (38–100× our frozen ~0.012).
 *
 * Hypothesis (the #111 payoff): the relaxed clock frees the merged edge + the
 * split + the new node age, and the MTM SELECTS among (age, rates) by realign-
 * marginal weight, so reattachment lands at a length that the data accepts —
 * unfreezing topology where the Mode-1 fixed-length regraft could not.
 *
 * Fixture: our own posterior sample (tree + alignment) from `~/baliphy/exp/
 * ourtrace/BB12029.samples.stk` — 12 protein leaves, real BB12029 alignment.
 * The unrooted tree is rooted at its NH root (a trifurcation; `coalescentIntervals`
 * handles it, and the slide never touches the root).  Mode-2 conversion is EXACT
 * (likelihood-preserving): node times by depth-from-leaves, then per-branch clock
 * rate ρ = B / (t_parent − t_child); the UCLN hyperparameters are FIT to those
 * rates so the init sits at the prior centre, and Ne is the coalescent MLE.
 *
 * Both chains run the SAME wall-clock budget from the SAME H0; we compare topology
 * mixing achieved (topology-move acceptance, distinct topologies visited, lag-1
 * normalised RF between successive thinned tree samples).
 *
 * Usage: npx tsx ts/experiments/bb12029-timetree-mtm-bench.ts [stk] [seconds] [bandWidth] [thin]
 */
import * as fs from 'fs';
import * as zlib from 'zlib';
import { parseStockholm, History } from '../history';
import { runMCMC } from '../mcmc-runner';
import { denseRateMatrixFromJSON } from '../submat';
import { TKF92Params } from '../tkf';
import { Node, BranchKey, makeBranchKey, parseBranch, GetTreeNodes, degree, Children } from '../tree';
import { StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot, deriveBranchLengths } from '../tree-state';
import { constantCoalescentTermFixedNe, coalescentIntervals } from '../timetree/coalescent';
import { uclnClockTerm } from '../timetree/clocks';
import { timeTreeMovesTerm, timeTreeRateMovesTerm } from '../timetree/moves';
import { exponentialBranchLengthPrior } from '../priors';
import { extendedObservedAlphabet, decodeResidue } from '../iupac';

const STK = process.argv[2] ?? `${process.env.HOME}/baliphy/exp/ourtrace/BB12029.samples.stk`;
const SECONDS = Number(process.argv[3] ?? 90);
// FULL ENVELOPE by default (bandWidth = Infinity).  A banded envelope confines the
// realignment DP to a diagonal around the CURRENT alignment, so on a divergent
// alignment the new topology's alignment lies outside the band and the move can't
// reach it → manufactured freeze ([[no-band-for-hard-alignments]], [[baliphy-topology-mixing]]).
// The arg is kept only as an explicit override for near-certain alignments.
const BAND = process.argv[4] && process.argv[4] !== 'inf' ? Number(process.argv[4]) : Infinity;
const THIN = Number(process.argv[5] ?? 20);

const lg = JSON.parse(fs.readFileSync('ts/__tests__/__data__/lg.json', 'utf8'));
// Match the warm-init / ourtrace generation params (evolmoves CLI defaults, per
// branchlen-spr-diagnostic.ts) so the foreign-start burn-in is short.
const params: TKF92Params = { sub: denseRateMatrixFromJSON(lg), indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
const ALPHABET = (lg.alphabet as string).split('');
const ext = extendedObservedAlphabet(ALPHABET);
const decodeChar = (c: string) => decodeResidue(c, ext, 'lenient');

/** Bipartition signature of a tree (set of "minLeafSet|maxLeafSet" strings over
 *  leaf NAMES, so it is comparable across chains / re-id'd histories). */
function bipartitions(h: History): Set<string> {
    const leafSet = new Set<number>();
    for (const n of GetTreeNodes(h.tree)) if (degree(n, h.tree) <= 1) leafSet.add(n);
    const name = (n: number) => h.nodeName!.nodeToName.get(n) ?? String(n);
    const reach = (start: number, blocked: number): Set<number> => {
        const out = new Set<number>(); const seen = new Set<number>([blocked]); const stk = [start];
        while (stk.length) {
            const v = stk.pop()!; if (seen.has(v)) continue; seen.add(v);
            if (leafSet.has(v)) out.add(v);
            for (const bk of h.tree) { const [a, b] = parseBranch(bk); if (a === v && !seen.has(b)) stk.push(b); if (b === v && !seen.has(a)) stk.push(a); }
        }
        return out;
    };
    const bips = new Set<string>();
    for (const bk of h.tree) {
        const [a, b] = parseBranch(bk);
        const la = [...reach(a, b)].map(name).sort(); const lb = [...reach(b, a)].map(name).sort();
        if (la.length < 2 && lb.length < 2) continue; // trivial (leaf) edge — skip
        const sa = la.join(','), sb = lb.join(',');
        bips.add(sa < sb ? `${sa}|${sb}` : `${sb}|${sa}`);
    }
    return bips;
}
const symDiff = (x: Set<string>, y: Set<string>): number => {
    let d = 0; for (const e of x) if (!y.has(e)) d++; for (const e of y) if (!x.has(e)) d++; return d;
};

/** EXACT Mode-2 conversion of a rooted Mode-1 history: node times by depth-from-
 *  leaves (t_n = max_c(t_c + B(n,c))), then ρ(n,c) = B(n,c)/(t_n − t_c).  Returns
 *  the extra-state, the fitted UCLN (M, σ) and the coalescent-MLE Ne. */
function toMode2(h: History, root: Node) {
    const nodeTimes = new Map<Node, number>();
    const visit = (n: number): number => {
        const kids = Children(n, h.tree, root);
        if (kids.length === 0) { nodeTimes.set(n, 0); return 0; }
        let t = 0;
        for (const c of kids) { const tc = visit(c); t = Math.max(t, tc + h.branchLength.get(makeBranchKey(n, c))!); }
        nodeTimes.set(n, t); return t;
    };
    visit(root);
    const clockRates = new Map<BranchKey, number>();
    const logr: number[] = [];
    for (const bk of h.tree) {
        const [a, b] = parseBranch(bk);
        const [p, c] = nodeTimes.get(a)! > nodeTimes.get(b)! ? [a, b] : [b, a];
        const dur = nodeTimes.get(p)! - nodeTimes.get(c)!;
        const rho = dur > 0 ? h.branchLength.get(bk)! / dur : 1;
        clockRates.set(bk, rho > 0 ? rho : 1e-6);
        logr.push(Math.log(clockRates.get(bk)!));
    }
    const M = logr.reduce((s, x) => s + x, 0) / logr.length;
    const sigma = Math.max(0.25, Math.sqrt(logr.reduce((s, x) => s + (x - M) * (x - M), 0) / logr.length));
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
        ['tree.clockRates', clockRatesStateSlot(clockRates)],
        ['tree.root', rootStateSlot(root)],
    ]);
    const { N, S } = coalescentIntervals(h.tree, nodeTimes);
    const Ne = Math.max(1e-3, S / Math.max(1, N - 1)); // coalescent MLE
    return { extra, M, sigma, Ne };
}

interface MixStats { label: string; iters: number; topoAcc: string; samples: number; uniqueTopos: number; lag1RF: number; meanRawRF: number; logL0: number; logL1: number; }

async function runChain(label: string, h0: History, mode2Extra: Map<string, StateSlot> | undefined,
    priorTerms: any[], moveWeights: any, seed: number): Promise<MixStats> {
    const sigs: Set<string>[] = [];
    let lastCap = -1;
    const res = await runMCMC(h0, {
        seed, numIterations: 100_000_000, params, bandWidth: BAND, thinning: 1, burnIn: 0,
        skipSampledHistoriesStorage: true, subtreeExpansionProb: 0.6,
        maxWallClockSeconds: SECONDS, moveWeights, priorTerms,
        ...(mode2Extra ? { resumeExtra: mode2Extra } : {}),
        onSampleState: (h: History, _e: Map<string, StateSlot>, iter: number) => {
            if (iter - lastCap < THIN) return; lastCap = iter;
            sigs.push(bipartitions(h));
        },
    } as any);
    const acc = res.acceptanceCounts;
    const nz = Object.entries(acc).filter(([, v]: any) => v.proposed > 0).map(([k, v]: any) => `${k}=${v.accepted}/${v.proposed}`).join(' ');
    console.error(`  [${label}] move counts: ${nz} | termOps=${[...res.termOpAcceptanceCounts].map(([k, v]) => `${k}=${v.accepted}/${v.proposed}`).join(' ')}`);
    const topoKeys = ['timeValidSlideMtm', 'gibbsSPR', 'spraPendantMtm', 'pruneGraftAlign', 'nni'];
    let ta = 0, tp = 0; for (const k of topoKeys) { const c = (acc as any)[k]; if (c) { ta += c.accepted; tp += c.proposed; } }
    // Post-hoc burn-in: discard the first 40% of thinned samples (the chain re-
    // equilibrates from a foreign-param start) for the lag-1-RF / unique-topology
    // mixing summary; topology ACCEPT counts are reported over the whole run.
    const burn = Math.floor(sigs.length * 0.4);
    const post = sigs.slice(burn);
    const uniq = new Set(post.map(s => [...s].sort().join(';'))).size;
    let rfSum = 0, n = 0; for (let i = 1; i < post.length; i++) { rfSum += symDiff(post[i - 1], post[i]); n++; }
    const NLEAF = [...GetTreeNodes(h0.tree)].filter(x => degree(x, h0.tree) <= 1).length;
    const maxRF = 2 * (NLEAF - 3);
    const meanRawRF = n > 0 ? rfSum / n : 0;
    const ll = res.logLikelihoods;
    return { label, iters: ll.length, topoAcc: `${ta}/${tp}`, samples: post.length,
        uniqueTopos: uniq, lag1RF: meanRawRF / maxRF, meanRawRF,
        logL0: ll.length ? ll[0] : NaN, logL1: ll.length ? ll[ll.length - 1] : NaN };
}

(async () => {
    const raw = STK.endsWith('.gz') ? zlib.gunzipSync(fs.readFileSync(STK)).toString('utf8') : fs.readFileSync(STK, 'utf8');
    // Take the FIRST sample block (up to the second "# STOCKHOLM" or EOF).
    const blocks = raw.split(/(?=# STOCKHOLM)/).filter(b => /#=GF\s+NH/.test(b));
    const { history: H0 } = parseStockholm(blocks[0], ext.alphabet, '-', decodeChar);
    const root = H0.nodeName!.nameToNode.get('anc_21')!;
    const NLEAF = [...GetTreeNodes(H0.tree)].filter(x => degree(x, H0.tree) <= 1).length;
    const { extra, M, sigma, Ne } = toMode2(H0, root);
    // Sanity: the EXACT conversion must reproduce H0's branch lengths.
    const derived = deriveBranchLengths(extra, H0.tree);
    let maxBLerr = 0; for (const [bk, ell] of derived) maxBLerr = Math.max(maxBLerr, Math.abs(ell - H0.branchLength.get(bk)!));
    const Ls = [...GetTreeNodes(H0.tree)].filter(x => degree(x, H0.tree) <= 1).map(x => H0.seqLen.get(x)!);
    console.log(`# BB12029 time-tree MTM benchmark — ${STK}`);
    console.log(`# ${NLEAF} leaves, seqLen[${Math.min(...Ls)}..${Math.max(...Ls)}], band=${BAND}, ${SECONDS}s/chain, thin=${THIN} | Mode-2: Ne=${Ne.toFixed(3)} UCLN(M=${M.toFixed(3)},σ=${sigma.toFixed(3)}) BLconv-err=${maxBLerr.toExponential(1)}`);
    if (maxBLerr > 1e-6) { console.error(`FATAL: Mode-2 conversion not length-preserving (${maxBLerr}).`); process.exit(3); }

    // Mode-1 baseline: ALL Mode-1 moves — alignment (alignBranch/alignNode/
    // alignSubtree) + topology (gibbsSPR, spraPendantMtm, NNI, PGA) + BL relax
    // (branchSlide, treeScale).  (pruneGraftAlign/pruneGraft are read WITHOUT a
    // `?? 0` default in the runner, so they must be passed explicitly or totalWeight
    // goes NaN and selectMove falls through to the last move.)
    const mode1 = await runChain('Mode-1 (full move set)', H0, undefined,
        [exponentialBranchLengthPrior(1 / 0.5)],
        { alignBranch: 2, alignNode: 2, alignSubtree: 2, pruneGraftAlign: 1, pruneGraft: 0,
          gibbsSpr: 3, spraPendantMtm: 3, nni: 1, branchSlide: 1, treeScale: 1, pendantTries: 4 }, 20260618);
    // Mode-2: ALL Mode-2-compatible moves — alignment (same as Mode-1) + the time-
    // valid slide MTM (the Mode-2 topology move) + the time/rate term-ops (the Mode-2
    // BL relaxation; Mode-1 branchSlide/treeScale/PGA are EXCLUDED — they set branch
    // lengths the Mode-1 way, which conflicts with the derived times×rates).
    const mode2 = await runChain('Mode-2 (timeValidSlideMtm)', { ...H0, branchLength: derived }, extra,
        [constantCoalescentTermFixedNe(Ne), uclnClockTerm({ logMean: M, logSd: sigma }),
         timeTreeMovesTerm({ logScaleBound: 0.5 }), timeTreeRateMovesTerm({ logScaleBound: 0.5 })],
        { alignBranch: 2, alignNode: 2, alignSubtree: 2, pruneGraftAlign: 0, pruneGraft: 0, timeValidSlideMtm: 6 }, 20260618);

    console.log(`\n${'chain'.padEnd(28)} ${'iters'.padStart(6)} ${'topoAcc'.padStart(10)} ${'uniqTopo'.padStart(8)} ${'lag1RF'.padStart(7)} ${'rawRF'.padStart(6)} ${'logL: start→end'.padStart(22)}`);
    for (const s of [mode1, mode2])
        console.log(`${s.label.padEnd(28)} ${String(s.iters).padStart(6)} ${s.topoAcc.padStart(10)} ${String(s.uniqueTopos).padStart(8)} ${s.lag1RF.toFixed(3).padStart(7)} ${s.meanRawRF.toFixed(2).padStart(6)} ${(s.logL0.toFixed(0) + '→' + s.logL1.toFixed(0)).padStart(22)}`);
    // bali-phy bar, computed directly from ~/baliphy/exp/BB12029-1/C1.trees with the
    // SAME bipartition-symmetric-difference metric (/tmp/baliphy_bar.py): 555 trees,
    // 33 unique topologies, raw lag-1 RF ≈ 0.47 (normalised 0.026), 17% of consecutive
    // samples change topology.  Matches [[baliphy-topology-mixing]]'s "0.455" (that was
    // RAW RF).  Our Mode-1 historically froze (~0.012 raw).  NB: thinning differs, so
    // compare ORDERS OF MAGNITUDE (does Mode-2 get off zero) not exact lag-1 values.
    console.log(`\n# bali-phy bar (BB12029, C1.trees, same metric): raw lag-1 RF≈0.47 (norm 0.026), 33 topos, 17% change.`);
    console.log(`# Mode-1 historically frozen (~0.012 raw). Question: does Mode-2 MTM get OFF zero?`);
})();
