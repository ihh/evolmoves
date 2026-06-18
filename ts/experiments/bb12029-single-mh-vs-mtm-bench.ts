/**
 * BB12029 THROUGHPUT head-to-head: the Mode-2 SINGLE-MH time-valid slide
 * (`tryTimeValidSlideMove`, one realignment DP per topology move, blind-prior
 * reattachment, lengths refined by the cheap time/rate slice moves) vs the
 * MULTIPLE-TRY MTM (`tryTimeValidSlideMtm`, ~2|B_valid| marginalization DPs per
 * move) at reach=∞ and reach=1, all against the instrumented bali-phy bar.
 *
 * This answers the design question Ian raised: "Why are we doing 40 DPs where
 * bali-phy does 3?  Does bali-phy do one DP to get an alignment and then MCMC on
 * the branch length given that alignment?"  bali-phy's shape is: ONE around-node
 * (marginalization) DP per topology candidate over the LOCAL NNI neighbourhood,
 * then SEPARATE cheap branch-length slice moves that re-score the likelihood at
 * the FIXED alignment (no DP).  We mirror that two ways:
 *   - single-MH slide  = bali-phy SPR(flat)/(path) shape: propose topology+blind
 *     reattachment, single-MH accept (1 DP), cheap slices refine lengths after.
 *   - MTM reach=1       = bali-phy NNI(3-way) shape: marginalize the alignment over
 *     the NNI neighbourhood (~3 candidates × 1 DP), select by realign-marginal.
 *   - MTM reach=∞       = the "40 DP" full-SPR enumeration (the move we doubted).
 *
 * The cheap branch-length slices in all three Mode-2 chains are the time/rate
 * term-ops (node-height slide, times-scaling, up-down, clock-rate slide/swap):
 * they re-derive branchLength and re-score the likelihood at the FIXED alignment
 * — NO Forward DP, exactly bali-phy's branch-length-slice.
 *
 * FULL ENVELOPE by default ([[no-band-for-hard-alignments]]).  Same wall-clock
 * budget from the same H0; we compare moves/s, topology-accept%, topology-
 * accepts/s, and topology mixing (unique topologies, lag-1 normalised RF).
 *
 * Usage: npx tsx ts/experiments/bb12029-single-mh-vs-mtm-bench.ts [stk] [seconds] [band] [thin]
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
import { extendedObservedAlphabet, decodeResidue } from '../iupac';

const STK = process.argv[2] ?? `${process.env.HOME}/baliphy/exp/ourtrace/BB12029.samples.stk`;
const SECONDS = Number(process.argv[3] ?? 120);
const BAND = process.argv[4] && process.argv[4] !== 'inf' ? Number(process.argv[4]) : Infinity;
const THIN = Number(process.argv[5] ?? 20);

const lg = JSON.parse(fs.readFileSync('ts/__tests__/__data__/lg.json', 'utf8'));
const params: TKF92Params = { sub: denseRateMatrixFromJSON(lg), indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
const ALPHABET = (lg.alphabet as string).split('');
const ext = extendedObservedAlphabet(ALPHABET);
const decodeChar = (c: string) => decodeResidue(c, ext, 'lenient');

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
        if (la.length < 2 && lb.length < 2) continue;
        const sa = la.join(','), sb = lb.join(',');
        bips.add(sa < sb ? `${sa}|${sb}` : `${sb}|${sa}`);
    }
    return bips;
}
const symDiff = (x: Set<string>, y: Set<string>): number => {
    let d = 0; for (const e of x) if (!y.has(e)) d++; for (const e of y) if (!x.has(e)) d++; return d;
};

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
    const Ne = Math.max(1e-3, S / Math.max(1, N - 1));
    return { extra, M, sigma, Ne };
}

interface MixStats {
    label: string; wallS: number; iters: number; movesPerS: number;
    topoAttempt: number; topoAccept: number; topoAccPct: number; topoAccPerS: number;
    samples: number; uniqueTopos: number; lag1RF: number; logL0: number; logL1: number;
    moveBreakdown: string;
}

async function runChain(label: string, h0: History, mode2Extra: Map<string, StateSlot>,
    priorTerms: any[], moveWeights: any, slideReach: number, seed: number): Promise<MixStats> {
    const sigs: Set<string>[] = [];
    let lastCap = -1;
    const t0 = Date.now();
    const res = await runMCMC(h0, {
        seed, numIterations: 100_000_000, params, bandWidth: BAND, thinning: 1, burnIn: 0,
        skipSampledHistoriesStorage: true, subtreeExpansionProb: 0.6, slideReach,
        maxWallClockSeconds: SECONDS, moveWeights, priorTerms, resumeExtra: mode2Extra,
        onSampleState: (h: History, _e: Map<string, StateSlot>, iter: number) => {
            if (iter - lastCap < THIN) return; lastCap = iter;
            sigs.push(bipartitions(h));
        },
    } as any);
    const wallS = (Date.now() - t0) / 1000;
    const acc = res.acceptanceCounts;
    const nz = Object.entries(acc).filter(([, v]: any) => v.proposed > 0).map(([k, v]: any) => `${k}=${v.accepted}/${v.proposed}`).join(' ');
    const termOps = [...res.termOpAcceptanceCounts].map(([k, v]) => `${k}=${v.accepted}/${v.proposed}`).join(' ');
    // Topology moves across BOTH single-try and MTM (only one is active per chain).
    const topoKeys = ['timeValidSlide', 'timeValidSlideMtm'];
    let ta = 0, tp = 0; for (const k of topoKeys) { const c = (acc as any)[k]; if (c) { ta += c.accepted; tp += c.proposed; } }
    const burn = Math.floor(sigs.length * 0.4);
    const post = sigs.slice(burn);
    const uniq = new Set(post.map(s => [...s].sort().join(';'))).size;
    let rfSum = 0, n = 0; for (let i = 1; i < post.length; i++) { rfSum += symDiff(post[i - 1], post[i]); n++; }
    const NLEAF = [...GetTreeNodes(h0.tree)].filter(x => degree(x, h0.tree) <= 1).length;
    const maxRF = 2 * (NLEAF - 3);
    const ll = res.logLikelihoods;
    const iters = ll.length;
    return {
        label, wallS, iters, movesPerS: iters / wallS,
        topoAttempt: tp, topoAccept: ta, topoAccPct: tp > 0 ? 100 * ta / tp : 0, topoAccPerS: ta / wallS,
        samples: post.length, uniqueTopos: uniq, lag1RF: n > 0 ? (rfSum / n) / maxRF : 0,
        logL0: iters ? ll[0] : NaN, logL1: iters ? ll[iters - 1] : NaN,
        moveBreakdown: `${nz} | termOps: ${termOps}`,
    };
}

(async () => {
    const raw = STK.endsWith('.gz') ? zlib.gunzipSync(fs.readFileSync(STK)).toString('utf8') : fs.readFileSync(STK, 'utf8');
    const blocks = raw.split(/(?=# STOCKHOLM)/).filter(b => /#=GF\s+NH/.test(b));
    const { history: H0 } = parseStockholm(blocks[0], ext.alphabet, '-', decodeChar);
    const root = H0.nodeName!.nameToNode.get('anc_21')!;
    const NLEAF = [...GetTreeNodes(H0.tree)].filter(x => degree(x, H0.tree) <= 1).length;
    const { extra, M, sigma, Ne } = toMode2(H0, root);
    const derived = deriveBranchLengths(extra, H0.tree);
    let maxBLerr = 0; for (const [bk, ell] of derived) maxBLerr = Math.max(maxBLerr, Math.abs(ell - H0.branchLength.get(bk)!));
    const Ls = [...GetTreeNodes(H0.tree)].filter(x => degree(x, H0.tree) <= 1).map(x => H0.seqLen.get(x)!);
    console.log(`# BB12029 single-MH vs MTM THROUGHPUT benchmark — ${STK}`);
    console.log(`# ${NLEAF} leaves, seqLen[${Math.min(...Ls)}..${Math.max(...Ls)}], band=${BAND}, ${SECONDS}s/chain, thin=${THIN} | Mode-2: Ne=${Ne.toFixed(3)} UCLN(M=${M.toFixed(3)},σ=${sigma.toFixed(3)}) BLconv-err=${maxBLerr.toExponential(1)}`);
    if (maxBLerr > 1e-6) { console.error(`FATAL: Mode-2 conversion not length-preserving (${maxBLerr}).`); process.exit(3); }

    const h0Mode2: History = { ...H0, branchLength: derived };
    // Cheap-slice term-ops shared by all three designs (the bali-phy branch-length slices).
    const mkTerms = () => [
        constantCoalescentTermFixedNe(Ne), uclnClockTerm({ logMean: M, logSd: sigma }),
        timeTreeMovesTerm({ logScaleBound: 0.5 }), timeTreeRateMovesTerm({ logScaleBound: 0.5 }),
    ];
    // Alignment Gibbs (alignBranch/alignNode/alignSubtree) + the Mode-2 topology mover.
    // Topology weight 6, alignment 6, cheap term-ops = 5 (5 ops × default 1): ~35% topo,
    // ~35% align, ~29% cheap — close to bali-phy's ~40% topology / ~60% cheap+realign mix.
    const alignW = { alignBranch: 2, alignNode: 2, alignSubtree: 2, pruneGraftAlign: 0, pruneGraft: 0 };

    console.error(`\n--- [1/3] single-MH timeValidSlide (1 DP/topo-move) ---`);
    const single = await runChain('single-MH slide (1 DP)', h0Mode2, extra, mkTerms(),
        { ...alignW, timeValidSlide: 6 }, Infinity, 20260618);
    console.error(`  ${single.moveBreakdown}`);

    console.error(`\n--- [2/3] MTM reach=1 (NNI-neighbourhood, ~3-6 DP/topo-move) ---`);
    const mtm1 = await runChain('MTM reach=1 (~3-6 DP)', h0Mode2, extra, mkTerms(),
        { ...alignW, timeValidSlideMtm: 6 }, 1, 20260618);
    console.error(`  ${mtm1.moveBreakdown}`);

    console.error(`\n--- [3/3] MTM reach=∞ (full-SPR enumeration, ~40 DP/topo-move) ---`);
    const mtmInf = await runChain('MTM reach=∞ (~40 DP)', h0Mode2, extra, mkTerms(),
        { ...alignW, timeValidSlideMtm: 6 }, Infinity, 20260618);
    console.error(`  ${mtmInf.moveBreakdown}`);

    const rows = [single, mtm1, mtmInf];
    console.log(`\n${'design'.padEnd(24)} ${'wall_s'.padStart(7)} ${'moves'.padStart(7)} ${'moves/s'.padStart(8)} ${'topoAtt'.padStart(8)} ${'topoAcc%'.padStart(9)} ${'topoAcc/s'.padStart(10)} ${'uniqT'.padStart(6)} ${'lag1RF'.padStart(7)} ${'logL:start→end'.padStart(20)}`);
    for (const s of rows)
        console.log(`${s.label.padEnd(24)} ${s.wallS.toFixed(0).padStart(7)} ${String(s.iters).padStart(7)} ${s.movesPerS.toFixed(1).padStart(8)} ${String(s.topoAttempt).padStart(8)} ${s.topoAccPct.toFixed(1).padStart(9)} ${s.topoAccPerS.toFixed(3).padStart(10)} ${String(s.uniqueTopos).padStart(6)} ${s.lag1RF.toFixed(3).padStart(7)} ${(s.logL0.toFixed(0) + '→' + s.logL1.toFixed(0)).padStart(20)}`);
    console.log(`\n# bali-phy bar (BB12029, instrumented fork, 1000 iters / 380s clean box):`);
    console.log(`#   237 moves/s, 105 TOPOLOGY-moves/s; accept: SPR(flat) 21.6%, SPR(path) 30.0%, NNI(3-way) 2.3%.`);
    console.log(`#   bali-phy's topo moves are 1 around-node DP each (NNI) or propose+accept (SPR); the BULK`);
    console.log(`#   of its 237 moves/s are cheap no-DP branch-length slices (14424 branch-slice trials/run).`);
    console.log(`# Question answered: does the 1-DP single-MH slide match the MTM's topology mixing at far higher`);
    console.log(`# throughput (closing on bali-phy's moves/s), or does dropping the per-candidate marginalization`);
    console.log(`# DP collapse topology acceptance (the #103 blind-reattachment bottleneck)?`);
})();
