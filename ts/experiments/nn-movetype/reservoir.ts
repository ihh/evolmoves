/**
 * Reversible ENERGY-RESERVOIR moveState (NOT ballistic momentum — see
 * `doc/proposals/nn-aux-momentum-movestate.md`).  Augment the target π(x) → π(x)·p(u), u ∈ {0..K−1},
 * p(u)=uniform; the MLP gains onehot(u) as input and a K-output u-transition head.  DB by Option-C
 * COMPOSITION (no runMCMC surgery): within a SEGMENT `u` is FIXED, so the u-conditioned move-type
 * policy is exactly the existing (DB-validated) move-type-policy chain that preserves π(x); BETWEEN
 * segments an MH u-transition targets the uniform p(u) (proposal q = softmax(u-head); accept
 * min(1, q(u|x,u')/q(u'|x,u)), p(u) cancels), holding x fixed.  A cycle of these preserves π(x)·p(u)
 * ⇒ the x-marginal is π(x).
 *
 * K=0 ⇒ input=63, output=3 ⇒ EXACTLY the stateless move-type MLP — so running K=0 vs K=4 on the same
 * fixtures/seeds is a paired test that ISOLATES the u contribution.  Compared here against the
 * hand-set strong fixed policy (C_topology=3, the calibrated baseline that ~2×'s topo-ESS) and uniform.
 *
 * Run: EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/nn-movetype/reservoir.ts
 */
import { variedProteinFixture, deployFixed, CompositeLoopConfig } from './composite-train-loop';
import { runMCMC, MCMCConfig } from '../../mcmc-runner';
import {
    MlpDims, MlpParams, mlpInit, mlpForward, mlpBackward, mlpAccum, flattenMlp, unflattenMlp,
    mlpAdamInit, mlpAdamStep, fitStandardizer, standardize, FeatureStandardizer,
} from '../../nn/movetype/mlp-head';
import { extractStateFeatures, N_STATE_FEATURES } from '../../nn/movetype/state-features';
import { MoveTypePolicy } from '../../nn/movetype/policy';
import { computeWindowedMSD } from '../../nn/shared/reward';
import { topologyTraceESSGuarded } from '../../diagnostics';
import { setGpuPolicy } from '../../gpu-policy';
import { seededRNG } from '../../rng';
import type { History } from '../../history';
import type { MoveClass } from '../../moves/move-descriptor';

setGpuPolicy('neither');

const F = N_STATE_FEATURES;                       // 63
const resDims = (K: number): MlpDims => ({ in: F + K, h1: 32, h2: 16, out: 3 + K });
const softmax = (x: number[]): number[] => { const m = Math.max(...x); const e = x.map(v => Math.exp(v - m)); const s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };

/** Standardized 63-feature vector ++ onehot(u), the MLP input (u-input columns are NOT standardized). */
function resInput(h: History, params: CompositeLoopConfig['params'], sc: FeatureStandardizer, u: number, K: number): Float64Array {
    const z = standardize(extractStateFeatures(h, params), sc);
    const inp = new Float64Array(F + K);
    inp.set(z, 0);
    if (K > 0) inp[F + u] = 1;
    return inp;
}

/** A u-conditioned move-type policy with `u` FIXED (a segment); classResidual = the first-3 (move-class) logits.
 *  2-slot memo over history identity, like makeMlpClassHead. */
function uPolicy(params: MlpParams, dims: MlpDims, p: CompositeLoopConfig['params'], sc: FeatureStandardizer, classOrder: MoveClass[], u: number, K: number): MoveTypePolicy {
    const idxOf = new Map(classOrder.map((c, i) => [c, i] as const));
    const cH: (History | undefined)[] = [undefined, undefined]; const cL: (Float64Array | undefined)[] = [undefined, undefined]; let mru = 0;
    const logits = (h: History): Float64Array => {
        if (h === cH[0]) { mru = 0; return cL[0]!; } if (h === cH[1]) { mru = 1; return cL[1]!; }
        const out = mlpForward(params, dims, resInput(h, p, sc, u, K)).logits;
        const s = mru ^ 1; cH[s] = h; cL[s] = out; mru = s; return out;
    };
    return { classResidual: (cls, ctx) => { const i = idxOf.get(cls); return i === undefined ? 0 : logits(ctx.history)[i]; } };
}

interface LoggedMove { history: History; chosenClass: MoveClass; classLogProbs: Map<MoveClass, number>; }
const stdadv = (r: number[]): number[] => { const n = r.length; if (!n) return r; const m = r.reduce((a, b) => a + b, 0) / n; const v = r.reduce((a, b) => a + (b - m) ** 2, 0) / n; const s = Math.sqrt(v) || 1; return r.map(x => (x - m) / s); };

/** Run one segment (u fixed) → return the continued history + logged moves + mean topology reward. */
async function runSegment(cfg: CompositeLoopConfig, policy: MoveTypePolicy, h0: History, iters: number, seed: number, window: number): Promise<{ hEnd: History; moves: LoggedMove[]; segReward: number; samples: History[] }> {
    const moves: LoggedMove[] = [];
    const res = await runMCMC(h0, {
        seed, numIterations: iters, params: cfg.params, moveWeights: cfg.moveWeights, moveTypePolicy: policy,
        subtreeExpansionProb: 0.6, bandWidth: Infinity as unknown as number, priorTerms: cfg.priorTerms,
        recordSampledHistories: true, burnIn: 0, thinning: 1,
        onMoveTypeSelection: (info: { chosenClass?: MoveClass | null; history?: History | null; classLogProbs: Map<string, number> }) => {
            if (info.chosenClass == null || info.history == null) return;
            const clp = new Map<MoveClass, number>(); for (const [c, lp] of info.classLogProbs) clp.set(c as MoveClass, lp);
            moves.push({ history: info.history, chosenClass: info.chosenClass, classLogProbs: clp });
        },
    } as MCMCConfig);
    const samples = res.trace.sampledHistories;
    const rf = computeWindowedMSD(samples, { weights: [1, 0, 0], window }).rfSq;
    const segReward = rf.length ? rf.reduce((a, b) => a + b, 0) / rf.length : 0;
    return { hEnd: samples.length ? samples[samples.length - 1] : h0, moves, segReward, samples };
}

/** Train a reservoir (K>0) or stateless (K=0) MLP on one fixture; return trained flat weights. */
async function trainReservoir(cfg: CompositeLoopConfig, sc: FeatureStandardizer, K: number, segs: number, segIters: number, window: number, seed: number): Promise<Float64Array> {
    const dims = resDims(K);
    const params = mlpInit(dims, seed, true);          // zero head ⇒ starts at the fixed-weight baseline
    const adam = mlpAdamInit(dims);
    const rng = seededRNG(seed);
    const nParams = flattenMlp(params).length;
    let h = cfg.h0; let u = 0;
    let pendingU: { hEnd: History; u: number; uNext: number } | null = null;   // one-segment-lagged u-credit
    for (let step = 0; step < segs; step++) {
        const policy = uPolicy(params, dims, cfg.params, sc, cfg.classOrder, u, K);
        const { hEnd, moves, segReward, samples } = await runSegment(cfg, policy, h, segIters, seed + step * 17 + 1, window);
        h = hEnd;

        const acc = unflattenMlp(new Float64Array(nParams), dims);   // zero gradient
        let used = 0;
        // (a) move-class REINFORCE (per move; u fixed this segment).
        const rewards = computeWindowedMSD(samples, { weights: [1, 0, 0], window }).reward;
        const n = Math.min(moves.length, rewards.length); const adv = stdadv(rewards.slice(0, n));
        for (let i = 0; i < n; i++) {
            if (adv[i] === 0) continue;
            const inp = resInput(moves[i].history, cfg.params, sc, u, K);
            const fw = mlpForward(params, dims, inp);
            const dl = new Float64Array(dims.out);
            for (let k = 0; k < cfg.classOrder.length; k++) {
                const lp = moves[i].classLogProbs.get(cfg.classOrder[k]); if (lp === undefined) continue;
                dl[k] = adv[i] * (Math.exp(lp) - (cfg.classOrder[k] === moves[i].chosenClass ? 1 : 0));
            }
            mlpAccum(acc, mlpBackward(params, dims, inp, fw, dl)); used++;
        }
        // (b) u-head REINFORCE for the PREVIOUS transition (u→uNext produced THIS segment's u), credited with
        //     this segment's reward (scaled by `used` so the /used in the Adam step leaves it ~full-weight).
        //     (K=0 ⇒ no u-head ⇒ skipped.)
        if (K > 0 && pendingU) {
            const inp = resInput(pendingU.hEnd, cfg.params, sc, pendingU.u, K);
            const fw = mlpForward(params, dims, inp);
            const q = softmax(Array.from(fw.logits.slice(3, 3 + K)));
            const dl = new Float64Array(dims.out); const w = Math.max(1, used);
            for (let a = 0; a < K; a++) dl[3 + a] = w * segReward * (q[a] - (a === pendingU.uNext ? 1 : 0));
            mlpAccum(acc, mlpBackward(params, dims, inp, fw, dl)); used++;
        }
        if (used > 0) mlpAdamStep(params, adam, acc, used, step + 1, cfg.lr ?? 0.02);   // mutates params in place

        // MH u-transition (K>0): propose u' ~ q(·|hEnd,u); accept min(1, qRev[u]/q[u']) (p(u) uniform cancels).
        if (K > 0) {
            const qF = softmax(Array.from(mlpForward(params, dims, resInput(hEnd, cfg.params, sc, u, K)).logits.slice(3, 3 + K)));
            let cum = 0, uNext = u; const r = rng(); for (let a = 0; a < K; a++) { cum += qF[a]; if (r < cum) { uNext = a; break; } }
            const qR = softmax(Array.from(mlpForward(params, dims, resInput(hEnd, cfg.params, sc, uNext, K)).logits.slice(3, 3 + K)));
            const accept = Math.min(1, (qR[u] || 1e-12) / (qF[uNext] || 1e-12));
            pendingU = { hEnd, u, uNext };
            if (rng() < accept) u = uNext; else pendingU.uNext = u;   // rejected ⇒ u stays; credit the stay
        }
    }
    return flattenMlp(params);
}

/** Evaluate topo-ESS of the reservoir chain (segments + u-evolution) over `evalIters` total. */
async function evalReservoir(cfg: CompositeLoopConfig, sc: FeatureStandardizer, flat: Float64Array, K: number, evalIters: number, segIters: number, window: number, seed: number): Promise<number> {
    const dims = resDims(K); const p = unflattenMlp(flat, dims); const rng = seededRNG(seed);
    let h = cfg.h0; let u = 0; const all: History[] = [];
    const nSeg = Math.max(1, Math.floor(evalIters / segIters));
    for (let s = 0; s < nSeg; s++) {
        const { hEnd, samples } = await runSegment(cfg, uPolicy(p, dims, cfg.params, sc, cfg.classOrder, u, K), h, segIters, seed + s * 31 + 5, window);
        all.push(...samples); h = hEnd;
        if (K > 0) {
            const qF = softmax(Array.from(mlpForward(p, dims, resInput(hEnd, cfg.params, sc, u, K)).logits.slice(3, 3 + K)));
            let cum = 0, uN = u; const r = rng(); for (let a = 0; a < K; a++) { cum += qF[a]; if (r < cum) { uN = a; break; } }
            const qR = softmax(Array.from(mlpForward(p, dims, resInput(hEnd, cfg.params, sc, uN, K)).logits.slice(3, 3 + K)));
            if (rng() < Math.min(1, (qR[u] || 1e-12) / (qF[uN] || 1e-12))) u = uN;
        }
    }
    const { ess, frozen } = topologyTraceESSGuarded(all);
    return frozen ? 0 : ess;
}

(async () => {
    /* eslint-disable no-console */
    const REPS = Number(process.env.RES_REPS ?? 3);
    const SEGS = Number(process.env.RES_SEGS ?? 8);
    const SEG_ITERS = Number(process.env.RES_SEG_ITERS ?? 400);
    const EVAL = Number(process.env.RES_EVAL ?? 4000);
    const WINDOW = Number(process.env.RES_WINDOW ?? 150);   // τ_corr-matched
    const K = Number(process.env.RES_K ?? 4);
    const CTOPO = Number(process.env.RES_CTOPO ?? 3);       // hand-set strong fixed baseline
    const seed0 = Number(process.env.RES_SEED ?? 20260712);
    console.log(`[reservoir] K=${K} vs stateless(K=0) vs strong-fixed(C_topo=${CTOPO}) vs base | REPS=${REPS} SEGS=${SEGS}×${SEG_ITERS} EVAL=${EVAL} WINDOW=${WINDOW}`);
    const rows: { base: number; fixed: number; stateless: number; res: number; nL: number }[] = [];
    for (let r = 0; r < REPS; r++) {
        const cfg = await variedProteinFixture(seed0 + r * 1000);
        const scSamples = [cfg.h0].map(h => extractStateFeatures(h, cfg.params));
        for (let s = 0; s < 12; s++) scSamples.push(extractStateFeatures((await variedProteinFixture(seed0 + 500000 + s * 777)).h0, cfg.params));
        const sc = fitStandardizer(scSamples);
        const nL = [...cfg.h0.seqs.keys()].length;
        // Baselines (paired eval seed).
        const evalSeed = 909 + r;
        const base = await evalReservoir(cfg, sc, flattenMlp(mlpInit(resDims(0), 1, true)), 0, EVAL, SEG_ITERS, WINDOW, evalSeed);   // K=0 zero-head = uniform residual
        const ti = cfg.classOrder.indexOf('topology' as MoveClass); const fl = new Float32Array(cfg.classOrder.length); if (ti >= 0) fl[ti] = Math.log(CTOPO);
        const fixedPol = deployFixed(cfg, fl);
        const fRes = await runMCMC(cfg.h0, { seed: evalSeed, numIterations: EVAL, params: cfg.params, moveWeights: cfg.moveWeights, moveTypePolicy: fixedPol, subtreeExpansionProb: 0.6, bandWidth: Infinity as unknown as number, priorTerms: cfg.priorTerms, recordSampledHistories: true, burnIn: 0, thinning: 1 } as MCMCConfig);
        const fg = topologyTraceESSGuarded(fRes.trace.sampledHistories); const fixed = fg.frozen ? 0 : fg.ess;
        // Train + eval the stateless MLP (K=0) and the reservoir (K).
        const flat0 = await trainReservoir(cfg, sc, 0, SEGS, SEG_ITERS, WINDOW, seed0 + r * 1000 + 1);
        const stateless = await evalReservoir(cfg, sc, flat0, 0, EVAL, SEG_ITERS, WINDOW, evalSeed);
        const flatK = await trainReservoir(cfg, sc, K, SEGS, SEG_ITERS, WINDOW, seed0 + r * 1000 + 1);
        const res = await evalReservoir(cfg, sc, flatK, K, EVAL, SEG_ITERS, WINDOW, evalSeed);
        rows.push({ base, fixed, stateless, res, nL });
        console.log(`[rep ${r}] ${nL}-leaf | topo-ESS — base ${base.toFixed(1)} | strong-fixed ${fixed.toFixed(1)} | stateless-MLP ${stateless.toFixed(1)} | RESERVOIR ${res.toFixed(1)} | RES−stateless ${(res - stateless).toFixed(1)} | RES−fixed ${(res - fixed).toFixed(1)}`);
    }
    const mean = (f: (x: typeof rows[0]) => number) => rows.reduce((a, x) => a + f(x), 0) / rows.length;
    console.log(`\n=== ${REPS} reps: RESERVOIR ${mean(x => x.res).toFixed(1)} | stateless ${mean(x => x.stateless).toFixed(1)} | strong-fixed ${mean(x => x.fixed).toFixed(1)} | base ${mean(x => x.base).toFixed(1)}`);
    console.log(`RES−stateless ${mean(x => x.res - x.stateless).toFixed(2)} (isolates u) | RES−fixed ${mean(x => x.res - x.fixed).toFixed(2)} (vs the real baseline)`);
    /* eslint-enable no-console */
})().catch(e => { console.error('THREW:', e); process.exit(1); });
