/**
 * Axis-A training T6 — the ON-POLICY loop for the selectssm-Mamba COMPOSITE move-type policy + the ESS
 * measurement.  Single-source burn: the composite (forward + weight-grad) lives in burn/wasm; TS owns only the
 * RL — the `∂loss/∂logits` REINFORCE gradient and the Adam step on the flat weights.
 *
 * One on-policy step: deploy the composite (current flat weights) → run a logged chain capturing per move the
 * PRE-move history + chosen class + `log π(class|x)` (`onMoveTypeSelection`, now carrying the history) → join the
 * windowed-MSD reward → for each move compute `∂L/∂g_θ[c] = A·(π(c) − 1[c==chosen])` (the softmax-CE gradient of
 * `L = −Σ A·log π(chosen)`) and backprop it through the composite (`composite_grad_flat`) → accumulate → one
 * Adam step.  Because `w=0`/fresh weights reproduce the logged policy, a single step per fresh chain is
 * ON-POLICY.  Then EVAL on **ESS** (per-iteration, NOT per-second — [[movetype-train-eval-on-ess-not-per-second]]).
 *
 * Not a jest test (long); smoke-covered by `nn-movetype-composite-train-loop.test.ts`.  Run:
 *   EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/nn-movetype/composite-train-loop.ts
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../../tkf';
import { History, parseTreeAndMSA } from '../../history';
import { Alphabet } from '../../sequence';
import { denseRateMatrixFromJSON, alphabetFromModelJSON } from '../../submat';
import { parseBranch } from '../../tree';
import { SimulateHistory } from '../../simulator';
import { seededRNG } from '../../rng';
import { exponentialBranchLengthPrior } from '../../priors';
import { displaceHistory, randomBifurcatingTree } from '../benchmarks/recovery';
import type { BranchKey } from '../../tree';
import { runMCMC, MCMCConfig } from '../../mcmc-runner';
import { topologyTraceESS, alignmentTraceESS, mixedTraceESS } from '../../diagnostics';
import type { MoveClass } from '../../moves/move-descriptor';
import { computeWindowedMSD } from '../../nn/shared/reward';
import type { MoveTypePolicy } from '../../nn/movetype/policy';
import { makeCompositeClassHead, makeFixedClassHead } from '../../nn/movetype/composite-head';
import {
    MLP_DIMS, MlpParams, mlpInit, mlpForward, mlpBackward, mlpAccum, mlpAdamInit, mlpAdamStep,
    flattenMlp, unflattenMlp, makeMlpClassHead, fitStandardizer, standardize, FeatureStandardizer,
} from '../../nn/movetype/mlp-head';
import { extractStateFeatures } from '../../nn/movetype/state-features';
import { assembleMoveTypeMambaInput } from '../../nn/movetype/msa-embedding-input';
import { defaultMoveTypeBlockConfig } from '../../nn/movetype/msa-embedding';
import { mambaCompositeInitFlat, mambaCompositeGradFlat, BidirMambaConfig, CompositeDims } from '../../wasm/mamba-wasm';

export interface CompositeLoopConfig {
    h0: History;
    params: TKF92Params;
    moveWeights: MCMCConfig['moveWeights'];
    priorTerms: MCMCConfig['priorTerms'];
    dims: CompositeDims;                 // featDim MUST = params.sub.getSize()+1
    classOrder: MoveClass[];             // composite logit index → MoveClass (length dims.nClasses)
    iters: number;                       // logged iters per training step + per eval run
    lr?: number;
    seed?: number;
    config?: Partial<BidirMambaConfig>;  // block-config overrides (merged over defaultMoveTypeBlockConfig)
    gradClip?: number;                   // per-step gradient-norm clip (default 1.0)
    chainsPerStep?: number;              // on-policy chains POOLED into one minibatch per Adam step (default 1)
    rewardWeights?: [number, number, number]; // windowed-MSD axis weights [topology, branch, alignment]
    rewardWindow?: number;               // windowed-MSD backward window; default 8. Set ≈ τ_corr (the empirical
                                         // topology correlation time, ~40-50) so the reward tracks long-range
                                         // mixing, not short-lag churn (see estimate-tau-corr.ts + the findings).
}

interface LoggedMove { history: History; chosenClass: MoveClass; classLogProbs: Map<MoveClass, number>; }

export function blockConfig(cfg: CompositeLoopConfig): BidirMambaConfig {
    return { ...defaultMoveTypeBlockConfig(), ...(cfg.config ?? {}) };
}

function baseConfig(cfg: CompositeLoopConfig, policy: MoveTypePolicy | undefined, seed: number, iters: number): MCMCConfig {
    return {
        seed, numIterations: iters, params: cfg.params, moveWeights: cfg.moveWeights,
        moveTypePolicy: policy, subtreeExpansionProb: 0.6, bandWidth: Infinity,
        priorTerms: cfg.priorTerms, recordSampledHistories: true,
    };
}

function stdadv(rewards: number[]): number[] {
    const n = rewards.length; if (n === 0) return [];
    let mean = 0; for (const r of rewards) mean += r; mean /= n;
    let v = 0; for (const r of rewards) v += (r - mean) ** 2; v /= n;
    const sd = Math.sqrt(v);
    return sd === 0 ? rewards.map(() => 0) : rewards.map(r => (r - mean) / sd);
}

/** Run ONE logged on-policy chain under the current `flat` weights; return its moves + WITHIN-CHAIN standardized
 *  advantages (each chain is its own windowed-MSD reward baseline — pooling standardized advantages across chains
 *  keeps the per-chain scale/mean from leaking into the pooled gradient). */
async function loggedChain(
    cfg: CompositeLoopConfig, flat: Float32Array, cfgBlk: BidirMambaConfig, seed: number,
): Promise<{ moves: LoggedMove[]; adv: number[] }> {
    const policy = makeCompositeClassHead({ flat, dims: cfg.dims, sub: cfg.params.sub, classOrder: cfg.classOrder, config: cfgBlk });
    const moves: LoggedMove[] = [];
    const result = await runMCMC(cfg.h0, {
        ...baseConfig(cfg, policy, seed, cfg.iters), burnIn: 0, thinning: 1,
        onMoveTypeSelection: (info) => {
            if (info.chosenClass == null || info.history == null) return;
            const clp = new Map<MoveClass, number>();
            for (const [c, lp] of info.classLogProbs) clp.set(c as MoveClass, lp);
            moves.push({ history: info.history, chosenClass: info.chosenClass, classLogProbs: clp });
        },
    });
    // Reward = windowed MSD on the axes chosen by cfg.rewardWeights (default TOPOLOGY-ONLY [1,0,0]:
    // topology mixing is the bottleneck the policy must learn; equal-weighting the trivially-movable
    // branch-length axis lets the policy farm cheap displacement instead — see the branchLength collapse).
    const rewards = computeWindowedMSD(result.trace.sampledHistories, { weights: cfg.rewardWeights ?? [1, 0, 0], window: cfg.rewardWindow ?? 8 }).reward;
    const n = Math.min(moves.length, rewards.length);
    return { moves: moves.slice(0, n), adv: stdadv(rewards.slice(0, n)) };
}

/** Run one logged chain and accumulate its UN-normalised partial REINFORCE gradient (`Σ_move ∂L/∂weights`, with
 *  `d_logits = A·(π(c) − 1[c==chosen])`) + the move count.  NO clip, NO Adam — this is the per-chain primitive that
 *  a worker computes in isolation (returns a transferable `Float64Array`); the pool sums the partials. */
export async function chainPartialGradient(
    cfg: CompositeLoopConfig, flat: Float32Array, cfgBlk: BidirMambaConfig, seed: number,
): Promise<{ grad: Float64Array; used: number }> {
    const { moves, adv } = await loggedChain(cfg, flat, cfgBlk, seed);
    const grad = new Float64Array(flat.length);
    let used = 0;
    for (let i = 0; i < moves.length; i++) {
        if (adv[i] === 0) continue;
        const mv = moves[i];
        const mi = assembleMoveTypeMambaInput(mv.history, cfg.params.sub);
        const dl = new Float32Array(cfg.dims.nClasses);
        for (let k = 0; k < cfg.classOrder.length; k++) {
            const c = cfg.classOrder[k];
            const lp = mv.classLogProbs.get(c);
            if (lp === undefined) continue;                     // inactive class ⇒ 0
            const pi = Math.exp(lp);
            dl[k] = adv[i] * (pi - (c === mv.chosenClass ? 1 : 0));
        }
        const g = mambaCompositeGradFlat(flat, mi.data, mi.nodes, mi.cols, cfg.dims, cfgBlk, dl);
        for (let j = 0; j < grad.length; j++) grad[j] += g[j];
        used++;
    }
    return { grad, used };
}

/** Clip the pooled (summed) gradient and take one Adam step on `flat` (mutating `flat`,`m`,`v`).  Returns the
 *  pre-clip gradient norm.  Shared by the single-thread and worker-pool step drivers. */
function applyPooledGradient(
    cfg: CompositeLoopConfig, flat: Float32Array, m: Float64Array, v: Float64Array, t: number,
    grad: Float64Array, used: number,
): number {
    if (used === 0) return 0;
    for (let j = 0; j < grad.length; j++) grad[j] /= used;

    // Gradient-norm CLIP (naive REINFORCE otherwise explodes g_θ → exp overflow → degenerate policy).
    let gnorm2 = 0; for (const gj of grad) gnorm2 += gj * gj;
    const gnorm = Math.sqrt(gnorm2);
    const clip = cfg.gradClip ?? 1.0;
    if (gnorm > clip) for (let j = 0; j < grad.length; j++) grad[j] *= clip / gnorm;

    // Adam descent on L (minimise −Σ A·log π ⇒ ascend reward-weighted log-likelihood).
    const lr = cfg.lr ?? 0.02, b1 = 0.9, b2 = 0.999, eps = 1e-8;
    for (let j = 0; j < flat.length; j++) {
        m[j] = b1 * m[j] + (1 - b1) * grad[j];
        v[j] = b2 * v[j] + (1 - b2) * grad[j] * grad[j];
        const mh = m[j] / (1 - b1 ** t), vh = v[j] / (1 - b2 ** t);
        flat[j] -= lr * mh / (Math.sqrt(vh) + eps);
    }
    return gnorm;   // pre-clip gradient norm (the diagnostic)
}

/** One SINGLE-THREAD on-policy step: `chainsPerStep` chains via Promise.all (interleave, one core) → pool → Adam.
 *  All chains sampled under the SAME current weights ⇒ pooling is on-policy; a bigger pool = lower-variance minibatch.
 *  For TRUE multi-core pooling use {@link trainCompositeOnPolicyPooled}. */
async function onPolicyStep(
    cfg: CompositeLoopConfig, flat: Float32Array, m: Float64Array, v: Float64Array, t: number, seed: number,
): Promise<number> {
    const cfgBlk = blockConfig(cfg);
    const nChains = Math.max(1, cfg.chainsPerStep ?? 1);
    const partials = await Promise.all(
        Array.from({ length: nChains }, (_, c) => chainPartialGradient(cfg, flat, cfgBlk, seed + c * 7919)),
    );
    const grad = new Float64Array(flat.length);
    let used = 0;
    for (const p of partials) { for (let j = 0; j < grad.length; j++) grad[j] += p.grad[j]; used += p.used; }
    return applyPooledGradient(cfg, flat, m, v, t, grad, used);
}

/** Multi-step SINGLE-THREAD on-policy training of the composite; returns the trained flat weights + per-step grad
 *  norms.  (Multi-core pooling: {@link trainCompositeOnPolicyPooled}.) */
export async function trainCompositeOnPolicy(cfg: CompositeLoopConfig, steps: number): Promise<{ flat: Float32Array; gradNorms: number[] }> {
    const seed0 = cfg.seed ?? 20260710;
    // zeroHead ⇒ g_θ≡0 at init ⇒ the policy STARTS at the fixed-weight baseline (clean on-policy start).
    const flat = Float32Array.from(mambaCompositeInitFlat(cfg.dims, blockConfig(cfg), (seed0 % 1000) + 1, true));
    const m = new Float64Array(flat.length), v = new Float64Array(flat.length);
    const gradNorms: number[] = [];
    for (let step = 0; step < steps; step++) {
        gradNorms.push(await onPolicyStep(cfg, flat, m, v, step + 1, seed0 + step * 101));
    }
    return { flat, gradNorms };
}

interface GradResult { grad: Float64Array; used: number }
interface EssResult { topo: number; aln: number; mixed: number; n: number }

/**
 * A shared pool of worker_threads with a job QUEUE — the whole reason the harness uses multiple cores.  A single
 * MCMC chain is inherently sequential (can't be split across cores), so parallelism is ACROSS chains: every unit of
 * work — each training grad-chain AND each eval-chain, from ANY rep — is a job the pool routes to whichever worker
 * is free.  Reps run concurrently, so eval-chains overlap training and each other automatically.
 *
 * Workers reconstruct each rep's fixture from the primitive `fixtureSeed` (the cfg holds a non-cloneable RateMatrix
 * + prior closures), caching per seed; only weights + seeds cross the boundary per job.  Determinism is unaffected
 * by scheduling order — each job carries its own (fixtureSeed, seed), so results don't depend on which worker ran it.
 */
export class ChainPool {
    private workers: import('worker_threads').Worker[] = [];
    private idle: import('worker_threads').Worker[] = [];
    private queue: { job: object; transfer: ArrayBuffer[]; resolve: (v: unknown) => void }[] = [];
    private pending = new Map<number, (v: unknown) => void>();
    private busy = new Map<import('worker_threads').Worker, number>();
    private nextId = 1;

    private constructor() { /* use ChainPool.create */ }

    static async create(poolSize: number): Promise<ChainPool> {
        const { Worker } = await import('worker_threads');
        const pool = new ChainPool();
        const workerPath = path.join(process.cwd(), 'ts/experiments/nn-movetype/composite-chain-worker.ts');
        // tsx must transpile the worker's .ts.  `--import tsx` in execArgv is NOT honoured in worker threads
        // (tsx 4.21), so bootstrap via an eval'd stub that registers the tsx ESM loader, then imports the worker.
        const boot = `import('tsx/esm/api').then(async ({ register }) => { register(); await import(${JSON.stringify('file://' + workerPath)}); });`;
        for (let i = 0; i < poolSize; i++) {
            const w = new Worker(boot, { eval: true });
            w.on('message', (msg: { id: number } & Record<string, unknown>) => {
                const resolve = pool.pending.get(msg.id);
                pool.pending.delete(msg.id);
                pool.busy.delete(w);
                pool.idle.push(w);
                pool.drain();
                resolve?.(msg);
            });
            w.on('error', (e) => { throw e; });   // a worker fault is a bug signal — surface it loudly, don't mask
            pool.workers.push(w);
            pool.idle.push(w);
        }
        return pool;
    }

    private drain(): void {
        while (this.queue.length && this.idle.length) {
            const w = this.idle.pop()!;
            const { job, transfer, resolve } = this.queue.shift()!;
            const id = (job as { id: number }).id;
            this.pending.set(id, resolve);
            this.busy.set(w, id);
            w.postMessage(job, transfer);
        }
    }

    private submit(job: object, transfer: ArrayBuffer[]): Promise<unknown> {
        const id = this.nextId++;
        return new Promise((resolve) => { this.queue.push({ job: { ...job, id }, transfer, resolve }); this.drain(); });
    }

    /** One logged training chain → its partial REINFORCE gradient. */
    async grad(fixtureSeed: number, flat: Float32Array, seed: number): Promise<GradResult> {
        const buf = flat.buffer.slice(0);       // fresh copy per job (transferred; keep the caller's `flat` intact)
        const msg = await this.submit({ kind: 'grad', fixtureSeed, flatBuffer: buf, seed }, [buf]) as { gradBuffer: ArrayBuffer; used: number };
        return { grad: new Float64Array(msg.gradBuffer), used: msg.used };
    }

    /** One FIXED-policy training chain → its 3-class REINFORCE gradient (state-independent control). */
    async fixedGrad(fixtureSeed: number, logits: Float32Array, seed: number): Promise<GradResult> {
        const msg = await this.submit({ kind: 'fixedgrad', fixtureSeed, fixedLogits: Array.from(logits), seed }, []) as { grad: number[]; used: number };
        return { grad: Float64Array.from(msg.grad), used: msg.used };
    }

    /** One ESS measurement chain under a FIXED policy (baseline if `logits` is null, else deploy those logits). */
    async fixedEval(fixtureSeed: number, logits: Float32Array | null, seed: number, iters: number): Promise<EssResult> {
        const msg = await this.submit({ kind: 'fixedeval', fixtureSeed, fixedLogits: logits ? Array.from(logits) : null, seed, iters }, []) as EssResult;
        return { topo: msg.topo, aln: msg.aln, mixed: msg.mixed, n: msg.n };
    }

    /** One MLP training chain → its flat REINFORCE gradient. */
    async mlpGrad(fixtureSeed: number, flat: Float64Array, sc: FeatureStandardizer, seed: number): Promise<GradResult> {
        const msg = await this.submit({ kind: 'mlpgrad', fixtureSeed, mlpFlat: Array.from(flat), scMean: Array.from(sc.mean), scStd: Array.from(sc.std), seed }, []) as { grad: number[]; used: number };
        return { grad: Float64Array.from(msg.grad), used: msg.used };
    }

    /** One ESS measurement chain under the MLP policy (baseline if `flat` is null, else deploy). */
    async mlpEval(fixtureSeed: number, flat: Float64Array | null, sc: FeatureStandardizer, seed: number, iters: number): Promise<EssResult> {
        const msg = await this.submit({ kind: 'mlpeval', fixtureSeed, mlpFlat: flat ? Array.from(flat) : null, scMean: Array.from(sc.mean), scStd: Array.from(sc.std), seed, iters }, []) as EssResult;
        return { topo: msg.topo, aln: msg.aln, mixed: msg.mixed, n: msg.n };
    }

    /** One ESS measurement chain (baseline if `flat` is null, else deploy those weights). */
    async eval(fixtureSeed: number, flat: Float32Array | null, seed: number, iters: number): Promise<EssResult> {
        const transfer: ArrayBuffer[] = [];
        let flatBuffer: ArrayBuffer | null = null;
        if (flat) { flatBuffer = flat.buffer.slice(0); transfer.push(flatBuffer); }
        const msg = await this.submit({ kind: 'eval', fixtureSeed, flatBuffer, seed, iters }, transfer) as EssResult;
        return { topo: msg.topo, aln: msg.aln, mixed: msg.mixed, n: msg.n };
    }

    async close(): Promise<void> { await Promise.all(this.workers.map(w => w.terminate())); }
}

/**
 * Multi-step MULTI-CORE on-policy training over a shared {@link ChainPool}: each step submits `chainsPerStep` grad
 * jobs (which run on whatever cores are free, interleaved with other reps' jobs), sums the partials on the main
 * thread, clips, takes the Adam step, and broadcasts the new weights for the next step.  Training is sequential
 * across steps (each needs the prior step's weights); the parallelism is within a step and across concurrent reps.
 */
export async function trainCompositeOnPolicyPooled(
    cfg: CompositeLoopConfig, steps: number, fixtureSeed: number, pool: ChainPool,
    onStep?: (step: number, gnorm: number, used: number) => void,
): Promise<{ flat: Float32Array; gradNorms: number[] }> {
    const seed0 = cfg.seed ?? 20260710;
    const nChains = Math.max(1, cfg.chainsPerStep ?? 1);
    const flat = Float32Array.from(mambaCompositeInitFlat(cfg.dims, blockConfig(cfg), (seed0 % 1000) + 1, true));
    const m = new Float64Array(flat.length), v = new Float64Array(flat.length);
    const gradNorms: number[] = [];
    for (let step = 0; step < steps; step++) {
        const seed = seed0 + step * 101;
        const results = await Promise.all(
            Array.from({ length: nChains }, (_, c) => pool.grad(fixtureSeed, flat, seed + c * 7919)),
        );
        const grad = new Float64Array(flat.length);
        let used = 0;
        for (const r of results) { for (let j = 0; j < grad.length; j++) grad[j] += r.grad[j]; used += r.used; }
        const gnorm = applyPooledGradient(cfg, flat, m, v, step + 1, grad, used);
        gradNorms.push(gnorm);
        onStep?.(step + 1, gnorm, used);
    }
    return { flat, gradNorms };
}

/** Per-iteration ESS under a given policy (deterministic; NO wall-clock). */
export async function measureESS(cfg: CompositeLoopConfig, policy: MoveTypePolicy | undefined, seed: number, iters: number): Promise<{ topo: number; aln: number; mixed: number; n: number }> {
    const result = await runMCMC(cfg.h0, { ...baseConfig(cfg, policy, seed, iters), burnIn: Math.floor(iters * 0.1), thinning: 1 });
    const s = result.trace.sampledHistories;
    return { topo: topologyTraceESS(s), aln: alignmentTraceESS(s), mixed: mixedTraceESS(s), n: s.length };
}

// ---- FIXED (state-independent) class-weight policy: the adaptive-MCMC / ESJD control ----

/** Deploy the trained fixed class logits as a state-independent {@link MoveTypePolicy}. */
export function deployFixed(cfg: CompositeLoopConfig, classLogits: Float32Array): MoveTypePolicy {
    return makeFixedClassHead(classLogits, cfg.classOrder);
}

/**
 * Train a FIXED (state-independent) class-weight policy by the SAME REINFORCE objective — the adaptive-operator-
 * weighting / ESJD-adaptation control.  The gradient `Σ_move A·(π(c) − 1[c==chosen])` goes straight into the 3
 * class logits (no featurizer, no Mamba backprop), so it is cheap.  Single-thread (the chains are fast — a fixed
 * policy has no per-move featurizer + no Hastings correction).  Returns the trained logits + per-step grad norms.
 */
export async function fixedChainGradient(
    cfg: CompositeLoopConfig, classLogits: Float32Array, seed: number,
): Promise<{ grad: Float64Array; used: number }> {
    const nC = cfg.classOrder.length;
    const policy = deployFixed(cfg, classLogits);
    const moves: LoggedMove[] = [];
    const result = await runMCMC(cfg.h0, {
        ...baseConfig(cfg, policy, seed, cfg.iters), burnIn: 0, thinning: 1,
        onMoveTypeSelection: (info) => {
            if (info.chosenClass == null) return;
            const clp = new Map<MoveClass, number>();
            for (const [c, lp] of info.classLogProbs) clp.set(c as MoveClass, lp);
            moves.push({ history: info.history!, chosenClass: info.chosenClass, classLogProbs: clp });
        },
    });
    const rewards = computeWindowedMSD(result.trace.sampledHistories, { weights: cfg.rewardWeights ?? [1, 0, 0], window: cfg.rewardWindow ?? 8 }).reward;
    const n = Math.min(moves.length, rewards.length);
    const adv = stdadv(rewards.slice(0, n));
    const grad = new Float64Array(nC); let used = 0;
    for (let i = 0; i < n; i++) {
        if (adv[i] === 0) continue;
        for (let k = 0; k < nC; k++) {
            const lp = moves[i].classLogProbs.get(cfg.classOrder[k]);
            if (lp === undefined) continue;
            grad[k] += adv[i] * (Math.exp(lp) - (cfg.classOrder[k] === moves[i].chosenClass ? 1 : 0));
        }
        used++;
    }
    return { grad, used };
}

/** One Adam step on the fixed class logits from a (summed) gradient — mirrors {@link applyPooledGradient}. */
function applyFixedGradient(cfg: CompositeLoopConfig, theta: Float32Array, m: Float64Array, v: Float64Array, t: number, grad: Float64Array, used: number): number {
    const nC = theta.length;
    if (!used) return 0;
    for (let k = 0; k < nC; k++) grad[k] /= used;
    let gnorm = 0; for (const g of grad) gnorm += g * g; gnorm = Math.sqrt(gnorm);
    const clip = cfg.gradClip ?? 1.0;
    if (gnorm > clip) for (let k = 0; k < nC; k++) grad[k] *= clip / gnorm;
    const lr = cfg.lr ?? 0.02, b1 = 0.9, b2 = 0.999, eps = 1e-8;
    for (let k = 0; k < nC; k++) {
        m[k] = b1 * m[k] + (1 - b1) * grad[k]; v[k] = b2 * v[k] + (1 - b2) * grad[k] * grad[k];
        theta[k] -= lr * (m[k] / (1 - b1 ** t)) / (Math.sqrt(v[k] / (1 - b2 ** t)) + eps);
    }
    return gnorm;
}

export async function trainFixedClassPolicy(
    cfg: CompositeLoopConfig, steps: number, seed0: number,
): Promise<{ logits: Float32Array; gradNorms: number[] }> {
    const theta = new Float32Array(cfg.classOrder.length); // init 0 ⇒ uniform ⇒ the baseline
    const m = new Float64Array(theta.length), v = new Float64Array(theta.length);
    const gradNorms: number[] = [];
    for (let step = 0; step < steps; step++) {
        const { grad, used } = await fixedChainGradient(cfg, theta, seed0 + step * 101);
        gradNorms.push(applyFixedGradient(cfg, theta, m, v, step + 1, grad, used));
    }
    return { logits: theta, gradNorms };
}

/** MULTI-CORE fixed-policy training over a {@link ChainPool}: `chains` fixedGrad jobs per step (pooled minibatch,
 *  like the Mamba trainer), summed → one Adam step on the 3 logits.  Reps run concurrently on the shared pool. */
export async function trainFixedClassPolicyPooled(
    cfg: CompositeLoopConfig, steps: number, fixtureSeed: number, pool: ChainPool, chains: number,
): Promise<{ logits: Float32Array; gradNorms: number[] }> {
    const seed0 = cfg.seed ?? 20260710;
    const theta = new Float32Array(cfg.classOrder.length);
    const m = new Float64Array(theta.length), v = new Float64Array(theta.length);
    const gradNorms: number[] = [];
    for (let step = 0; step < steps; step++) {
        const seed = seed0 + step * 101;
        const results = await Promise.all(
            Array.from({ length: Math.max(1, chains) }, (_, c) => pool.fixedGrad(fixtureSeed, theta, seed + c * 7919)),
        );
        const grad = new Float64Array(theta.length); let used = 0;
        for (const r of results) { for (let k = 0; k < theta.length; k++) grad[k] += r.grad[k]; used += r.used; }
        gradNorms.push(applyFixedGradient(cfg, theta, m, v, step + 1, grad, used));
    }
    return { logits: theta, gradNorms };
}

// ---- MLP (hand-crafted alphabet-independent features) policy: the interpretable NN control ----

/** Deploy a flat MLP weight vector as a state-dependent {@link MoveTypePolicy}. */
export function deployMlp(cfg: CompositeLoopConfig, flat: Float64Array, sc: FeatureStandardizer): MoveTypePolicy {
    return makeMlpClassHead({ params: unflattenMlp(flat, MLP_DIMS), standardizer: sc, tkfParams: cfg.params, classOrder: cfg.classOrder });
}

/** One logged MLP chain → its FLAT partial REINFORCE gradient (∂L/∂weights) + move count.  Re-extracts the state
 *  features per logged move and backprops `A·(π−1[chosen])` through the MLP (no featurizer cache across the two
 *  passes — matches the Mamba/fixed pattern). */
export async function mlpChainGradient(
    cfg: CompositeLoopConfig, flat: Float64Array, sc: FeatureStandardizer, seed: number,
): Promise<{ grad: Float64Array; used: number }> {
    const params = unflattenMlp(flat, MLP_DIMS);
    const policy = makeMlpClassHead({ params, standardizer: sc, tkfParams: cfg.params, classOrder: cfg.classOrder });
    const moves: LoggedMove[] = [];
    const result = await runMCMC(cfg.h0, {
        ...baseConfig(cfg, policy, seed, cfg.iters), burnIn: 0, thinning: 1,
        onMoveTypeSelection: (info) => {
            if (info.chosenClass == null || info.history == null) return;
            const clp = new Map<MoveClass, number>();
            for (const [c, lp] of info.classLogProbs) clp.set(c as MoveClass, lp);
            moves.push({ history: info.history, chosenClass: info.chosenClass, classLogProbs: clp });
        },
    });
    const rewards = computeWindowedMSD(result.trace.sampledHistories, { weights: cfg.rewardWeights ?? [1, 0, 0], window: cfg.rewardWindow ?? 8 }).reward;
    const n = Math.min(moves.length, rewards.length);
    const adv = stdadv(rewards.slice(0, n));
    const acc: MlpParams = unflattenMlp(new Float64Array(flat.length), MLP_DIMS); // zeros
    let used = 0;
    for (let i = 0; i < n; i++) {
        if (adv[i] === 0) continue;
        const z = standardize(extractStateFeatures(moves[i].history, cfg.params), sc);
        const fw = mlpForward(params, MLP_DIMS, z);
        const dl = new Float64Array(cfg.dims.nClasses);
        for (let k = 0; k < cfg.classOrder.length; k++) {
            const lp = moves[i].classLogProbs.get(cfg.classOrder[k]);
            if (lp === undefined) continue;
            dl[k] = adv[i] * (Math.exp(lp) - (cfg.classOrder[k] === moves[i].chosenClass ? 1 : 0));
        }
        mlpAccum(acc, mlpBackward(params, MLP_DIMS, z, fw, dl));
        used++;
    }
    return { grad: flattenMlp(acc), used };
}

/** Fit the feature standardizer from a sample of displaced histories across the given fixtures. */
export function buildStandardizer(cfgs: CompositeLoopConfig[]): FeatureStandardizer {
    const samples: Float32Array[] = [];
    for (const cfg of cfgs) samples.push(extractStateFeatures(cfg.h0, cfg.params));
    return fitStandardizer(samples);
}

/** MULTI-CORE MLP training over a {@link ChainPool}: `chains` mlpGrad jobs/step (pooled minibatch) → sum → Adam. */
export async function trainMlpPooled(
    cfg: CompositeLoopConfig, steps: number, fixtureSeed: number, pool: ChainPool, chains: number, sc: FeatureStandardizer,
): Promise<{ flat: Float64Array; gradNorms: number[] }> {
    const seed0 = cfg.seed ?? 20260710;
    const params = mlpInit(MLP_DIMS, (seed0 % 1000) + 1, true); // zeroHead ⇒ starts at uniform
    const adam = mlpAdamInit(MLP_DIMS);
    let flat = flattenMlp(params);
    const gradNorms: number[] = [];
    for (let step = 0; step < steps; step++) {
        const seed = seed0 + step * 101;
        const results = await Promise.all(
            Array.from({ length: Math.max(1, chains) }, (_, c) => pool.mlpGrad(fixtureSeed, flat, sc, seed + c * 7919)),
        );
        const g = unflattenMlp(new Float64Array(flat.length), MLP_DIMS); let used = 0;
        for (const r of results) { mlpAccum(g, unflattenMlp(r.grad, MLP_DIMS)); used += r.used; }
        gradNorms.push(mlpAdamStep(params, adam, g, used, step + 1, cfg.lr ?? 0.01, cfg.gradClip ?? 1.0));
        flat = flattenMlp(params);
    }
    return { flat, gradNorms };
}

/** Deploy a flat weight vector as the composite policy (for eval). */
export function deployComposite(cfg: CompositeLoopConfig, flat: Float32Array): MoveTypePolicy {
    return makeCompositeClassHead({ flat, dims: cfg.dims, sub: cfg.params.sub, classOrder: cfg.classOrder, config: blockConfig(cfg) });
}

// ---- runnable research experiment: baseline (fixed-weight) vs trained-composite ESS at a fixed budget ----


/**
 * The neural-kernel benchmark fixture (Ian [[neural-kernel-benchmarks-protein-gtr]]): PROTEIN, LG08 scoring
 * (ALWAYS), LG08-simulated to start (d3f1 later for heterogeneity), 8 leaves.  Never DNA/JC.  Simulate a truth
 * history with SimulateHistory (LG08 + TKF92) and use it as the start state; scoring `params.sub` = the SAME
 * LG08.
 */
export async function proteinFixture(seed: number): Promise<CompositeLoopConfig> {
    const lgJson = JSON.parse(fs.readFileSync(path.join(process.cwd(), 'ts/__tests__/__data__/lg.json'), 'utf-8'));
    const Q = denseRateMatrixFromJSON(lgJson);                       // LG08 (20-aa, unequal exchangeabilities + freqs)
    const alpha: Alphabet = alphabetFromModelJSON(lgJson.alphabet);
    // 8-leaf balanced tree, divergent branch lengths (real alignment + topology uncertainty).
    const newick = '(((A:0.5,B:0.5)I1:0.4,(C:0.5,D:0.5)I2:0.4)I3:0.3,((E:0.5,F:0.5)I4:0.4,(G:0.5,H:0.5)I5:0.4)I6:0.3)R;';
    const dummy = new Map<string, string>();
    for (const n of ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']) dummy.set(n, 'aa');
    for (const n of ['I1', 'I2', 'I3', 'I4', 'I5', 'I6', 'R']) dummy.set(n, '**');
    const scaffold = parseTreeAndMSA(newick, dummy, alpha).history;
    let root = -1; for (const bk of scaffold.tree) { const [a, b] = parseBranch(bk); root = Math.max(root, a, b); }
    // Indel rates tuned for ~150-residue protein leaves (real family scale), capped at 260.
    const params: TKF92Params = { sub: Q, indel: { lambda: 0.485, mu: 0.5, r: 0.85 } };
    const truth = SimulateHistory(seededRNG(seed), scaffold.tree, scaffold.branchLength, root, scaffold.nodeName, params, 260);
    // START A FEW PGA MOVES OFF TRUTH (Ian, 2026-07-11): starting AT the simulated truth freezes the topology
    // (moves only leave the mode ⇒ rejected ⇒ the topology trace is constant ⇒ the topology-only reward is
    // identically zero ⇒ no gradient).  A displaced start gives the chain topology to recover, so topology
    // moves get accepted and the reward is dense.  Deterministic in `seed` ⇒ workers rebuild the same start.
    const nDisplace = Number(process.env.MT_DISPLACE ?? 5);
    const h0 = nDisplace > 0
        ? await displaceHistory(seededRNG(seed + 918273), truth, nDisplace, params, Infinity)
        : truth;
    const classOrder: MoveClass[] = ['alignment', 'topology', 'branchLength'];
    return {
        h0, params,   // scoring = LG08 (params.sub = Q)
        moveWeights: { alignSubtree: 1.0, nni: 0.6, pruneGraftAlign: 0.4, pruneGraft: 0, branchSlide: 0.5 },
        priorTerms: [exponentialBranchLengthPrior(1)],
        dims: { featDim: Q.getSize() + 1, dModel: 32, hidden: 16, nClasses: classOrder.length },
        // Shrunk SSM (Ian, 2026-07-11): expansion_factor 2→1 (ed 64→32) + hidden_features 8→4 (state N)
        // ⇒ the per-move forward drops 126→52 ms (the 5.67M→1.4M exp cut + smaller proj matmuls) and the
        // GPU rematerializing backward's memory ~4× ⇒ past the B=64 OOM ceiling.  Scoped to the experiment
        // (NOT the global defaultMoveTypeBlockConfig, so existing move-type tests/fixtures are untouched).
        config: { expansion_factor: 1, hidden_features: 4 },
        classOrder, iters: Number(process.env.MT_ITERS ?? 2000), lr: 0.02, seed,
        chainsPerStep: Number(process.env.MT_CHAINS ?? 1),   // pooled on-policy chains per Adam step
    };
}

/**
 * VARIED protein fixture (anti-overspecialization): sample tree SHAPE + SIZE + divergence + indel rate per seed,
 * simulate under LG08, displace off truth.  #leaves ∈ {4,6,8,12,16}, random bifurcating topology (shape variety),
 * branch-length scale ~0.5–2×, indel r ∈ [0.6,0.9], μ>λ (finite length).  Deterministic in `seed` ⇒ workers
 * rebuild the identical fixture (gated by MT_VARIED).  Protein-only (Ian).
 */
export async function variedProteinFixture(seed: number): Promise<CompositeLoopConfig> {
    const rng = seededRNG(seed);
    const lgJson = JSON.parse(fs.readFileSync(path.join(process.cwd(), 'ts/__tests__/__data__/lg.json'), 'utf-8'));
    const Q = denseRateMatrixFromJSON(lgJson);
    // ≥8 leaves: below that, topology-ESS is near-degenerate (4 leaves ⇒ only 3 topologies) and dominates the
    // cross-fixture variance.  Cap sampled via MT_MAXLEAVES (16-leaf trees are ~4× slower — drop for fast iteration).
    const maxL = Number(process.env.MT_MAXLEAVES ?? 16);
    const nChoices = [8, 10, 12, 16].filter(n => n <= maxL);
    const nLeaves = nChoices[Math.floor(rng() * nChoices.length)];
    const { tree, nodeName, rootNode } = randomBifurcatingTree(seededRNG(seed + 3), nLeaves);
    const scale = 0.5 + 1.5 * rng();
    const branchLength = new Map<BranchKey, number>();
    for (const bk of tree) branchLength.set(bk, (0.15 + 0.45 * rng()) * scale);
    const r = 0.6 + 0.3 * rng();
    const mu = 0.4 + 0.3 * rng();
    const lambda = mu * (0.88 + 0.1 * rng()); // λ<μ ⇒ finite equilibrium length
    const params: TKF92Params = { sub: Q, indel: { lambda, mu, r } };
    const truth = SimulateHistory(seededRNG(seed + 7), tree, branchLength, rootNode, nodeName, params, 300);
    const nDisplace = Number(process.env.MT_DISPLACE ?? 5);
    const h0 = nDisplace > 0 ? await displaceHistory(seededRNG(seed + 918273), truth, nDisplace, params, Infinity) : truth;
    const classOrder: MoveClass[] = ['alignment', 'topology', 'branchLength'];
    return {
        h0, params,
        moveWeights: { alignSubtree: 1.0, nni: 0.6, pruneGraftAlign: 0.4, pruneGraft: 0, branchSlide: 0.5 },
        priorTerms: [exponentialBranchLengthPrior(1)],
        dims: { featDim: Q.getSize() + 1, dModel: 32, hidden: 16, nClasses: classOrder.length },
        config: { expansion_factor: 1, hidden_features: 4 },
        classOrder, iters: Number(process.env.MT_ITERS ?? 300), lr: 0.01, seed,
        chainsPerStep: Number(process.env.MT_CHAINS ?? 4), rewardWeights: [1, 0, 0],
        rewardWindow: Number(process.env.MT_REWARD_WINDOW ?? 8),   // set ≈ τ_corr (~45) to reward long-range mixing
    };
}

/** Mean leaf sequence length + a coarse divergence read (for logging the fixture is a sane protein set). */
function fixtureStats(cfg: CompositeLoopConfig): string {
    const leaves: number[] = [];
    for (const [n, L] of cfg.h0.seqLen) { const deg = [...cfg.h0.tree].filter(bk => { const [a, b] = parseBranch(bk); return a === n || b === n; }).length; if (deg === 1) leaves.push(L); }
    const mean = leaves.reduce((s, v) => s + v, 0) / (leaves.length || 1);
    return `${leaves.length} leaves, mean leaf len ${mean.toFixed(0)} (${Math.min(...leaves)}–${Math.max(...leaves)})`;
}

async function main(): Promise<void> {
    const STEPS = Number(process.env.MT_STEPS ?? 6);
    const EVAL = Number(process.env.MT_EVAL ?? 5000);
    const REPS = Number(process.env.MT_REPS ?? 4);
    const CHAINS = Number(process.env.MT_CHAINS ?? 1);   // grad-chains POOLED per Adam step
    const POOL = Number(process.env.MT_POOL ?? Math.min(16, REPS * CHAINS + REPS));   // worker_threads shared by all jobs
    const seed0 = Number(process.env.MT_SEED ?? 20260710);
    /* eslint-disable no-console */
    console.log(`[config] STEPS=${STEPS} REPS=${REPS} EVAL=${EVAL} CHAINS/step=${CHAINS} POOL=${POOL} workers (reps concurrent; every grad- AND eval-chain is a pool job)`);

    const pool = await ChainPool.create(POOL);
    const deltas: (number | null)[] = new Array(REPS).fill(null);
    try {
        const t0 = process.hrtime.bigint();
        const el = () => `${(Number(process.hrtime.bigint() - t0) / 1e9).toFixed(0)}s`;
        await Promise.all(Array.from({ length: REPS }, async (_, r) => {
            const fixtureSeed = seed0 + r * 1000;
            const cfg = await proteinFixture(fixtureSeed);  // a fresh LG08-simulated, PGA-displaced dataset per rep (main-thread, for logging + weights bookkeeping)
            console.log(`[rep ${r} +${el()}] launch — ${fixtureStats(cfg)} | train ${STEPS}×${cfg.iters} × ${CHAINS} chains, ESS@${EVAL}`);
            // Baseline eval is independent of the trained weights ⇒ run it CONCURRENTLY with training (both are pool jobs).
            const baseP = pool.eval(fixtureSeed, null, 111, EVAL).then(x => { console.log(`[rep ${r} +${el()}] baseline eval done (mixed ${x.mixed.toFixed(1)})`); return x; });
            const trainP = trainCompositeOnPolicyPooled(cfg, STEPS, fixtureSeed, pool,
                (step, gnorm, used) => console.log(`[rep ${r} +${el()}] train step ${step}/${STEPS} done (grad ${gnorm.toExponential(1)}, ${used} moves)`));
            const [base, { flat, gradNorms }] = await Promise.all([baseP, trainP]);
            const trained = await pool.eval(fixtureSeed, flat, 111, EVAL);
            console.log(`[rep ${r} +${el()}] trained eval done`);
            // Reward is TOPOLOGY-only, so Δtopo is the axis we actually optimise (the primary metric).
            const d = trained.topo - base.topo;
            deltas[r] = d;
            console.log(`[rep ${r} +${el()}] BASE topo ${base.topo.toFixed(1)} aln ${base.aln.toFixed(1)} mixed ${base.mixed.toFixed(1)}  |  TRAINED topo ${trained.topo.toFixed(1)} aln ${trained.aln.toFixed(1)} mixed ${trained.mixed.toFixed(1)}  |  Δtopo ${d.toFixed(1)}  | grad ${gradNorms.map(g => g.toExponential(1)).join(',')}`);
        }));
    } finally {
        await pool.close();
    }
    const ds = deltas.filter((x): x is number => x != null);
    const mean = ds.reduce((s, x) => s + x, 0) / ds.length;
    const sd = Math.sqrt(ds.reduce((s, x) => s + (x - mean) ** 2, 0) / ds.length);
    const pos = ds.filter(d => d > 0).length;
    console.log(`\n=== Δtopo over ${ds.length} reps: mean ${mean.toFixed(1)} ± ${sd.toFixed(1)}  [${ds.map(d => d.toFixed(0)).join(', ')}]  ·  trained>baseline in ${pos}/${ds.length} ===`);
    /* eslint-enable no-console */
}

/**
 * FIXED-policy control (MT_MODE=fixed): the adaptive-operator-weight / ESJD baseline.  Per rep on the SAME
 * displaced fixtures/seeds as the Mamba run: baseline (uniform) → train the 3 fixed class logits → eval.  All
 * main-thread (the fixed policy has no featurizer + no Hastings correction ⇒ ~base-MCMC speed, no worker pool).
 * Compare FIXED topo-ESS to the Mamba's to answer "does state-dependence beat global adaptation?".
 */
async function mainFixed(): Promise<void> {
    const STEPS = Number(process.env.MT_STEPS ?? 6);
    const EVAL = Number(process.env.MT_EVAL ?? 1000);
    const REPS = Number(process.env.MT_REPS ?? 3);
    const CHAINS = Number(process.env.MT_CHAINS ?? 4);
    const POOL = Number(process.env.MT_POOL ?? Math.min(16, REPS * CHAINS + REPS));
    const seed0 = Number(process.env.MT_SEED ?? 20260710);
    /* eslint-disable no-console */
    console.log(`[fixed-control] adaptive-operator-weight (ESJD) baseline: STEPS=${STEPS} REPS=${REPS} EVAL=${EVAL} CHAINS=${CHAINS} POOL=${POOL} (pooled, reps concurrent)`);
    const pool = await ChainPool.create(POOL);
    const deltas: (number | null)[] = new Array(REPS).fill(null);
    try {
        const t0 = process.hrtime.bigint();
        const el = () => `${(Number(process.hrtime.bigint() - t0) / 1e9).toFixed(0)}s`;
        await Promise.all(Array.from({ length: REPS }, async (_, r) => {
            const fixtureSeed = seed0 + r * 1000;
            const cfg = await proteinFixture(fixtureSeed);
            const baseP = pool.fixedEval(fixtureSeed, null, 111, EVAL);
            const trainP = trainFixedClassPolicyPooled(cfg, STEPS, fixtureSeed, pool, CHAINS);
            const [base, { logits, gradNorms }] = await Promise.all([baseP, trainP]);
            const trained = await pool.fixedEval(fixtureSeed, logits, 111, EVAL);
            const d = trained.topo - base.topo;
            deltas[r] = d;
            const w = Array.from(logits).map((x, i) => `${cfg.classOrder[i].slice(0, 4)} ${x.toFixed(2)}`).join(' ');
            console.log(`[rep ${r} +${el()}] BASE topo ${base.topo.toFixed(1)} | FIXED topo ${trained.topo.toFixed(1)} | Δtopo ${d.toFixed(1)} | learned-logits [${w}] | grad ${gradNorms.map(g => g.toExponential(1)).join(',')}`);
        }));
    } finally {
        await pool.close();
    }
    const ds = deltas.filter((x): x is number => x != null);
    const mean = ds.reduce((s, x) => s + x, 0) / ds.length;
    const sd = Math.sqrt(ds.reduce((s, x) => s + (x - mean) ** 2, 0) / ds.length);
    console.log(`\n=== FIXED Δtopo over ${ds.length} reps: mean ${mean.toFixed(1)} ± ${sd.toFixed(1)}  [${ds.map(d => d.toFixed(0)).join(', ')}] ===`);
    /* eslint-enable no-console */
}

/**
 * MLP control (MT_MODE=mlp, MT_VARIED=1): the interpretable hand-crafted-feature NN.  Per rep on a VARIED protein
 * fixture, three-way head-to-head — uniform baseline vs fixed-ESJD (adaptive operator weighting) vs the MLP
 * (state-dependent).  Answers whether the 63 alphabet-independent features + state-dependence beat global ESJD.
 */
async function mainMlp(): Promise<void> {
    const STEPS = Number(process.env.MT_STEPS ?? 8);
    const EVAL = Number(process.env.MT_EVAL ?? 1000);
    const REPS = Number(process.env.MT_REPS ?? 4);
    const CHAINS = Number(process.env.MT_CHAINS ?? 4);
    const POOL = Number(process.env.MT_POOL ?? 16);
    const seed0 = Number(process.env.MT_SEED ?? 20260710);
    /* eslint-disable no-console */
    console.log(`[mlp] MLP(63-feat) vs fixed-ESJD vs uniform: STEPS=${STEPS} REPS=${REPS} EVAL=${EVAL} CHAINS=${CHAINS} POOL=${POOL} (VARIED protein fixtures)`);
    // Rep fixtures + a broader sample for the frozen standardizer.
    const repCfgs: CompositeLoopConfig[] = [];
    for (let r = 0; r < REPS; r++) repCfgs.push(await variedProteinFixture(seed0 + r * 1000));
    const sampleCfgs = [...repCfgs];
    for (let s = 0; s < 16; s++) sampleCfgs.push(await variedProteinFixture(seed0 + 500000 + s * 777));
    const sc = buildStandardizer(sampleCfgs);
    console.log(`[mlp] standardizer fit from ${sampleCfgs.length} varied fixtures; leaf-counts ${repCfgs.map(c => [...new Set([...c.h0.tree].flatMap(bk => { const [a, b] = parseBranch(bk); return [a, b]; }))].length).join(',')} nodes`);

    const KEVAL = Number(process.env.MT_KEVAL ?? 3); // eval chains averaged per policy (paired seeds)
    const pool = await ChainPool.create(POOL);
    const rows: { base: number; fixed: number; mlp: number; nLeaves: number }[] = new Array(REPS);
    try {
        const t0 = process.hrtime.bigint();
        const el = () => `${(Number(process.hrtime.bigint() - t0) / 1e9).toFixed(0)}s`;
        await Promise.all(Array.from({ length: REPS }, async (_, r) => {
            const cfg = repCfgs[r]; const fixtureSeed = seed0 + r * 1000;
            const nL = [...new Set([...cfg.h0.tree].flatMap(bk => { const [a, b] = parseBranch(bk); return [a, b]; }))].filter(n => [...cfg.h0.tree].filter(bk => { const [a, b] = parseBranch(bk); return a === n || b === n; }).length === 1).length;
            // Averaged topo-ESS over KEVAL chains with PAIRED seeds (common random numbers ⇒ lower-variance diffs).
            const avgTopo = async (deploy: (seed: number) => Promise<EssResult>): Promise<number> => {
                const rs = await Promise.all(Array.from({ length: KEVAL }, (_, k) => deploy(111 + k * 137)));
                return rs.reduce((s, x) => s + x.topo, 0) / KEVAL;
            };
            const base = await avgTopo(s => pool.fixedEval(fixtureSeed, null, s, EVAL));
            const fixedTrain = await trainFixedClassPolicyPooled(cfg, STEPS, fixtureSeed, pool, CHAINS);
            const fixed = await avgTopo(s => pool.fixedEval(fixtureSeed, fixedTrain.logits, s, EVAL));
            const mlpTrain = await trainMlpPooled(cfg, STEPS, fixtureSeed, pool, CHAINS, sc);
            const mlp = await avgTopo(s => pool.mlpEval(fixtureSeed, mlpTrain.flat, sc, s, EVAL));
            rows[r] = { base, fixed, mlp, nLeaves: nL };
            console.log(`[rep ${r} +${el()}] ${nL}-leaf | topo (avg${KEVAL}) — BASE ${base.toFixed(1)} | FIXED ${fixed.toFixed(1)} (Δ${(fixed - base).toFixed(1)}) | MLP ${mlp.toFixed(1)} (Δ${(mlp - base).toFixed(1)}) | MLP−FIXED ${(mlp - fixed).toFixed(1)} | grad ${mlpTrain.gradNorms.map(g => g.toExponential(1)).join(',')}`);
        }));
    } finally { await pool.close(); }
    const mean = (xs: number[]) => xs.reduce((s, x) => s + x, 0) / xs.length;
    const sd = (xs: number[]) => { const m = mean(xs); return Math.sqrt(mean(xs.map(x => (x - m) ** 2))); };
    const dFixed = rows.map(x => x.fixed - x.base), dMlp = rows.map(x => x.mlp - x.base), dMvF = rows.map(x => x.mlp - x.fixed);
    const rFixed = rows.map(x => x.fixed / Math.max(x.base, 1e-9)), rMlp = rows.map(x => x.mlp / Math.max(x.base, 1e-9)), rMvF = rows.map(x => x.mlp / Math.max(x.fixed, 1e-9));
    const nWin = dMvF.filter(d => d > 0).length;
    console.log(`\n=== over ${REPS} reps (leaves ${rows.map(x => x.nLeaves).join(',')}) ===`);
    console.log(`FIXED-ESJD  Δtopo ${mean(dFixed).toFixed(2)}±${sd(dFixed).toFixed(2)} | ratio ${mean(rFixed).toFixed(2)}±${sd(rFixed).toFixed(2)}`);
    console.log(`MLP         Δtopo ${mean(dMlp).toFixed(2)}±${sd(dMlp).toFixed(2)} | ratio ${mean(rMlp).toFixed(2)}±${sd(rMlp).toFixed(2)}`);
    console.log(`MLP − FIXED Δtopo ${mean(dMvF).toFixed(2)}±${sd(dMvF).toFixed(2)} | ratio ${mean(rMvF).toFixed(2)}±${sd(rMvF).toFixed(2)} | MLP wins ${nWin}/${REPS}  [Δ ${dMvF.map(d => d.toFixed(1)).join(', ')}]`);
    /* eslint-enable no-console */
}

/**
 * INTERPRETABILITY PROBE (MT_MODE=probe): does the trained MLP actually USE state-dependence?  Train the MLP,
 * run a chain to collect states, then for each state compute the MLP's proposed move-class distribution
 * softmax(g_θ) and report how much it SWINGS across states.  Near-constant ⇒ the MLP effectively learned a global
 * reweighting (like fixed) and its "win" is a better optimizer/point, not state-dependence.  Large swing ⇒
 * genuine state-adaptivity.  Also dumps the trained weights + the top features by |mean gradient of logit|.
 */
async function mainProbe(): Promise<void> {
    const STEPS = Number(process.env.MT_STEPS ?? 12), CHAINS = Number(process.env.MT_CHAINS ?? 4);
    const POOL = Number(process.env.MT_POOL ?? 16), seed0 = Number(process.env.MT_SEED ?? 20260710);
    const PROBE = Number(process.env.MT_PROBE_ITERS ?? 1500);
    /* eslint-disable no-console */
    const cfg = await variedProteinFixture(seed0);
    const sampleCfgs = [cfg]; for (let s = 0; s < 16; s++) sampleCfgs.push(await variedProteinFixture(seed0 + 500000 + s * 777));
    const sc = buildStandardizer(sampleCfgs);
    const pool = await ChainPool.create(POOL);
    const { flat, gradNorms } = await trainMlpPooled(cfg, STEPS, seed0, pool, CHAINS, sc);
    const fixedTrain = await trainFixedClassPolicyPooled(cfg, STEPS, seed0, pool, CHAINS);
    await pool.close();
    console.log(`[probe] trained MLP (grads ${gradNorms.map(g => g.toExponential(1)).join(',')}); fixed logits [${cfg.classOrder.map((c, i) => `${c.slice(0, 4)} ${fixedTrain.logits[i].toFixed(2)}`).join(' ')}]`);

    // Collect states from an MLP-policy chain.
    const policy = deployMlp(cfg, flat, sc);
    const result = await runMCMC(cfg.h0, { ...baseConfig(cfg, policy, 111, PROBE), burnIn: Math.floor(PROBE * 0.1), thinning: 5 });
    const states = result.trace.sampledHistories;
    const params = unflattenMlp(flat, MLP_DIMS);
    const dists: number[][] = [];
    for (const h of states) {
        const lg = mlpForward(params, MLP_DIMS, standardize(extractStateFeatures(h, cfg.params), sc)).logits;
        const m = Math.max(...lg); let s = 0; const e = Array.from(lg, x => { const v = Math.exp(x - m); s += v; return v; });
        dists.push(e.map(v => v / s));
    }
    const nC = cfg.classOrder.length;
    console.log(`[probe] MLP proposed move-class distribution over ${dists.length} states (softmax g_θ):`);
    let meanSwing = 0;
    for (let k = 0; k < nC; k++) {
        const col = dists.map(d => d[k]); const mu = col.reduce((s, x) => s + x, 0) / col.length;
        const sd = Math.sqrt(col.reduce((s, x) => s + (x - mu) ** 2, 0) / col.length);
        const lo = Math.min(...col), hi = Math.max(...col);
        console.log(`   ${cfg.classOrder[k].padEnd(12)} mean ${mu.toFixed(3)} ± ${sd.toFixed(3)}  range [${lo.toFixed(2)}, ${hi.toFixed(2)}]`);
        meanSwing += sd;
    }
    meanSwing /= nC;
    console.log(`[probe] state-dependence = mean across-state SD of proposal = ${meanSwing.toFixed(3)}  (near 0 ⇒ ~global reweighting; >~0.05 ⇒ genuinely state-adaptive)`);
    /* eslint-enable no-console */
}

/**
 * STRONG-FIXED SWEEP (MT_MODE=sweep): is the MLP's win just a stronger GLOBAL topology allocation the ESJD
 * REINFORCE failed to find?  Per fixture, eval the MLP vs the ESJD-trained fixed vs a SWEEP of hand-set fixed
 * policies at topology up-weight T∈{0,.5,1,1.5,2} (logits [0,T,0]; T≈1 ⇒ ~64% topology = the MLP's allocation).
 * If the best-fixed reaches the MLP's topo-ESS ⇒ global allocation suffices (fixed REINFORCE was stuck at +0.06);
 * if the MLP still beats the best-fixed ⇒ its (modest) state-dependence adds real value.
 */
async function mainSweep(): Promise<void> {
    const STEPS = Number(process.env.MT_STEPS ?? 12), EVAL = Number(process.env.MT_EVAL ?? 800);
    const REPS = Number(process.env.MT_REPS ?? 4), CHAINS = Number(process.env.MT_CHAINS ?? 4);
    const KEVAL = Number(process.env.MT_KEVAL ?? 3), POOL = Number(process.env.MT_POOL ?? 16);
    const seed0 = Number(process.env.MT_SEED ?? 20260710);
    /* eslint-disable no-console */
    const Tvals = [0, 0.5, 1.0, 1.5, 2.0];
    console.log(`[sweep] MLP vs ESJD-fixed vs strong-fixed(T=${Tvals.join(',')}): STEPS=${STEPS} REPS=${REPS} EVAL=${EVAL} KEVAL=${KEVAL}`);
    const repCfgs: CompositeLoopConfig[] = [];
    for (let r = 0; r < REPS; r++) repCfgs.push(await variedProteinFixture(seed0 + r * 1000));
    const sampleCfgs = [...repCfgs]; for (let s = 0; s < 12; s++) sampleCfgs.push(await variedProteinFixture(seed0 + 500000 + s * 777));
    const sc = buildStandardizer(sampleCfgs);
    const pool = await ChainPool.create(POOL);
    const rows: { mlp: number; esjd: number; sweep: number[]; best: number }[] = new Array(REPS);
    try {
        const t0 = process.hrtime.bigint(); const el = () => `${(Number(process.hrtime.bigint() - t0) / 1e9).toFixed(0)}s`;
        await Promise.all(Array.from({ length: REPS }, async (_, r) => {
            const cfg = repCfgs[r]; const fs = seed0 + r * 1000;
            const avg = async (d: (s: number) => Promise<EssResult>) => (await Promise.all(Array.from({ length: KEVAL }, (_, k) => d(111 + k * 137)))).reduce((s, x) => s + x.topo, 0) / KEVAL;
            const mlpTrain = await trainMlpPooled(cfg, STEPS, fs, pool, CHAINS, sc);
            const mlp = await avg(s => pool.mlpEval(fs, mlpTrain.flat, sc, s, EVAL));
            const fixedTrain = await trainFixedClassPolicyPooled(cfg, STEPS, fs, pool, CHAINS);
            const esjd = await avg(s => pool.fixedEval(fs, fixedTrain.logits, s, EVAL));
            const sweep: number[] = [];
            for (const T of Tvals) sweep.push(await avg(s => pool.fixedEval(fs, Float32Array.from([0, T, 0]), s, EVAL)));
            const best = Math.max(esjd, ...sweep);
            rows[r] = { mlp, esjd, sweep, best };
            console.log(`[rep ${r} +${el()}] topo — MLP ${mlp.toFixed(1)} | ESJD-fix ${esjd.toFixed(1)} | strong-fix[${sweep.map(x => x.toFixed(1)).join(',')}] | best-fix ${best.toFixed(1)} | MLP−best ${(mlp - best).toFixed(1)}`);
        }));
    } finally { await pool.close(); }
    const mean = (xs: number[]) => xs.reduce((s, x) => s + x, 0) / xs.length;
    const dMB = rows.map(x => x.mlp - x.best);
    console.log(`\n=== over ${REPS} reps ===`);
    console.log(`per-T strong-fixed topo means: ${Tvals.map((T, i) => `T${T}:${mean(rows.map(r => r.sweep[i])).toFixed(1)}`).join(' ')}`);
    console.log(`MLP ${mean(rows.map(r => r.mlp)).toFixed(1)} | best-fixed ${mean(rows.map(r => r.best)).toFixed(1)} | MLP−best-fixed ${mean(dMB).toFixed(2)}  (>0 ⇒ state-dependence adds over global allocation; ≈0 ⇒ global suffices)  [${dMB.map(d => d.toFixed(1)).join(', ')}]`);
    /* eslint-enable no-console */
}

// ESM-safe entry check (works under tsx; harmless under jest, where argv[1] is the jest runner).
if (process.argv[1]?.endsWith('composite-train-loop.ts')) {
    const m = process.env.MT_MODE;
    const run = m === 'mlp' ? mainMlp : m === 'fixed' ? mainFixed : m === 'probe' ? mainProbe : m === 'sweep' ? mainSweep : main;
    run().catch(e => { console.error(e); process.exit(1); });
}
