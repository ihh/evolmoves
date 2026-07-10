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
import { TKF92Params } from '../../tkf';
import { History, parseTreeAndMSA } from '../../history';
import { Alphabet, createDummyAlphabetMapping } from '../../sequence';
import { DenseRateMatrix } from '../../submat';
import { exponentialBranchLengthPrior } from '../../priors';
import { runMCMC, MCMCConfig } from '../../mcmc-runner';
import { topologyTraceESS, alignmentTraceESS, mixedTraceESS } from '../../diagnostics';
import type { MoveClass } from '../../moves/move-descriptor';
import { computeWindowedMSD } from '../../nn/shared/reward';
import type { MoveTypePolicy } from '../../nn/movetype/policy';
import { makeCompositeClassHead } from '../../nn/movetype/composite-head';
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
    config?: BidirMambaConfig;
    gradClip?: number;                   // per-step gradient-norm clip (default 1.0)
}

interface LoggedMove { history: History; chosenClass: MoveClass; classLogProbs: Map<MoveClass, number>; }

function blockConfig(cfg: CompositeLoopConfig): BidirMambaConfig {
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

/** One on-policy step: deploy → logged chain → reward → REINFORCE grad → Adam (updates `flat` + `m`,`v`). */
async function onPolicyStep(
    cfg: CompositeLoopConfig, flat: Float32Array, m: Float64Array, v: Float64Array, t: number, seed: number,
): Promise<number> {
    const cfgBlk = blockConfig(cfg);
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
    const rewards = computeWindowedMSD(result.trace.sampledHistories).reward;
    const n = Math.min(moves.length, rewards.length);
    const adv = stdadv(rewards.slice(0, n));

    // Accumulate ∂L/∂weights over the batch via composite_grad_flat with d_logits = A·(π(c) − 1[c==chosen]).
    const grad = new Float64Array(flat.length);
    let used = 0;
    for (let i = 0; i < n; i++) {
        if (adv[i] === 0) continue;
        const mv = moves[i];
        const mi = assembleMoveTypeMambaInput(mv.history, cfg.params.sub);
        const dl = new Float32Array(cfg.dims.nClasses);
        for (let k = 0; k < cfg.classOrder.length; k++) {
            const c = cfg.classOrder[k];
            const lp = mv.classLogProbs.get(c);
            if (lp === undefined) continue;                 // inactive class ⇒ 0
            const pi = Math.exp(lp);
            dl[k] = adv[i] * (pi - (c === mv.chosenClass ? 1 : 0));
        }
        const g = mambaCompositeGradFlat(flat, mi.data, mi.nodes, mi.cols, cfg.dims, cfgBlk, dl);
        for (let j = 0; j < grad.length; j++) grad[j] += g[j];
        used++;
    }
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

/** Multi-step on-policy training of the composite; returns the trained flat weights + per-step grad norms. */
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

/** Per-iteration ESS under a given policy (deterministic; NO wall-clock). */
export async function measureESS(cfg: CompositeLoopConfig, policy: MoveTypePolicy | undefined, seed: number, iters: number): Promise<{ topo: number; aln: number; mixed: number; n: number }> {
    const result = await runMCMC(cfg.h0, { ...baseConfig(cfg, policy, seed, iters), burnIn: Math.floor(iters * 0.1), thinning: 1 });
    const s = result.trace.sampledHistories;
    return { topo: topologyTraceESS(s), aln: alignmentTraceESS(s), mixed: mixedTraceESS(s), n: s.length };
}

/** Deploy a flat weight vector as the composite policy (for eval). */
export function deployComposite(cfg: CompositeLoopConfig, flat: Float32Array): MoveTypePolicy {
    return makeCompositeClassHead({ flat, dims: cfg.dims, sub: cfg.params.sub, classOrder: cfg.classOrder, config: blockConfig(cfg) });
}

// ---- runnable research experiment: baseline (fixed-weight) vs trained-composite ESS at a fixed budget ----

function dnaFixture(): CompositeLoopConfig {
    const dna: Alphabet = ['A', 'C', 'G', 'T'];
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.25);
    Q.setNegativeDiagonal();
    const rows = new Map([
        ['A', 'ACGTAC'], ['B', 'ACCTAG'], ['C', 'AGGTTC'], ['D', 'ACGAAC'],
        ['P', '******'], ['Q', '******'], ['R', '******'],
    ]);
    const h0 = parseTreeAndMSA('((A:0.3,B:0.4)P:0.2,(C:0.35,D:0.45)Q:0.25)R;', rows, dna).history;
    const classOrder: MoveClass[] = ['alignment', 'topology', 'branchLength'];
    return {
        h0, params: { sub: Q, indel: { lambda: 0.06, mu: 0.07, r: 0.4 } },
        moveWeights: { alignSubtree: 1.0, nni: 0.6, pruneGraftAlign: 0.4, pruneGraft: 0, branchSlide: 0.5 },
        priorTerms: [exponentialBranchLengthPrior(1)],
        dims: { featDim: Q.getSize() + 1, dModel: 32, hidden: 16, nClasses: classOrder.length },
        classOrder, iters: 2000, lr: 0.02, seed: 20260710,
    };
}

async function main(): Promise<void> {
    const cfg = dnaFixture();
    const STEPS = Number(process.env.MT_STEPS ?? 8);
    const EVAL = Number(process.env.MT_EVAL ?? 6000);
    /* eslint-disable no-console */
    console.log(`Composite on-policy training (${STEPS} steps × ${cfg.iters} iters), ESS eval at ${EVAL} iters…`);
    const base = await measureESS(cfg, undefined, 111, EVAL);
    const { flat, gradNorms } = await trainCompositeOnPolicy(cfg, STEPS);
    const trained = await measureESS(cfg, deployComposite(cfg, flat), 111, EVAL);
    console.log(`  grad norms: ${gradNorms.map(g => g.toExponential(2)).join(' → ')}`);
    console.log(`  ESS (per ${EVAL} iters)   topo      aln       mixed`);
    console.log(`    BASELINE:              ${base.topo.toFixed(1)}\t${base.aln.toFixed(1)}\t${base.mixed.toFixed(1)}`);
    console.log(`    TRAINED:               ${trained.topo.toFixed(1)}\t${trained.aln.toFixed(1)}\t${trained.mixed.toFixed(1)}`);
    console.log(`    Δmixed = ${(trained.mixed - base.mixed).toFixed(1)} (per iteration; rescale by measured per-move rates for wall-clock)`);
    /* eslint-enable no-console */
}

// ESM-safe entry check (works under tsx; harmless under jest, where argv[1] is the jest runner).
if (process.argv[1]?.endsWith('composite-train-loop.ts')) main().catch(e => { console.error(e); process.exit(1); });
