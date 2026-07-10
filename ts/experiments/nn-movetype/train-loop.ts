/**
 * Axis-A M-A3(c) — the on-policy class-head training loop + the ESS-based measurement.
 *
 * MEASURE ON ESS, NOT ESS/second (Ian, [[movetype-train-eval-on-ess-not-per-second]]): ESS is the statistical
 * mixing efficiency PER ITERATION — deterministic given (chain, seed), platform-independent, and the actual
 * learnable object.  A wall-clock number, if ever wanted, is a POST-HOC rescale by empirically-measured
 * per-move RATES (a separate microbenchmark), never mixed into training or the core eval.
 *
 * On-policy loop: each step deploys the current class head, runs a logged chain (`burnIn:0, thinning:1` ⇒ rows
 * align 1:1 with samples), joins the windowed-MSD reward, takes ONE REINFORCE step (on-policy since `w=0`
 * reproduces the logged policy and each step re-logs under `π_w`).  Then EVAL: run the fixed-weight baseline
 * and the trained head for the SAME iteration budget and compare topology / alignment / mixed trace-ESS.
 *
 * Not a jest test (long); smoke-covered by `nn-movetype-train-loop.test.ts`.  Run:
 *   EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/nn-movetype/train-loop.ts
 */
import { TKF92Params } from '../../tkf';
import { DenseRateMatrix } from '../../submat';
import { Alphabet, createDummyAlphabetMapping } from '../../sequence';
import { parseTreeAndMSA, History } from '../../history';
import { runMCMC, MCMCConfig } from '../../mcmc-runner';
import { exponentialBranchLengthPrior } from '../../priors';
import { topologyTraceESS, alignmentTraceESS, mixedTraceESS } from '../../diagnostics';
import type { MoveClass } from '../../moves/move-descriptor';
import { computeWindowedMSD } from '../../nn/shared/reward';
import { ClassTrainingExample, trainClassHeadReinforce, deployClassHead } from '../../nn/movetype/train';
import { makeLinearClassHead, type ClassHeadWeights } from '../../nn/movetype/class-head';
import type { MoveTypePolicy } from '../../nn/movetype/policy';

export interface LoopConfig {
    h0: History;
    params: TKF92Params;
    moveWeights: MCMCConfig['moveWeights'];
    priorTerms: MCMCConfig['priorTerms'];
    /** iterations per training step (logged) + per eval run. */
    iters: number;
    lr?: number;
    seed?: number;
}

function baseConfig(cfg: LoopConfig, policy: MoveTypePolicy | undefined, seed: number, iters: number): MCMCConfig {
    return {
        seed,
        numIterations: iters,
        params: cfg.params,
        moveWeights: cfg.moveWeights,
        moveTypePolicy: policy,
        subtreeExpansionProb: 0.6,
        bandWidth: Infinity,
        priorTerms: cfg.priorTerms,
        recordSampledHistories: true,
    };
}

/** One on-policy log → reward → examples pass under a given head. */
async function logStep(cfg: LoopConfig, policy: MoveTypePolicy, seed: number): Promise<ClassTrainingExample[]> {
    const infos: { features: Float32Array; chosenClass: MoveClass | null; baseLogits: Map<MoveClass, number> }[] = [];
    const result = await runMCMC(cfg.h0, {
        ...baseConfig(cfg, policy, seed, cfg.iters), burnIn: 0, thinning: 1,
        onMoveTypeSelection: (info) => infos.push({
            features: info.features, chosenClass: info.chosenClass ?? null,
            baseLogits: new Map(info.classLogProbs) as Map<MoveClass, number>,
        }),
    });
    const rewards = computeWindowedMSD(result.trace.sampledHistories).reward;
    const ex: ClassTrainingExample[] = [];
    for (let i = 0; i < infos.length && i < rewards.length; i++) {
        if (infos[i].chosenClass === null) continue;
        ex.push({ features: infos[i].features, chosenClass: infos[i].chosenClass!, baseLogits: infos[i].baseLogits, reward: rewards[i] });
    }
    return ex;
}

/** Multi-step on-policy training: deploy → re-log → REINFORCE, returning the accumulated head + surrogates. */
export async function trainClassHeadOnPolicy(
    cfg: LoopConfig, steps: number,
): Promise<{ weights: Map<MoveClass, Float64Array>; surrogates: number[] }> {
    const seed0 = cfg.seed ?? 20260709;
    let weights: Map<MoveClass, Float64Array> = new Map();
    const surrogates: number[] = [];
    for (let step = 0; step < steps; step++) {
        const head = weights.size ? deployClassHead(weights) : makeLinearClassHead(new Map());
        const ex = await logStep(cfg, head, seed0 + step * 101);
        const res = trainClassHeadReinforce(ex, { lr: cfg.lr ?? 0.1, epochs: 1, init: weights });
        weights = res.weights;
        surrogates.push(res.surrogate[0]);
    }
    return { weights, surrogates };
}

/** Per-iteration ESS of a chain under a given head (deterministic; NO wall-clock). */
export async function measureESS(cfg: LoopConfig, policy: MoveTypePolicy | undefined, seed: number, iters: number): Promise<{ topo: number; aln: number; mixed: number; n: number }> {
    const result = await runMCMC(cfg.h0, { ...baseConfig(cfg, policy, seed, iters), burnIn: Math.floor(iters * 0.1), thinning: 1 });
    const s = result.trace.sampledHistories;
    return { topo: topologyTraceESS(s), aln: alignmentTraceESS(s), mixed: mixedTraceESS(s), n: s.length };
}

function dnaFixture(): LoopConfig {
    const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(alphabet));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.25);
    Q.setNegativeDiagonal();
    const rows = new Map([
        ['A', 'ACGTAC'], ['B', 'ACCTAG'], ['C', 'AGGTTC'], ['D', 'ACGAAC'],
        ['P', '******'], ['Q', '******'], ['R', '******'],
    ]);
    const h0 = parseTreeAndMSA('((A:0.3,B:0.4)P:0.2,(C:0.35,D:0.45)Q:0.25)R;', rows, alphabet).history;
    return {
        h0, params: { sub: Q, indel: { lambda: 0.06, mu: 0.07, r: 0.4 } },
        moveWeights: { alignSubtree: 1.0, nni: 0.6, pruneGraftAlign: 0.4, pruneGraft: 0, branchSlide: 0.5 },
        priorTerms: [exponentialBranchLengthPrior(1)], iters: 4000, lr: 0.1,
    };
}

async function main(): Promise<void> {
    const cfg = dnaFixture();
    const STEPS = Number(process.env.MT_STEPS ?? 6);
    const EVAL = Number(process.env.MT_EVAL ?? 8000);
    // eslint-disable-next-line no-console
    console.log(`Training class head on-policy (${STEPS} steps × ${cfg.iters} iters), evaluating on ESS at ${EVAL} iters…`);
    const base = await measureESS(cfg, makeLinearClassHead(new Map()), 111, EVAL);
    const { weights, surrogates } = await trainClassHeadOnPolicy(cfg, STEPS);
    const trained = await measureESS(cfg, deployClassHead(weights), 111, EVAL);
    // eslint-disable-next-line no-console
    console.log(`  surrogate trajectory: ${surrogates.map(s => s.toFixed(2)).join(' → ')}`);
    // eslint-disable-next-line no-console
    console.log(`  ESS (per ${EVAL} iters)   topo      aln       mixed`);
    // eslint-disable-next-line no-console
    console.log(`    BASELINE:              ${base.topo.toFixed(1)}\t${base.aln.toFixed(1)}\t${base.mixed.toFixed(1)}`);
    // eslint-disable-next-line no-console
    console.log(`    TRAINED:               ${trained.topo.toFixed(1)}\t${trained.aln.toFixed(1)}\t${trained.mixed.toFixed(1)}`);
    // eslint-disable-next-line no-console
    console.log(`    Δmixed = ${(trained.mixed - base.mixed).toFixed(1)} (per iteration; rescale by per-move rates for a wall-clock number)`);
}

if (require.main === module) main().catch(e => { console.error(e); process.exit(1); });
