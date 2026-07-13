/**
 * Multi-chain hands-free MCMC with an ASDSF (topology) convergence stop.
 *
 * Why this exists: the single-chain hands-free auto-stop (`runMCMC` with
 * `targetESS`/`essMetric`) gates on the chain's OWN alignment- or logL-trace
 * ESS.  That cannot certify the *tree topology* has converged — a single
 * chain's RF-distance trace is degenerate (a frozen tree reads as ESS = N, and
 * "converged to one tree" is indistinguishable from "stuck on one tree" from a
 * single trace; see `doc/findings/balibase-5method-10x-2026-06-14.md`).
 *
 * The standard fix (MrBayes) is the **Average Standard Deviation of Split
 * Frequencies** across ≥2 INDEPENDENT chains: run K chains from the same start
 * with different seeds, and stop only when the chains AGREE on the bipartition
 * (split) posterior — `ASDSF < threshold` (default 0.01).  This is robust to
 * the frozen artifact: two chains frozen on the same tree → ASDSF 0 (genuinely
 * converged); frozen on different trees → ASDSF large (correctly NOT converged
 * → keep sampling).
 *
 * Implementation: block-wise.  Each block advances every chain by
 * `asdsfCheckEverySamples · thinning` iterations (a fresh `runMCMC` resumed
 * from the chain's previous final state — restarting a memoryless kernel from
 * its own last state is valid MCMC), then ASDSF is recomputed on the
 * accumulated post-burn-in topology samples.  Chains run serially within a
 * block (correctness first; worker-thread parallelism is a follow-up).
 */
import { History } from './history';
import { Real, Integer } from './mathutil';
import { checkpointMTRNG } from './rng';
import {
    runMCMC, MCMCConfig, MCMCResult, MoveType,
} from './mcmc-runner';
import { averageStdDevSplitFrequencies } from './diagnostics';
import { wallClockShouldStop, combineShouldStop } from './run-controls';

export interface MultiChainMCMCConfig extends MCMCConfig {
    /** Wall-clock cap (seconds) for the WHOLE multi-chain run.  Default: NONE (unbounded).  The kernel owns
     *  no clock (see `ts/run-controls.ts`): this orchestrator checks elapsed time itself and
     *  hands each per-chain block a boundary `shouldStop` derived from the remaining budget. */
    maxWallClockSeconds?: number;
    /** Number of INDEPENDENT chains (different seeds).  ASDSF needs ≥2.
     *  Default 2. */
    numChains?: Integer;
    /** Stop once `ASDSF < asdsfThreshold` across the chains.  Default 0.01
     *  (the MrBayes "good convergence" rule of thumb; 0.05 is "acceptable"). */
    asdsfThreshold?: Real;
    /** ASDSF is re-checked every `asdsfCheckEverySamples` recorded (thinned)
     *  samples per chain.  Default 50. */
    asdsfCheckEverySamples?: Integer;
    /** Fraction of each chain's accumulated samples discarded as burn-in
     *  before computing ASDSF (sliding — re-applied each check).  Default 0.25. */
    asdsfBurnInFraction?: Real;
    /** Minimum post-burn-in samples PER CHAIN before ASDSF may trigger a stop
     *  (so split frequencies are estimable).  Default 20. */
    asdsfMinPostBurnInSamples?: Integer;
    /** Optional per-check callback (live diagnostics). */
    onAsdsf?: (info: { iter: Integer; asdsf: Real; samplesPerChain: Integer[]; converged: boolean }) => void;
}

export interface MultiChainMCMCResult {
    /** Synthesised single-chain-shaped result for downstream compatibility:
     *  `sampledHistories` / `logLikelihoodThinned` are the POOLED post-burn-in
     *  samples across all chains (ideal for consensus once converged); accept
     *  counts are summed; `finalHistory` is chain 0's; `stoppedReason` is
     *  `'asdsf'` on convergence. */
    primary: MCMCResult;
    /** Final ASDSF (NaN if never enough samples to compute). */
    asdsf: Real;
    /** ASDSF at every check (for a convergence-trace plot). */
    asdsfHistory: Real[];
    /** True iff ASDSF dropped below the threshold. */
    converged: boolean;
    /** Why sampling stopped. */
    stoppedReason: 'asdsf' | 'wallClock' | 'iterations';
    /** Chains actually run. */
    numChains: Integer;
    /** Iterations advanced per chain. */
    iterationsPerChain: Integer;
    /** Each chain's final history (independent endpoints). */
    finalHistories: History[];
    /** Post-burn-in sample count per chain at the stop. */
    postBurnInPerChain: Integer[];
}

type AcceptanceCounts = MCMCResult['acceptanceCounts'];

function emptyAcceptanceCounts(): AcceptanceCounts {
    const z = () => ({ accepted: 0, proposed: 0 });
    return {
        alignSubtree: z(), alignBranch: z(), alignNode: z(), alignBranchFull: z(),
        alignNodeFull: z(), pruneGraftAlign: z(), pruneGraft: z(), nniAlign: z(),
        termOperator: z(), nni: z(), treeScale: z(), branchSlide: z(),
        sliceBranch: z(), slideNode: z(), slideNodeAlign: z(),
        reattachMtm: z(), batchReattach: z(), timeValidSlideMtm: z(), timeValidSlide: z(), tkfdpTopology: z(),
    };
}

function mergeAcceptanceCounts(into: AcceptanceCounts, from: AcceptanceCounts): void {
    for (const k of Object.keys(into) as (keyof AcceptanceCounts)[]) {
        into[k].accepted += from[k].accepted;
        into[k].proposed += from[k].proposed;
    }
}

export async function runMultiChainMCMC(
    initialHistory: History,
    config: MultiChainMCMCConfig,
): Promise<MultiChainMCMCResult> {
    const K = config.numChains ?? 2;
    if (K < 2) throw new Error(`runMultiChainMCMC: numChains must be >= 2 (ASDSF needs independent chains); got ${K}`);
    const threshold = config.asdsfThreshold ?? 0.01;
    if (!(threshold > 0)) throw new Error(`runMultiChainMCMC: asdsfThreshold must be > 0; got ${threshold}`);
    const thinning = config.thinning ?? 1;
    const checkEvery = config.asdsfCheckEverySamples ?? 50;
    const blockIters = Math.max(thinning, checkEvery * thinning);
    const burnFrac = config.asdsfBurnInFraction ?? 0.25;
    const minPost = config.asdsfMinPostBurnInSamples ?? 20;
    const maxIter = config.numIterations;
    const maxWallMs = (config.maxWallClockSeconds ?? Infinity) * 1000;   // no default wall cap (Ian 2026-07-12); bounded by ASDSF convergence + numIterations
    const startMs = Date.now();

    const histories: History[] = new Array(K).fill(initialHistory);
    const samples: History[][] = Array.from({ length: K }, () => []);
    const llThinned: Real[][] = Array.from({ length: K }, () => []);
    const accCounts: AcceptanceCounts[] = Array.from({ length: K }, emptyAcceptanceCounts);
    const finalMW: (Map<MoveType, number> | undefined)[] = new Array(K).fill(undefined);
    let lengthCapRejections = 0;

    let totalIter = 0;
    let asdsf = NaN;
    const asdsfHistory: Real[] = [];
    let converged = false;
    let stoppedReason: 'asdsf' | 'wallClock' | 'iterations' | undefined;

    while (totalIter < maxIter) {
        const block = Math.min(blockIters, maxIter - totalIter);
        const remainingSec = Math.max(1, (maxWallMs - (Date.now() - startMs)) / 1000);
        for (let k = 0; k < K; k++) {
            // Per-chain, per-block config: independent seed per ladder position +
            // block; NO single-chain auto-stop (the orchestrator owns stopping).
            const blockConfig: MCMCConfig = {
                ...config,
                seed: config.seed + k * 1_000_003 + totalIter * 31,
                numIterations: block,
                burnIn: 0,
                targetESS: undefined,
                essMetric: undefined,
                essCheckIntervalSamples: undefined,
                onDiagnostic: undefined,
                // The kernel owns no wall clock; fold the remaining global budget into the
                // block's `shouldStop` (AND-combined with any caller cancel).  The outer loop
                // below still owns the authoritative global-cap break.
                shouldStop: combineShouldStop(config.shouldStop, wallClockShouldStop(remainingSec)),
            };
            const r = await runMCMC(histories[k], blockConfig);
            histories[k] = r.finalHistory;
            for (const h of r.sampledHistories) samples[k].push(h);
            for (const v of r.logLikelihoodThinned) llThinned[k].push(v);
            mergeAcceptanceCounts(accCounts[k], r.acceptanceCounts);
            lengthCapRejections += r.lengthCapRejections;
            if (r.finalMoveWeights) finalMW[k] = r.finalMoveWeights;
        }
        totalIter += block;

        // ASDSF on each chain's post-burn-in topology samples.
        const post = samples.map(s => s.slice(Math.floor(burnFrac * s.length)));
        const minLen = Math.min(...post.map(p => p.length));
        if (minLen >= minPost) {
            asdsf = averageStdDevSplitFrequencies(post);
            asdsfHistory.push(asdsf);
            const samplesPerChain = post.map(p => p.length);
            if (config.onAsdsf) {
                config.onAsdsf({ iter: totalIter, asdsf, samplesPerChain, converged: asdsf < threshold });
            }
            if (asdsf < threshold) { converged = true; stoppedReason = 'asdsf'; break; }
        }

        if (Date.now() - startMs >= maxWallMs) { stoppedReason = 'wallClock'; break; }
    }
    if (stoppedReason === undefined) stoppedReason = 'iterations';

    // Pool post-burn-in samples + lls across chains (parallel slices).
    const burnPer = samples.map(s => Math.floor(burnFrac * s.length));
    const pooledSamples: History[] = [];
    const pooledLL: Real[] = [];
    const postBurnInPerChain: Integer[] = [];
    for (let k = 0; k < K; k++) {
        const cut = burnPer[k];
        postBurnInPerChain.push(samples[k].length - cut);
        for (let i = cut; i < samples[k].length; i++) pooledSamples.push(samples[k][i]);
        for (let i = cut; i < llThinned[k].length; i++) pooledLL.push(llThinned[k][i]);
    }

    const summed = emptyAcceptanceCounts();
    for (const a of accCounts) mergeAcceptanceCounts(summed, a);

    const moveKeys = Object.keys(summed) as MoveType[];
    const primary: MCMCResult = {
        finalHistory: histories[0],
        finalExtra: new Map(),   // #160: multichain summary carries no single sampled-extra
        finalRngState: checkpointMTRNG(0).saveState(),   // aggregate summary — no single RNG stream to resume
        finalMoveState: {},                              // aggregate summary — no single move-state to resume
        iterations: histories.length ? maxIter : 0,      // aggregate: the per-chain iteration count
        acceptanceCounts: summed,
        termOpAcceptanceCounts: new Map(),
        logHRs: [],
        logLikelihoods: pooledLL,
        logPriors: [],
        sampledHistories: pooledSamples,
        logLikelihoodThinned: pooledLL,
        logPriorThinned: [],
        burnInRecords: 0,
        lengthCapRejections,
        // `primary` is the kernel-shaped `MCMCResult`, whose `stoppedReason` no longer carries
        // a wall-clock value (the kernel owns no clock).  A wall-clock stop surfaces here as
        // `'cancelled'`; the multi-chain-level `wallClock` reason stays on `MultiChainMCMCResult.stoppedReason`.
        stoppedReason: stoppedReason === 'wallClock' ? 'cancelled' : stoppedReason,
        finalMoveWeights: finalMW[0],
        trace: {
            logLikelihood: pooledLL,
            acceptanceRates: new Map(moveKeys.map(key => [key, summed[key]])),
            errorCounts: new Map(moveKeys.map(key => [key, 0])),
            wallClockByMoveType: new Map(),
            sampledHistories: pooledSamples,
            treeDistance: [],
            alignmentDistance: [],
            totalSeqLength: [],
            maxSeqLength: [],
            wallClockMs: pooledLL.map(() => 0),
            burnInRecords: 0,
            lengthCapRejections,
        },
    };

    return {
        primary,
        asdsf,
        asdsfHistory,
        converged,
        stoppedReason,
        numChains: K,
        iterationsPerChain: totalIter,
        finalHistories: histories,
        postBurnInPerChain,
    };
}
