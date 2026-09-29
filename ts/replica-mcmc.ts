/**
 * Async replica-tempered MCMC ("MC³"; parallel tempering) — Phase 4
 * stage 5j.  Mirrors `runReplicaMCMC` (replica-mcmc.ts) but each
 * per-chain block uses `runMCMC` so WGSL/GPU dispatches land
 * between iterations.
 *
 * Differences from sync runReplicaMCMC, by design:
 *   - The accumulated per-chain "trace" is the streamlined
 *     `MCMCResult` shape (logLikelihoodThinned, sampledHistories,
 *     logPriorThinned, acceptanceCounts, length-cap & wall-clock
 *     fields).  Distance fields (treeDistance, alignmentDistance,
 *     ...) are NOT computed in the async path — they live in the
 *     sync `MCMCTrace` because `referenceHistory` plumbing is sync-
 *     only.  When you need those, run the sync orchestrator.
 *   - Move kernels are the seven that `runMCMC` supports
 *     (AS/PGA/PG/NNIAlign/NNI/TS/BS).  NNI/NNIA, prior terms, length
 *     caps, snapshot/resume etc. are all forwarded.
 */
// Type-only import — erased at compile time, so this runner carries NO static
// dependency on `fs` (checkpoint-store.ts is the `fs`-touching Node adapter).
// The concrete `fsCheckpointStore` is obtained via the guarded lazy `require`
// in `fsCheckpointStoreLazy` below, keeping the module importable from a
// browser / Web-Worker bundle.
import type { CheckpointStore } from './checkpoint-store-memory';
import { Integer, Real , Util } from './mathutil';
import { History } from './history';
import { TKF92Params, tkf92ParamsFromState } from './tkf';
import { StateSlot, ChainState, emptyExtraState, serializeExtra, deserializeExtra } from './priors';
import { makeTargetLogLikelihoodComponents } from './mcmc';
import type { PluggableFinalTarget } from './mcmc';
import { GpuPolicy } from './gpu-policy';
import {
    runMCMC, MCMCConfig, MCMCResult, MoveType, buildTargetConfig,
} from './mcmc-runner';
import { seededRNG, withCallCount } from './rng';
import { wallClockShouldStop } from './run-controls';
import { Alphabet } from './sequence';
import { historyToCigarTree, cigarTreeToHistory } from './cigartree';
import { traceStopESS, ESSMetric } from './diagnostics';
import { LogTargetTermSpec } from './term-codec';

export interface ReplicaMCMCAsyncConfig {
    seed: number;
    numIterations: Integer;
    params: TKF92Params;
    moveWeights: MCMCConfig['moveWeights'];
    /** Class×move product-weight class-effort levers (`C_class`), forwarded to every rung.
     *  See {@link MCMCConfig.classWeights}.  Omitted ⇒ every `C_class = 1` ⇒ effective ≡ moveWeights. */
    classWeights?: MCMCConfig['classWeights'];
    subtreeExpansionProb: number;
    bandWidth: Integer;
    thinning?: Integer;
    burnIn?: Integer;
    logScaleBound?: number;
    /** Task #37 — Mode-2 (time-tree) warm-start pre-seed.  A PARTIAL `extra`
     *  (the tree-state slots `tree.nodeTimes` / `tree.clockRates` / `tree.root`)
     *  derived once by the CLI from the warm-start tree.  Each rung's FIRST block
     *  starts from an INDEPENDENT deep clone of this map (no aliasing between
     *  rungs — a move on one rung's node ages must never touch another's), folded
     *  with the terms' `sampleInitial` param slots by the runner's partial-resume
     *  path (`runMCMC`'s `resumeExtra` seam).  Without it every Mode-2 tree-prior
     *  term throws "requires Mode 2 (tree.nodeTimes)" because `sampleInitial` seeds
     *  only PARAM slots.  Ignored when `resumeChainExtras` is supplied (a genuine
     *  snapshot resume already carries each rung's full state).  Works on BOTH rung
     *  paths: serial seeds each rung's `chainExtras` with an independent deep clone;
     *  parallel (`rungConcurrency > 1`) serializes it ONCE into every worker
     *  (`initialExtra` → the pool → `initialExtraSnap`, structuredCloned per worker),
     *  so the Mode-2 tree state reaches the worker's block-0 `resumeExtra`.  (The
     *  non-structured Mode-2 tree priors carry across via term-codec specs; the
     *  STRUCTURED priors — BDMM/MASCO/SEIR-PhyDyn — stay serial pending leaf-annotation
     *  transport.) */
    initialExtra?: Map<string, StateSlot>;
    priorTerms?: MCMCConfig['priorTerms'];
    /** Phase 1 (doc/archive/worker-term-serialization.md): plain-data specs for the
     *  `priorTerms`, parallel to that array.  REQUIRED to run priorTerms on the
     *  concurrent path (`rungConcurrency > 1`) — the live terms are function-valued
     *  and cannot cross the worker boundary, so each worker rebuilds them from these
     *  specs via `buildTerm`.  The serial path ignores them (it uses the live
     *  `priorTerms`).  Build them from the SAME source as `priorTerms` (ideally
     *  `priorTerms = specs.map(buildTerm)`) so the two never drift. */
    priorTermSpecs?: LogTargetTermSpec[];
    /** #145B/#147 — pluggable final-target likelihood.  Forwarded to every rung
     *  (each rung's `runMCMC` folds it into its term list) AND consulted by the
     *  swap criterion, so the untempered swap energies are evaluated against the
     *  SAME distribution the rungs sample (substitution-only or substitution+indel
     *  per the target).  SERIAL path only (`rungConcurrency ≤ 1`): the worker pool
     *  transports state by cigar encoding and cannot carry a function-valued
     *  target across the boundary — `rungConcurrency > 1` with a `finalTarget`
     *  throws, exactly like `priorTerms`.  Absent ⇒ base TKF92 swap, unchanged. */
    finalTarget?: PluggableFinalTarget;
    maxInternalSeqLenRatio?: number;
    maxSeqLength?: number;
    /** Hard cap on every branch length.  Forwarded to each rung.  See
     *  `MCMCConfig.maxBranchLength` for the prior framing.  Default
     *  Infinity. */
    maxBranchLength?: number;
    maxWallClockSeconds?: number;
    /** #174: SMIDE Forward memory budget, forwarded to each chain. See
     *  `MCMCConfig.forwardMemoryBudget`. */
    forwardMemoryBudget?: number;
    /** Program-wide GPU policy for every rung (swarm workloads typically pin the
     *  Forward to CPU via `'felsenstein'`/`'neither'`).  Forwarded to each rung's
     *  `runMCMC`.  See `MCMCConfig.gpuPolicy`. */
    gpuPolicy?: GpuPolicy;
    /** #21: number of ladder rungs to run concurrently between swap attempts.
     *  `1` (default) = the historical SERIAL path, byte-for-byte unchanged.
     *  `> 1` fans the rungs across persistent `worker_threads` (model (b):
     *  each worker owns one chain's state, a swap exchanges only the
     *  position LABEL — temperature + seed-key + reporting index — so the
     *  result is bit-identical to serial; see
     *  `doc/archive/replica-ladder-parallelization.md`).  Use ONLY when FEW
     *  replicates run on a MANY-core box (a single deep-ladder inference);
     *  the SBC swarm keeps this at 1 (replicate-level parallelism already
     *  saturates the cores).  Each worker forces CPU forward (N rungs can't
     *  share one GPU).  Requires running under the tsx loader (the campaign
     *  does); `priorTerms` / `proposeEnvCoords` (function-valued config) are
     *  not yet supported across the worker boundary and throw if set with
     *  `rungConcurrency > 1`. */
    rungConcurrency?: Integer;
    proposeEnvCoords?: MCMCConfig['proposeEnvCoords'];
    logEnvCoordsProposalProb?: MCMCConfig['logEnvCoordsProposalProb'];
    /** Prune-regraft / slide / slice move tunables — forwarded VERBATIM to every
     *  rung's `runMCMC`.  Previously absent, so the ladder rungs silently ran with
     *  the runner defaults (uniform attachment, etc.) regardless of the caller's
     *  intent — the likelihood-weighted attachment (\secref{attachpolicy}) and the
     *  reattachMtm pendant resample were DORMANT in a tempered run.  Temperature-
     *  independent (the swap criterion uses only untempered likelihood components),
     *  so forwarding them does not affect swap correctness. */
    reattachAttach?: MCMCConfig['reattachAttach'];
    reattachAttachBeta?: MCMCConfig['reattachAttachBeta'];
    reattachRealign?: MCMCConfig['reattachRealign'];
    /** F2.10 minimal-envelope features (default-ON at the move boundary), forwarded per rung. */
    realignOnlyWhenNecessary?: MCMCConfig['realignOnlyWhenNecessary'];
    minimalRealignEnvelope?: MCMCConfig['minimalRealignEnvelope'];
    pendantTries?: MCMCConfig['pendantTries'];
    pendantSigma?: MCMCConfig['pendantSigma'];
    slideReach?: MCMCConfig['slideReach'];
    slideDecay?: MCMCConfig['slideDecay'];
    sliceWidth?: MCMCConfig['sliceWidth'];
    sliceSteps?: MCMCConfig['sliceSteps'];
    /** Temperature ladder.  Same union form as sync ReplicaMCMCConfig:
     *  either a single `Real[]` (legacy: same T for sub + indel) or
     *  `{ sub, indel }` separable form.  Both arrays start with 1. */
    temperatures: Real[] | { sub: Real[]; indel: Real[] };
    /** F2.5b DP-7 — the THIRD (coupling) tempering axis (`\secref{tkfdp-tempering}`),
     *  governing the cap-2 TKF-DP coupling factor f_coup = Σ Δ_coup (the data-driven
     *  coupling excess alone; Amendment 3 leaves the CRP partition prior untempered).
     *  Geometric in log temperature: rung `c` gets `T_coup = 2^{sCoup·c}` (0-based
     *  `c`, so the cold rung c=0 is always T_coup = 1).  `sCoup = 0` (the DEFAULT)
     *  DISABLES the axis (T_coup = 1 on every rung — the two-axis swap criterion,
     *  bit-identical to pre-DP-7).  Enable only for a chain carrying the
     *  `columnCRPCap2Prior` term whose pairing structure is mode-trapped under a
     *  (T_sub, T_indel)-only ladder; the spec's recipe is `sCoup ∈ [0.5, 1.0]`
     *  with N ≥ 4 rungs.  `ladderCoup` overrides the geometric form with an
     *  explicit per-rung `T_coup[]` (length = N, first entry 1); mirrors the
     *  `Real[]` `temperatures` form for the sub/indel axes. */
    sCoup?: Real;
    /** F2.5b DP-7 — explicit per-rung coupling temperatures (length = N, [0] = 1),
     *  overriding the geometric `sCoup` form.  Mirrors a `Real[]` `temperatures`. */
    ladderCoup?: number[];
    /** Iterations between swap attempts.  Should divide `numIterations`. */
    swapInterval: Integer;
    /** #175 — hands-free ESS auto-stop on the COLD (T=1) chain.  When set, the
     *  runner checks the cold rung's accumulated thinned trace after each swap
     *  block and stops once the post-burn-in ESS (per `essMetric`) reaches this
     *  target, still upper-bounded by `numIterations` / `maxWallClockSeconds`.
     *  DB-NEUTRAL: a stopping rule on the cold rung, whose target is always T=1,
     *  so the posterior samples are unaffected (the cold-chain diminishing-
     *  adaptation argument that licenses adaptLadder/adaptMoveWeights applies — the
     *  stop reads the trace, it does not steer it).  Works on BOTH the serial and
     *  parallel-rung paths (the cold chain's thinned logL + histories are
     *  accumulated on both).  Absent ⇒ run the full budget (legacy). */
    targetESS?: number;
    /** Which cold-chain trace the `targetESS` stop tracks (default 'logL').  For
     *  MSA-consensus work pass 'alignment' (alignment-trace ESS of the cold rung's
     *  histories — the signal that saturates the consensus). */
    essMetric?: ESSMetric;
    /** Minimum cold-chain thinned samples before the first ESS check (default 50). */
    essMinSamples?: Integer;
    /** Re-check the cold-chain ESS at most once per this many NEW cold thinned
     *  samples (default 50) — bounds the cost of the alignment/topology trace-ESS
     *  estimate on long runs (the check is otherwise once per swap block). */
    essCheckIntervalSamples?: Integer;
    /** Optional live cold-chain ESS diagnostic callback (mirrors the single-chain
     *  runner's `onDiagnostic`); fired at each ESS check with the cold rung's
     *  current ESS estimates. */
    onColdEss?: (info: {
        iter: number; samples: number; postBurnIn: number; burnIn: number;
        essLL: number; essAlignment: number; essTopology: number;
        essMetric: ESSMetric; rHatLL: number;
    }) => void;
    /** #76 — MODERATE indel tempering.  When a model-wide `Real[]` ladder is
     *  used (T_sub = T_indel = T), set `T_indel = 1 + (T − 1)·indelTemperFraction`
     *  so the indel/length likelihood is tempered LESS than substitution.  This
     *  prevents the hot-rung length runaway (full model-wide indel tempering
     *  makes insertions cheap → the kernel proposes runaway-length sequences
     *  whose O(L²) DP is scored before the length cap reverts them).  Default 1
     *  (full model-wide, legacy).  ~0.3 is a good moderate value; the cold rung
     *  (T=1) is unaffected so the posterior is unchanged.  Applies to the initial
     *  ladder AND every adaptive-ladder re-space. */
    indelTemperFraction?: Real;
    /** Adaptive ladder: periodically re-space the INTERIOR temperatures during the
     *  run to equalise adjacent-pair swap acceptance (endpoints T_0=1 and T_{N-1}
     *  stay fixed).  Valid because the cold chain's target is ALWAYS T=1 — its
     *  samples stay correct while only the auxiliary spacing changes; a decaying
     *  gain settles the ladder.  Serial path (rungConcurrency≤1) + single `Real[]`
     *  ladder only; needs N≥3 (an interior to move). */
    adaptLadder?: boolean;
    /** Swap blocks between ladder adaptations (default 5). */
    ladderAdaptInterval?: Integer;
    /** Adaptation gain κ₀ (default 0.5); decays as κ₀/(1 + 0.1·adaptCount). */
    ladderAdaptGain?: Real;
    /** 0a — floor on the (decaying) ladder-adaptation gain (default 0 = pure
     *  decay, original behaviour).  When > 0 the gain never decays below this, so
     *  the ladder keeps re-spacing toward the EQUILIBRIUM adjacent-swap rate
     *  instead of freezing at the burn-in spacing.  Safe because the cold (T=1)
     *  target never changes — the cold-chain samples stay valid; the interior
     *  re-spacing naturally migrates rungs toward the cold end if that is where
     *  swaps are collapsing.  Fixes the equilibrium swap-collapse seen at long
     *  budgets (24-44% during burn-in → ~1-14% at equilibrium, 6-rung 12-leaf);
     *  see doc/findings/replica-exchange-mixing-2026-06-15.md. */
    ladderAdaptGainFloor?: Real;
    /** #71 — auto-adjusting kernel (move-mix) weights, PER RUNG.  Each rung
     *  adapts its OWN move weights toward its highest-ESJD moves (the optimal
     *  mix is temperature-dependent — hot rungs favour big topology jumps);
     *  the weights stay with the ladder POSITION, not the swapped state.  The
     *  cold (T=1) rung — the posterior trace — adapts validly by the same
     *  diminishing-adaptation argument as the single-chain runner; the swap
     *  acceptance depends only on untempered likelihood components, so move-mix
     *  adaptation never affects swap correctness.  Implemented by running each
     *  per-swap block with `adaptMoveWeights` and a block-length interval (one
     *  re-tune per block) and carrying each rung's weights + adapt-count
     *  forward (so the gain keeps decaying).  Serial path only (rungConcurrency
     *  ≤ 1), like `adaptLadder`. */
    adaptMoveWeights?: boolean;
    /** #71 — initial gain for the per-rung move-weight adaptation (see
     *  `MCMCConfig.moveWeightAdaptGain`).  Default 0.4. */
    moveWeightAdaptGain?: Real;
    /** Periodic snapshot path (cigartree-encoded per-chain state). */
    snapshotPath?: string;
    snapshotInterval?: Integer;
    /** Pluggable checkpoint sink (web-readiness §2-D/§3).  When supplied, the
     *  periodic snapshot goes through this store instead of the `fs` default;
     *  when absent and a `snapshotPath` is set, the runner falls back to the
     *  Node `fsCheckpointStore(snapshotPath)` (byte-identical to before).  See
     *  `ts/checkpoint-store.ts`. */
    checkpointStore?: CheckpointStore;
    alphabet?: Alphabet;
    /** Resume offsets (set internally by `resumeReplicaMCMC`). */
    resumeIter?: Integer;
    resumeSwapRngCallCount?: number;
    resumeChainHistories?: History[];
    /** Phase 3: per-chain sampled `extra` to resume (parallel to
     *  `resumeChainHistories`); `undefined` entries draw fresh via `sampleInitial`. */
    resumeChainExtras?: (Map<string, StateSlot> | undefined)[];
    resumeAccumulatedResults?: AccumulatedAsyncResult[];
    resumeSwapStats?: ReplicaSwapStats[];
}

/** Per-chain accumulator across swap-block boundaries.  Each chain has
 *  one of these; trace fields are pushed at the end of every block. */
export interface AccumulatedAsyncResult {
    acceptanceCounts: MCMCResult['acceptanceCounts'];
    logHRs: Real[];
    logLikelihoods: Real[];
    logPriors: Real[];
    sampledHistories: History[];
    logLikelihoodThinned: Real[];
    logPriorThinned: Real[];
    lengthCapRejections: Integer;
    wallClockHit: boolean;
    /** Per-term-operator acceptance, keyed `${termName}.${opName}` (e.g.
     *  `gtr.freqBlockGibbs`, `indel-rates.kappaSlide`).  Accumulated across blocks
     *  from each rung's `MCMCResult.termOpAcceptanceCounts`, so the cold rung's
     *  parameter-resampling move acceptance is reportable on the replica path (the
     *  aggregate `acceptanceCounts.termOperator` only carries the lumped total).
     *  Empty when no term operators ran (the parallel-rung path has none). */
    termOpAcceptanceCounts: Map<string, { accepted: number; proposed: number }>;
}

export interface ReplicaSwapStats {
    /** Index of the lower (colder) chain in the swap pair. */
    i: number;
    accepted: number;
    proposed: number;
}

export interface ReplicaMCMCAsyncResult {
    /** Trace from the T=1 chain. */
    coldResult: AccumulatedAsyncResult;
    /** Sync-API-compatible trace view of the cold (T=1) chain (a projection of
     *  `coldResult`): per-iter log-likelihoods, thinned sampled histories, and a
     *  per-move acceptance Map. */
    coldTrace: {
        logLikelihood: Real[];
        sampledHistories: History[];
        acceptanceRates: Map<string, { accepted: number; proposed: number }>;
    };
    /** All N chains' accumulated traces. */
    allResults: AccumulatedAsyncResult[];
    /** Final history per chain. */
    finalHistories: History[];
    /** #160: final sampled `extra` (term/owned-state slots) per chain, parallel to
     *  `finalHistories` — the cold (T=1) rung is index 0.  `undefined` per rung when
     *  the chain had no sampled state.  Lets callers read the posterior param /
     *  owned-state draw and (future) resume per-rung sampled state. */
    finalChainExtras: (Map<string, StateSlot> | undefined)[];
    config: ReplicaMCMCAsyncConfig;
    elapsedMs: Real;
    /** Swap acceptance counts per adjacent pair. */
    swapStats: ReplicaSwapStats[];
    /** The temperature ladder after adaptation (equals the input ladder when
     *  `adaptLadder` is off). */
    finalTemperatures: Real[];
    /** Per-adjacent-pair swap acceptance over the FINAL adaptation window — the
     *  converged-ladder regime, a fairer quality signal than the cumulative rate
     *  (which is diluted by the early, un-adapted ladder).  Empty if adaptLadder off. */
    recentSwapRates: Real[];
    /** #71 — the cold (T=1) rung's final adapted move-mix weights (keyed by
     *  built-in MoveType, active moves only).  Present iff `adaptMoveWeights`
     *  was on; the cold rung is what the posterior trace samples, so this is
     *  the mix to report / reuse.  `undefined` when auto-weighting was off. */
    finalMoveWeights?: Map<MoveType, number>;
    /** #175 — true iff the run stopped early because the cold (T=1) chain reached
     *  `config.targetESS` (vs exhausting `numIterations` or hitting the wall-clock
     *  cap).  `false`/absent when `targetESS` was unset or never reached. */
    coldEssStopped?: boolean;
}

interface ReplicaMCMCAsyncSnapshot {
    iter: number;
    chainHistoriesCigar: Record<string, unknown>[];
    /** Phase 3 (doc/archive/worker-term-serialization.md): per-chain serialized
     *  sampled `extra` (param slots), parallel to `chainHistoriesCigar`; `null`
     *  when that chain carries no sampled state.  Absent in pre-Phase-3 snapshots
     *  (resume then re-draws via `sampleInitial`, the old behaviour). */
    chainExtrasSnap?: (Record<string, { kind: string; value: unknown }> | null)[];
    accumulatedResults: {
        acceptanceCounts: MCMCResult['acceptanceCounts'];
        logHRs: Real[];
        logLikelihoods: Real[];
        logPriors: Real[];
        sampledHistoriesCigar: Record<string, unknown>[];
        logLikelihoodThinned: Real[];
        logPriorThinned: Real[];
        lengthCapRejections: Integer;
        wallClockHit: boolean;
    }[];
    swapStats: ReplicaSwapStats[];
    swapRngCallCount: number;
    alphabet: Alphabet;
    timestampMs: number;
}

function makeEmptyAccumulated(): AccumulatedAsyncResult {
    return {
        acceptanceCounts: {
            alignSubtree: { accepted: 0, proposed: 0 },
            alignBranch: { accepted: 0, proposed: 0 },
            alignNode: { accepted: 0, proposed: 0 },
            alignBranchFull: { accepted: 0, proposed: 0 },
            alignNodeFull: { accepted: 0, proposed: 0 },
            pruneGraftAlign: { accepted: 0, proposed: 0 },
            pruneGraft: { accepted: 0, proposed: 0 },
            nniAlign: { accepted: 0, proposed: 0 },
            nni: { accepted: 0, proposed: 0 },
            treeScale: { accepted: 0, proposed: 0 },
            branchSlide: { accepted: 0, proposed: 0 },
            sliceBranch: { accepted: 0, proposed: 0 },
            slideNode: { accepted: 0, proposed: 0 },
            slideNodeAlign: { accepted: 0, proposed: 0 },
            reattachMtm: { accepted: 0, proposed: 0 },
            batchReattach: { accepted: 0, proposed: 0 },
            timeValidSlideMtm: { accepted: 0, proposed: 0 },
            timeValidSlide: { accepted: 0, proposed: 0 },
            tkfdpTopology: { accepted: 0, proposed: 0 },
            termOperator: { accepted: 0, proposed: 0 },
        },
        logHRs: [],
        logLikelihoods: [],
        logPriors: [],
        sampledHistories: [],
        logLikelihoodThinned: [],
        logPriorThinned: [],
        lengthCapRejections: 0,
        wallClockHit: false,
        termOpAcceptanceCounts: new Map(),
    };
}

function appendAcceptance(
    dst: MCMCResult['acceptanceCounts'],
    src: MCMCResult['acceptanceCounts'],
): void {
    for (const k of Object.keys(dst) as Array<keyof typeof dst>) {
        dst[k].accepted += src[k].accepted;
        dst[k].proposed += src[k].proposed;
    }
}

/** The subset of `MCMCResult` that `appendResult` consumes.  Both a full
 *  `MCMCResult` (serial path) and the pool's decoded block result (parallel
 *  path) satisfy this, so one accumulator serves both. */
export type AppendableResult = Pick<MCMCResult,
    'acceptanceCounts' | 'logHRs' | 'logLikelihoods' | 'logPriors'
    | 'sampledHistories' | 'logLikelihoodThinned' | 'logPriorThinned'
    | 'lengthCapRejections' | 'termOpAcceptanceCounts'>;

function appendResult(dst: AccumulatedAsyncResult, src: AppendableResult): void {
    appendAcceptance(dst.acceptanceCounts, src.acceptanceCounts);
    dst.logHRs.push(...src.logHRs);
    dst.logLikelihoods.push(...src.logLikelihoods);
    dst.logPriors.push(...src.logPriors);
    dst.sampledHistories.push(...src.sampledHistories);
    dst.logLikelihoodThinned.push(...src.logLikelihoodThinned);
    dst.logPriorThinned.push(...src.logPriorThinned);
    dst.lengthCapRejections += src.lengthCapRejections;
    // `wallClockHit` is NOT merged from the rung results: the kernel no longer reports one
    // (it owns no clock).  The global wall-clock cap is enforced by the outer swap loop's
    // own elapsed check, which sets `accumulated[*].wallClockHit` directly (see below).
    // Merge per-term-operator counts (the parameter-resampling move acceptance).
    if (src.termOpAcceptanceCounts) {
        for (const [k, st] of src.termOpAcceptanceCounts) {
            const cur = dst.termOpAcceptanceCounts.get(k) ?? { accepted: 0, proposed: 0 };
            cur.accepted += st.accepted; cur.proposed += st.proposed;
            dst.termOpAcceptanceCounts.set(k, cur);
        }
    }
}

function resolveTemperatures(t: Real[] | { sub: Real[]; indel: Real[] }): { sub: Real[]; indel: Real[] } {
    if (Array.isArray(t)) return { sub: [...t], indel: [...t] };
    return { sub: [...t.sub], indel: [...t.indel] };
}

/**
 * Node-only default checkpoint store, obtained via a guarded lazy `require`
 * (the same pattern as `ts/wasm/wasm-loader.ts`).  This runner never statically
 * imports `fs` or `ts/checkpoint-store.ts`, so its import closure stays free of
 * node builtins.  Reached only on Node, and only when a caller configured a
 * `snapshotPath` without supplying an explicit `checkpointStore`.
 */
function fsCheckpointStoreLazy(path: string): CheckpointStore {
    // eslint-disable-next-line @typescript-eslint/no-var-requires, @typescript-eslint/no-require-imports
    const { fsCheckpointStore } = require('./checkpoint-store') as typeof import('./checkpoint-store');
    return fsCheckpointStore(path);
}

function writeReplicaSnapshotAsync(
    store: CheckpointStore,
    iter: number,
    chainHistories: History[],
    chainExtras: (Map<string, StateSlot> | undefined)[],
    accumulated: AccumulatedAsyncResult[],
    swapStats: ReplicaSwapStats[],
    swapRngCallCount: number,
    alphabet: Alphabet,
): void {
    const snapshot: ReplicaMCMCAsyncSnapshot = {
        iter,
        chainHistoriesCigar: chainHistories.map(h => historyToCigarTree(h, undefined, alphabet)),
        chainExtrasSnap: chainExtras.map(e => (e ? serializeExtra(e) : null)),
        accumulatedResults: accumulated.map(a => ({
            acceptanceCounts: a.acceptanceCounts,
            logHRs: a.logHRs,
            logLikelihoods: a.logLikelihoods,
            logPriors: a.logPriors,
            sampledHistoriesCigar: a.sampledHistories.map(h => historyToCigarTree(h, undefined, alphabet)),
            logLikelihoodThinned: a.logLikelihoodThinned,
            logPriorThinned: a.logPriorThinned,
            lengthCapRejections: a.lengthCapRejections,
            wallClockHit: a.wallClockHit,
        })),
        swapStats: swapStats.map(s => ({ ...s })),
        swapRngCallCount,
        alphabet: [...alphabet],
        timestampMs: Date.now(),
    };
    store.save(snapshot);
}

/** Build the `MCMCConfig` for rung `c`'s inter-swap block.  The seed is
 *  POSITIONAL — `config.seed + c*1_000_003 + totalIterDone*31` — so it depends
 *  only on the ladder position `c` and the block start, never on completion
 *  order.  This is what makes the parallel path bit-identical to serial. */
function buildRungSubConfig(
    config: ReplicaMCMCAsyncConfig,
    Tsub: Real[], Tind: Real[], Tcoup: Real[],
    c: number, totalIterDone: number, block: number,
    /** #71 — per-rung overrides for auto-adjusting move weights.  When
     *  `adaptMoveWeights` is on, the block runs with the rung's CURRENT weights
     *  and adapts once at the block end (interval = block length), seeding the
     *  gain-decay counter with `adaptCount0` so it keeps decaying across blocks. */
    moveWeights: MCMCConfig['moveWeights'] = config.moveWeights,
    adaptMoveWeights = false,
    adaptCount0 = 0,
    /** #160 — resume the rung's sampled `extra` (term/owned-state slots) from the
     *  previous block, so owned/param state PERSISTS across swap blocks (and rides
     *  along on a swap) instead of resetting via `sampleInitial` each block.
     *  `undefined` on the first block ⇒ the rung draws its initial state. */
    resumeExtra?: Map<string, StateSlot>,
): MCMCConfig {
    const chainParams: TKF92Params = {
        ...config.params,
        temperature: undefined,
        temperatureSub: Tsub[c],
        temperatureIndel: Tind[c],
        // DP-7: the coupling axis (1 on every rung when the axis is disabled).
        temperatureCoup: Tcoup[c],
    };
    return {
        seed: config.seed + c * 1_000_003 + totalIterDone * 31,
        numIterations: block,
        params: chainParams,
        moveWeights,
        // Class-effort levers are user-owned + constant across blocks (adaptation
        // only retunes the within-class `m_i` carried in `moveWeights`).
        classWeights: config.classWeights,
        // One re-tune per block (interval = block length); count carried forward.
        adaptMoveWeights,
        moveWeightAdaptInterval: adaptMoveWeights ? block : undefined,
        moveWeightAdaptGain: config.moveWeightAdaptGain,
        moveWeightAdaptCount0: adaptCount0,
        subtreeExpansionProb: config.subtreeExpansionProb,
        bandWidth: config.bandWidth,
        thinning: config.thinning,
        burnIn: 0,  // burn-in applied at the end across accumulated trace
        logScaleBound: config.logScaleBound,
        priorTerms: config.priorTerms,
        resumeExtra,   // #160: per-rung sampled-state continuity across blocks
        // #147: each rung folds the pluggable target into its own term list, so
        // the rung samples π* (substitution-only or sub+indel per the target);
        // the swap criterion uses the matching components (see below).
        finalTarget: config.finalTarget,
        maxInternalSeqLenRatio: config.maxInternalSeqLenRatio,
        maxSeqLength: config.maxSeqLength,
        maxBranchLength: config.maxBranchLength,
        // The kernel owns no wall clock; hand each rung-block a fresh boundary cap (same
        // per-block `?? 1800` budget the old `maxWallClockSeconds` default gave via runMCMC).
        // The GLOBAL cap is the outer swap loop's own elapsed check below.
        shouldStop: wallClockShouldStop(config.maxWallClockSeconds ?? Infinity),  // no default wall cap (Ian 2026-07-12)
        proposeEnvCoords: config.proposeEnvCoords,
        logEnvCoordsProposalProb: config.logEnvCoordsProposalProb,
        forwardMemoryBudget: config.forwardMemoryBudget,
        gpuPolicy: config.gpuPolicy,
        // Prune-regraft / slide / slice tunables (forwarded so the likelihood
        // attachment + reattachMtm/slide/slice moves are configurable per ladder).
        reattachAttach: config.reattachAttach,
        reattachAttachBeta: config.reattachAttachBeta,
        reattachRealign: config.reattachRealign,
        realignOnlyWhenNecessary: config.realignOnlyWhenNecessary,
        minimalRealignEnvelope: config.minimalRealignEnvelope,
        pendantTries: config.pendantTries,
        pendantSigma: config.pendantSigma,
        slideReach: config.slideReach,
        slideDecay: config.slideDecay,
        sliceWidth: config.sliceWidth,
        sliceSteps: config.sliceSteps,
    };
}

/** Run one inter-swap block for all `N` rungs SERIALLY and return their block
 *  results in ladder-position order (index `c` = position `c`): rung `c` starts
 *  from `chainHistories[c]` and runs `runMCMC` with `buildSubConfig(c)`,
 *  one at a time — byte-for-byte identical to the pre-#21 loop.  Each rung block
 *  only reads/writes its own state, so collecting all N then applying is
 *  equivalent to the old update-as-you-go loop.  Parallel execution
 *  (`rungConcurrency > 1`) goes through the worker pool instead (see
 *  `runReplicaMCMC`). */
async function runRungBlocks(
    N: number,
    _rungConcurrency: number,
    chainHistories: History[],
    buildSubConfig: (c: number) => MCMCConfig,
): Promise<MCMCResult[]> {
    const results: MCMCResult[] = new Array(N);
    for (let c = 0; c < N; c++) {
        results[c] = await runMCMC(chainHistories[c], buildSubConfig(c));
    }
    return results;
}

/** Task #37 — carry a rung's `finalExtra` to the next swap block WITHOUT the stale
 *  Mode-1 branch-length mirror.  In Mode-2 (time-tree) the ENABLED alignment moves
 *  (alignSubtree/alignBranch/alignNode) write `tree.branchLengths` via the runner's
 *  `withBranchLengthSlot` mirror — harmless within ONE chain (branch lengths are
 *  DERIVED from `tree.nodeTimes`×`tree.clockRates`, the mirror is never read, and the
 *  mode is validated only ONCE at chain start).  But the replica runner RE-enters
 *  `runMCMC` per block on the carried extra, and `validateTreeStateMode` rejects an
 *  extra that has BOTH the Mode-1 mirror AND the Mode-2 slots.  So when the Mode-2
 *  slots are present, drop the mirror before carrying (returns a fresh map iff it
 *  needs to change ⇒ Mode-1 runs are untouched / not copied). */
function stripStaleBranchLengthMirror(
    extra: Map<string, StateSlot> | undefined,
): Map<string, StateSlot> | undefined {
    if (extra === undefined) return undefined;
    if (extra.has('tree.nodeTimes') && extra.has('tree.branchLengths')) {
        const out = new Map(extra);
        out.delete('tree.branchLengths');
        return out;
    }
    return extra;
}

export async function runReplicaMCMC(
    initialHistory: History,
    config: ReplicaMCMCAsyncConfig,
): Promise<ReplicaMCMCAsyncResult> {
    const { sub: Tsub, indel: Tind } = resolveTemperatures(config.temperatures);
    if (Tsub.length !== Tind.length) {
        throw new Error(`runReplicaMCMC: temperatures.sub and .indel must have equal length`);
    }
    // #76 — moderate indel tempering: dampen the indel ladder relative to sub
    // (only meaningful for a model-wide Real[] ladder, where Tind == Tsub here).
    const indelTemperFraction = config.indelTemperFraction ?? 1;
    const dampIndel = (Tsub_i: Real) => 1 + (Tsub_i - 1) * indelTemperFraction;
    if (Array.isArray(config.temperatures) && indelTemperFraction !== 1) {
        for (let i = 0; i < Tind.length; i++) Tind[i] = dampIndel(Tsub[i]);
    }
    const N = Tsub.length;
    if (N < 1) throw new Error('runReplicaMCMC: temperatures must be non-empty');
    // F2.5b DP-7: resolve the coupling-axis ladder.  `ladderCoup` (explicit) wins;
    // else geometric `T_coup = 2^{sCoup·c}` (0-based c, so cold rung = 1); `sCoup`
    // unset / 0 ⇒ all-1 (axis disabled, two-axis swap, bit-identical to pre-DP-7).
    let Tcoup: Real[];
    if (config.ladderCoup !== undefined) {
        if (config.ladderCoup.length !== N) {
            throw new Error(`runReplicaMCMC: ladderCoup length ${config.ladderCoup.length} must equal the ladder size ${N}`);
        }
        Tcoup = [...config.ladderCoup];
    } else {
        const sCoup = config.sCoup ?? 0;
        Tcoup = Array.from({ length: N }, (_unused, c) => 2 ** (sCoup * c));
    }
    if (Tsub[0] !== 1 || Tind[0] !== 1 || Tcoup[0] !== 1) {
        throw new Error(`runReplicaMCMC: cold chain must have T_sub = T_indel = T_coup = 1`);
    }
    if (config.swapInterval <= 0) {
        throw new Error(`runReplicaMCMC: swapInterval must be positive`);
    }
    // #145B/#147: a pluggable final-target (via `config.finalTarget`, or a prior
    // term carrying `likelihoodFactorOverrides`) is now supported on the SERIAL
    // path — the swap criterion below evaluates its untempered components against
    // the SAME target the rungs sample (`makeTargetLogLikelihoodComponents` with
    // the shared `buildTargetConfig`), so hot and cold rungs target the same
    // distribution.  The PARALLEL path (rungConcurrency > 1) cannot carry a
    // function-valued target across the worker boundary and is rejected below.
    // A snapshot is written when EITHER a `snapshotPath` OR an injected
    // `checkpointStore` is configured (the store is the browser/Web-Worker seam).
    if (config.snapshotPath !== undefined || config.checkpointStore !== undefined) {
        if (!config.alphabet) {
            throw new Error('runReplicaMCMC: snapshotPath / checkpointStore requires alphabet');
        }
        if (!config.snapshotInterval || config.snapshotInterval <= 0) {
            throw new Error('runReplicaMCMC: snapshotPath / checkpointStore requires snapshotInterval > 0');
        }
    }

    const swapRngBase = seededRNG(config.seed + 0x99999);
    const swapRng = withCallCount(swapRngBase);
    if (config.resumeSwapRngCallCount && config.resumeSwapRngCallCount > 0) {
        for (let i = 0; i < config.resumeSwapRngCallCount; i++) swapRng();
    }
    const startTime = Date.now();

    const chainHistories: History[] = config.resumeChainHistories
        ? [...config.resumeChainHistories]
        : new Array(N).fill(initialHistory);
    // #160: per-rung sampled `extra` (term/owned-state slots), parallel to
    // chainHistories.  `undefined` ⇒ the rung's next block draws its initial state
    // (first block, or no sampled state).  Swapped alongside histories on accept.
    const chainExtras: (Map<string, StateSlot> | undefined)[] = config.resumeChainExtras
        ? config.resumeChainExtras.map(e => (e ? new Map(e) : undefined))
        // Task #37 — Mode-2 pre-seed: give EACH rung an INDEPENDENT deep clone of the
        // warm-start tree-state so the tree priors resolve Mode 2 from block 0.  The
        // serialize→deserialize round-trip clones the inner `RealMap`/`IntegerArray`
        // slot values (not just the outer Map), so a node-age move on one rung can
        // never alias another's ages.  runMCMC's partial-resume path folds each term's
        // `sampleInitial` PARAM slots on top (present tree slots are never overwritten).
        : config.initialExtra
            ? Array.from({ length: N }, () => deserializeExtra(serializeExtra(config.initialExtra!)))
            : new Array(N).fill(undefined);
    const accumulated: AccumulatedAsyncResult[] = config.resumeAccumulatedResults
        ? config.resumeAccumulatedResults.map(a => ({
            ...a,
            logHRs: [...a.logHRs],
            logLikelihoods: [...a.logLikelihoods],
            logPriors: [...a.logPriors],
            sampledHistories: [...a.sampledHistories],
            logLikelihoodThinned: [...a.logLikelihoodThinned],
            logPriorThinned: [...a.logPriorThinned],
            acceptanceCounts: { ...a.acceptanceCounts },
            termOpAcceptanceCounts: new Map(a.termOpAcceptanceCounts ?? []),
        }))
        : new Array(N).fill(null).map(() => makeEmptyAccumulated());
    const swapStats: ReplicaSwapStats[] = config.resumeSwapStats
        ? config.resumeSwapStats.map(s => ({ ...s }))
        : [];
    if (!config.resumeSwapStats) {
        for (let i = 0; i < N - 1; i++) swapStats.push({ i, accepted: 0, proposed: 0 });
    }

    // Untempered indel + sub likelihood components for the two-term swap
    // acceptance criterion (LaTeX §"Tempered MCMC and replica exchange").
    // Used only on the serial path; the parallel path's workers compute their
    // own untempered components in-worker (the state lives there).
    //
    // #147: built through the SHARED `buildTargetConfig` so these untempered
    // energies are scored against exactly the distribution each rung samples — a
    // pluggable finalTarget (or a prior term carrying likelihood-factor
    // overrides) routes logSub/logIndel through the target's overrides; absent
    // any override the targetConfig is `undefined` ⇒ base TKF92, bit-identical to
    // the old `makeTKFLogLikelihoodComponents` path.  (The parallel path rejects
    // a finalTarget above, so this pluggable form is reached only when serial.)
    const { terms: swapTerms, targetConfig: swapTargetConfig } = buildTargetConfig(config.priorTerms, config.finalTarget);
    // F2.5b DP-7 (`\secref{tkfdp-tempering}`, Amendment 3): the coupling factor
    // f_coup tempered on the swap's third axis is the DATA coupling-excess Σ Δ_coup
    // ALONE (the `'coupling-excess'` likelihood factor, returned as `logCoup` by the
    // components).  The CRP partition prior is UNTEMPERED — Amendment 3 puts it on the
    // `'default'` axis — so it does NOT enter f_coup and cancels from the swap (both
    // rungs score it at T=1).  This helper sums any prior term's `'coup'`-axis
    // `logProbDecomposed` contribution (the swap-side counterpart of the single-chain
    // `sumTermLogProbsTempered` seam); it is identically 0 for TKF-DP and for any
    // ladder with no tempered-prior term, so f_coup = logCoup in practice.  Kept
    // general so a future tempered-prior term is picked up symmetrically here and in
    // the single-chain tempered target.
    const priorTermsCoupAxis = (history: History, extra: Map<string, StateSlot> | undefined): Real => {
        if (swapTerms.length === 0) return 0;
        const state: ChainState = { history, extra: extra ?? emptyExtraState() };
        let s = 0;
        for (const term of swapTerms) {
            if (term.logProbDecomposed) s += term.logProbDecomposed(state).get('coup') ?? 0;
        }
        return s;
    };
    // #160: the swap criterion scores each rung against its ACTUAL sampled state.
    // It is rebuilt per-rung per block from that rung's params (derived from its
    // resumed `extra`) and, when the target overrides a factor, its `extra` bound
    // for the override (`makeRungComponents`) — so an override that OWNS extra
    // state (and param-sampling generally) is scored correctly across the ladder.
    // Replaces the #157 guard (owned-state targets are now supported on serial).
    // Returns the three UNTEMPERED swap factors {logIndel, logSub, fCoup} (DP-7).
    const makeRungComponents = (extra: Map<string, StateSlot> | undefined) => {
        const rp = extra ? tkf92ParamsFromState(extra, config.params) : config.params;
        const cfg = swapTargetConfig ? { ...swapTargetConfig, boundExtra: extra } : undefined;
        const components = makeTargetLogLikelihoodComponents(rp, cfg);
        return async (history: History): Promise<{ logIndel: Real; logSub: Real; fCoup: Real }> => {
            const { logIndel, logSub, logCoup } = await components(history);
            return { logIndel, logSub, fCoup: logCoup + priorTermsCoupAxis(history, extra) };
        };
    };

    // #21: parallel rung execution.  rungConcurrency=1 (default) keeps the
    // serial path untouched.  >1 spawns a persistent worker pool (model (b));
    // see ts/replica-worker-pool.ts and doc/archive/replica-ladder-parallelization.md.
    const rungConcurrency = config.rungConcurrency ?? 1;
    type Pool = import('./replica-worker-pool').ReplicaWorkerPool;
    let pool: Pool | null = null;
    if (rungConcurrency > 1) {
        if (config.resumeIter || config.resumeChainHistories || config.resumeAccumulatedResults) {
            throw new Error(
                'runReplicaMCMC: rungConcurrency > 1 does not support resume yet '
                + '(run with rungConcurrency=1 to resume a snapshot)');
        }
        if (!config.alphabet) {
            throw new Error(
                'runReplicaMCMC: rungConcurrency > 1 requires `alphabet` '
                + '(workers transport state via cigar encoding)');
        }
        // F2.5b DP-7: the coupling axis needs the serial swap criterion (the worker
        // pool computes only {logIndel, logSub} in-worker and cannot evaluate the
        // TKF-DP coupling factor), so reject an enabled coupling ladder here.
        if (Tcoup.some((t) => t !== 1)) {
            throw new Error(
                'runReplicaMCMC: rungConcurrency > 1 does not support the coupling tempering axis '
                + '(sCoup / ladderCoup) — run with rungConcurrency=1');
        }
        // Phase 1 (doc/archive/worker-term-serialization.md): parameter-sampling
        // prior terms ARE supported on the parallel path now — but the live terms
        // are function-valued, so the caller must supply matching plain-data
        // `priorTermSpecs` (the worker rebuilds the terms via `buildTerm`).  Without
        // specs we cannot transport the terms; refuse loudly rather than silently
        // dropping them (which would change the target).
        if (config.priorTerms && config.priorTerms.length > 0
            && !(config.priorTermSpecs && config.priorTermSpecs.length === config.priorTerms.length)) {
            // Require a spec PER live term (length-match), not merely non-empty: a PARTIAL spec list would
            // silently drop the unspecced terms worker-side, changing the target.  A term with no codec spec
            // (e.g. a structured tree prior or a function-valued finalTarget/HD marginal) must keep the whole
            // run on the serial rung path — the CLI enforces this via `specsComplete`; this is the backstop.
            throw new Error(
                'runReplicaMCMC: rungConcurrency > 1 with priorTerms requires a `priorTermSpecs` entry PER '
                + 'term (plain-data specs the worker rebuilds via buildTerm) — supply matching specs for every '
                + 'priorTerm, or run with rungConcurrency=1');
        }
        if (config.finalTarget) {
            throw new Error(
                'runReplicaMCMC: rungConcurrency > 1 does not support a pluggable finalTarget '
                + '(function-valued config cannot cross the worker boundary) — use rungConcurrency=1');
        }
        if (config.proposeEnvCoords || config.logEnvCoordsProposalProb) {
            throw new Error(
                'runReplicaMCMC: rungConcurrency > 1 does not support proposeEnvCoords yet '
                + '(function-valued config cannot cross the worker boundary)');
        }
        // Per-position adaptation (ladder spacing / move-mix) needs the serial
        // path — the worker pool sends one fixed blockConfig and relabels on
        // swap, so per-position state can't ride along.  Throw HERE, before any
        // worker spawns, so the rejection doesn't leak a live pool.
        if (config.adaptLadder) {
            throw new Error('runReplicaMCMC: adaptLadder requires serial rungs (rungConcurrency≤1)');
        }
        if (config.adaptMoveWeights) {
            throw new Error('runReplicaMCMC: adaptMoveWeights requires serial rungs (rungConcurrency≤1)');
        }
        const { createReplicaWorkerPool } = await import('./replica-worker-pool');
        const { serializeTKF92Params } = await import('./tkf-params-codec');
        pool = await createReplicaWorkerPool({
            N, rungConcurrency,
            initialHistory,
            alphabet: config.alphabet,
            baseSeed: config.seed,
            Tsub, Tind,
            // Mode-2 (dated time-tree) pre-seed: the warm-start tree state (tree.nodeTimes /
            // tree.clockRates / tree.root) — the SAME initialExtra the serial path deep-clones per
            // rung (replica-mcmc.ts:670-678).  Mode-1 runs leave it undefined (byte-identical).
            initialExtra: config.initialExtra,
            blockConfig: {
                paramsSpec: serializeTKF92Params(config.params),
                termSpecs: config.priorTermSpecs,
                moveWeights: config.moveWeights,
                subtreeExpansionProb: config.subtreeExpansionProb,
                bandWidth: config.bandWidth,
                thinning: config.thinning,
                logScaleBound: config.logScaleBound,
                maxInternalSeqLenRatio: config.maxInternalSeqLenRatio,
                maxSeqLength: config.maxSeqLength,
                maxWallClockSeconds: config.maxWallClockSeconds,
                forwardMemoryBudget: config.forwardMemoryBudget,
                reattachAttach: config.reattachAttach,
                reattachAttachBeta: config.reattachAttachBeta,
                reattachRealign: config.reattachRealign,
                realignOnlyWhenNecessary: config.realignOnlyWhenNecessary,
                minimalRealignEnvelope: config.minimalRealignEnvelope,
                pendantTries: config.pendantTries,
                pendantSigma: config.pendantSigma,
                slideReach: config.slideReach,
                slideDecay: config.slideDecay,
                sliceWidth: config.sliceWidth,
                sliceSteps: config.sliceSteps,
            },
        });
    }

    // --- Adaptive ladder setup -------------------------------------------------
    const adaptLadder = !!config.adaptLadder;
    if (adaptLadder) {
        // (The rungConcurrency>1 incompatibility is enforced before pool
        // creation above, so a rejection never leaks a worker pool.)
        if (!Array.isArray(config.temperatures)) {
            throw new Error('runReplicaMCMC: adaptLadder requires a single Real[] ladder, not separable sub/indel');
        }
    }

    // --- #71 auto-adjusting move-mix weights setup -----------------------------
    // Each rung carries its OWN evolving weights + gain-decay counter across
    // swap blocks (weights belong to the ladder POSITION, not the swapped
    // state).  Serial path only — the worker pool sends one fixed blockConfig
    // and relabels on swap, so per-position weight state can't ride along yet.
    const adaptMoveWeights = !!config.adaptMoveWeights;
    // (The rungConcurrency>1 incompatibility is enforced before pool creation
    // above, so a rejection never leaks a worker pool.)
    const mwRungWeights: MCMCConfig['moveWeights'][] =
        new Array(N).fill(null).map(() => ({ ...config.moveWeights }));
    const mwRungAdaptCount: number[] = new Array(N).fill(0);
    let coldFinalMoveWeights: Map<MoveType, number> | undefined;
    const ladderAdaptInterval = config.ladderAdaptInterval ?? 4;
    const ladderAdaptGain0 = config.ladderAdaptGain ?? 1.2;   // moderate; per-step change is clamped below for stability
    const logHot = N >= 2 ? Util.log(Tsub[N - 1]) : 0;   // fixed hot endpoint (log T)
    const winAcc = new Array(Math.max(0, N - 1)).fill(0);  // windowed swap accepts per pair
    const winProp = new Array(Math.max(0, N - 1)).fill(0); // windowed swap proposals per pair
    let blocksSinceAdapt = 0, ladderAdaptCount = 0;
    let recentSwapRates: Real[] = [];   // per-pair acceptance over the most recent adapt window

    // #175 — cold-chain ESS auto-stop bookkeeping (no-op unless config.targetESS set).
    let lastColdEssCheck = 0;   // cold thinned-sample count at the previous ESS check
    let coldEssStopped = false;

    let totalIterDone = config.resumeIter ?? 0;
    try {
    while (totalIterDone < config.numIterations) {
        const block = Math.min(config.swapInterval, config.numIterations - totalIterDone);

        // Run each chain `block` iters at its (T_sub, T_indel, T_coup) triple, then
        // read off each position's untempered (logIndel, logSub, fCoup) for the swap.
        const fInd: Real[] = new Array(N);
        const fSub: Real[] = new Array(N);
        const fCoup: Real[] = new Array(N).fill(0);   // DP-7; 0 when the coupling axis is off / parallel
        if (pool) {
            // Parallel: workers own their state; outcomes are indexed by position
            // and carry worker-computed untempered components.  The coupling axis is
            // serial-only (a TKF-DP term cannot cross the worker boundary), so fCoup
            // stays 0 here — the parallel guard below rejects an enabled coupling axis.
            const outcomes = await pool.runBlock(totalIterDone, block);
            for (let c = 0; c < N; c++) {
                appendResult(accumulated[c], outcomes[c].blockResult);
                fInd[c] = outcomes[c].untempered.logIndel;
                fSub[c] = outcomes[c].untempered.logSub;
            }
        } else {
            const blockResults = await runRungBlocks(
                N, 1, chainHistories,
                (c) => buildRungSubConfig(
                    config, Tsub, Tind, Tcoup, c, totalIterDone, block,
                    mwRungWeights[c], adaptMoveWeights, mwRungAdaptCount[c],
                    chainExtras[c]),   // #160: resume the rung's sampled state
            );
            for (let c = 0; c < N; c++) {
                chainHistories[c] = blockResults[c].finalHistory;
                chainExtras[c] = stripStaleBranchLengthMirror(blockResults[c].finalExtra);   // #160: carry sampled state forward (task #37: drop the Mode-2 stale BL mirror)
                appendResult(accumulated[c], blockResults[c]);
                const { logIndel, logSub, fCoup: fc } = await makeRungComponents(chainExtras[c])(chainHistories[c]);
                fInd[c] = logIndel;
                fSub[c] = logSub;
                fCoup[c] = fc;
                // #71: carry this rung's adapted move-mix + gain-decay counter
                // into its next block.  `moveWeightAdaptCount` only advances on a
                // re-tune that actually fired (a dead, all-rejected block leaves
                // it — and the weights — unchanged), so the schedule stays exact.
                if (adaptMoveWeights) {
                    const fmw = blockResults[c].finalMoveWeights;
                    if (fmw) {
                        const w = { ...mwRungWeights[c] } as Record<string, number>;
                        for (const [k, v] of fmw) w[k] = v;
                        mwRungWeights[c] = w as MCMCConfig['moveWeights'];
                        if (c === 0) coldFinalMoveWeights = new Map(fmw);
                    }
                    mwRungAdaptCount[c] = blockResults[c].moveWeightAdaptCount ?? mwRungAdaptCount[c];
                }
            }
        }

        totalIterDone += block;

        // Swap attempts.  Identical Metropolis test + swapRng draws on both
        // paths; on accept the serial path swaps states, the parallel path
        // relabels workers (no state crosses the wire) — equivalent.
        if (totalIterDone < config.numIterations + block) {
            for (let c = 0; c < N - 1; c++) {
                const logHR_ind = (1 / Tind[c] - 1 / Tind[c + 1]) * (fInd[c + 1] - fInd[c]);
                const logHR_sub = (1 / Tsub[c] - 1 / Tsub[c + 1]) * (fSub[c + 1] - fSub[c]);
                // F2.5b DP-7 (Amendment 3): the third (additive) axis of the swap
                // criterion (`\secref{tkfdp-tempering}` swap paragraph), using the
                // untempered f_coup = Σ Δ_coup (the coupling-excess; the CRP partition
                // prior is untempered on the `'default'` axis and cancels).  Both Tcoup
                // entries are 1 when the axis is disabled, so this term is identically
                // 0 (two-axis swap).
                const logHR_coup = (1 / Tcoup[c] - 1 / Tcoup[c + 1]) * (fCoup[c + 1] - fCoup[c]);
                const logHR = logHR_ind + logHR_sub + logHR_coup;
                swapStats[c].proposed += 1;
                winProp[c] += 1;
                if (Util.log(swapRng()) < logHR) {
                    if (pool) pool.applySwap(c);
                    else {
                        // #160: the FULL rung state (history + sampled extra) swaps.
                        [chainHistories[c], chainHistories[c + 1]] = [chainHistories[c + 1], chainHistories[c]];
                        [chainExtras[c], chainExtras[c + 1]] = [chainExtras[c + 1], chainExtras[c]];
                    }
                    [fInd[c], fInd[c + 1]] = [fInd[c + 1], fInd[c]];
                    [fSub[c], fSub[c + 1]] = [fSub[c + 1], fSub[c]];
                    [fCoup[c], fCoup[c + 1]] = [fCoup[c + 1], fCoup[c]];
                    swapStats[c].accepted += 1;
                    winAcc[c] += 1;
                }
            }
        }

        // Adaptive ladder: every `ladderAdaptInterval` blocks, re-space the INTERIOR
        // temperatures to drive the adjacent-pair swap acceptances toward a common
        // value.  A pair that swaps too often (rungs too close) gets its spacing
        // widened; too rarely → narrowed.  Endpoints (T_0=1, T_{N-1}) are pinned and
        // the spacings renormalised so the [1, T_hot] range is preserved.  Gain
        // decays so the ladder settles; the cold (T=1) target never changes, so the
        // cold-chain samples stay valid throughout.
        if (adaptLadder && N >= 3) {
            blocksSinceAdapt += 1;
            if (blocksSinceAdapt >= ladderAdaptInterval) {
                blocksSinceAdapt = 0;
                const A = winAcc.map((a, i) => (winProp[i] > 0 ? a / winProp[i] : -1));
                recentSwapRates = A.map(x => (x >= 0 ? x : 0));
                const obs = A.filter(x => x >= 0);
                if (obs.length >= 1) {
                    const meanA = obs.reduce((s, x) => s + x, 0) / obs.length;
                    const gain = Math.max(
                        config.ladderAdaptGainFloor ?? 0,
                        ladderAdaptGain0 / (1 + 0.15 * ladderAdaptCount),
                    );  // decays → ladder settles, but never below the floor (0a: keep tracking equilibrium swaps)
                    const L = Tsub.map(t => Util.log(t));            // log-temps
                    const s = new Array(N - 1);
                    for (let i = 0; i < N - 1; i++) s[i] = L[i + 1] - L[i];
                    for (let i = 0; i < N - 1; i++) {
                        // Widen a too-hot (high-accept) spacing, narrow a too-cold one;
                        // clamp each step to ±40% so a noisy window can't run a spacing
                        // away into a degenerate ladder.
                        if (A[i] >= 0) s[i] *= Math.min(1.4, Math.max(0.7, Util.exp(gain * (A[i] - meanA))));
                        if (!(s[i] > 1e-9)) s[i] = 1e-9;             // keep strictly increasing
                    }
                    const scale = logHot / s.reduce((a, b) => a + b, 0);
                    let accLog = 0;
                    for (let i = 1; i < N - 1; i++) {                // rebuild interior only
                        accLog += s[i - 1] * scale;
                        const t = Util.exp(accLog);
                        Tsub[i] = t; Tind[i] = dampIndel(t);
                    }
                    Tsub[N - 1] = Util.exp(logHot); Tind[N - 1] = dampIndel(Util.exp(logHot));  // pin hot
                    ladderAdaptCount += 1;
                }
                winAcc.fill(0); winProp.fill(0);
            }
        }

        // #175 — hands-free ESS auto-stop on the COLD (T=1) chain.  Checked after
        // each swap block on a coarse cold-sample cadence; the cold rung's target
        // is always T=1, so stopping once its post-burn-in ESS reaches the goal
        // yields a valid posterior sample (DB-neutral — the stop reads the cold
        // trace, it does not steer it).  Still bounded by numIterations /
        // maxWallClockSeconds.  `accumulated[0]` is the T=1 position's trace on
        // both the serial and parallel-rung paths.
        if (config.targetESS !== undefined) {
            const cold = accumulated[0];
            const coldN = cold.logLikelihoodThinned.length;
            const minN = config.essMinSamples ?? 50;
            const cadence = config.essCheckIntervalSamples ?? 50;
            if (coldN >= minN && coldN - lastColdEssCheck >= cadence) {
                lastColdEssCheck = coldN;
                // Default 'alignment' = the documented CLI default (--ess-metric); audit M2 (2026-07-13).
                const metric = config.essMetric ?? 'alignment';
                const ess = traceStopESS(
                    cold.logLikelihoodThinned, cold.sampledHistories, metric,
                    { maxLag: 200, alsoComputeAlignment: !!config.onColdEss },
                );
                if (config.onColdEss) {
                    config.onColdEss({
                        iter: totalIterDone, samples: coldN, postBurnIn: ess.postBurnIn,
                        burnIn: ess.burnIn, essLL: ess.essLL, essAlignment: ess.essAlignment,
                        essTopology: ess.essTopology, essMetric: metric, rHatLL: ess.rHatLL,
                    });
                }
                if (Number.isFinite(ess.essTarget) && ess.essTarget >= config.targetESS) {
                    coldEssStopped = true;
                    break;
                }
            }
        }

        // Periodic snapshot.  Triggered by a `snapshotPath` OR an injected
        // `checkpointStore` (the browser/Web-Worker seam).
        if ((config.snapshotPath || config.checkpointStore) && config.snapshotInterval
            && totalIterDone % config.snapshotInterval === 0
            && totalIterDone < config.numIterations) {
            let snapStates = chainHistories, snapExtras = chainExtras;
            if (pool) { const s = await pool.getStates(); snapStates = s.histories; snapExtras = s.extras; }
            const store = config.checkpointStore ?? fsCheckpointStoreLazy(config.snapshotPath!);
            writeReplicaSnapshotAsync(
                store, totalIterDone, snapStates, snapExtras,
                accumulated, swapStats, swapRng.getCallCount(), config.alphabet!,
            );
        }

        // Global wall-clock cap.  The per-block runMCMC cap only bounds a single
        // swapInterval-iteration block, so the outer swap loop must check elapsed
        // time itself to honour `maxWallClockSeconds` for early stopping (without
        // this it runs the full numIterations regardless of the cap).
        if (config.maxWallClockSeconds !== undefined
            && (Date.now() - startTime) / 1000 >= config.maxWallClockSeconds) {
            for (const a of accumulated) a.wallClockHit = true;
            break;
        }
    }

    // Pull final per-position states (history + sampled extra) out of the workers.
    if (pool) {
        const finalStates = await pool.getStates();
        for (let c = 0; c < N; c++) {
            chainHistories[c] = finalStates.histories[c];
            chainExtras[c] = finalStates.extras[c];   // Phase 1: report final param draws
        }
    }
    } finally {
        if (pool) await pool.shutdown();
    }

    // Apply burn-in (iter-based) to accumulated traces.
    if (config.burnIn && config.burnIn > 0) {
        const thinning = config.thinning ?? 1;
        const burnSamples = Math.floor(config.burnIn / thinning);
        for (const a of accumulated) {
            if (burnSamples >= a.logLikelihoodThinned.length) {
                a.sampledHistories = [];
                a.logLikelihoodThinned = [];
                a.logPriorThinned = [];
            } else {
                a.sampledHistories = a.sampledHistories.slice(burnSamples);
                a.logLikelihoodThinned = a.logLikelihoodThinned.slice(burnSamples);
                a.logPriorThinned = a.logPriorThinned.slice(burnSamples);
            }
        }
    }

    return {
        coldResult: accumulated[0],
        coldTrace: {
            // Thinned, to match runMCMC's `.trace.logLikelihood` (and the
            // already-thinned `sampledHistories` below): one record per
            // `thinning` iterations, not one per iteration.
            logLikelihood: accumulated[0].logLikelihoodThinned,
            sampledHistories: accumulated[0].sampledHistories,
            acceptanceRates: new Map(Object.entries(accumulated[0].acceptanceCounts)),
        },
        allResults: accumulated,
        finalHistories: chainHistories,
        finalChainExtras: chainExtras,   // #160
        config,
        elapsedMs: Date.now() - startTime,
        swapStats,
        finalTemperatures: [...Tsub],
        recentSwapRates,
        finalMoveWeights: coldFinalMoveWeights,
        coldEssStopped,
    };
}

/** Resume a replica-MC³ chain from a snapshot. */
export async function resumeReplicaMCMC(
    snapshotPath: string,
    config: ReplicaMCMCAsyncConfig,
): Promise<ReplicaMCMCAsyncResult> {
    // Read via the injected store when present (the `snapshotPath` arg is then a
    // label only); otherwise the Node fs store for `snapshotPath`.
    const store = config.checkpointStore ?? fsCheckpointStoreLazy(snapshotPath);
    const raw = store.load();
    if (raw === null) {
        throw new Error(`resumeReplicaMCMC: no snapshot found at ${snapshotPath}`);
    }
    const snap: ReplicaMCMCAsyncSnapshot = JSON.parse(raw);
    const alphabet = config.alphabet ?? snap.alphabet;
    if (!alphabet) {
        throw new Error('resumeReplicaMCMC: alphabet not provided and not present in snapshot');
    }
    const chainHistories = snap.chainHistoriesCigar.map(
        c => cigarTreeToHistory(c as Record<string, any>, alphabet));
    // Phase 3: restore per-chain sampled param state (absent in pre-Phase-3 snapshots).
    const chainExtras = snap.chainExtrasSnap
        ? snap.chainExtrasSnap.map(e => (e ? deserializeExtra(e) : undefined))
        : undefined;
    const accumulated: AccumulatedAsyncResult[] = snap.accumulatedResults.map(s => ({
        acceptanceCounts: s.acceptanceCounts,
        logHRs: [...s.logHRs],
        logLikelihoods: [...s.logLikelihoods],
        logPriors: [...s.logPriors],
        sampledHistories: s.sampledHistoriesCigar.map(
            c => cigarTreeToHistory(c as Record<string, any>, alphabet)),
        logLikelihoodThinned: [...s.logLikelihoodThinned],
        logPriorThinned: [...s.logPriorThinned],
        lengthCapRejections: s.lengthCapRejections,
        wallClockHit: false,
        // Per-operator term counts aren't snapshotted (diagnostic only); they
        // resume empty and re-accumulate from the post-resume blocks.
        termOpAcceptanceCounts: new Map(),
    }));
    return runReplicaMCMC(chainHistories[0], {
        ...config,
        alphabet,
        resumeIter: snap.iter,
        resumeSwapRngCallCount: snap.swapRngCallCount,
        resumeChainHistories: chainHistories,
        resumeChainExtras: chainExtras,
        resumeAccumulatedResults: accumulated,
        resumeSwapStats: snap.swapStats,
    });
}
