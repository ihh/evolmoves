/**
 * Persistent rung worker for the parallel replica ladder (#21, model (b)).
 *
 * One worker = one chain "particle".  It OWNS its `History` state across the
 * whole run (the state never leaves the worker), which is what makes the
 * parallel ladder bit-identical to the serial one: a cigar round-trip permutes
 * node IDs on topology-changing moves, so re-transporting state every block
 * (model (a)) would diverge.  Here the only thing that changes between blocks is
 * the worker's POSITION LABEL — supplied per block by the main thread — which
 * sets the temperature and the positional RNG seed.  A swap on the main thread
 * is just a relabeling; no state crosses the wire.
 *
 * Loaded by `replica-worker-boot.mjs` (which registers the tsx loader so this
 * `.ts` module resolves inside the worker thread).  See
 * `ts/replica-worker-pool.ts` for the main-thread side and
 * `doc/archive/replica-ladder-parallelization.md` for the design.
 *
 * Protocol (main -> worker): { cmd:'block', seq, label, totalIterDone, block }
 *   | { cmd:'getState', seq } | { cmd:'shutdown' }.
 * Replies (worker -> main): { type:'ready', workerId }
 *   | { type:'block', seq, workerId, label, result, untempered }
 *   | { type:'state', seq, workerId, historyCigar }
 *   | { type:'error', seq, workerId, message, stack }.
 *
 * The worker always forces CPU forward (N rungs share cores; one GPU can't
 * serve them all — see the force-CPU flag in `mcmc-runner.ts`).
 */
import { parentPort, workerData } from 'worker_threads';
import { History } from './history';
import { Alphabet } from './sequence';
import { TKF92Params, tkf92ParamsFromState } from './tkf';
import { Real } from './mathutil';
import { runMCMC, MCMCConfig, MCMCResult, buildTargetConfig } from './mcmc-runner';
import { wallClockShouldStop } from './run-controls';
import { makeTargetLogLikelihoodComponents } from './mcmc';
import { StateSlot, serializeExtra, deserializeExtra } from './priors';
import { LogTargetTerm } from './priors';
import { buildTerm, LogTargetTermSpec } from './term-codec';
import { historyToCigarTree, cigarTreeToHistory } from './cigartree';
import { TKF92ParamsSpec, deserializeTKF92Params } from './tkf-params-codec';

/** The JSON-safe subset of MCMCConfig the worker needs to run a block.
 *  Function-valued fields (priorTerms, proposeEnvCoords) are intentionally
 *  absent — they cannot cross the boundary and are rejected by the pool. */
export interface ReplicaWorkerBlockConfig {
    paramsSpec: TKF92ParamsSpec;
    /** Plain-data specs for parameter-sampling prior terms (Phase 1 of
     *  doc/archive/worker-term-serialization.md).  The worker rebuilds the live
     *  `LogTargetTerm`s from these via {@link buildTerm}, so `--gtr`/`--sample-indel`
     *  now run on the concurrent ladder.  Absent ⇒ no prior terms (base TKF92). */
    termSpecs?: LogTargetTermSpec[];
    moveWeights: MCMCConfig['moveWeights'];
    subtreeExpansionProb: number;
    bandWidth: number;
    thinning?: number;
    logScaleBound?: number;
    maxInternalSeqLenRatio?: number;
    maxSeqLength?: number;
    maxWallClockSeconds?: number;
    forwardMemoryBudget?: number;
    // Prune-regraft / slide / slice tunables (all scalar ⇒ cloneable across the
    // worker boundary), so a parallel ladder uses the SAME attachment policy etc.
    // as serial — bit-identical.  Mirrors `buildRungSubConfig`.
    reattachAttach?: MCMCConfig['reattachAttach'];
    reattachAttachBeta?: MCMCConfig['reattachAttachBeta'];
    reattachRealign?: MCMCConfig['reattachRealign'];
    /** F2.10 minimal-envelope features (default-ON at the move boundary), forwarded per worker block. */
    realignOnlyWhenNecessary?: MCMCConfig['realignOnlyWhenNecessary'];
    minimalRealignEnvelope?: MCMCConfig['minimalRealignEnvelope'];
    pendantTries?: MCMCConfig['pendantTries'];
    pendantSigma?: MCMCConfig['pendantSigma'];
    slideReach?: MCMCConfig['slideReach'];
    slideDecay?: MCMCConfig['slideDecay'];
    sliceWidth?: MCMCConfig['sliceWidth'];
    sliceSteps?: MCMCConfig['sliceSteps'];
}

export interface ReplicaWorkerData {
    workerId: number;
    alphabet: string[];
    initialHistoryCigar: Record<string, unknown>;
    baseSeed: number;
    Tsub: number[];
    Tind: number[];
    blockConfig: ReplicaWorkerBlockConfig;
    /** Mode-2 (dated time-tree) pre-seed: the serialized initial `extra` (tree.nodeTimes /
     *  tree.clockRates / tree.root + any tree-prior param slots) the warm-start built on the main
     *  thread.  Absent ⇒ Mode-1 (every slot draws its initial value via the terms' `sampleInitial`,
     *  positionally seeded — the pre-existing behaviour).  structuredClone per `new Worker` gives each
     *  worker an INDEPENDENT copy, matching the serial path's per-rung `deserializeExtra(serializeExtra(…))`
     *  deep clone.  The Mode-2 tree slots are NOT produced by any `term.sampleInitial` (they come from the
     *  warm-start), so without this channel a dated tree prior throws `requires Mode 2 (tree.nodeTimes)`
     *  on the worker's first logProb. */
    initialExtraSnap?: Record<string, { kind: string; value: unknown }>;
    /** NAME-keyed per-leaf annotations (`{annotationKind: {leafName: value}}`) for the STRUCTURED
     *  phylogeographic priors (BDMM/MASCO/SEIR-PhyDyn) + the Lemey trait-CTMC — terms that read
     *  `history.leafAnnotations` at logProb time.  The cigar worker boundary drops leafAnnotations (and
     *  node ids, though preserved by stored-id mode, are a fragile key across serialization), so they are
     *  transported NAME-keyed and re-attached to the worker's decoded history via `nodeName.nameToNode`.
     *  Absent ⇒ no annotation-dependent term (byte-identical to the pre-existing behaviour). */
    leafAnnotationsByName?: Record<string, Record<string, unknown>>;
}

/** MCMCResult with the History objects cigar-encoded for transport. */
export interface SerializedBlockResult {
    acceptanceCounts: MCMCResult['acceptanceCounts'];
    logHRs: Real[];
    logLikelihoods: Real[];
    logPriors: Real[];
    logLikelihoodThinned: Real[];
    logPriorThinned: Real[];
    sampledHistoriesCigar: Record<string, unknown>[];
    lengthCapRejections: number;
    /** Per-term-operator acceptance, as `[key, {accepted, proposed}]` entries (a
     *  Map serialized to a plain array for the boundary).  Non-empty once
     *  parameter-sampling terms run on the parallel path (Phase 1). */
    termOpAcceptanceCounts: [string, { accepted: number; proposed: number }][];
}

export type ReplicaWorkerMsg =
    | { cmd: 'block'; seq: number; label: number; totalIterDone: number; block: number }
    | { cmd: 'getState'; seq: number }
    | { cmd: 'shutdown' };

export type ReplicaWorkerReply =
    | { type: 'ready'; workerId: number }
    | {
        type: 'block'; seq: number; workerId: number; label: number;
        result: SerializedBlockResult; untempered: { logIndel: Real; logSub: Real };
    }
    | {
        type: 'state'; seq: number; workerId: number; historyCigar: Record<string, unknown>;
        /** Serialized sampled `extra` (param slots), or null if the worker has none. */
        extraSnap: Record<string, { kind: string; value: unknown }> | null;
    }
    | { type: 'error'; seq: number; workerId: number; message: string; stack?: string };

if (!parentPort) {
    throw new Error('replica-worker: must be run as a worker_threads worker (no parentPort)');
}
const port = parentPort;
const data = workerData as ReplicaWorkerData;

const alphabet: Alphabet = data.alphabet as Alphabet;
// Decode the initial state ONCE.  All subsequent evolution happens in-worker;
// node IDs never get re-permuted by a cigar round-trip (the model-(b) invariant).
let myState: History = cigarTreeToHistory(data.initialHistoryCigar as Record<string, any>, alphabet);
// Re-attach NAME-keyed leaf annotations dropped by the cigar boundary (structured priors / trait-CTMC),
// mapping leaf name → the worker's Node id via the reconstructed nodeName.  Attaching once to the initial
// history suffices: myState is a LIVE object carried across blocks + swaps, and the History move ops
// (MakeSubtree/MergeBranches via filter/unionLeafAnnotations) propagate annotations through moves — the
// SAME code the serial path relies on.
if (data.leafAnnotationsByName && Object.keys(data.leafAnnotationsByName).length > 0) {
    const nameToNode = myState.nodeName?.nameToNode;
    const la = new Map<string, Map<import('./tree').Node, unknown>>();
    for (const [kind, byName] of Object.entries(data.leafAnnotationsByName)) {
        const inner = new Map<import('./tree').Node, unknown>();
        for (const [name, value] of Object.entries(byName)) {
            const node = nameToNode?.get(name);
            if (node !== undefined) inner.set(node, value);
        }
        la.set(kind, inner);
    }
    myState = { ...myState, leafAnnotations: la };
}
// Base (untempered) params, rebuilt from the spec.  Per-block temperatures are
// applied on top from the worker's current label.
const baseParams: TKF92Params = deserializeTKF92Params(data.blockConfig.paramsSpec);
// Phase 1 (doc/archive/worker-term-serialization.md): rebuild the parameter-sampling
// prior terms from their plain specs, so `--gtr`/`--sample-indel` run on the
// concurrent ladder.  Each worker holds its OWN term instances — functionally
// identical to the serial path's shared terms (same factory + opts + initial
// adaptive state; `adapt` does not fire for swapInterval < ADAPT_INTERVAL_ITERS, so
// per-worker vs shared makes no numerical difference).
const priorTerms: LogTargetTerm[] =
    (data.blockConfig.termSpecs ?? []).map(s => buildTerm(s, { base: baseParams }));
// The per-rung sampled `extra` (param slots + Mode-2 tree slots) lives in the worker, like
// `myState`, and rides along on a swap (a relabel) instead of crossing the wire — the model-(b)
// invariant extended to owned state.  SEEDED from `initialExtraSnap` when present (the Mode-2
// warm-start tree state — nodeTimes/clockRates/root — which no `term.sampleInitial` produces), so
// block 0's `resumeExtra` carries it; the partial-resume path (mcmc-runner) then adopts the tree
// slots and re-derives branch lengths, and `phydynTerm.sampleInitial` can read the tree.  Absent
// (Mode-1) ⇒ undefined ⇒ the next block draws its initial values via `sampleInitial` (positionally
// seeded) — the pre-existing behaviour.
let myExtra: Map<string, StateSlot> | undefined =
    data.initialExtraSnap ? deserializeExtra(data.initialExtraSnap) : undefined;

/** Drop the stale Mode-1 `tree.branchLengths` mirror when Mode-2's `tree.nodeTimes` is present.
 *  A REALIGNING move (alignSubtree/alignBranch/alignNode) writes the Mode-1 branch-length mirror via
 *  the runner; carrying both slots into the next block's `resumeExtra` trips `validateTreeStateMode`
 *  (a state can't be both modes).  Mirrors `stripStaleBranchLengthMirror` in replica-mcmc.ts (kept a
 *  local copy to avoid an import cycle — replica-mcmc imports the worker pool). */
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
// Shared target config for the swap criterion (mirrors the serial path's
// `buildTargetConfig(priorTerms, finalTarget)`).  finalTarget is rejected on the
// parallel path, so only priorTerm factor overrides (if any) are folded.
const { targetConfig: swapTargetConfig } = buildTargetConfig(priorTerms, undefined);
// Untempered (logIndel, logSub) for the main-thread swap test, scored against the
// rung's ACTUAL sampled params (extra folded through `tkf92ParamsFromState` + any
// term factor overrides) — identical to the serial path's `makeRungComponents`.
const makeRungComponents = (extra: Map<string, StateSlot> | undefined) => {
    const rp = extra ? tkf92ParamsFromState(extra, baseParams) : baseParams;
    const cfg = swapTargetConfig ? { ...swapTargetConfig, boundExtra: extra } : undefined;
    return makeTargetLogLikelihoodComponents(rp, cfg);
};

function buildSubConfig(label: number, totalIterDone: number, block: number): MCMCConfig {
    const bc = data.blockConfig;
    const params: TKF92Params = {
        ...baseParams,
        temperature: undefined,
        temperatureSub: data.Tsub[label],
        temperatureIndel: data.Tind[label],
    };
    return {
        // POSITIONAL seed — identical to the serial path's
        // `config.seed + c*1_000_003 + totalIterDone*31`.
        seed: data.baseSeed + label * 1_000_003 + totalIterDone * 31,
        numIterations: block,
        params,
        moveWeights: bc.moveWeights,
        // Phase 1: the rebuilt prior terms + the worker's resumed sampled state —
        // exactly what the serial `buildRungSubConfig` passes each rung.
        priorTerms: priorTerms.length > 0 ? priorTerms : undefined,
        resumeExtra: myExtra,
        subtreeExpansionProb: bc.subtreeExpansionProb,
        bandWidth: bc.bandWidth,
        thinning: bc.thinning,
        burnIn: 0,
        logScaleBound: bc.logScaleBound,
        maxInternalSeqLenRatio: bc.maxInternalSeqLenRatio,
        maxSeqLength: bc.maxSeqLength,
        // Boundary wall-clock cap (the kernel owns no clock): a fresh per-block budget, same
        // `?? 1800` default the old `maxWallClockSeconds` gave.  Global cap = the main-thread
        // swap loop's own elapsed check.
        shouldStop: wallClockShouldStop(bc.maxWallClockSeconds ?? Infinity),  // no default wall cap (Ian 2026-07-12)
        forwardMemoryBudget: bc.forwardMemoryBudget,
        gpuPolicy: 'neither',  // N rungs share cores; never the GPU
        reattachAttach: bc.reattachAttach,
        reattachAttachBeta: bc.reattachAttachBeta,
        reattachRealign: bc.reattachRealign,
        realignOnlyWhenNecessary: bc.realignOnlyWhenNecessary,
        minimalRealignEnvelope: bc.minimalRealignEnvelope,
        pendantTries: bc.pendantTries,
        pendantSigma: bc.pendantSigma,
        slideReach: bc.slideReach,
        slideDecay: bc.slideDecay,
        sliceWidth: bc.sliceWidth,
        sliceSteps: bc.sliceSteps,
    };
}

function serializeResult(r: MCMCResult): SerializedBlockResult {
    return {
        acceptanceCounts: r.acceptanceCounts,
        logHRs: r.logHRs,
        logLikelihoods: r.logLikelihoods,
        logPriors: r.logPriors,
        logLikelihoodThinned: r.logLikelihoodThinned,
        logPriorThinned: r.logPriorThinned,
        sampledHistoriesCigar: r.sampledHistories.map(h => historyToCigarTree(h, undefined, alphabet)),
        lengthCapRejections: r.lengthCapRejections,
        termOpAcceptanceCounts: [...r.termOpAcceptanceCounts],
    };
}

port.on('message', async (msg: ReplicaWorkerMsg) => {
    try {
        if (msg.cmd === 'block') {
            const result = await runMCMC(myState, buildSubConfig(msg.label, msg.totalIterDone, msg.block));
            myState = result.finalHistory;
            // Carry the rung's sampled param + Mode-2 tree state forward (and, on a later swap,
            // along with the particle) — mirrors serial `chainExtras[c] = stripStaleBranchLengthMirror(
            // finalExtra)` (replica-mcmc.ts:907): drop the stale Mode-1 BL mirror a realign move may
            // have written, else the next block's resumeExtra fails validateTreeStateMode.
            myExtra = stripStaleBranchLengthMirror(result.finalExtra);
            // DP-7: the parallel path rejects the coupling axis, so only the two
            // untempered swap factors {logIndel, logSub} cross the wire (the
            // components' third field `logCoup` is identically 0 here).
            const { logIndel, logSub } = await makeRungComponents(myExtra)(myState);
            const reply: ReplicaWorkerReply = {
                type: 'block', seq: msg.seq, workerId: data.workerId, label: msg.label,
                result: serializeResult(result), untempered: { logIndel, logSub },
            };
            port.postMessage(reply);
        } else if (msg.cmd === 'getState') {
            const reply: ReplicaWorkerReply = {
                type: 'state', seq: msg.seq, workerId: data.workerId,
                historyCigar: historyToCigarTree(myState, undefined, alphabet),
                extraSnap: myExtra ? serializeExtra(myExtra) : null,
            };
            port.postMessage(reply);
        } else if (msg.cmd === 'shutdown') {
            port.close();
        }
    } catch (e) {
        const err = e instanceof Error ? e : new Error(String(e));
        const reply: ReplicaWorkerReply = {
            type: 'error', seq: (msg as { seq?: number }).seq ?? -1,
            workerId: data.workerId, message: err.message, stack: err.stack,
        };
        port.postMessage(reply);
    }
});

// Announce readiness so the pool can await all workers before the first block.
const ready: ReplicaWorkerReply = { type: 'ready', workerId: data.workerId };
port.postMessage(ready);
