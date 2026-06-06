/**
 * Configurable MCMC kernel runner.
 *
 * Provides a high-level interface for running MCMC chains on evolutionary histories,
 * with configurable move weights, diagnostics tracing, and deterministic seeding.
 */

import { Integer, Real, RandomNumberGenerator } from './mathutil';
import { seededRNG, withCallCount, CountedRNG } from './rng';
import { Node, Tree, BranchKey, BranchLength, GetTreeNodes, Children, Parent, parseBranch, makeBranchKey, degree, Descendants } from './tree';
import { History, BuildMSA, isValidHistory } from './history';
import { TKF92Params } from './tkf';
import { SampleSubtree, AlignSubtree, PruneGraftAlign, PruneGraft, makeTKFLogLikelihood } from './mcmc';
import {
    LogTargetTerm, chainStateFromHistory, sumTermLogProbs, checkMoveCompatibility,
    MoveConstraints,
} from './priors';
import { NoTracebackPathError } from './smide';
import { getForwardMemoryBudget, setForwardMemoryBudget } from './wasm/smide-wasm';
import { robinsonFouldsDistance, alignmentDistance, branchLengthDistance, treeHeight, totalTreeLength, totalAlignmentLength } from './diagnostics';
import { historyToCigarTree, cigarTreeToHistory } from './cigartree';
import { Alphabet } from './sequence';
import { fastForwardRNG } from './rng';
import * as fs from 'fs';

// ============================================================
// Types
// ============================================================

export type MoveType = 'alignSubtree' | 'pruneGraftAlign' | 'pruneGraft' | 'nniAlign' | 'nni' | 'treeScale' | 'branchSlide';

export type MCMCMoveWeights = {
    alignSubtree: number;
    pruneGraftAlign: number;
    pruneGraft: number;
    treeScale: number;
    branchSlide: number;
    /** NNI with realignment — SPRA constrained to i=l (target branch
     *  adjacent to one of j's non-x neighbors).  Per LaTeX §3.10.5.
     *  Optional; defaults to 0. */
    nniAlign?: number;
    /** NNI without realignment — SPR constrained to i=l.  Optional;
     *  defaults to 0. */
    nni?: number;
};

export type MCMCConfig = {
    seed: number;
    numIterations: number;
    params: TKF92Params;
    moveWeights: MCMCMoveWeights;
    subtreeExpansionProb: number;
    bandWidth: Integer;
    thinning: number;
    logScaleBound: number;           // A parameter for tree-scaling move
    referenceHistory?: History;      // for distance tracking
    /** Number of initial iterations to discard from the trace.  Acceptance
     *  counters tally pre- and post-burn-in proposals separately. */
    burnIn?: number;
    /** #174: cap the SMIDE Forward working memory (envelope-cell count).  When
     *  finite, the alignment-proposal kernels (AlignNodes / SplitAndAlign and
     *  their reverse-density twins) sample and score via O(SMIDE·min(Lx,Ly))
     *  linear-space strips instead of materializing the full Lx·Ly Forward
     *  matrix — trading ~2× compute for a large memory cut at protein/genome
     *  scale.  The proposal distribution (hence the stationary target) is
     *  unchanged; only per-proposal memory differs.  Default Infinity preserves
     *  the WGSL>WASM>TS full-matrix path bit-for-bit. */
    forwardMemoryBudget?: number;
    /** @deprecated No-op since 2026-05-24: kernel exceptions are now
     *  always propagated.  Retained as an accepted (but ignored) field
     *  so existing callers that pass `strictMoves: true` continue to
     *  type-check. */
    strictMoves?: boolean;
    /** When true, record per-iteration move type and accept flag into
     *  `trace.perIterMoveType` / `trace.perIterAccepted`.  Defaults to false
     *  to avoid memory overhead in long runs. */
    recordPerIter?: boolean;
    /** Optional callback fired *before* each move kernel runs, with the
     *  selected move type.  Useful for tracking which move is in flight
     *  when the chain stalls or hangs. */
    onIterStart?: (iter: number, moveType: MoveType, h: History) => void;
    /** Optional streaming callback invoked after every iteration (after
     *  the accept/reject decision is made and any per-iter recording).
     *  Receives the current History *by reference* — the consumer must not
     *  retain it across iterations.  Fires for every iter, including
     *  burn-in; the consumer can compare `iter` to `config.burnIn` if it
     *  needs to discard burn-in samples.  Intended for diagnostics that
     *  would otherwise require storing all sampled Histories (which is
     *  O(N × |H|) memory and triggers GC thrash on long chains). */
    onSample?: (h: History, iter: number, moveType: MoveType, accepted: boolean) => void;
    /** Diagnostic callback fired AFTER the move kernel computes its
     *  H-R and the accept/reject decision is made, BEFORE `current` is
     *  updated.  Receives the pre-iter `current`, the kernel's proposed
     *  `h_proposed`, the per-component H-R breakdown (only the
     *  AlignSubtree breakdown is plumbed currently; other move types
     *  pass undefined), the M-H acceptance flag, and the iter index.
     *  Intended for targeted diagnostics that need to inspect the H-R
     *  numerator/denominator/forward/reverse/source/target terms
     *  separately — e.g., to localise which factor is responsible for
     *  a wrong-stationary chain on a known-bimodal fixture.  Off by
     *  default for speed; threading the breakdown adds a small per-iter
     *  cost. */
    onProposal?: (h_pre: History, h_proposed: History, iter: number, moveType: MoveType, accepted: boolean, breakdown: unknown, rngCallCountBefore?: number) => void;
    /** When true, suppress the per-thinning-interval `trace.sampledHistories.push`.
     *  Useful with `onSample` when the consumer does its own streaming
     *  bookkeeping and does not need the History array.  Defaults to false
     *  (preserves existing behaviour). */
    skipSampledHistoriesStorage?: boolean;
    /** Hard absolute cap on every node's sequence length (leaves and
     *  internals alike).  When set, any proposal whose history has any
     *  `seqLen` value exceeding `maxSeqLength` is rejected outright.
     *
     *  This is the SBC-validity-preserving cap: when the simulator
     *  also uses `maxSeqLength` (`SimulateHistory(..., maxSeqLength)`),
     *  both the truth-draw and the chain target are restricted to
     *  the same truncated TKF92 prior `p(history) · I{max_n L_n ≤
     *  cap}`, so Talts SBC applies exactly to the truncated model.
     *
     *  Defaults to undefined (no absolute cap; the ratio cap
     *  `maxInternalSeqLenRatio` still applies independently). */
    maxSeqLength?: number;
    /** Wall-clock cap on a single `runMCMC` invocation, in seconds.
     *  When the elapsed time exceeds this at the top of an iteration
     *  the loop exits early; the trace contains whatever thinned
     *  samples were collected up to that point.  Default 1800 (30
     *  minutes) — chosen to survive the heavy-tail truth-length regime
     *  (κ=0.98 4-leaf p90-rep ~6 min DP time, max-rep ~1h DP time;
     *  30-min cap keeps the slow ~1% of reps from sinking a whole
     *  shard).  Set explicitly to `Infinity` to disable. */
    maxWallClockSeconds?: number;
    /** Hard cap on internal-node sequence length, expressed as a
     *  multiplier of the maximum leaf sequence length.  Any proposal
     *  whose proposed history has
     *      max_{n in internal} L_n > maxInternalSeqLenRatio · max_{n in leaves} L_n
     *  is rejected outright (treated as Q(h'|h) = 0).  Per LaTeX
     *  §"Tempered MCMC and replica exchange" → "Hard cap on internal
     *  sequence lengths", this truncates the target by an indicator and
     *  preserves detailed balance for the truncated target.
     *
     *  **Default 2** — applied unconditionally (no longer opt-in).  The
     *  cap is cheap insurance against pathological cases that arise at
     *  high κ regardless of tempering: TKF92's marginal leaf length has
     *  a heavy tail (at κ=0.98, mean=49 but p99 ≈ 400, max can be
     *  >700 — observed empirically 2026-06-04), and the chain hitting a
     *  long-leaf truth + drifting longer in the alignment costs O(L²)
     *  per branch per iter.  A factor-2 cap is loose enough to leave
     *  the unaligned-marginal posterior essentially untouched (under
     *  typical TKF92 parameters insert excursions past 2× the longest
     *  leaf have negligible mass) but bounds wall-clock cost.  Set
     *  larger when data plausibly contains internal sequences much
     *  longer than the longest leaf (multi-domain protein families,
     *  retroelement-rich loci, etc.); set explicitly to a very large
     *  value to effectively disable. */
    maxInternalSeqLenRatio?: number;
    /** Optional proposer for AlignSubtree's local-envelope coordinates.
     *  When both `proposeEnvCoords` and `logEnvCoordsProposalProb` are
     *  supplied, `tryAlignSubtree` forwards them to `AlignSubtree`,
     *  enabling the LocalAlignmentEnvelope code path.  When unset, the
     *  global (bandWidth-banded or full) envelope is used.  See LaTeX
     *  `\alignsubtree` paragraph "Default form of $\proposal_\envcoords$"
     *  for the canonical uniform default in `ts/envelope.ts`. */
    proposeEnvCoords?: (rng: RandomNumberGenerator, msa: import('./msa').MSA, nodeset: Set<import('./tree').Node>) => import('./history').EnvelopeCoordinates;
    /** Companion to `proposeEnvCoords`: log proposal density of the
     *  envelope coordinates produced.  Required for the H-R correction
     *  in `\alignsubtree`.  See `uniformAdmissibleLogEnvCoordsProposalProb`
     *  in `ts/envelope.ts` for the canonical default. */
    logEnvCoordsProposalProb?: (msa: import('./msa').MSA, nodeset: Set<import('./tree').Node>, envCoords: import('./history').EnvelopeCoordinates) => Real;
    /** Periodic snapshot.  When set, writes a full chain-state JSON to
     *  `snapshotPath` every `snapshotInterval` iterations.  See
     *  `resumeMCMC` for the inverse operation.  `alphabet` must be set;
     *  it's used to round-trip sequence integers ↔ characters. */
    snapshotPath?: string;
    snapshotInterval?: number;
    /** On-error snapshot.  When set, runMCMC catches any exception in
     *  the iteration loop, writes the snapshot of the last completed
     *  iteration to this path, and then re-throws.  Pair with
     *  `resumeMCMC(errorSnapshotPath, alphabet, { onIterStart: ... })`
     *  to attach a diagnostic right before the failing iteration. */
    errorSnapshotPath?: string;
    /** Alphabet for the cigartree encoding used by snapshots; required
     *  when `snapshotPath` or `errorSnapshotPath` is set. */
    alphabet?: Alphabet;
    /** Resume offset.  When set, `runMCMC` advances its internal RNG by
     *  `resumeRngCallCount` calls before the iteration loop and starts
     *  the loop at iteration `resumeIter`.  Used internally by
     *  `resumeMCMC`; not normally set by callers. */
    resumeIter?: number;
    resumeRngCallCount?: number;
    /** Stream progress to stderr every `progressInterval` iterations.
     *  Each line includes iter, total, current target log-likelihood, and
     *  pooled accept rate.  Default unset (no progress output).  Useful
     *  for multi-hour chains where silent-until-done is bad UX. */
    progressInterval?: number;
    /** Optional prefix for progress lines (e.g., `"r=0 c=3"`).  Helps
     *  disambiguate when many parallel chains share a terminal. */
    progressLabel?: string;
    /**
     * Additive log-target terms beyond the bare TKF92 likelihood.  Each
     * term contributes `term.logProb(state)` to the chain's log target;
     * the M-H accept ratio at every move is adjusted accordingly.
     *
     * The simplest use is a branch-length prior — see
     * `priors.exponentialBranchLengthPrior(rate)`.  Future use covers
     * Yule / birth-death / coalescent / FBD priors (roadmap F3.1), each
     * implementing the same `LogTargetTerm` interface.
     *
     * Terms with sampled internal state (e.g. skyline-Ne, relaxed-clock
     * rates) declare it via `stateSchema` and provide their own
     * `operators[]`; the runner schedules term-operators alongside the
     * History operators.  When unset or empty, the chain target is just
     * the likelihood (backward-compatible).
     */
    terms?: LogTargetTerm[];
};

/**
 * Self-contained snapshot of an MCMC chain at a single iteration.  Sufficient
 * to deterministically resume the chain via `resumeMCMC`.
 *
 * Persisted as JSON.  Numeric Node identifiers in the underlying History are
 * re-derived from `history` (cigartree) on resume; consumers that need stable
 * node-name keys should use `nodeName` lookups, not raw node IDs.
 */
export interface MCMCSnapshot {
    /** Iteration index of the last completed loop iteration (so resume
     *  picks up at `iter + 1`).  For the on-error case this is the
     *  iteration that was *in flight* when the exception fired. */
    iter: number;
    /** Full History as a cigartree-JSON object. */
    history: Record<string, unknown>;
    /** Cached log-target at `history`, to avoid recomputation on resume. */
    currentLogLikelihood: number;
    /** Seed the chain was started with. */
    rngSeed: number;
    /** Number of `rng()` calls made up to (and including) `iter`. */
    rngCallCount: number;
    /** Per-move-type accept/proposed/error counts at the snapshot time. */
    acceptanceCounts: Record<string, { accepted: number; proposed: number }>;
    errorCounts: Record<string, number>;
    /** burnInRecords accounting (the trace itself isn't snapshotted). */
    burnInRecords: number;
    /** Alphabet used for sequence encoding. */
    alphabet: Alphabet;
    /** True if this snapshot was captured because the iteration loop
     *  threw an exception.  The accompanying `errorMessage` and
     *  `errorStack` describe what went wrong. */
    failedIter?: boolean;
    errorMessage?: string;
    errorStack?: string;
    /** Wall-clock at snapshot time, useful for elapsed-time tracking on
     *  long resumes. */
    timestampMs: number;
}

function writeSnapshot(
    path: string, iter: number, current: History, currentLL: number,
    rngSeed: number, rngCallCount: number, trace: MCMCTrace,
    alphabet: Alphabet,
    failedIter?: boolean, error?: Error,
): void {
    const snapshot: MCMCSnapshot = {
        iter,
        history: historyToCigarTree(current, undefined, alphabet),
        currentLogLikelihood: currentLL,
        rngSeed,
        rngCallCount,
        acceptanceCounts: Object.fromEntries(trace.acceptanceRates),
        errorCounts: Object.fromEntries(trace.errorCounts),
        burnInRecords: trace.burnInRecords,
        alphabet: [...alphabet],
        failedIter,
        errorMessage: error?.message,
        errorStack: error?.stack,
        timestampMs: Date.now(),
    };
    fs.writeFileSync(path, JSON.stringify(snapshot));
}

/**
 * Resume an MCMC chain from a snapshot written by `runMCMC` (either a
 * periodic checkpoint or an `errorSnapshotPath` death snapshot).
 *
 * The resumed chain reseeds with the original seed and advances the RNG
 * by `rngCallCount` calls, then starts the iteration loop at
 * `snapshot.iter + 1` (or at `snapshot.iter` for the failed-iter case,
 * so the failing proposal can be re-encountered with whatever
 * diagnostic the caller attaches via `onIterStart` / `onProposal`).
 *
 * @deprecated Prefer `resumeMCMCAsync` (ts/mcmc-runner-async.ts).
 */
export function resumeMCMC(
    snapshotPath: string,
    config: MCMCConfig,
): MCMCResult {
    const raw = fs.readFileSync(snapshotPath, 'utf-8');
    const snapshot: MCMCSnapshot = JSON.parse(raw);
    const alphabet = config.alphabet ?? snapshot.alphabet;
    if (!alphabet) {
        throw new Error('resumeMCMC: alphabet not provided and not present in snapshot');
    }
    const history = cigarTreeToHistory(snapshot.history as Record<string, any>, alphabet);
    const startIter = snapshot.failedIter ? snapshot.iter : snapshot.iter + 1;
    const resumeConfig: MCMCConfig = {
        ...config,
        seed: snapshot.rngSeed,
        resumeIter: startIter,
        resumeRngCallCount: snapshot.rngCallCount,
        alphabet,
    };
    return runMCMC(history, resumeConfig);
}

/** Streaming statistics for per-move-type wall-clock cost.  Sufficient to
 *  derive mean (sumMs / count) and stddev (sqrt(sumMsSq/count − mean²))
 *  without storing per-iter values. */
export interface MoveWallStats {
    /** Sum of per-iter wall times (ms) for this move type. */
    sumMs: number;
    /** Sum of squared per-iter wall times (ms²) for this move type. */
    sumMsSq: number;
    /** Number of iters tallied (matches acceptanceRates[move].proposed
     *  for this move type, modulo per-iter-vs-thinning timing). */
    count: number;
}

export type MCMCTrace = {
    logLikelihood: number[];
    treeDistance: number[];
    alignmentDistance: number[];
    treeHeight: number[];
    totalTreeLength: number[];
    alignmentLength: number[];
    /** Sum of all sequence lengths in the History at this thinned record
     *  (i.e. $\sum_n \len_n$ — leaf + internal + root).  Tracks ancestral-
     *  sequence-length excursions that drive O(L²) Pair-HMM DP cost
     *  fluctuations, especially relevant on hot replica chains where
     *  tempered indel HMMs propose longer alignments. */
    totalSeqLength: number[];
    /** Max sequence length over all nodes in the History at this thinned
     *  record (i.e. $\max_n \len_n$).  The single-branch DP cost driver. */
    maxSeqLength: number[];
    acceptanceRates: Map<string, { accepted: number; proposed: number }>;
    /** Per-move-type count of proposals that raised an exception inside the
     *  proposal kernel.  Distinct from "proposed but rejected": a non-zero
     *  count usually points at a structural bug in the move. */
    errorCounts: Map<string, number>;
    /** Per-move-type per-iter wall-clock summary.  Mean and stddev are
     *  derived as `sumMs/count` and `sqrt(sumMsSq/count − (sumMs/count)²)`.
     *  Lets you see e.g. "hot-chain AlignSubtree iter is 30× the cold
     *  chain's" without retaining a full per-iter timing array. */
    wallClockByMoveType: Map<string, MoveWallStats>;
    /** Number of proposals rejected by `maxInternalSeqLenRatio` (per
     *  LaTeX §"Hard cap on internal sequence lengths").  A non-zero
     *  count indicates the chain is exploring states where internal
     *  sequences exceed the configured cap; the user should review
     *  whether to widen or remove the cap.  Zero when the cap is
     *  unset. */
    lengthCapRejections: number;
    /** True if the chain exited early because `maxWallClockSeconds`
     *  was exceeded.  When set, `trace.sampledHistories.length` may be
     *  smaller than `(numIterations - burnIn) / thinning`. */
    wallClockHit: boolean;
    wallClockMs: number[];
    sampledHistories: History[];
    /** Index of the first post-burn-in entry in the trace arrays.  When
     *  burnIn is 0 this is 0; otherwise it equals the number of thinned
     *  records that were discarded. */
    burnInRecords: number;
    /** Per-iteration move type that was attempted.  Length = number of
     *  iterations (not thinned). Useful for per-move-type DB diagnostics. */
    perIterMoveType?: string[];
    /** Per-iteration accept/reject flag, parallel to perIterMoveType. */
    perIterAccepted?: boolean[];
};

export type MCMCResult = {
    trace: MCMCTrace;
    finalHistory: History;
    config: MCMCConfig;
    elapsedMs: number;
};

// ============================================================
// Tree-scaling move
// ============================================================

/**
 * Tree-scaling move: scale all branch lengths by a factor alpha.
 *
 * Samples log(alpha) ~ uniform(-A, A), then sets B'_e = alpha * B_e for all branches.
 *
 * Derivation of the kernel Hastings ratio (proposal × Jacobian; the
 * target ratio is added by the caller):
 *
 * The move is singular: it deterministically scales all n branch
 * lengths by the same α, so the chain only ever moves along the
 * 1-dim ray b_e = c · b_e^{(0)} from any starting point.  However,
 * the chain's state lives in the full n-D bl space and detailed
 * balance must hold w.r.t. a target on that n-D space.
 *
 * For a target π_full(H) = Π_e Exp(rate)(b_e) (iid per branch), the
 * marginal of `total = Σ b_e` under iid is Gamma(n, rate) — with
 * density ∝ total^{n−1} · exp(−rate·total).  For TS to be DB-correct
 * for that target, the chain's accept probability for total → α·total
 * must follow that Gamma's density ratio.  The 1-D q-ratio for the
 * singular kernel along the diagonal ray is α (computed via
 * q(b→b') = 1/(2A·b'), q(b'→b) = 1/(2A·b)), so M-H gives
 *
 *     R = π_full(αH)/π_full(H) · α · α^{n−1}
 *       = exp(−rate·(α−1)·total) · α^n
 *
 * where the α^{n−1} factor matches the (n−1) power in the Gamma
 * marginal of total.  Hence the kernel logHR (excluding the target
 * ratio that the runner adds) is **n · logα**.
 *
 * Until 2026-06-04 the implementation returned (6 − 2·n) · logα,
 * which traced to a LaTeX derivation in `doc/tex/main.tex` §"Tree-
 * scaling move" that used the augmented-Jacobian form with
 * |tree| = nseqs − 2 (an incorrect identification of the actual
 * branch count).  Existing per-state DB tests bin discrete state
 * space and were insensitive to the bl marginal, masking the bug.
 * The pure-TS + Exp prior diagnostic in
 * `_diag_ts_prior_marginal.test.ts` exposes it directly: with
 * kernel HR = n · logα, the chain converges to total ~ Gamma(n,
 * rate) and to b_e ~ Exp(rate) iid on the full space when combined
 * with branch-sliding.
 *
 * @param rng Random number generator
 * @param history Current history
 * @param logScaleBound The bound A for log(alpha) ~ uniform(-A, A)
 * @returns New history and log Hastings ratio (kernel-side: nBranches × logα)
 */
export function TreeScaling(
    rng: RandomNumberGenerator,
    history: History,
    logScaleBound: number
): { h_prime: History; logHastingsRatio: Real } {
    const logAlpha = (rng() * 2 - 1) * logScaleBound;
    const alpha = Math.exp(logAlpha);

    const newBranchLengths = new Map(history.branchLength);
    for (const [bk, len] of newBranchLengths) {
        newBranchLengths.set(bk, len * alpha);
    }

    const h_prime: History = {
        ...history,
        branchLength: newBranchLengths
    };

    // Kernel-side HR = n · logα — see comment above.
    const nBranches = history.tree.size;
    const logHastingsRatio = nBranches * logAlpha;

    return { h_prime, logHastingsRatio };
}

// ============================================================
// Branch-sliding move
// ============================================================

/**
 * Branch-sliding move: redistribute branch lengths between two adjacent branches
 * sharing an internal node.
 *
 * Samples internal node j, picks two neighbors i,k, samples u ~ uniform(0,1),
 * then sets B'_{ij} = u * (B_{ij} + B_{jk}), B'_{jk} = (1-u) * (B_{ij} + B_{jk}).
 * The proposal is symmetric, so the Hastings ratio is just P(H')/P(H).
 *
 * @param rng Random number generator
 * @param history Current history
 * @returns New history and log Hastings ratio (0, since proposal is symmetric)
 */
export function BranchSliding(
    rng: RandomNumberGenerator,
    history: History
): { h_prime: History; logHastingsRatio: Real } | null {
    const nodes = GetTreeNodes(history.tree);
    // Find internal nodes (degree >= 2)
    const internalNodes: Node[] = [];
    for (const n of nodes) {
        if (degree(n, history.tree) >= 2) {
            internalNodes.push(n);
        }
    }
    if (internalNodes.length === 0) return null;

    // Pick a random internal node j
    const j = internalNodes[Math.floor(rng() * internalNodes.length)];

    // Get all neighbors of j
    const neighbors: Node[] = [];
    for (const bk of history.tree) {
        const [u, v] = parseBranch(bk);
        if (u === j) neighbors.push(v);
        else if (v === j) neighbors.push(u);
    }
    if (neighbors.length < 2) return null;

    // Pick two distinct neighbors i, k
    const idx1 = Math.floor(rng() * neighbors.length);
    let idx2 = Math.floor(rng() * (neighbors.length - 1));
    if (idx2 >= idx1) idx2++;
    const i = neighbors[idx1];
    const k = neighbors[idx2];

    const bk_ij = makeBranchKey(i, j);
    const bk_jk = makeBranchKey(j, k);
    const l_ij = history.branchLength.get(bk_ij);
    const l_jk = history.branchLength.get(bk_jk);
    if (l_ij === undefined || l_jk === undefined) return null;

    const totalLen = l_ij + l_jk;
    const u = rng();

    const newBranchLengths = new Map(history.branchLength);
    newBranchLengths.set(bk_ij, u * totalLen);
    newBranchLengths.set(bk_jk, (1 - u) * totalLen);

    const h_prime: History = {
        ...history,
        branchLength: newBranchLengths
    };

    // Symmetric proposal: log Hastings ratio = 0
    return { h_prime, logHastingsRatio: 0 };
}

// ============================================================
// Move selection and execution
// ============================================================

function selectMove(rng: RandomNumberGenerator, weights: MCMCMoveWeights): MoveType {
    const wNniAlign = weights.nniAlign ?? 0;
    const wNni = weights.nni ?? 0;
    const total = weights.alignSubtree + weights.pruneGraftAlign + weights.pruneGraft
        + wNniAlign + wNni + weights.treeScale + weights.branchSlide;
    const r = rng() * total;
    let cumulative = 0;
    cumulative += weights.alignSubtree;
    if (r < cumulative) return 'alignSubtree';
    cumulative += weights.pruneGraftAlign;
    if (r < cumulative) return 'pruneGraftAlign';
    cumulative += weights.pruneGraft;
    if (r < cumulative) return 'pruneGraft';
    cumulative += wNniAlign;
    if (r < cumulative) return 'nniAlign';
    cumulative += wNni;
    if (r < cumulative) return 'nni';
    cumulative += weights.treeScale;
    if (r < cumulative) return 'treeScale';
    return 'branchSlide';
}

/**
 * Attempt an AlignSubtree move.  Throws on structural errors; the caller
 * decides whether to swallow.
 */
function tryAlignSubtree(
    rng: RandomNumberGenerator,
    history: History,
    params: TKF92Params,
    expansionProb: number,
    bandWidth: Integer,
    logLikelihood: (h: History) => Real,
    proposeEnvCoords?: MCMCConfig['proposeEnvCoords'],
    logEnvCoordsProposalProb?: MCMCConfig['logEnvCoordsProposalProb'],
    /** Additional log-target contribution from priors (sum over all
     *  LogTargetTerms).  Defaults to zero; non-zero values are added
     *  to the M-H accept threshold as `priorLogProb(proposed) -
     *  priorLogProb(history)`.  AlignSubtree's reported `logHR` already
     *  includes the likelihood ratio, so we add ONLY the prior delta
     *  here (not a full target delta — that would double-count). */
    priorLogProb: (h: History) => Real = () => 0,
): { h_prime: History; accepted: boolean; proposed?: History; breakdown?: unknown; logHR?: Real } {
    const [subtree, rootNode, leaves] = SampleSubtree(rng, history.tree, expansionProb);
    if (leaves.length < 2) return { h_prime: history, accepted: false };

    const filteredLeaves = leaves.filter(l => l !== rootNode);
    if (filteredLeaves.length < 2) return { h_prime: history, accepted: false };

    const nodes = new Set(GetTreeNodes(subtree));
    nodes.add(rootNode);

    let proposed: History, logHR: Real, breakdown: unknown;
    try {
        [proposed, logHR, breakdown] = AlignSubtree(
            rng, nodes, rootNode, filteredLeaves, history, bandWidth, params,
            proposeEnvCoords, logEnvCoordsProposalProb,
        );
    } catch (e) {
        if (e instanceof NoTracebackPathError) {
            // The proposal sampler had no positive-probability candidate
            // cell (Forward DP all -∞ along some branch).  Q(h'|h) = 0 → reject.
            return { h_prime: history, accepted: false, logHR: -Infinity };
        }
        throw e;
    }

    // A kernel returning an invalid history is a bug — silently rejecting
    // it produces asymmetric flux that breaks detailed balance and masks
    // the underlying kernel bug.  Per the runner's invariant (no silent
    // move-rejection except for causes explicitly on our radar), surface
    // it immediately.
    if (!isValidHistory(proposed)) {
        const reasons: string[] = [];
        isValidHistory(proposed, { logger: m => reasons.push(m) });
        throw new Error(`AlignSubtree returned an invalid history (kernel bug); silent reject would break detailed balance. Reasons: [${reasons.join('; ')}]`);
    }

    // NaN logHR silently auto-rejects (any NaN comparison is false), which
    // would cause the chain to stick at certain states.  Throw on NaN to
    // surface kernel bugs immediately.
    if (Number.isNaN(logHR)) {
        throw new Error(`AlignSubtree returned NaN logHR (proposed valid history); kernel bug.`);
    }
    // AlignSubtree returns the full M-H log acceptance ratio
    // (proposal Q-ratio + target log-likelihood ratio), matching the
    // LaTeX `\alignsubtree` algorithm at doc/tex/main.tex:2701-2704.
    // We add ONLY the prior delta here; the likelihood ratio is
    // already in `logHR`.
    const priorDelta = priorLogProb(proposed) - priorLogProb(history);
    const logAccept = logHR + priorDelta;
    if (Math.log(rng()) < logAccept) {
        return { h_prime: proposed, accepted: true, proposed, breakdown, logHR: logAccept };
    }
    return { h_prime: history, accepted: false, proposed, breakdown, logHR: logAccept };
}

/** Reachable nodes from `start` in `tree`, NOT using edges that pass through
 *  `excludedEdge`.  Used to determine which side of an edge a node sits on. */
function reachableFromExcludingEdge(
    tree: Tree, start: Node, excludedEdge: BranchKey,
): Set<Node> {
    const visited = new Set<Node>([start]);
    const queue: Node[] = [start];
    while (queue.length > 0) {
        const u = queue.shift()!;
        for (const bk of tree) {
            if (bk === excludedEdge) continue;
            const [a, b] = parseBranch(bk);
            const v = a === u ? b : (b === u ? a : null);
            if (v !== null && !visited.has(v)) {
                visited.add(v);
                queue.push(v);
            }
        }
    }
    return visited;
}

/**
 * Attempt a PruneGraft or PruneGraftAlign move.
 *
 * Implements the LaTeX `\prunegraftalign` / `\prunegraft` node selection
 * Per the LaTeX `\prunegraftalign` and `\prunegraft` Conventions (doc/tex/main.tex
 * §"Subtree prune and regraft with alignment" / §"…without alignment"):
 *
 *   - `j` is the internal node from which `x` is pruned.
 *   - `(l, n)` is the target branch, located in the connected component of
 *     `tree \ {(j, x)}` that contains `j` (i.e. on the opposite side of `j` from `x`).
 *   - `i` is the neighbor of `j` on the path from `j` to `(l, n)`.  Purely geometric;
 *     no choice of root node ρ is involved.  In particular, ρ does NOT appear in
 *     `\prunegraftalign` or `\prunegraft` and does not affect the Hastings ratio:
 *     by TKF92 reversibility (LaTeX §"The likelihood function"), the joint pair
 *     HMM and the marginal likelihood are root-independent, so any auxiliary
 *     "root" needed internally for path orientation in `\samplepaths` carries
 *     a proposal density of 1 (uniform over a state-invariant candidate set in
 *     forward and reverse), and the corresponding term in the H-R cancels.
 *   - `k` is the third neighbor of `j` (the sibling of `x` when `i` plays the
 *     role of parent).
 *   - `l` is the endpoint of `(l, n)` reachable from `j` without crossing `(l, n)`;
 *     `n` is the other.
 *
 * Sampling procedure (LaTeX §"Subtree prune and regraft with alignment", line ~3087):
 *   1. Draw `j` uniformly from internal nodes of degree ≥ 3 (probability 1/|internal|).
 *   2. Draw `x` uniformly from `j`'s three neighbors (probability 1/3).
 *   3. Compute the (i, k)-subtree (branches reachable from `j` without crossing
 *      `(j, x)`); draw the target branch uniformly from it (probability 1/|T_{ik}|).
 *   4. Identify `i` and `l` geometrically from `(j, x, target)` (deterministic).
 *
 * Length correction (LaTeX line ~3097): the Hastings ratio returned by
 * `PruneGraftAlign`/`PruneGraft` is multiplied by `l_ik / l_ln`, where `l_ik`
 * is the merged-branch length in the forward direction (= `l_ij + l_jk`).
 * This is the Jacobian of the uniform-`u` parameterisation of the new midpoint
 * position `l_lm = u * l_ln`.
 */
function tryPruneGraftMove(
    rng: RandomNumberGenerator,
    history: History,
    params: TKF92Params,
    bandWidth: Integer,
    logLikelihood: (h: History) => Real,
    withAlignment: boolean,
    /** When true, restrict the target branch set so the resulting i equals
     *  the lower-endpoint l of the target branch — i.e., the NNI / NNIA
     *  special case of SPR / SPRA (LaTeX §3.10.5).  Geometrically: the
     *  target branch must be adjacent to one of j's non-x neighbors,
     *  excluding the back-edge to j itself.  Per LaTeX line 3253, the
     *  proposal is symmetric so the topology-selection length correction
     *  is omitted. */
    nniOnly: boolean = false,
    /** Additional log-target contribution from priors.  See
     *  `tryAlignSubtree` for the semantics — PG / PGA also return the
     *  full M-H ratio including likelihoodRatio, so we add only the
     *  prior delta. */
    priorLogProb: (h: History) => Real = () => 0,
): { h_prime: History; accepted: boolean; proposed?: History; breakdown?: unknown; logHR?: Real } {
    const nodes = GetTreeNodes(history.tree);

    // Step 1: pick j uniformly from internal nodes (degree ≥ 3).
    // No root-node filter — j-eligibility is purely degree-based.
    const internalNodes: Node[] = [];
    for (const n of nodes) {
        if (degree(n, history.tree) >= 3) {
            internalNodes.push(n);
        }
    }
    if (internalNodes.length < 1) return { h_prime: history, accepted: false };
    const j = internalNodes[Math.floor(rng() * internalNodes.length)];

    // Get j's three neighbors.
    const neighbors: Node[] = [];
    for (const bk of history.tree) {
        const [u, v] = parseBranch(bk);
        if (u === j) neighbors.push(v);
        else if (v === j) neighbors.push(u);
    }
    if (neighbors.length < 3) return { h_prime: history, accepted: false };

    // Step 2: pick x uniformly from j's three neighbors.
    const xIdx = Math.floor(rng() * neighbors.length);
    const x = neighbors[xIdx];

    // Step 3: target branch must be in the (i, k)-subtree, i.e. reachable
    // from j without crossing (j, x).  Build candidate set.  For the NNI/
    // NNIA case (nniOnly === true), further restrict to branches adjacent
    // to one of j's non-x neighbors (so i = l in the resulting move; see
    // LaTeX §3.10.5).
    const reachableFromJSansX = reachableFromExcludingEdge(history.tree, j, makeBranchKey(j, x));
    const nonXNeighborSet: Set<Node> = nniOnly
        ? new Set(neighbors.filter(nb => nb !== x))
        : new Set();
    const candidateBranches: BranchKey[] = [];
    for (const bk of history.tree) {
        const [u, v] = parseBranch(bk);
        // Exclude branches adjacent to j and branches in the x-subtree.
        if (u === j || v === j) continue;
        if (!reachableFromJSansX.has(u) || !reachableFromJSansX.has(v)) continue;
        if (nniOnly) {
            // NNI constraint: target branch must have one endpoint in
            // {j's non-x neighbors}.  This forces the geometrically-derived
            // i (= the non-x neighbor of j on the path to the target) to
            // equal l (the target's near endpoint), per LaTeX line 3156.
            if (!nonXNeighborSet.has(u) && !nonXNeighborSet.has(v)) continue;
        }
        candidateBranches.push(bk);
    }
    if (candidateBranches.length === 0) return { h_prime: history, accepted: false };
    const targetBranch = candidateBranches[Math.floor(rng() * candidateBranches.length)];

    // Step 4: identify i geometrically.  i = the neighbor of j on the path from
    // j to the target branch.  Equivalently, the unique non-x neighbor of j
    // whose "without-(j,nb)" reachable set intersects the target branch.
    const [tEndA, tEndB] = parseBranch(targetBranch);
    let i: Node | null = null;
    for (const nb of neighbors) {
        if (nb === x) continue;
        const reachable = reachableFromExcludingEdge(history.tree, nb, makeBranchKey(j, nb));
        if (reachable.has(tEndA) || reachable.has(tEndB)) {
            i = nb;
            break;
        }
    }
    if (i === null) return { h_prime: history, accepted: false };
    // k is the remaining neighbor (not i, not x).
    const k = neighbors.find(nb => nb !== i && nb !== x)!;

    // Identify l, n: l is the endpoint of targetBranch reachable from j
    // without crossing targetBranch.
    const reachableFromJ = reachableFromExcludingEdge(history.tree, j, targetBranch);
    let l: Node, n: Node;
    if (reachableFromJ.has(tEndA)) {
        l = tEndA; n = tEndB;
    } else if (reachableFromJ.has(tEndB)) {
        l = tEndB; n = tEndA;
    } else {
        // Both endpoints reachable only via targetBranch — shouldn't happen for a tree.
        return { h_prime: history, accepted: false };
    }

    // Sample graft position: l_lm = u * l_ln (uniform u ∈ [0, 1]).
    const l_ln = history.branchLength.get(targetBranch)!;
    const u = rng();
    const l_lm = u * l_ln;
    const l_jx = history.branchLength.get(makeBranchKey(j, x))!;
    const l_mx = l_jx; // Keep x's branch length the same.

    // Length correction factor: l_ln / l_ik per the RJMCMC Jacobian
    // derivation (LaTeX §"Subtree prune and regraft" / line ~3185).  Per
    // LaTeX line 3253, the NNI/NNIA topology selection is symmetric so the
    // correction is omitted in that case.
    const l_ij = history.branchLength.get(makeBranchKey(i, j))!;
    const l_jk = history.branchLength.get(makeBranchKey(j, k))!;
    const logLengthCorrection = nniOnly
        ? 0
        : Math.log(l_ln) - Math.log(l_ij + l_jk);

    // PruneGraftAlign and PruneGraft both return the full M-H log
    // acceptance ratio (matching the LaTeX `\prunegraftalign` and
    // `\prunegraft` algorithms).  We only fold in the topology-
    // selection length-correction here; no extra target-ratio.
    if (withAlignment) {
        let result;
        try {
            result = PruneGraftAlign(
                rng, i, j, x, l, n, history, l_lm, l_mx, bandWidth, params
            );
        } catch (e) {
            if (e instanceof NoTracebackPathError) {
                // Q(h'|h) = 0 (sampler had no positive-probability cell) → reject.
                return { h_prime: history, accepted: false, logHR: -Infinity };
            }
            throw e;
        }
        if (!isValidHistory(result.h_prime)) {
            const reasons: string[] = [];
            isValidHistory(result.h_prime, { logger: m => reasons.push(m) });
            throw new Error(`PruneGraftAlign returned an invalid history (kernel bug); silent reject would break detailed balance. Reasons: [${reasons.join('; ')}]`);
        }
        const priorDelta = priorLogProb(result.h_prime) - priorLogProb(history);
        const logAccept = result.logHastingsRatio + logLengthCorrection + priorDelta;
        if (Number.isNaN(logAccept)) {
            throw new Error(`PruneGraftAlign returned NaN logHR (proposed valid history); kernel bug.`);
        }
        if (Math.log(rng()) < logAccept) {
            return { h_prime: result.h_prime, accepted: true, proposed: result.h_prime, logHR: logAccept };
        }
        return { h_prime: history, accepted: false, proposed: result.h_prime, logHR: logAccept };
    } else {
        const result = PruneGraft(
            rng, i, j, x, l, n, history, l_lm, l_mx, params
        );
        if (!isValidHistory(result.h_prime)) {
            const reasons: string[] = [];
            isValidHistory(result.h_prime, { logger: m => reasons.push(m) });
            throw new Error(`PruneGraft returned an invalid history (kernel bug); silent reject would break detailed balance. Reasons: [${reasons.join('; ')}]`);
        }
        const priorDelta = priorLogProb(result.h_prime) - priorLogProb(history);
        const logAccept = result.logHastingsRatio + logLengthCorrection + priorDelta;
        if (Number.isNaN(logAccept)) {
            throw new Error(`PruneGraft returned NaN logHR (proposed valid history); kernel bug.`);
        }
        if (Math.log(rng()) < logAccept) {
            return { h_prime: result.h_prime, accepted: true, proposed: result.h_prime, logHR: logAccept };
        }
        return { h_prime: history, accepted: false, proposed: result.h_prime, logHR: logAccept };
    }
}

// ============================================================
// Main runner
// ============================================================

/**
 * Run an MCMC chain on an evolutionary history.
 *
 * @deprecated Prefer `runMCMCAsync` (ts/mcmc-runner-async.ts).  The
 * sync runner stays available for diagnostics that explicitly want
 * the sync MCMCTrace shape (treeDistance, alignmentDistance,
 * wallClockMs, sampledHistories+wallClockByMoveType etc.), but
 * production callers (CLI, SBC harness, replica orchestrator) have
 * all migrated.  See `doc/plans/webgpu-port.md` §11.bis.
 *
 * @param initialHistory Starting history
 * @param config MCMC configuration
 * @returns MCMC result with trace, final history, and timing
 */
export function runMCMC(initialHistory: History, config: MCMCConfig): MCMCResult {
    // If resuming, fast-forward the RNG to the recorded call count.  Otherwise
    // build a fresh RNG from the seed and wrap with a counter.
    const baseRng = config.resumeRngCallCount && config.resumeRngCallCount > 0
        ? fastForwardRNG(config.seed, config.resumeRngCallCount)
        : seededRNG(config.seed);
    const rng: CountedRNG = withCallCount(baseRng);
    // Note: rng.getCallCount() reports calls since wrapper init, NOT
    // absolute calls since seed.  Snapshots add `config.resumeRngCallCount`
    // to recover the absolute count.
    const logLikelihood = makeTKFLogLikelihood(config.params);
    // ── Prior terms ───────────────────────────────────────────────────────
    // Sum of all term log-probs at a given history.  When no terms are
    // configured this is a constant-zero closure (back-compatible).  The
    // chain target is `logLikelihood(h) + priorLogProb(h)`; move accept
    // tests adjust accordingly (see tryAlignSubtree / tryPruneGraftMove
    // and the TS/BS accept paths below).
    const terms = config.terms ?? [];
    const priorLogProb = terms.length === 0
        ? (_h: History): Real => 0
        : (h: History): Real => sumTermLogProbs(terms, chainStateFromHistory(h));
    // Config-load compatibility check: every enabled History operator must
    // preserve every constraint required by any term.  Catches e.g.
    // enabling PG / PGA under an ultrametric tree prior.
    if (terms.length > 0) {
        const enabledOps: { name: string; constraints: MoveConstraints }[] = [];
        const w = config.moveWeights;
        if (w.alignSubtree     > 0) enabledOps.push({ name: 'alignSubtree',     constraints: { preserves: ['fixedTotalBranchLength'] } });
        if (w.pruneGraftAlign  > 0) enabledOps.push({ name: 'pruneGraftAlign',  constraints: { preserves: ['fixedTotalBranchLength'] } });
        if (w.pruneGraft       > 0) enabledOps.push({ name: 'pruneGraft',       constraints: { preserves: ['fixedTotalBranchLength'] } });
        if ((w.nniAlign ?? 0)  > 0) enabledOps.push({ name: 'nniAlign',         constraints: { preserves: ['fixedTotalBranchLength'] } });
        if ((w.nni ?? 0)       > 0) enabledOps.push({ name: 'nni',              constraints: { preserves: ['fixedTotalBranchLength'] } });
        if (w.treeScale        > 0) enabledOps.push({ name: 'treeScale',        constraints: { preserves: [] } });
        if (w.branchSlide      > 0) enabledOps.push({ name: 'branchSlide',      constraints: { preserves: ['fixedTotalBranchLength'] } });
        checkMoveCompatibility(terms, enabledOps);
    }
    const burnIn = Math.max(0, config.burnIn ?? 0);
    void config.strictMoves;  // accepted but ignored; see MCMCConfig.strictMoves
    const snapshotPath = config.snapshotPath;
    const snapshotInterval = config.snapshotInterval ?? 0;
    const errorSnapshotPath = config.errorSnapshotPath;
    const startIter = config.resumeIter ?? 0;
    const progressInterval = config.progressInterval ?? 0;
    const progressLabel = config.progressLabel ?? '';
    if ((snapshotPath || errorSnapshotPath) && !config.alphabet) {
        throw new Error('runMCMC: snapshotPath or errorSnapshotPath requires `alphabet`');
    }

    const moveTypes: MoveType[] = [
        'alignSubtree', 'pruneGraftAlign', 'pruneGraft', 'nniAlign', 'nni', 'treeScale', 'branchSlide',
    ];
    const trace: MCMCTrace = {
        logLikelihood: [],
        treeDistance: [],
        alignmentDistance: [],
        treeHeight: [],
        totalTreeLength: [],
        alignmentLength: [],
        totalSeqLength: [],
        maxSeqLength: [],
        acceptanceRates: new Map(moveTypes.map(m => [m, { accepted: 0, proposed: 0 }])),
        errorCounts: new Map(moveTypes.map(m => [m, 0])),
        wallClockByMoveType: new Map(moveTypes.map(m => [m, { sumMs: 0, sumMsSq: 0, count: 0 }])),
        lengthCapRejections: 0,
        wallClockHit: false,
        wallClockMs: [],
        sampledHistories: [],
        burnInRecords: 0,
        perIterMoveType: config.recordPerIter ? [] : undefined,
        perIterAccepted: config.recordPerIter ? [] : undefined,
    };

    let current = initialHistory;
    let currentLL = logLikelihood(current);
    // Prior log-density at the current history.  Updated alongside
    // `currentLL` after every accepted move.  Zero when terms is empty.
    let currentPrior = priorLogProb(current);
    const startTime = Date.now();

    // Reference history root for RF distance
    const refRoot = config.referenceHistory
        ? Math.max(...Array.from(GetTreeNodes(config.referenceHistory.tree)))
        : undefined;
    const refNames = config.referenceHistory?.nodeName.nodeToName;

    // Optional hard cap on internal-node sequence length (per LaTeX
    // §"Hard cap on internal sequence lengths").  Pre-computed once from
    // the initial history's leaves; leaf lengths are observation-fixed
    // across moves, so the cap value is invariant.  Default ratio is 2,
    // applied unconditionally as a cheap safety net against heavy-tail
    // truth lengths (see field doc).
    const ratio = config.maxInternalSeqLenRatio ?? 2;
    if (ratio < 1) {
        throw new Error(`maxInternalSeqLenRatio must be >= 1; got ${ratio}`);
    }
    let maxLeafLen = 0;
    for (const [n, len] of initialHistory.seqLen.entries()) {
        if (degree(n, initialHistory.tree) === 1 && len > maxLeafLen) {
            maxLeafLen = len;
        }
    }
    const lengthCap: number = ratio * maxLeafLen;
    const absSeqCap = config.maxSeqLength ?? Infinity;
    if (Number.isFinite(absSeqCap) && absSeqCap < 1) {
        throw new Error(`maxSeqLength must be >= 1; got ${absSeqCap}`);
    }
    /** True iff every node length in h is <= lengthCap (ratio cap on
     *  internals) AND <= absSeqCap (hard absolute cap on all).  When
     *  both caps are Infinity, always true. */
    const respectsLengthCap = (h: History): boolean => {
        if (Number.isFinite(absSeqCap)) {
            for (const L of h.seqLen.values()) if (L > absSeqCap) return false;
        }
        if (!Number.isFinite(lengthCap)) return true;
        for (const [n, len] of h.seqLen.entries()) {
            if (len > lengthCap && degree(n, h.tree) !== 1) {
                return false;
            }
        }
        return true;
    };

    // Loop is wrapped so that an exception at iter `iter` triggers a
    // dump of `(current, currentLL, rng.getCallCount(), iter)` to
    // `errorSnapshotPath` before the throw escapes — which lets
    // `resumeMCMC(errorSnapshotPath, configWithDiagnostic)` re-encounter
    // the same failure with diagnostic hooks attached.
    let currentIter = startIter;
    const wallClockCapMs = (config.maxWallClockSeconds ?? 1800) * 1000;
    const wallClockStartMs = Date.now();
    // #174: route proposal-kernel SMIDE Forwards through linear-space strips for
    // this run when a finite budget is configured; restored in the finally below.
    const prevForwardMemoryBudget = getForwardMemoryBudget();
    setForwardMemoryBudget(config.forwardMemoryBudget ?? Infinity);
    try {
    for (let iter = startIter; iter < config.numIterations; iter++) {
        if (Number.isFinite(wallClockCapMs) && Date.now() - wallClockStartMs > wallClockCapMs) {
            trace.wallClockHit = true;
            currentIter = iter;
            break;
        }
        currentIter = iter;
        // Capture rng call count BEFORE move-selection draw, so that
        // fastForwardRNG(seed, rngCallCountBefore) replays the exact
        // RNG state at the start of this proposal (move-type draw + kernel).
        // Note: when resuming, the absolute rng call count is offset by
        // `config.resumeRngCallCount` (we re-seeded and fast-forwarded).
        const rngCallCountBefore = rng.getCallCount() + (config.resumeRngCallCount ?? 0);
        const moveType = selectMove(rng, config.moveWeights);
        const stats = trace.acceptanceRates.get(moveType)!;
        stats.proposed++;

        if (config.onIterStart) {
            config.onIterStart(iter, moveType, current);
        }

        // Move kernel exceptions are always propagated.  A move kernel
        // detecting a violation of its input contract or invariants is a
        // bug (in the kernel, or in the chain state it received), not a
        // legitimate rejection — silently turning it into a rejection
        // produces asymmetric flux that breaks detailed balance.  The
        // previous strictMoves: false silent-swallow path has been
        // removed; any kernel-internal throw escapes the runner.
        const h_pre = current;
        const iterStartMs = Date.now();
        let result: { h_prime: History; accepted: boolean; proposed?: History; breakdown?: unknown; logHR?: Real } | null = null;
        switch (moveType) {
            case 'alignSubtree':
                result = tryAlignSubtree(
                    rng, current, config.params,
                    config.subtreeExpansionProb, config.bandWidth, logLikelihood,
                    config.proposeEnvCoords, config.logEnvCoordsProposalProb,
                    priorLogProb,
                );
                break;

            case 'pruneGraftAlign':
                result = tryPruneGraftMove(
                    rng, current, config.params,
                    config.bandWidth, logLikelihood, true, false, priorLogProb,
                );
                break;

            case 'pruneGraft':
                result = tryPruneGraftMove(
                    rng, current, config.params,
                    config.bandWidth, logLikelihood, false, false, priorLogProb,
                );
                break;

            case 'nniAlign':
                result = tryPruneGraftMove(
                    rng, current, config.params,
                    config.bandWidth, logLikelihood, true, true, priorLogProb,
                );
                break;

            case 'nni':
                result = tryPruneGraftMove(
                    rng, current, config.params,
                    config.bandWidth, logLikelihood, false, true, priorLogProb,
                );
                break;

            case 'treeScale': {
                const tsResult = TreeScaling(rng, current, config.logScaleBound);
                const newLL = logLikelihood(tsResult.h_prime);
                const newPrior = priorLogProb(tsResult.h_prime);
                const logAccept = tsResult.logHastingsRatio
                    + (newLL - currentLL) + (newPrior - currentPrior);
                if (Number.isNaN(logAccept)) {
                    throw new Error(`TreeScaling returned NaN logAccept; kernel bug.`);
                }
                if (Math.log(rng()) < logAccept) {
                    result = { h_prime: tsResult.h_prime, accepted: true, proposed: tsResult.h_prime, logHR: logAccept };
                    currentLL = newLL;
                    currentPrior = newPrior;
                } else {
                    result = { h_prime: current, accepted: false, proposed: tsResult.h_prime, logHR: logAccept };
                }
                break;
            }

            case 'branchSlide': {
                const bsResult = BranchSliding(rng, current);
                // BranchSliding returns null only when the tree has no
                // internal nodes (degree ≥ 2).  Such topologies cannot
                // arise mid-chain from any of our move kernels, since
                // they preserve binary-tree structure.  If null fires,
                // it's a kernel/tree-state invariant violation — surface
                // it rather than silently rejecting (per the runner's
                // no-silent-reject invariant).
                if (!bsResult) {
                    throw new Error(`BranchSliding returned null on a tree that should have internal nodes (kernel/state invariant violation); silent reject would break detailed balance.`);
                }
                const newLL = logLikelihood(bsResult.h_prime);
                const newPrior = priorLogProb(bsResult.h_prime);
                const logAccept = bsResult.logHastingsRatio
                    + (newLL - currentLL) + (newPrior - currentPrior);
                if (Number.isNaN(logAccept)) {
                    throw new Error(`BranchSliding returned NaN logAccept; kernel bug.`);
                }
                if (Math.log(rng()) < logAccept) {
                    result = { h_prime: bsResult.h_prime, accepted: true, proposed: bsResult.h_prime, logHR: logAccept };
                    currentLL = newLL;
                    currentPrior = newPrior;
                } else {
                    result = { h_prime: current, accepted: false, proposed: bsResult.h_prime, logHR: logAccept };
                }
                break;
            }
        }

        // Per-iter wall-clock tally by move type.  Captures the kernel cost
        // before the post-kernel bookkeeping below, so the timing reflects
        // the actual sampling work, not the per-iter overhead.
        const iterMs = Date.now() - iterStartMs;
        const wallStats = trace.wallClockByMoveType.get(moveType)!;
        wallStats.sumMs += iterMs;
        wallStats.sumMsSq += iterMs * iterMs;
        wallStats.count += 1;

        // Hard internal-sequence-length cap (per LaTeX §"Hard cap on
        // internal sequence lengths").  Applied as a post-proposal
        // override: any otherwise-accepted move whose proposed history
        // violates the cap is reverted to rejection.  This implements
        // the truncated-target indicator from the LaTeX without changing
        // the per-kernel proposal density (the cap multiplies both
        // numerator and denominator of the M-H ratio by the same
        // indicator on the bounded region, and zeros it elsewhere).
        if (result && result.accepted && !respectsLengthCap(result.h_prime)) {
            result.accepted = false;
            trace.lengthCapRejections++;
        }

        if (result) {
            if (result.accepted) {
                stats.accepted++;
                current = result.h_prime;
                // Update cached log-likelihood + prior for alignment/topology
                // moves.  TS / BS update both inline in their accept blocks.
                if (moveType !== 'treeScale' && moveType !== 'branchSlide') {
                    currentLL = logLikelihood(current);
                    currentPrior = priorLogProb(current);
                }
            }
        }

        if (config.recordPerIter) {
            trace.perIterMoveType!.push(moveType);
            trace.perIterAccepted!.push(result?.accepted ?? false);
        }

        if (config.onProposal && result?.proposed !== undefined) {
            config.onProposal(h_pre, result.proposed, iter, moveType, result.accepted, result.breakdown, rngCallCountBefore);
        }

        if (config.onSample) {
            config.onSample(current, iter, moveType, result?.accepted ?? false);
        }

        // Record trace at thinning intervals
        if ((iter + 1) % config.thinning === 0) {
            if (iter < burnIn) {
                // During burn-in, count records but do not append to the trace.
                trace.burnInRecords++;
                continue;
            }
            trace.logLikelihood.push(currentLL);
            trace.wallClockMs.push(Date.now() - startTime);

            // Per-parameter summaries
            trace.treeHeight.push(treeHeight(current));
            trace.totalTreeLength.push(totalTreeLength(current));
            trace.alignmentLength.push(totalAlignmentLength(current));
            // Sequence-length excursion tracking.  Σ_n L_n and max_n L_n.
            // For an empty seqLen map (degenerate), default both to 0.
            let totalLen = 0, maxLen = 0;
            for (const len of current.seqLen.values()) {
                totalLen += len;
                if (len > maxLen) maxLen = len;
            }
            trace.totalSeqLength.push(totalLen);
            trace.maxSeqLength.push(maxLen);

            // Store sampled history for split-frequency diagnostics
            if (!config.skipSampledHistoriesStorage) {
                trace.sampledHistories.push(current);
            }

            if (config.referenceHistory && refRoot !== undefined && refNames) {
                const curRoot = Math.max(...Array.from(GetTreeNodes(current.tree)));
                const curNames = current.nodeName.nodeToName;
                trace.treeDistance.push(
                    robinsonFouldsDistance(
                        config.referenceHistory.tree, refRoot, refNames,
                        current.tree, curRoot, curNames
                    )
                );
                trace.alignmentDistance.push(
                    alignmentDistance(config.referenceHistory, current)
                );
            } else {
                trace.treeDistance.push(0);
                trace.alignmentDistance.push(0);
            }
        }

        // Periodic snapshot (after the iter is fully processed).
        if (snapshotPath && snapshotInterval > 0 && (iter + 1) % snapshotInterval === 0) {
            writeSnapshot(
                snapshotPath, iter, current, currentLL,
                config.seed, rng.getCallCount() + (config.resumeRngCallCount ?? 0),
                trace, config.alphabet!,
            );
        }
        // Stream progress to stderr (bypasses jest's stdout buffering).
        if (progressInterval > 0 && (iter + 1) % progressInterval === 0) {
            let totalProp = 0, totalAcc = 0;
            for (const s of trace.acceptanceRates.values()) {
                totalProp += s.proposed; totalAcc += s.accepted;
            }
            const accRate = totalProp > 0 ? totalAcc / totalProp : 0;
            const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
            const prefix = progressLabel ? `[${progressLabel}] ` : '';
            process.stderr.write(
                `${prefix}iter=${iter + 1}/${config.numIterations} ` +
                `logL=${currentLL.toFixed(3)} accept=${accRate.toFixed(3)} ` +
                `wall=${elapsed}s\n`,
            );
        }
    }
    } catch (e) {
        if (errorSnapshotPath && config.alphabet) {
            try {
                writeSnapshot(
                    errorSnapshotPath, currentIter, current, currentLL,
                    config.seed, rng.getCallCount() + (config.resumeRngCallCount ?? 0),
                    trace, config.alphabet,
                    true, e instanceof Error ? e : new Error(String(e)),
                );
            } catch (writeErr) {
                // Don't shadow the original error if the snapshot writer fails.
                // eslint-disable-next-line no-console
                console.error('Failed to write error snapshot:', writeErr);
            }
        }
        throw e;
    } finally {
        setForwardMemoryBudget(prevForwardMemoryBudget);
    }

    return {
        trace,
        finalHistory: current,
        config,
        elapsedMs: Date.now() - startTime,
    };
}
