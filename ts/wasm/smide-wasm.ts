/**
 * WASM-accelerated SMIDE Forward DP with TS fallback.
 *
 * `makeSmideForward(jointHMM, x, y, guidepair, K, envCoords)` returns a
 * `SmideForwardLike` object that exposes the same `getLogF`,
 * `getLogForward`, and `traceback(rng)` interface as the in-process TS
 * `SmideForwardMatrix`.  When the rust/pkg WASM artifact is present
 * and the envelope arguments are well-formed, the inner Forward DP
 * runs in Rust+WASM; the stochastic traceback stays in TS via
 * `smideTraceback` (bit-equivalent RNG semantics).
 *
 * The three envelope variants mirror `MakeEnvelope` in
 * `ts/history.ts`:
 *
 * - `K === Infinity && envCoords === null` → `FullEnvelope`.
 * - `K !== Infinity && envCoords === null` → `AlignmentBandedEnvelope`.
 * - `envCoords !== null` → `LocalAlignmentEnvelope`.
 *
 * Opt out of WASM at runtime by setting `EVOLMOVES_DISABLE_WASM=1`.
 */
import { getWasmModuleSync } from './wasm-loader';
import { debugFlag, DEBUG_CHANNELS } from '../debug-flags';
import { getBackend } from '../backend-policy';
import { timedAsync, bumpPerf } from '../perf-counters';
import { Integer, Real, RandomNumberGenerator, Util } from '../mathutil';
import { ForkedRng } from '../rng';
import {
    SmideStateIndex,
    SmideStatePath,
    smideTraceback,
    MostProbableStatePath,
    forwardLikelihoodLinearSpace,
    smideForwardTracebackLinearSpace,
} from '../smide';
import { buildProbspaceForwardMatrix, buildProbspaceForwardMatrixEnveloped, ProbspaceForwardMatrix, smideProbspaceLogForwardLinear } from '../smide-probspace';
import { smideProbspaceForwardTraceback } from '../smide-probspace-traceback';
import { LogProfile, StatePath } from '../hmm';
import type { WebGPUHost } from '../webgpu/host';
import { AlignmentEnvelope } from '../envelope';
import { TKF92JointPairHMM } from '../tkf';
import { PairwiseAlignment } from '../pairalign';
import { MakeEnvelope, PairwiseEnvelopeCoordinates, isMinimalPairwiseEnvelope } from '../history';
import { getForwardThresholds } from '../forward-thresholds';
import { forwardGpuEnabled } from '../gpu-policy';
import { recordTier } from '../tier-usage';

interface WasmSmideMatrix {
    get_log_forward(): number;
    get_log_f(i: number, j: number, state: number): number;
    lx(): number;
    ly(): number;
    free?: () => void;
}

/** Result of a linear-space WASM traceback: the S…E state path + its logProb. */
interface WasmLinSpaceTraceback {
    path(): Uint8Array;
    log_prob(): number;
    free?: () => void;
}

/** The stateful linear-space (rolling-strip) WASM Forward.  Exposes only the
 *  absorbing-state normalizer (both conventions) + a stochastic traceback —
 *  interior cell reads are unsupported under the linear-memory budget. */
interface WasmLinSpaceMatrix {
    get_log_forward(): number;
    get_internal_forward(): number;
    traceback(rng: RandomNumberGenerator): WasmLinSpaceTraceback;
    free?: () => void;
}

interface WasmModule {
    smide_forward_full_wasm(
        log_trans: Float64Array,
        log_sub: Float64Array,
        log_ins: Float64Array,
        log_del: Float64Array,
        x_log_profile: Float64Array,
        y_log_profile: Float64Array,
        alphabet_size: number,
        block_size: number,
        lx: number,
        ly: number,
    ): WasmSmideMatrix | undefined;
    /** Rescaled-probspace FULL-envelope Forward (log→prob consolidation, Window 3): the
     *  transcendental-free analog of `smide_forward_full_wasm`, exposing the same
     *  get_log_forward/get_log_f/lx/ly (so it backs a WasmBackedForward unchanged). */
    smide_probspace_forward_full_wasm(
        log_trans: Float64Array,
        log_sub: Float64Array,
        log_ins: Float64Array,
        log_del: Float64Array,
        x_log_profile: Float64Array,
        y_log_profile: Float64Array,
        alphabet_size: number,
        block_size: number,
        lx: number,
        ly: number,
    ): WasmSmideMatrix | undefined;
    smide_forward_banded_wasm(
        log_trans: Float64Array,
        log_sub: Float64Array,
        log_ins: Float64Array,
        log_del: Float64Array,
        x_log_profile: Float64Array,
        y_log_profile: Float64Array,
        alphabet_size: number,
        block_size: number,
        lx: number,
        ly: number,
        pair_xs: Uint32Array,
        pair_ys: Uint32Array,
        bandwidth: number,
    ): WasmSmideMatrix | undefined;
    /** Rescaled-probspace BANDED Forward (Window 3 band swap): same signature + TS surface as
     *  smide_forward_banded_wasm; value-consistent to ~1e-12 (DB-safe). */
    smide_probspace_forward_banded_wasm(
        log_trans: Float64Array,
        log_sub: Float64Array,
        log_ins: Float64Array,
        log_del: Float64Array,
        x_log_profile: Float64Array,
        y_log_profile: Float64Array,
        alphabet_size: number,
        block_size: number,
        lx: number,
        ly: number,
        pair_xs: Uint32Array,
        pair_ys: Uint32Array,
        bandwidth: number,
    ): WasmSmideMatrix | undefined;
    smide_forward_local_wasm(
        log_trans: Float64Array,
        log_sub: Float64Array,
        log_ins: Float64Array,
        log_del: Float64Array,
        x_log_profile: Float64Array,
        y_log_profile: Float64Array,
        alphabet_size: number,
        block_size: number,
        lx: number,
        ly: number,
        x1: number,
        y1: number,
        x2: number,
        y2: number,
        inside_pair_xs: Uint32Array,
        inside_pair_ys: Uint32Array,
        bandwidth: number,
        outside_state_path: Uint8Array,
    ): WasmSmideMatrix | undefined;
    /** Rescaled-probspace LOCAL Forward (Window 3 band swap): same signature + TS surface as
     *  smide_forward_local_wasm; value-consistent to ~1e-12 (DB-safe). */
    smide_probspace_forward_local_wasm(
        log_trans: Float64Array,
        log_sub: Float64Array,
        log_ins: Float64Array,
        log_del: Float64Array,
        x_log_profile: Float64Array,
        y_log_profile: Float64Array,
        alphabet_size: number,
        block_size: number,
        lx: number,
        ly: number,
        x1: number,
        y1: number,
        x2: number,
        y2: number,
        inside_pair_xs: Uint32Array,
        inside_pair_ys: Uint32Array,
        bandwidth: number,
        outside_state_path: Uint8Array,
    ): WasmSmideMatrix | undefined;
    smide_linspace_forward_full_wasm(
        log_trans: Float64Array,
        log_sub: Float64Array,
        log_ins: Float64Array,
        log_del: Float64Array,
        x_log_profile: Float64Array,
        y_log_profile: Float64Array,
        alphabet_size: number,
        lx: number,
        ly: number,
        budget: number,
    ): WasmLinSpaceMatrix | undefined;
    // FULL-envelope probspace linear-space forward (transcendental-free); same TS
    // surface as WasmLinSpaceMatrix (get_log_forward/get_internal_forward/traceback).
    smide_probspace_linspace_forward_full_wasm(
        log_trans: Float64Array,
        log_sub: Float64Array,
        log_ins: Float64Array,
        log_del: Float64Array,
        x_log_profile: Float64Array,
        y_log_profile: Float64Array,
        alphabet_size: number,
        lx: number,
        ly: number,
        budget: number,
    ): WasmLinSpaceMatrix | undefined;
    smide_linspace_forward_banded_wasm(
        log_trans: Float64Array,
        log_sub: Float64Array,
        log_ins: Float64Array,
        log_del: Float64Array,
        x_log_profile: Float64Array,
        y_log_profile: Float64Array,
        alphabet_size: number,
        lx: number,
        ly: number,
        pair_xs: Uint32Array,
        pair_ys: Uint32Array,
        bandwidth: number,
        budget: number,
    ): WasmLinSpaceMatrix | undefined;
    smide_linspace_forward_local_wasm(
        log_trans: Float64Array,
        log_sub: Float64Array,
        log_ins: Float64Array,
        log_del: Float64Array,
        x_log_profile: Float64Array,
        y_log_profile: Float64Array,
        alphabet_size: number,
        lx: number,
        ly: number,
        x1: number,
        y1: number,
        x2: number,
        y2: number,
        inside_pair_xs: Uint32Array,
        inside_pair_ys: Uint32Array,
        bandwidth: number,
        outside_state_path: Uint8Array,
        budget: number,
    ): WasmLinSpaceMatrix | undefined;
}

/** The shared loader, narrowed to this shim's kernel surface.  Node: lazily
 *  requires rust/pkg on first call.  Browser: returns the module initialised by
 *  initBrowserWasm() (throws if called pre-init — see wasm-loader). */
function loadSmideWasm(): WasmModule | null {
    return getWasmModuleSync() as WasmModule | null;
}

let forceTsFallback = false;
export function setForceTsFallback(v: boolean): void {
    forceTsFallback = v;
}

// SMIDE Forward memory budget (envelope-cell count).  When finite,
// makeSmideForward / makeSmideForwardAsync return a linear-space-backed
// forward (O(SMIDE·min(Lx,Ly)) rolling-strip memory) instead of materializing
// the full O(Lx·Ly) matrix: the alignment path is sampled by
// smideForwardTracebackLinearSpace and the reverse-move normalizer is read
// from forwardLikelihoodLinearSpace.  Infinity (default) preserves the
// WGSL > WASM > TS full-matrix path bit-for-bit.  This is a run-scoped knob,
// like setForceTsFallback: the MCMC runners set it from
// MCMCConfig.forwardMemoryBudget and restore it in a finally.
let forwardMemoryBudget = Infinity;
export function setForwardMemoryBudget(b: number): void { forwardMemoryBudget = b; }
export function getForwardMemoryBudget(): number { return forwardMemoryBudget; }

export function wasmAvailable(): boolean {
    if (forceTsFallback) return false;
    if (getBackend() === 'ts') return false;
    return loadSmideWasm() !== null;
}

/** Uniform interface for either WASM-backed or TS-backed forward matrix. */
export interface SmideForwardLike {
    getLogF(i: Integer, j: Integer, state: SmideStateIndex): Real;
    getLogForward(): Real;
    traceback(rng: RandomNumberGenerator): { path: StatePath; logProb: Real };
    /** Release any backing native/WASM memory immediately.  REQUIRED in
     *  hot loops (MCMC proposals): the wasm-bindgen FinalizationRegistry only
     *  reclaims WASM linear memory when the JS GC runs, and the GC triggers on
     *  JS-heap pressure — NOT on WASM-memory pressure — so per-proposal WASM
     *  matrices accumulate until `memory.grow` fails ("RuntimeError:
     *  unreachable").  Callers MUST `free?.()` after the last read.  No-op for
     *  pure-TS backings. */
    free?(): void;
    /** #22: async stochastic sample, present ONLY on the GPU linear-space
     *  backing (whose true sampler is async — it awaits GPU strip read-backs).
     *  Returns the path AND its proposal log-density from the SAME f32 mechanism,
     *  so it pairs with {@link scoreAsync} to the last bit (DB-exact).  Async
     *  proposal kernels MUST prefer this over the sync {@link traceback} when it
     *  is present (mixing an f32 sample with an f64 score breaks detailed
     *  balance — Q_used != Q_actual). */
    sampleAsync?(rng: ForkedRng): Promise<{ path: StatePath; logProb: Real }>;
    /** #22: async reverse-move density — the log probability that
     *  {@link sampleAsync} produces `path`, via the reverse-cut-replay over the
     *  same f32 GPU strips.  Present iff `sampleAsync` is.  `scoreAsync(sampled)
     *  === sampled.logProb` to f32 tolerance (proven by run-smide-linspace-parity).
     *  Replaces the full-matrix `logTransProb + logOddsEmit − getLogF(E)` formula
     *  on the GPU linear-space path. */
    scoreAsync?(path: SmideStatePath): Promise<Real>;
}

class WasmBackedForward implements SmideForwardLike {
    private wasm: WasmSmideMatrix;
    private logTrans: Real[][];
    private lxVal: number;
    private lyVal: number;

    constructor(wasm: WasmSmideMatrix, logTrans: Real[][]) {
        this.wasm = wasm;
        this.logTrans = logTrans;
        this.lxVal = wasm.lx();
        this.lyVal = wasm.ly();
    }

    getLogF(i: Integer, j: Integer, state: SmideStateIndex): Real {
        return this.wasm.get_log_f(i, j, state);
    }

    getLogForward(): Real {
        return this.wasm.get_log_forward();
    }

    traceback(rng: RandomNumberGenerator): { path: StatePath; logProb: Real } {
        return smideTraceback(
            this.lxVal,
            this.lyVal,
            (i, j, s) => this.wasm.get_log_f(i, j, s),
            this.logTrans,
            rng,
        );
    }

    /** Release the wasm-bindgen matrix's WASM linear memory now.  Idempotent
     *  (wasm-bindgen `free()` nulls the ptr).  See SmideForwardLike.free. */
    free(): void {
        this.wasm.free?.();
    }
}

/**
 * FULL-envelope rescaled-probability-space SMIDE Forward — the TS drop-in for the
 * log-space full-matrix {@link SmideForwardMatrix}, materializing the O(Lx·Ly)
 * matrix ONCE in linear probability space (per-row rescale) instead of log space,
 * so the DP hot loop is transcendental-free (~1.9–8.8× the log kernel;
 * doc/findings/probspace-conversion-2026-07-13.md, "Window 3").
 *
 * The three externally-used reads all come from the single retained matrix, so the
 * sampler (`traceback`) and its normalizer (`getLogForward` / the internal
 * `getLogF(Lx,Ly,E)` that logAlignNodesProb divides by) are mutually consistent to
 * ~1e-13 — detailed-balance-safe by the same-forward proof (the probspace value
 * matches log to ~1e-12, and `traceback` reuses the identical {@link smideTraceback}
 * walk on the probspace F, so for a given rng it samples the path the log full-matrix
 * traceback would, to a ~1e-13 tie: {@link smideProbspaceForwardMatrixTraceback}'s
 * gate `smide-probspace-matrix-traceback.test.ts`).
 *
 * Serves ANY envelope: a FULL envelope uses the faster no-`visits()` builder
 * {@link buildProbspaceForwardMatrix}; a banded / local / minimal-realign envelope uses the
 * `visits()`-gated {@link buildProbspaceForwardMatrixEnveloped} (canonical convention, bit-parity
 * vs {@link SmideForwardMatrix}).  Either way `getLogF`/`traceback` read the single retained matrix,
 * so sampler + normalizer stay mutually consistent (DB-safe).
 */
class ProbspaceBackedForward implements SmideForwardLike {
    private m: ProbspaceForwardMatrix;
    private logTrans: Real[][];
    private lxVal: number;
    private lyVal: number;

    constructor(hmm: TKF92JointPairHMM, x: LogProfile, y: LogProfile, env: AlignmentEnvelope, full: boolean) {
        this.m = full
            ? buildProbspaceForwardMatrix(hmm, x, y, env)
            : buildProbspaceForwardMatrixEnveloped(hmm, x, y, env);
        this.logTrans = hmm.getLogTransitionMatrix();
        this.lxVal = x.length;
        this.lyVal = y.length;
    }

    /** Full log-Forward (odds-convention internal + the path-independent del/ins totals). */
    getLogForward(): Real {
        return this.m.logForwardInternal + this.m.logDelTotal + this.m.logInsTotal;
    }

    /** Odds-convention internal Forward at cell (i,j,state), read off the retained probspace
     *  matrix.  Matches {@link SmideForwardMatrix.getLogF}: at E it returns the internal
     *  absorbing Forward (what logAlignNodesProb divides by — NOT the del/ins-inclusive total);
     *  at S the origin; interior M/I/D from `log(F)+cumScale`. */
    getLogF(i: Integer, j: Integer, state: SmideStateIndex): Real {
        if (state === SmideStateIndex.SmideStateE)
            return (i === this.lxVal && j === this.lyVal) ? this.m.logForwardInternal : -Infinity;
        if (state === SmideStateIndex.SmideStateS)
            return (i === 0 && j === 0) ? 0 : -Infinity;
        const p = this.m.F[i][j][state - 1];
        return p > 0 ? Util.log(p) + this.m.cumScale[i] : -Infinity;
    }

    traceback(rng: RandomNumberGenerator): { path: StatePath; logProb: Real } {
        const F = this.m.F, cumScale = this.m.cumScale;
        const getLogF = (i: number, j: number, s: SmideStateIndex): Real => {
            const p = F[i][j][s - 1];
            return p > 0 ? Util.log(p) + cumScale[i] : -Infinity;
        };
        return smideTraceback(this.lxVal, this.lyVal, getLogF, this.logTrans, rng);
    }
}

/**
 * Linear-space SMIDE Forward — never materializes the O(Lx·Ly) matrix.
 *
 * Returned by makeSmideForward / makeSmideForwardAsync when a finite
 * forwardMemoryBudget is set.  `traceback(rng)` samples a path from the same
 * conditional posterior as the full-matrix traceback via
 * smideForwardTracebackLinearSpace (O(SMIDE·min(Lx,Ly)) strip memory +
 * O(budget) base case); `getLogF(Lx,Ly,E)` returns the internal odds-
 * convention Forward normalizer (what logAlignNodesProb divides by) via
 * forwardLikelihoodLinearSpace.  Interior-cell reads are intentionally
 * unsupported — they would defeat the linear-memory guarantee — so the proposal
 * kernels' two access patterns (sample, and read the absorbing-state
 * normalizer) are covered while a stray O(Lx·Ly) read fails loudly.
 */
class LinearSpaceBackedForward implements SmideForwardLike {
    constructor(
        private hmm: TKF92JointPairHMM,
        private x: LogProfile,
        private y: LogProfile,
        private env: AlignmentEnvelope,
        private budget: number,
        // FULL-envelope linear-space runs the transcendental-free rescaled
        // probspace rolling-strip forward + D&C traceback (parity ~1e-12 vs log,
        // DB-safe: fwd sampler + rev normalizer are both probspace here).  Banded/
        // local stay on the log kernels until the band-compact conversion window
        // (they carry the pre-existing transposed-banded convention gap).
        private probspace: boolean,
    ) {}

    getLogForward(): Real {
        return this.probspace
            ? smideProbspaceLogForwardLinear(this.hmm, this.x, this.y, this.env)
            : forwardLikelihoodLinearSpace(this.hmm, this.x, this.y, this.env);
    }

    getLogF(i: Integer, j: Integer, state: SmideStateIndex): Real {
        const Lx = this.x.length, Ly = this.y.length;
        if (state === SmideStateIndex.SmideStateE)
            return (i === Lx && j === Ly)
                ? (this.probspace
                    ? smideProbspaceLogForwardLinear(this.hmm, this.x, this.y, this.env, { internal: true })
                    : forwardLikelihoodLinearSpace(this.hmm, this.x, this.y, this.env, { internal: true }))
                : -Infinity;
        if (state === SmideStateIndex.SmideStateS)
            return (i === 0 && j === 0) ? 0 : -Infinity;
        throw new Error(
            'LinearSpaceBackedForward.getLogF: interior (M/I/D) cell reads are not supported '
            + 'under a finite forwardMemoryBudget (only the absorbing E normalizer and the S '
            + 'origin).  Set the budget to Infinity to materialize the full matrix.',
        );
    }

    traceback(rng: RandomNumberGenerator): { path: StatePath; logProb: Real } {
        return this.probspace
            ? smideProbspaceForwardTraceback(this.hmm, this.x, this.y, this.env, rng, this.budget)
            : smideForwardTracebackLinearSpace(this.hmm, this.x, this.y, this.env, rng, this.budget);
    }
}

/**
 * WASM (Rust f64) linear-space SMIDE Forward — the CPU-accelerated analog of
 * {@link LinearSpaceBackedForward} (and the f64 sibling of
 * {@link GpuLinSpaceBackedForward}).  Never materializes the O(Lx·Ly) matrix:
 * `getLogForward()` / `getLogF(Lx,Ly,E)` read the rolling-strip normalizer, and
 * `traceback(rng)` samples a path via the Rust divide-and-conquer recursion —
 * both in O(SMIDE·min(Lx,Ly)) strip memory + O(budget) base case.  The RNG is
 * the caller's own `() => number`, passed across the WASM boundary and invoked
 * once per categorical decision, so the sampler draws the same stream (and hence
 * the same conditional distribution) as the TS reference
 * {@link smideForwardTracebackLinearSpace}.
 *
 * As with the TS/GPU linear-space backings, interior (M/I/D) `getLogF` reads are
 * unsupported (they would defeat the linear-memory guarantee) and throw.
 */
class WasmLinSpaceBackedForward implements SmideForwardLike {
    constructor(
        private wasm: WasmLinSpaceMatrix,
        private lxVal: number,
        private lyVal: number,
    ) {}

    getLogForward(): Real {
        return this.wasm.get_log_forward();
    }

    getLogF(i: Integer, j: Integer, state: SmideStateIndex): Real {
        const Lx = this.lxVal, Ly = this.lyVal;
        if (state === SmideStateIndex.SmideStateE)
            return (i === Lx && j === Ly) ? this.wasm.get_internal_forward() : -Infinity;
        if (state === SmideStateIndex.SmideStateS)
            return (i === 0 && j === 0) ? 0 : -Infinity;
        throw new Error(
            'WasmLinSpaceBackedForward.getLogF: interior (M/I/D) cell reads are not supported '
            + 'under a finite forwardMemoryBudget (only the absorbing E normalizer and the S '
            + 'origin).  Set the budget to Infinity to materialize the full matrix.',
        );
    }

    traceback(rng: RandomNumberGenerator): { path: StatePath; logProb: Real } {
        const res = this.wasm.traceback(rng);
        const path = Array.from(res.path()) as StatePath;
        const logProb = res.log_prob();
        res.free?.();
        return { path, logProb };
    }

    /** Release the wasm-bindgen matrix's WASM linear memory now.  See
     *  SmideForwardLike.free (REQUIRED in hot MCMC loops). */
    free(): void {
        this.wasm.free?.();
    }
}

/**
 * GPU (f32) linear-space SMIDE Forward — the async analog of
 * {@link LinearSpaceBackedForward} (#22).  Samples and scores alignment paths
 * via the WebGPU rolling-strip recursion (ts/webgpu/dispatchers/smide-linspace),
 * whose sampler is inherently async (it awaits GPU strip read-backs).  Returned
 * by makeSmideForwardAsync only for FULL envelopes when WGSL is live and a
 * (finite-or-auto-threshold) memory budget selects linear-space; otherwise the
 * sync CPU LinearSpaceBackedForward is used.
 *
 * The DB-exact MH pair is {@link sampleAsync} (forward proposal) +
 * {@link scoreAsync} (reverse density), both over the SAME f32 strips so
 * `Q_used == Q_actual` (proven by run-smide-linspace-parity).  The async
 * proposal kernels (AlignNodesAsync / logAlignNodesProbAsync) consume exactly
 * these.
 *
 * Sync reads (getLogForward / getLogF at E,S) delegate to the f64 CPU
 * linear-space normalizer for interface completeness; the sync `traceback`
 * THROWS, because an f64 sync sample paired with an f32 async score would
 * silently break detailed balance — any sync sample on this backing is a bug.
 */
class GpuLinSpaceBackedForward implements SmideForwardLike {
    constructor(
        private host: WebGPUHost,
        private hmm: TKF92JointPairHMM,
        private x: LogProfile,
        private y: LogProfile,
        private env: AlignmentEnvelope,
        private budget: number,
    ) {}

    async sampleAsync(rng: ForkedRng): Promise<{ path: StatePath; logProb: Real }> {
        const { smideForwardTracebackLinearSpaceWebGPU } = await import('../webgpu/dispatchers/smide-linspace');
        return smideForwardTracebackLinearSpaceWebGPU(this.host, this.hmm, this.x, this.y, this.env, rng, this.budget);
    }

    async scoreAsync(path: SmideStatePath): Promise<Real> {
        const { smideLinearSpaceScoreWebGPU } = await import('../webgpu/dispatchers/smide-linspace');
        return smideLinearSpaceScoreWebGPU(this.host, this.hmm, this.x, this.y, this.env, path, this.budget);
    }

    getLogForward(): Real {
        return forwardLikelihoodLinearSpace(this.hmm, this.x, this.y, this.env);
    }

    getLogF(i: Integer, j: Integer, state: SmideStateIndex): Real {
        const Lx = this.x.length, Ly = this.y.length;
        if (state === SmideStateIndex.SmideStateE)
            return (i === Lx && j === Ly)
                ? forwardLikelihoodLinearSpace(this.hmm, this.x, this.y, this.env, { internal: true })
                : -Infinity;
        if (state === SmideStateIndex.SmideStateS)
            return (i === 0 && j === 0) ? 0 : -Infinity;
        throw new Error(
            'GpuLinSpaceBackedForward.getLogF: interior (M/I/D) cell reads are not supported '
            + 'on the linear-space backing.');
    }

    traceback(): { path: StatePath; logProb: Real } {
        throw new Error(
            'GpuLinSpaceBackedForward: sync traceback is unsupported — the GPU sampler is async. '
            + 'Async proposal kernels must call sampleAsync() (paired with scoreAsync() to keep the '
            + 'MH proposal detailed-balance-exact).');
    }
}

/** Pack emissions/transitions for the WASM call. */
function packHmmEmissions(jointHMM: TKF92JointPairHMM): {
    logTrans: Real[][];
    logTransFlat: Float64Array;
    logSubFlat: Float64Array;
    logInsFlat: Float64Array;
    logDelFlat: Float64Array;
    alphabetSize: number;
    blockSize: number;
} {
    const A = jointHMM.getAlphabet().length;
    const bs = jointHMM.getSubBlockSize(); // site-class block (= A for single class)
    const logTrans = jointHMM.getLogTransitionMatrix();
    const logEmit = jointHMM.getLogEmissionFunction();
    const logTransFlat = new Float64Array(25);
    for (let i = 0; i < 5; i++) {
        for (let j = 0; j < 5; j++) {
            logTransFlat[i * 5 + j] = logTrans[i][j];
        }
    }
    // M-emission BLOCK-PACKED: numBlocks contiguous bs×bs blocks (C·A² total, not
    // the dense (C·A)²).  Single class (bs=A, numBlocks=1) reproduces the dense
    // A² row-major layout byte-for-byte.
    const subLogBlocks = jointHMM.getSubLogBlocks();
    const numBlocks = A / bs;
    const logSubFlat = new Float64Array(numBlocks * bs * bs);
    for (let c = 0; c < numBlocks; c++) {
        const off = c * bs * bs, blk = subLogBlocks[c];
        for (let i = 0; i < bs; i++) for (let j = 0; j < bs; j++) logSubFlat[off + i * bs + j] = blk[i][j];
    }
    const logInsFlat = new Float64Array(A);
    const logDelFlat = new Float64Array(A);
    for (let i = 0; i < A; i++) {
        logInsFlat[i] = logEmit(SmideStateIndex.SmideStateI, null, i);
        logDelFlat[i] = logEmit(SmideStateIndex.SmideStateD, i, null);
    }
    return { logTrans, logTransFlat, logSubFlat, logInsFlat, logDelFlat, alphabetSize: A, blockSize: bs };
}

function flattenProfile(prof: LogProfile, alphabetSize: number): Float64Array {
    const out = new Float64Array(prof.length * alphabetSize);
    for (let i = 0; i < prof.length; i++) {
        for (let j = 0; j < alphabetSize; j++) {
            out[i * alphabetSize + j] = prof[i][j];
        }
    }
    return out;
}

/** Build a WASM-backed linear-space Forward for the given envelope, or `null`
 *  when it is unavailable / not applicable (WASM disabled, module missing, a
 *  multi-site-class block-packed emission, or a WASM-side shape rejection) — in
 *  which case the caller falls back to the TS {@link LinearSpaceBackedForward}.
 *  Mirrors the envelope dispatch of {@link makeSmideForward}, but calls the
 *  linear-space constructors and threads the base-case `budget`. */
function buildWasmLinSpace(
    jointHMM: TKF92JointPairHMM,
    x: LogProfile,
    y: LogProfile,
    guidepair: PairwiseAlignment,
    K: Integer,
    envCoords: PairwiseEnvelopeCoordinates,
    budget: number,
): WasmLinSpaceBackedForward | null {
    if (!wasmAvailable()) return null;
    // F2.10 minimal realign envelope (\secref{minimalrealignenvelope}) is a DISCONNECTED
    // (start,end,reach) band; the box WASM linear-space kernel assumes 2 corner anchors, so
    // fall back to the TS reference (visits/coordBounds-based, correct for the reach staircase).
    if (isMinimalPairwiseEnvelope(envCoords)) return null;
    const packed = packHmmEmissions(jointHMM);
    // The rolling-strip ctx uses a DENSE A×A emission; a block-packed multi-class
    // emission (blockSize != A) stays on the TS reference, which handles blocks.
    if (packed.blockSize !== packed.alphabetSize) return null;
    const mod = loadSmideWasm();
    if (!mod) return null;
    const lx = x.length, ly = y.length;
    const xFlat = flattenProfile(x, packed.alphabetSize);
    const yFlat = flattenProfile(y, packed.alphabetSize);

    let wasm: WasmLinSpaceMatrix | undefined;
    if (envCoords !== null) {
        const [c1, c2] = envCoords;
        const x1 = c1[0], y1 = c1[1], x2 = c2[0], y2 = c2[1];
        const pairs = guidepair.getPairs();
        const pairXs = new Uint32Array(pairs.length);
        const pairYs = new Uint32Array(pairs.length);
        for (let i = 0; i < pairs.length; i++) { pairXs[i] = pairs[i][0]; pairYs[i] = pairs[i][1]; }
        const mps = MostProbableStatePath(guidepair, lx, ly);
        const mpsU8 = new Uint8Array(mps.length);
        for (let i = 0; i < mps.length; i++) mpsU8[i] = mps[i];
        // Same infinite-band → whole-sub-region mapping as makeSmideForward's local
        // path (ToInt32(Infinity)=0 would collapse the band to the guide diagonal).
        const localBandwidth = Number.isFinite(K) ? K : (lx + ly);
        wasm = mod.smide_linspace_forward_local_wasm(
            packed.logTransFlat, packed.logSubFlat, packed.logInsFlat, packed.logDelFlat,
            xFlat, yFlat, packed.alphabetSize, lx, ly,
            x1, y1, x2, y2, pairXs, pairYs, localBandwidth, mpsU8, budget,
        );
    } else if (K !== Infinity) {
        const pairs = guidepair.getPairs();
        const pairXs = new Uint32Array(pairs.length);
        const pairYs = new Uint32Array(pairs.length);
        for (let i = 0; i < pairs.length; i++) { pairXs[i] = pairs[i][0]; pairYs[i] = pairs[i][1]; }
        wasm = mod.smide_linspace_forward_banded_wasm(
            packed.logTransFlat, packed.logSubFlat, packed.logInsFlat, packed.logDelFlat,
            xFlat, yFlat, packed.alphabetSize, lx, ly, pairXs, pairYs, K, budget,
        );
    } else {
        // FULL envelope ⇒ probspace rolling-strip forward + D&C traceback (parity
        // ~1e-12 vs log; DB-safe — fwd sampler + rev normalizer both probspace).
        // Banded/local above stay on the log kernels until the band-compact window.
        wasm = mod.smide_probspace_linspace_forward_full_wasm(
            packed.logTransFlat, packed.logSubFlat, packed.logInsFlat, packed.logDelFlat,
            xFlat, yFlat, packed.alphabetSize, lx, ly, budget,
        );
    }
    if (!wasm) return null;
    return new WasmLinSpaceBackedForward(wasm, lx, ly);
}

/** CPU linear-space Forward: WASM (Rust f64) when available/applicable, else the
 *  TS {@link LinearSpaceBackedForward} (transparent fallback).  Records the
 *  chosen tier, matching {@link makeSmideForward}. */
function makeCpuLinSpaceForward(
    jointHMM: TKF92JointPairHMM, x: LogProfile, y: LogProfile,
    guidepair: PairwiseAlignment, K: Integer, envCoords: PairwiseEnvelopeCoordinates,
    budget: number,
): SmideForwardLike {
    const w = buildWasmLinSpace(jointHMM, x, y, guidepair, K, envCoords, budget);
    if (w) { recordTier('forward', 'wasm'); return w; }
    recordTier('forward', 'ts');
    const env = MakeEnvelope(x.length, y.length, jointHMM, guidepair, K, envCoords);
    const isFull = K === Infinity && envCoords === null;
    return new LinearSpaceBackedForward(jointHMM, x, y, env, budget, isFull);
}

/** Select the linear-space SMIDE Forward backing for an async caller (#22): the
 *  GPU (f32) rolling-strip recursion when WGSL is live, a GPU host is available,
 *  and the envelope is full (the strip kernels are full-only); otherwise the CPU
 *  path (WASM f64 when available, else the TS recursion).  All expose the same
 *  SmideForwardLike — the GPU one additionally carries the async
 *  `sampleAsync`/`scoreAsync` DB-exact pair the async proposal kernels prefer. */
async function makeLinSpaceForwardAsync(
    jointHMM: TKF92JointPairHMM, x: LogProfile, y: LogProfile,
    guidepair: PairwiseAlignment, K: Integer, envCoords: PairwiseEnvelopeCoordinates,
    budget: number, gpuEligible: boolean,
): Promise<SmideForwardLike> {
    if (gpuEligible) {
        const { tryGetHost } = await import('../webgpu/host');
        const host = await tryGetHost();
        if (host) {
            recordTier('forward', 'gpu');
            const env = MakeEnvelope(x.length, y.length, jointHMM, guidepair, K, envCoords);
            return new GpuLinSpaceBackedForward(host, jointHMM, x, y, env, budget);
        }
    }
    // CPU linear-space: WASM rolling-strip when available (records tier 'wasm'), else the TS recursion ('ts').
    return makeCpuLinSpaceForward(jointHMM, x, y, guidepair, K, envCoords, budget);
}

/** Async variant of `makeSmideForward` that tries WGSL > WASM > TS.
 *  WGSL only fires when (a) the program-wide GPU policy enables the Forward
 *  (`forwardGpuEnabled()`, i.e. `'both'`; `EVOLMOVES_DISABLE_WGSL=1` forces it
 *  off) and (b) the envelope is full (K=∞, envCoords=null).  There is no length
 *  cutoff (gpuMinGeoMean abolished 2026-06-08).  This `useGpu` decision is
 *  applied uniformly to the threshold AND linear-space paths.
 *
 *  All callers from sync mcmc.ts code can use `makeSmideForward` (sync,
 *  WASM-default).  New async-runner code paths use this. */
export async function makeSmideForwardAsync(
    jointHMM: TKF92JointPairHMM,
    x: LogProfile,
    y: LogProfile,
    guidepair: PairwiseAlignment,
    K: Integer,
    envCoords: PairwiseEnvelopeCoordinates,
    memoryBudget: number = forwardMemoryBudget,
    scalarOnly: boolean = false,
): Promise<SmideForwardLike> {
    return timedAsync('forward', () => makeSmideForwardAsyncImpl(jointHMM, x, y, guidepair, K, envCoords, memoryBudget, scalarOnly));
}
async function makeSmideForwardAsyncImpl(
    jointHMM: TKF92JointPairHMM,
    x: LogProfile,
    y: LogProfile,
    guidepair: PairwiseAlignment,
    K: Integer,
    envCoords: PairwiseEnvelopeCoordinates,
    memoryBudget: number = forwardMemoryBudget,
    scalarOnly: boolean = false,
): Promise<SmideForwardLike> {
    const Lx = x.length, Ly = y.length;
    // GPU is FULL-envelope only (see doc/findings/gpu-smide-forward-benchmarks):
    // it wins the unconstrained O(L²) DP because every causal step saturates its
    // lanes, but LOSES narrow bands (idle lanes + dispatch overhead), where the
    // WASM band-compact is fastest.  So: full ⇒ GPU-eligible; banded/local ⇒ CPU.
    const isFull = K === Infinity && envCoords === null;
    bumpPerf(isFull ? 'env-full' : 'env-banded', 0);   // profiling: are the moves running FULL (GPU-eligible) or local envelopes?
    const th = getForwardThresholds();
    // CPU↔GPU is driven by the program-wide GPU policy ('both' ⇒ Forward on GPU)
    // plus the capability gate (the GPU SMIDE kernels are full-envelope only —
    // banded/local always fall to the WASM band-compact).  There is NO length
    // cutoff: the single-call GPU win starts at √(Lx·Ly)≈64 (negligible), and the
    // swarm case selects 'felsenstein' instead (gpuMinGeoMean abolished 2026-06-08).
    // `useGpu` is applied to BOTH the linear-space and the threshold paths below.
    const geoMean = Math.sqrt(Lx * Ly);   // still used for the rowscan↔antidiag choice
    const useGpu = isFull && forwardGpuEnabled();

    // (1) Explicit linear-space opt-in: a finite forwardMemoryBudget forces the
    // rolling-strip path with that base case, regardless of size or device.
    if (Number.isFinite(memoryBudget)) {
        return makeLinSpaceForwardAsync(jointHMM, x, y, guidepair, K, envCoords, memoryBudget, useGpu);
    }

    // (2) Auto memory threshold: a quadratic DP larger than the platform's cell
    // limit uses linear-space.  The GPU limit applies to a full envelope when
    // WGSL is live (VRAM-bound); otherwise the CPU limit (heap-bound).  Both
    // default to Infinity (off).  Backing is the GPU (f32) rolling-strip
    // recursion when gpuEligible + a host is available (#22 — the async
    // sampleAsync/scoreAsync pair the proposal kernels consume), else the sync
    // CPU/TS LinearSpaceBackedForward.
    const cellCount = (Lx + 1) * (Ly + 1);
    const cellLimit = useGpu ? th.gpuQuadraticCellLimit : th.cpuQuadraticCellLimit;
    if (cellCount > cellLimit) {
        return makeLinSpaceForwardAsync(jointHMM, x, y, guidepair, K, envCoords, th.linSpaceBaseCaseCells, useGpu);
    }

    // (3) Full envelope on GPU: row-scan (short) vs anti-diagonal (long), gated
    // by the geometric-mean GPU-eligibility threshold.
    if (useGpu) {
        try {
            const { smideForwardWebGPU, smideForwardAntidiagWebGPU } = await import('../webgpu/dispatchers/smide');
            const dispatch = geoMean >= th.rowscanAntidiagGeoMean
                ? smideForwardAntidiagWebGPU
                : smideForwardWebGPU;
            // minLength=0: GPU eligibility was already decided by the policy (useGpu).
            const wgslResult = await dispatch(jointHMM, x, y, 0, scalarOnly);
            if (wgslResult !== null) { recordTier('forward', 'gpu'); return wgslResult; }
        } catch (e) {
            if (debugFlag(DEBUG_CHANNELS.wgsl)) {
                console.error('[smide-wasm] WGSL path failed; falling back:', e);
            }
        }
    }

    // (4) CPU: banded/local band-compact, or full when GPU is ineligible /
    // unavailable / below the geo-mean threshold.
    return makeSmideForward(jointHMM, x, y, guidepair, K, envCoords);
}

/**
 * Drop-in replacement for `new SmideForwardMatrix(jointHMM, x, y, MakeEnvelope(...))`.
 * Builds either a WASM-backed or TS-backed forward matrix based on
 * runtime WASM availability.
 *
 * Returns a `SmideForwardLike` exposing `getLogF`, `getLogForward`, and
 * `traceback(rng)`.
 */
export function makeSmideForward(
    jointHMM: TKF92JointPairHMM,
    x: LogProfile,
    y: LogProfile,
    guidepair: PairwiseAlignment,
    K: Integer,
    envCoords: PairwiseEnvelopeCoordinates,
    memoryBudget: number = forwardMemoryBudget,
): SmideForwardLike {
    // F2.10 minimal realign envelope (\secref{minimalrealignenvelope}): a DISCONNECTED
    // (start,end,reach) band unsupported by the box/banded WASM kernels — route to the TS
    // full-matrix reference (SmideForwardMatrix reads env.visits cell-by-cell, honouring the
    // reach staircase that pins the matches).  Correctness-first; WASM acceleration is deferred.
    if (isMinimalPairwiseEnvelope(envCoords)) {
        recordTier('forward', 'ts');
        const env = MakeEnvelope(x.length, y.length, jointHMM, guidepair, K, envCoords);
        // Disconnected (start,end,reach) band — the visits()-gated probspace matrix reproduces the
        // reach staircase exactly (canonical convention), transcendental-free.  No WASM band kernel
        // supports a disconnected band, so this stays on the CPU probspace path.
        return new ProbspaceBackedForward(jointHMM, x, y, env, false);
    }
    if (Number.isFinite(memoryBudget)) {
        // Linear-space path: skip the full Lx·Ly matrix (WASM/WGSL/TS) entirely.
        // The proposal kernels only sample a path and read the E normalizer, both
        // of which the linear-space backing serves in O(SMIDE·min) memory.  Prefer
        // the WASM (Rust f64) rolling-strip when available; else the TS recursion.
        return makeCpuLinSpaceForward(jointHMM, x, y, guidepair, K, envCoords, memoryBudget);
    }
    if (!wasmAvailable()) {
        recordTier('forward', 'ts');
        const env = MakeEnvelope(x.length, y.length, jointHMM, guidepair, K, envCoords);
        // The transcendental-free probspace backing for EVERY envelope: FULL uses the faster
        // no-visits() builder; banded/local use the visits()-gated builder (canonical convention,
        // bit-parity vs the log SmideForwardMatrix).  Sampler + normalizer come from ONE matrix ⇒
        // DB-safe to ~1e-13.
        const isFull = K === Infinity && envCoords === null;
        return new ProbspaceBackedForward(jointHMM, x, y, env, isFull);
    }

    recordTier('forward', 'wasm');
    const mod = loadSmideWasm()!;
    const lx = x.length;
    const ly = y.length;
    const packed = packHmmEmissions(jointHMM);
    const xFlat = flattenProfile(x, packed.alphabetSize);
    const yFlat = flattenProfile(y, packed.alphabetSize);

    let wasm: WasmSmideMatrix | undefined;
    if (envCoords !== null) {
        // Local envelope — see ts/envelope.ts:LocalAlignmentEnvelope.
        // envCoords is `[[x1, y1], [x2, y2]]`.
        const [c1, c2] = envCoords;
        const x1 = c1[0], y1 = c1[1], x2 = c2[0], y2 = c2[1];
        const pairs = guidepair.getPairs();
        const pairXs = new Uint32Array(pairs.length);
        const pairYs = new Uint32Array(pairs.length);
        for (let i = 0; i < pairs.length; i++) {
            pairXs[i] = pairs[i][0];
            pairYs[i] = pairs[i][1];
        }
        // Outside-sub-region uses StatePathEnvelope over the full guide's
        // most-probable state path.
        const mps = MostProbableStatePath(guidepair, lx, ly);
        const mpsU8 = new Uint8Array(mps.length);
        for (let i = 0; i < mps.length; i++) mpsU8[i] = mps[i];
        // `K = Infinity` is the codebase's "full band" convention, and TS
        // `AlignmentBandedEnvelope` honours it — but here `K` is marshalled into Rust's
        // `bandwidth: u32`, where `ToInt32(Infinity) = 0` would collapse the in-box band to the
        // guide DIAGONAL (silently dropping off-diagonal mass, and forbidding ANY in-box indel ⇒
        // `−∞` for m≠x, which killed ~87% of alignNode-pinned realign proposals).  Map an infinite
        // band to a width that spans the whole sub-region so the band is genuinely full.  Regression:
        // `smide-local-envelope-parity.test.ts`.
        const localBandwidth = Number.isFinite(K) ? K : (lx + ly);
        // Rescaled-probspace LOCAL Forward (Window 3 band swap): transcendental-free, value-consistent
        // to ~1e-12 with the log kernel.  Wraps the SAME WasmBackedForward (get_log_f + TS smideTraceback).
        wasm = mod.smide_probspace_forward_local_wasm(
            packed.logTransFlat,
            packed.logSubFlat,
            packed.logInsFlat,
            packed.logDelFlat,
            xFlat,
            yFlat,
            packed.alphabetSize,
            packed.blockSize,
            lx,
            ly,
            x1,
            y1,
            x2,
            y2,
            pairXs,
            pairYs,
            localBandwidth,
            mpsU8,
        );
    } else if (K !== Infinity) {
        // Banded envelope.
        const pairs = guidepair.getPairs();
        const pairXs = new Uint32Array(pairs.length);
        const pairYs = new Uint32Array(pairs.length);
        for (let i = 0; i < pairs.length; i++) {
            pairXs[i] = pairs[i][0];
            pairYs[i] = pairs[i][1];
        }
        // Rescaled-probspace BANDED Forward (Window 3 band swap): transcendental-free, value-consistent
        // to ~1e-12 with the log band-compact.  Wraps the SAME WasmBackedForward (get_log_f + TS smideTraceback).
        wasm = mod.smide_probspace_forward_banded_wasm(
            packed.logTransFlat,
            packed.logSubFlat,
            packed.logInsFlat,
            packed.logDelFlat,
            xFlat,
            yFlat,
            packed.alphabetSize,
            packed.blockSize,
            lx,
            ly,
            pairXs,
            pairYs,
            K,
        );
    } else {
        // Full envelope — the transcendental-free rescaled-probspace kernel (log→prob
        // consolidation, Window 3).  Value-consistent with the log kernel to ~1e-12; its
        // matrix backs the SAME WasmBackedForward (get_log_forward/get_log_f/lx/ly + the TS
        // smideTraceback walk), so sampler + normalizer stay mutually consistent to ~1e-13
        // (DB-safe).  Multi-site-class block emissions (blockSize != A) are handled by the
        // probspace prep identically; nothing special-cased.
        wasm = mod.smide_probspace_forward_full_wasm(
            packed.logTransFlat,
            packed.logSubFlat,
            packed.logInsFlat,
            packed.logDelFlat,
            xFlat,
            yFlat,
            packed.alphabetSize,
            packed.blockSize,
            lx,
            ly,
        );
    }

    if (!wasm) {
        // WASM rejected the inputs (shape mismatch).  Fall back to the TS probspace backing.
        if (debugFlag(DEBUG_CHANNELS.fels)) {
            console.error('SMIDE WASM rejected inputs; falling back to TS.');
        }
        const env = MakeEnvelope(lx, ly, jointHMM, guidepair, K, envCoords);
        const isFull = K === Infinity && envCoords === null;
        return new ProbspaceBackedForward(jointHMM, x, y, env, isFull);
    }
    return new WasmBackedForward(wasm, packed.logTrans);
}

/**
 * Legacy helper kept for the existing smide-wasm parity tests.  Returns
 * just the log-Forward scalar.  See `smide_log_forward_full` in the
 * Rust API.
 */
export interface SmideLogForwardInputs {
    logTrans: number[];
    logSub: number[];
    logIns: number[];
    logDel: number[];
    x: number[];
    y: number[];
    A: number;
    Lx: number;
    Ly: number;
}

export function smideLogForwardFullWasm(i: SmideLogForwardInputs): number {
    const mod = loadSmideWasm();
    if (!mod) {
        throw new Error('WASM module not available');
    }
    const anyMod = mod as unknown as {
        smide_log_forward_full(
            log_trans: Float64Array,
            log_sub: Float64Array,
            log_ins: Float64Array,
            log_del: Float64Array,
            x_log_profile: Float64Array,
            y_log_profile: Float64Array,
            alphabet_size: number,
            lx: number,
            ly: number,
        ): number;
    };
    return anyMod.smide_log_forward_full(
        new Float64Array(i.logTrans),
        new Float64Array(i.logSub),
        new Float64Array(i.logIns),
        new Float64Array(i.logDel),
        new Float64Array(i.x),
        new Float64Array(i.y),
        i.A,
        i.Lx,
        i.Ly,
    );
}

// Re-export so callers that need MPS for local-envelope inputs can
// import it from one place (currently unused outside).
export { MostProbableStatePath };
