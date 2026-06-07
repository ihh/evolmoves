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
import { createRequire } from 'module';
import * as path from 'path';
import * as fs from 'fs';

import { Integer, Real, RandomNumberGenerator } from '../mathutil';
import {
    SmideForwardMatrix,
    SmideStateIndex,
    smideTraceback,
    MostProbableStatePath,
    forwardLikelihoodLinearSpace,
    smideForwardTracebackLinearSpace,
} from '../smide';
import { LogProfile, StatePath } from '../hmm';
import { AlignmentEnvelope } from '../envelope';
import { TKF92JointPairHMM } from '../tkf';
import { PairwiseAlignment } from '../pairalign';
import { MakeEnvelope, PairwiseEnvelopeCoordinates } from '../history';
import { getForwardThresholds } from '../forward-thresholds';

const nodeRequire = createRequire(import.meta.url);

interface WasmSmideMatrix {
    get_log_forward(): number;
    get_log_f(i: number, j: number, state: number): number;
    lx(): number;
    ly(): number;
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
}

let wasmModule: WasmModule | null = null;
let wasmTriedLoad = false;

function tryLoadWasm(): WasmModule | null {
    if (wasmTriedLoad) return wasmModule;
    wasmTriedLoad = true;
    try {
        const here = path.dirname(new URL(import.meta.url).pathname);
        const pkg = path.resolve(here, '../../rust/pkg/evolmoves.js');
        if (!fs.existsSync(pkg)) return null;
        wasmModule = nodeRequire(pkg) as WasmModule;
    } catch {
        wasmModule = null;
    }
    return wasmModule;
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
    if (typeof process !== 'undefined' && process.env.EVOLMOVES_DISABLE_WASM === '1') return false;
    return tryLoadWasm() !== null;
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
    ) {}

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
            'LinearSpaceBackedForward.getLogF: interior (M/I/D) cell reads are not supported '
            + 'under a finite forwardMemoryBudget (only the absorbing E normalizer and the S '
            + 'origin).  Set the budget to Infinity to materialize the full matrix.',
        );
    }

    traceback(rng: RandomNumberGenerator): { path: StatePath; logProb: Real } {
        return smideForwardTracebackLinearSpace(this.hmm, this.x, this.y, this.env, rng, this.budget);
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
} {
    const A = jointHMM.getAlphabet().length;
    const logTrans = jointHMM.getLogTransitionMatrix();
    const logEmit = jointHMM.getLogEmissionFunction();
    const logTransFlat = new Float64Array(25);
    for (let i = 0; i < 5; i++) {
        for (let j = 0; j < 5; j++) {
            logTransFlat[i * 5 + j] = logTrans[i][j];
        }
    }
    const logSubFlat = new Float64Array(A * A);
    for (let i = 0; i < A; i++) {
        for (let j = 0; j < A; j++) {
            logSubFlat[i * A + j] = logEmit(SmideStateIndex.SmideStateM, i, j);
        }
    }
    const logInsFlat = new Float64Array(A);
    const logDelFlat = new Float64Array(A);
    for (let i = 0; i < A; i++) {
        logInsFlat[i] = logEmit(SmideStateIndex.SmideStateI, null, i);
        logDelFlat[i] = logEmit(SmideStateIndex.SmideStateD, i, null);
    }
    return { logTrans, logTransFlat, logSubFlat, logInsFlat, logDelFlat, alphabetSize: A };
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

/** Async variant of `makeSmideForward` that tries WGSL > WASM > TS.
 *  WGSL only fires when (a) `EVOLMOVES_DISABLE_WGSL` is unset, (b)
 *  envelope is full (K=∞, envCoords=null), and (c) the workload meets
 *  a minimum-length threshold to amortise dispatch overhead.
 *  See `webgpu-port.md §8` for the heuristic.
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
    const Lx = x.length, Ly = y.length;
    // GPU is FULL-envelope only (see doc/findings/gpu-smide-forward-benchmarks):
    // it wins the unconstrained O(L²) DP because every causal step saturates its
    // lanes, but LOSES narrow bands (idle lanes + dispatch overhead), where the
    // WASM band-compact is fastest.  So: full ⇒ GPU-eligible; banded/local ⇒ CPU.
    const isFull = K === Infinity && envCoords === null;
    const wgslDisabled = typeof process !== 'undefined'
        && process.env.EVOLMOVES_DISABLE_WGSL === '1';
    const gpuEligible = !wgslDisabled && isFull;
    const th = getForwardThresholds();

    // (1) Explicit linear-space opt-in: a finite forwardMemoryBudget forces the
    // rolling-strip path with that base case, regardless of size or device.
    if (Number.isFinite(memoryBudget)) {
        const env = MakeEnvelope(Lx, Ly, jointHMM, guidepair, K, envCoords);
        return new LinearSpaceBackedForward(jointHMM, x, y, env, memoryBudget);
    }

    // (2) Auto memory threshold: a quadratic DP larger than the platform's cell
    // limit uses linear-space.  The GPU limit applies to a full envelope when
    // WGSL is live (VRAM-bound); otherwise the CPU limit (heap-bound).  Both
    // default to Infinity (off).  NB: the backing is the SYNC CPU/TS recursion
    // (LinearSpaceBackedForward); the GPU linear-space strips (smide-linspace.ts)
    // are built + parity-tested but expose an ASYNC sample/score API that the
    // sync SmideForwardLike.traceback (used by the proposal kernels) does not
    // consume yet — wiring that is a separate, proposal-path change.
    const cellCount = (Lx + 1) * (Ly + 1);
    const cellLimit = gpuEligible ? th.gpuQuadraticCellLimit : th.cpuQuadraticCellLimit;
    if (cellCount > cellLimit) {
        const env = MakeEnvelope(Lx, Ly, jointHMM, guidepair, K, envCoords);
        return new LinearSpaceBackedForward(jointHMM, x, y, env, th.linSpaceBaseCaseCells);
    }

    // (3) Full envelope on GPU: row-scan (short) vs anti-diagonal (long), gated
    // by the geometric-mean GPU-eligibility threshold.
    const geoMean = Math.sqrt(Lx * Ly);
    if (gpuEligible && geoMean >= th.gpuMinGeoMean) {
        try {
            const { smideForwardWebGPU, smideForwardAntidiagWebGPU } = await import('../webgpu/dispatchers/smide');
            const dispatch = geoMean >= th.rowscanAntidiagGeoMean
                ? smideForwardAntidiagWebGPU
                : smideForwardWebGPU;
            // minLength=0: the size gate is decided here (geoMean ≥ gpuMinGeoMean).
            const wgslResult = await dispatch(jointHMM, x, y, 0, scalarOnly);
            if (wgslResult !== null) return wgslResult;
        } catch (e) {
            if (typeof process !== 'undefined' && process.env.EVOLMOVES_WEBGPU_DEBUG === '1') {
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
    if (Number.isFinite(memoryBudget)) {
        // Linear-space path: skip the full Lx·Ly matrix (WASM/WGSL/TS) entirely.
        // The proposal kernels only sample a path and read the E normalizer,
        // both of which LinearSpaceBackedForward serves in O(SMIDE·min) memory.
        const env = MakeEnvelope(x.length, y.length, jointHMM, guidepair, K, envCoords);
        return new LinearSpaceBackedForward(jointHMM, x, y, env, memoryBudget);
    }
    if (!wasmAvailable()) {
        // TS fallback: identical to the existing call site.
        const env = MakeEnvelope(x.length, y.length, jointHMM, guidepair, K, envCoords);
        return new SmideForwardMatrix(jointHMM, x, y, env);
    }

    const mod = tryLoadWasm()!;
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
        wasm = mod.smide_forward_local_wasm(
            packed.logTransFlat,
            packed.logSubFlat,
            packed.logInsFlat,
            packed.logDelFlat,
            xFlat,
            yFlat,
            packed.alphabetSize,
            lx,
            ly,
            x1,
            y1,
            x2,
            y2,
            pairXs,
            pairYs,
            K,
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
        wasm = mod.smide_forward_banded_wasm(
            packed.logTransFlat,
            packed.logSubFlat,
            packed.logInsFlat,
            packed.logDelFlat,
            xFlat,
            yFlat,
            packed.alphabetSize,
            lx,
            ly,
            pairXs,
            pairYs,
            K,
        );
    } else {
        // Full envelope.
        wasm = mod.smide_forward_full_wasm(
            packed.logTransFlat,
            packed.logSubFlat,
            packed.logInsFlat,
            packed.logDelFlat,
            xFlat,
            yFlat,
            packed.alphabetSize,
            lx,
            ly,
        );
    }

    if (!wasm) {
        // WASM rejected the inputs (shape mismatch).  Fall back to TS.
        if (typeof process !== 'undefined' && process.env.EVOLMOVES_FELS_DEBUG === '1') {
            console.error('SMIDE WASM rejected inputs; falling back to TS.');
        }
        const env = MakeEnvelope(lx, ly, jointHMM, guidepair, K, envCoords);
        return new SmideForwardMatrix(jointHMM, x, y, env);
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
    const mod = tryLoadWasm();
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
