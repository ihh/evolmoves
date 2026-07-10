/**
 * GPU capability probe for the BATCHED multiple-try reattachment (BMTR,
 * \secref{batchforward}) — sizes the trial-set count N so a single batched dispatch
 * fills the device without exceeding its memory limits.
 *
 * LINEAR-SPACE sizing (the load-bearing choice).  BMTR's per-candidate weight needs
 * only the SCALAR realign-marginal Forward likelihood — not the full DP matrix / a
 * traceback — so each candidate runs the linear-space (rolling-strip) Forward that
 * already backs makeSmideForwardAsync (ts/smide.ts forwardLikelihoodLinearSpace, the
 * WASM smide_linspace_forward_*, the WebGPU smide-linspace dispatcher).  Its footprint
 * is O(Ly) (two rolling rows + one emission strip), NOT O(Lx·Ly), so N scales ~Lx×
 * larger than a quadratic-dp batch would allow — the whole point of batching the
 * weights.  `suggestedBatchNQuadratic` is retained for the (rarer) full-matrix /
 * traceback dispatch of the SELECTED candidate.
 *
 * The core sizing is a PURE function of the device limits (`computeBatchCapacity`), so
 * it is unit-testable with mocked `device.limits` and never needs a live GPU; the
 * async `probeGpuBatchCapacity` just reads `tryGetHost().device.limits` and delegates.
 *
 * Plan: doc/archive/batched-multitry-reattachment.md §3.3.
 */
import { tryGetHost } from './host';

/** The device limits the batch sizing depends on (a subset of GPUSupportedLimits). */
export interface BatchDeviceLimits {
    maxStorageBufferBindingSize: number;
    maxBufferSize: number;
    maxComputeWorkgroupsPerDimension: number;
    maxComputeInvocationsPerWorkgroup: number;
    maxComputeWorkgroupStorageSize: number;
}

export interface GpuBatchCapacity {
    maxStorageBinding: number;
    maxBufferSize: number;
    maxWorkgroupsPerDim: number;
    maxInvocationsPerWG: number;
    maxWgStorage: number;
    /** LINEAR-space per-candidate batch size (the default): footprint ≈
     *  2·(binLy+1)·3·4  (two rolling [M,I,D] rows)  +  binLy·A·4  (emission strip)  +
     *  cols·(A+1)·4      (the Felsenstein attach-combine buffers),
     *  usable = 0.8·min(maxBufferSize, maxStorageBinding), clamped by maxWorkgroupsPerDim. */
    suggestedBatchN(binLx: number, binLy: number, cols: number, A: number): number;
    /** QUADRATIC (full-matrix) per-candidate batch size — for the traceback dispatch of
     *  the selected candidate: footprint ≈ (binLx+1)(binLy+1)·3·4 + binLx·binLy·4 + combine. */
    suggestedBatchNQuadratic(binLx: number, binLy: number, cols: number, A: number): number;
}

/** Headroom fraction (mirrors profile-forward.ts's existing 0.8 for suggestedGpuCellLimit). */
const HEADROOM = 0.8;
const F32 = 4;

/** Per-candidate byte footprints. */
export function linearFootprintBytes(binLy: number, cols: number, A: number): number {
    const rollingRows = 2 * (binLy + 1) * 3 * F32;   // two [M,I,D] rows
    const emissionStrip = binLy * A * F32;           // the y-profile / log-match strip
    const combine = cols * (A + 1) * F32;            // Felsenstein attach-combine per column
    return rollingRows + emissionStrip + combine;
}
export function quadraticFootprintBytes(binLx: number, binLy: number, cols: number, A: number): number {
    const dp = (binLx + 1) * (binLy + 1) * 3 * F32;  // full [M,I,D] table
    const logMatch = binLx * binLy * F32;
    const combine = cols * (A + 1) * F32;
    return dp + logMatch + combine;
}

/** PURE core: derive the batch capacity + sizing closures from device limits.  Unit-
 *  testable without a GPU (feed a mocked `BatchDeviceLimits`). */
export function computeBatchCapacity(limits: BatchDeviceLimits): GpuBatchCapacity {
    const maxStorageBinding = limits.maxStorageBufferBindingSize;
    const maxBufferSize = limits.maxBufferSize;
    const maxWorkgroupsPerDim = limits.maxComputeWorkgroupsPerDimension;
    const usable = HEADROOM * Math.min(maxBufferSize, maxStorageBinding);
    const sizeFrom = (footprint: number): number => {
        if (!(footprint > 0) || !Number.isFinite(footprint)) return 1;
        const byMemory = Math.floor(usable / footprint);
        return Math.max(1, Math.min(byMemory, maxWorkgroupsPerDim));
    };
    return {
        maxStorageBinding, maxBufferSize, maxWorkgroupsPerDim,
        maxInvocationsPerWG: limits.maxComputeInvocationsPerWorkgroup,
        maxWgStorage: limits.maxComputeWorkgroupStorageSize,
        suggestedBatchN: (binLx, binLy, cols, A) => sizeFrom(linearFootprintBytes(binLy, cols, A)),
        suggestedBatchNQuadratic: (binLx, binLy, cols, A) => sizeFrom(quadraticFootprintBytes(binLx, binLy, cols, A)),
    };
}

/** Probe the live GPU device (via {@link tryGetHost}) and return its batch capacity;
 *  `null` on no-GPU (the caller falls back to the `--bmtr-candidates` CPU/WASM default). */
export async function probeGpuBatchCapacity(): Promise<GpuBatchCapacity | null> {
    const host = await tryGetHost();
    if (host === null) return null;
    const L = host.device.limits;
    return computeBatchCapacity({
        maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
        maxBufferSize: L.maxBufferSize,
        maxComputeWorkgroupsPerDimension: L.maxComputeWorkgroupsPerDimension,
        maxComputeInvocationsPerWorkgroup: L.maxComputeInvocationsPerWorkgroup,
        maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize,
    });
}
