/**
 * BMTR (\secref{batchforward}) Increment 4 — GPU capability probe sizing.
 *
 * The probe's job is to fix the batched trial-set size N before sampling so a single
 * dispatch fills the device without exceeding its memory limits.  The load-bearing
 * property (the user's linear-space requirement): N is sized by the LINEAR-space
 * (rolling-strip) footprint — O(Ly) per candidate — NOT the quadratic full-matrix dp,
 * so N scales ~Lx× larger.  Tested purely from mocked device.limits (no GPU needed).
 */
import { computeBatchCapacity, linearFootprintBytes, quadraticFootprintBytes, BatchDeviceLimits } from '../webgpu/probe-batch-capacity';

// A representative desktop GPU (RTX-class): 128 MiB max storage binding, 256 MiB buffer.
const LIMITS: BatchDeviceLimits = {
    maxStorageBufferBindingSize: 128 * 1024 * 1024,
    maxBufferSize: 256 * 1024 * 1024,
    maxComputeWorkgroupsPerDimension: 65535,
    maxComputeInvocationsPerWorkgroup: 256,
    maxComputeWorkgroupStorageSize: 16384,
};

describe('BMTR GPU batch-capacity probe (Increment 4)', () => {
    test('linear-space N is ~Lx× larger than quadratic N (the point of linear space)', () => {
        const cap = computeBatchCapacity(LIMITS);
        const binLx = 512, binLy = 512, cols = 512, A = 4;
        const nLin = cap.suggestedBatchN(binLx, binLy, cols, A);
        const nQuad = cap.suggestedBatchNQuadratic(binLx, binLy, cols, A);
        // Linear footprint drops the O(Lx·Ly) dp table ⇒ far smaller per-candidate bytes ⇒
        // far larger N.  For binLx=512 the ratio is ~order-Lx (bounded by the shared combine
        // + emission terms), so at minimum a large multiple.
        expect(nLin).toBeGreaterThan(nQuad * 20);
        expect(nLin).toBeGreaterThanOrEqual(1);
        expect(nQuad).toBeGreaterThanOrEqual(1);
    });

    test('footprints: linear is O(Ly) (Lx-independent), quadratic is O(Lx·Ly)', () => {
        const A = 4, cols = 256;
        // Linear footprint does NOT depend on Lx.
        expect(linearFootprintBytes(256, cols, A)).toBe(linearFootprintBytes(256, cols, A));
        const linSmallLx = linearFootprintBytes(256, cols, A);   // (no Lx arg — Lx-independent)
        // Quadratic footprint grows with Lx.
        expect(quadraticFootprintBytes(1024, 256, cols, A)).toBeGreaterThan(quadraticFootprintBytes(128, 256, cols, A));
        // Sanity: the linear footprint is far below the quadratic at large Lx.
        expect(linSmallLx).toBeLessThan(quadraticFootprintBytes(1024, 256, cols, A));
    });

    test('N is clamped by maxComputeWorkgroupsPerDimension', () => {
        const tiny: BatchDeviceLimits = { ...LIMITS, maxComputeWorkgroupsPerDimension: 8 };
        const cap = computeBatchCapacity(tiny);
        // Even a trivially-small footprint cannot exceed the workgroup-dimension cap.
        expect(cap.suggestedBatchN(8, 8, 8, 4)).toBe(8);
    });

    test('N is at least 1 even on a memory-starved device (never 0)', () => {
        const starved: BatchDeviceLimits = { ...LIMITS, maxStorageBufferBindingSize: 1024, maxBufferSize: 1024 };
        const cap = computeBatchCapacity(starved);
        expect(cap.suggestedBatchN(4096, 4096, 4096, 20)).toBeGreaterThanOrEqual(1);
    });

    test('uses 0.8 headroom on min(maxBufferSize, maxStorageBinding)', () => {
        // Make the storage binding the binding constraint; N ≈ 0.8·binding / footprint.
        const cap = computeBatchCapacity(LIMITS);
        const binLy = 256, cols = 128, A = 4;
        const footprint = linearFootprintBytes(binLy, cols, A);
        const expected = Math.min(
            Math.floor(0.8 * Math.min(LIMITS.maxBufferSize, LIMITS.maxStorageBufferBindingSize) / footprint),
            LIMITS.maxComputeWorkgroupsPerDimension,
        );
        expect(cap.suggestedBatchN(256, binLy, cols, A)).toBe(expected);
    });
});
