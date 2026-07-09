/**
 * Unit tests for the program-wide GPU dispatch policy (ts/gpu-policy.ts).
 *
 * Exercises the three policies ('neither' | 'felsenstein' | 'both'), the
 * per-engine derived gates, the config validator, and the snapshot/restore
 * (run-scoping) contract.  The GPU is disabled program-wide with
 * `setGpuPolicy('neither')` (the set-once replacement for the removed
 * EVOLMOVES_DISABLE_WGSL env kill-switch).
 */
import {
    GpuPolicy,
    getGpuPolicy,
    getGpuPolicyRaw,
    setGpuPolicy,
    resetGpuPolicy,
    validateGpuPolicy,
    forwardGpuEnabled,
    felsensteinGpuEnabled,
    triadGapGpuEnabled,
} from '../gpu-policy';

describe('gpu-policy', () => {
    beforeEach(() => { resetGpuPolicy(); });
    afterEach(() => { resetGpuPolicy(); });

    it('defaults to "both" (library default)', async () => {
        expect(getGpuPolicy()).toBe('both');
    });

    it('"neither" disables every engine', async () => {
        setGpuPolicy('neither');
        expect(forwardGpuEnabled()).toBe(false);
        expect(felsensteinGpuEnabled()).toBe(false);
        expect(triadGapGpuEnabled()).toBe(false);
    });

    it('"felsenstein" enables Felsenstein + triad-gap, NOT the Forward', async () => {
        setGpuPolicy('felsenstein');
        expect(forwardGpuEnabled()).toBe(false);
        expect(felsensteinGpuEnabled()).toBe(true);
        expect(triadGapGpuEnabled()).toBe(true);
    });

    it('"both" enables all three engines', async () => {
        setGpuPolicy('both');
        expect(forwardGpuEnabled()).toBe(true);
        expect(felsensteinGpuEnabled()).toBe(true);
        expect(triadGapGpuEnabled()).toBe(true);
    });

    it('setGpuPolicy("neither") disables every engine and is preserved by the raw getter', async () => {
        setGpuPolicy('neither');
        expect(getGpuPolicy()).toBe('neither');
        expect(forwardGpuEnabled()).toBe(false);
        expect(felsensteinGpuEnabled()).toBe(false);
        expect(triadGapGpuEnabled()).toBe(false);
        expect(getGpuPolicyRaw()).toBe('neither');
    });

    it('snapshot/restore (run-scoping) puts back exactly what was set', async () => {
        setGpuPolicy('felsenstein');
        const saved = getGpuPolicyRaw();
        setGpuPolicy('both');
        expect(getGpuPolicy()).toBe('both');
        setGpuPolicy(saved);
        expect(getGpuPolicy()).toBe('felsenstein');
    });

    it('validateGpuPolicy accepts the three valid values', async () => {
        for (const p of ['neither', 'felsenstein', 'both'] as GpuPolicy[]) {
            expect(validateGpuPolicy(p)).toBe(p);
        }
    });

    it('validateGpuPolicy throws on an invalid value (e.g. from a bad JSON config)', async () => {
        expect(() => validateGpuPolicy('gpu' as unknown as GpuPolicy)).toThrow(/invalid gpuPolicy/);
        expect(() => setGpuPolicy('always' as unknown as GpuPolicy)).toThrow(/invalid gpuPolicy/);
    });

    it('resetGpuPolicy restores the "both" default', async () => {
        setGpuPolicy('neither');
        resetGpuPolicy();
        expect(getGpuPolicy()).toBe('both');
    });
});
