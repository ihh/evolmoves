/**
 * Unit tests for the program-wide GPU dispatch policy (ts/gpu-policy.ts).
 *
 * Exercises the three policies ('neither' | 'felsenstein' | 'both'), the
 * per-engine derived gates, the EVOLMOVES_DISABLE_WGSL global kill-switch, the
 * config validator, and the snapshot/restore (run-scoping) contract.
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
    const savedEnv = process.env.EVOLMOVES_DISABLE_WGSL;
    beforeEach(() => {
        delete process.env.EVOLMOVES_DISABLE_WGSL;
        resetGpuPolicy();
    });
    afterEach(() => {
        if (savedEnv === undefined) delete process.env.EVOLMOVES_DISABLE_WGSL;
        else process.env.EVOLMOVES_DISABLE_WGSL = savedEnv;
        resetGpuPolicy();
    });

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

    it('EVOLMOVES_DISABLE_WGSL=1 forces effective "neither" regardless of policy', async () => {
        setGpuPolicy('both');
        process.env.EVOLMOVES_DISABLE_WGSL = '1';
        expect(getGpuPolicy()).toBe('neither');
        expect(forwardGpuEnabled()).toBe(false);
        expect(felsensteinGpuEnabled()).toBe(false);
        expect(triadGapGpuEnabled()).toBe(false);
        // ...but the RAW (configured) value is preserved for snapshot/restore.
        expect(getGpuPolicyRaw()).toBe('both');
    });

    it('EVOLMOVES_DISABLE_WGSL set to anything other than "1" does NOT disable', async () => {
        setGpuPolicy('both');
        process.env.EVOLMOVES_DISABLE_WGSL = '0';
        expect(getGpuPolicy()).toBe('both');
        process.env.EVOLMOVES_DISABLE_WGSL = 'true';
        expect(getGpuPolicy()).toBe('both');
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
