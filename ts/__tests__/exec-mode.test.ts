/**
 * ExecMode — compile-time bit-exactness tier enforcement (doc/plans/wasm-everywhere.md).
 *
 * The ledger's `tier` ('wasm-f64' bit-exact vs 'gpu-f32' statistical) is made HONEST by deriving it from a
 * compile-time run tag: a GPU chain cannot reach the bit-exact audit gate.  These verify the runtime backend
 * config + the tier-derivation; the `@ts-expect-error` line is the actual gate (checked by `tsc --noEmit`,
 * which the CI type-checks — swc strips types at jest runtime, so that line is a compile-time assertion).
 */
import { bitExactMode, acceleratedMode, tagRun, claimFromRun, auditTierClaim, activeBackendIsBitExact, ClaimBody, execModeToLedgerTier, ExecModeKind } from '../ledger/exec-mode';
import { resetGpuPolicy, getGpuPolicyRaw } from '../gpu-policy';

const BODY: ClaimBody = {
    chainId: 'c0', height: 1, manifestHash: 'H(M)', prevStateHash: 'H(X0)',
    seedIn: 'S0', steps: 100, nextStateHash: 'H(X1)', seedOut: 'S1',
};

describe('ExecMode — compile-time bit-exactness tier', () => {
    afterEach(() => resetGpuPolicy());

    it('bitExactMode configures the deterministic backend (GPU off)', () => {
        bitExactMode();
        expect(getGpuPolicyRaw()).toBe('neither');
        expect(activeBackendIsBitExact()).toBe(true);
    });

    it('acceleratedMode permits the GPU', () => {
        acceleratedMode();
        expect(getGpuPolicyRaw()).toBe('both');
        expect(activeBackendIsBitExact()).toBe(false);
    });

    it('tier is DERIVED from the run tag — a bit-exact run yields a wasm-f64 audit claim', () => {
        const run = tagRun(bitExactMode(), { steps: 100 });
        const claim = auditTierClaim(run, BODY);
        expect(claim.tier).toBe('wasm-f64');
    });

    it('a gpu-f32 run still produces a (statistical-tier) claim via claimFromRun', () => {
        const run = tagRun(acceleratedMode(), { steps: 100 });
        const claim = claimFromRun(run, BODY);
        expect(claim.tier).toBe('gpu-f32');
    });

    it('TYPE GATE: a gpu-f32 run cannot reach the bit-exact audit gate (compile error)', () => {
        const gpuRun = tagRun(acceleratedMode(), { steps: 100 });
        // @ts-expect-error — TaggedRun<'gpu-f32'> is NOT assignable to TaggedRun<'wasm-f64'>: GPU chains are
        // statically barred from the bit-exact ledger.  This line failing to error would fail the type-check.
        auditTierClaim(gpuRun, BODY);
        // (At jest runtime swc has stripped the types, so this call runs; the assertion above is the point.)
        expect(true).toBe(true);
    });

    // INC-O0c: the 3-value semantic ExecModeKind (mirrors Rust exec_mode::ExecMode) projects many-to-one
    // onto the 2-value ledger trust tier — only 'audit' is bit-exact ('wasm-f64'); 'throughput' (reordered
    // CPU-f64) and 'gpu-f32' are both the statistical 'gpu-f32' class.  LedgerTier stays binary.
    it('execModeToLedgerTier: audit→wasm-f64, throughput+gpu-f32→gpu-f32 (binary trust projection)', () => {
        expect(execModeToLedgerTier('audit')).toBe('wasm-f64');
        expect(execModeToLedgerTier('throughput')).toBe('gpu-f32');
        expect(execModeToLedgerTier('gpu-f32')).toBe('gpu-f32');
        // Every ExecModeKind maps to a real LedgerTier (exhaustive, no 3rd trust value leaks out).
        const kinds: ExecModeKind[] = ['audit', 'throughput', 'gpu-f32'];
        for (const k of kinds) expect(['wasm-f64', 'gpu-f32']).toContain(execModeToLedgerTier(k));
    });
});
