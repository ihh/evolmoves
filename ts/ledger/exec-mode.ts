/**
 * ExecMode — the COMPILE-TIME bit-exactness tag that makes the ledger's runtime `tier` field honest.
 *
 * The ledger already distinguishes bit-exact from approximate execution as a runtime string
 * ({@link LedgerTier}: `'wasm-f64'` = bit-exact & re-runnable, `'gpu-f32'` = statistical & quorum-checked;
 * see `block.ts`).  But a bare string can be MISLABELLED — nothing stops a GPU chain's result from being
 * stamped `'wasm-f64'` and submitted to the bit-exact audit tier.  This module lifts that distinction into the
 * TYPE system:
 *
 *   - a run executes under an {@link ExecMode}`<T>` whose `T` IS the `LedgerTier`;
 *   - the tag flows Mode → Runner → Result as a {@link TaggedRun}`<T>`;
 *   - the audit-tier gate {@link auditTierClaim} REQUIRES a `TaggedRun<'wasm-f64'>` — a `gpu-f32` run is a
 *     different, non-assignable type, so it will NOT compile there.
 *
 * ⇒ a GPU chain is *statically barred* from producing a bit-exactly-verifiable block.  A mislabel is a
 * compile error, not a latent trust hole.
 *
 * Why coarse (run-level) and not per-value: per-value bit-exactness can't be typed — `a + b` and `Math.sqrt`
 * strip any brand, so a JS `number` can't carry a phantom through arithmetic.  This run-level tag catches the
 * one mistake that matters: a non-bit-exact chain reaching the bit-exact ledger.
 *
 * Three independent layers meet at one concept: the {@link ExecMode} constructor is the single place that
 * configures the backend HONESTLY (bit-exact ⇒ GPU off); the TYPE gate prevents signing anything else; and
 * the cross-engine determinism gate (`ledger/determinism-harness.ts`) is the empirical proof that a
 * `'wasm-f64'` run really is byte-identical across engines.  See doc/plans/wasm-everywhere.md.
 */
import { setGpuPolicy, getGpuPolicyRaw } from '../gpu-policy';
import type { LedgerTier, BlockClaim } from './block';

// Phantom brand — `T`-indexed and NOT exported, so `ExecMode<'wasm-f64'>` and `ExecMode<'gpu-f32'>` are
// mutually non-assignable and neither can be forged outside the constructors below (short of a deliberate,
// auditable `as`-cast — the standard limit of TS branding).
declare const EXEC_BRAND: unique symbol;

/** A witness that a run is executing under tier `T`.  Obtainable ONLY from {@link bitExactMode} /
 *  {@link acceleratedMode} — which also configure the backend so the tag is truthful. */
export interface ExecMode<T extends LedgerTier> {
    readonly tier: T;
    readonly [EXEC_BRAND]: T;
}

/**
 * Enter BIT-EXACT mode: configure the fully-deterministic backend (GPU OFF ⇒ f64 WASM/CPU only; det-math is
 * the always-on `Util.*` seam) and return the compile-time witness.  The ONLY source of `ExecMode<'wasm-f64'>`.
 */
export function bitExactMode(): ExecMode<'wasm-f64'> {
    setGpuPolicy('neither');
    // (A future FastMode toggle will additionally route Util.* back to native Math.* for the gpu-f32 path;
    //  det-math is on by default today, so bit-exact mode needs only to disable the GPU.)
    return { tier: 'wasm-f64' } as unknown as ExecMode<'wasm-f64'>;
}

/** Enter ACCELERATED mode: permit the GPU (f32, not bit-reproducible).  The source of `ExecMode<'gpu-f32'>`. */
export function acceleratedMode(): ExecMode<'gpu-f32'> {
    setGpuPolicy('both');
    return { tier: 'gpu-f32' } as unknown as ExecMode<'gpu-f32'>;
}

/** The active backend tier, read back from the GPU policy — for a diagnostic/assertion that the runtime
 *  matches the mode's claim (`'neither'` ⇒ bit-exact-capable). */
export function activeBackendIsBitExact(): boolean {
    return getGpuPolicyRaw() === 'neither';
}

/** A run result carrying the tier it was computed under — the tag flows Mode → Runner → Result. */
export interface TaggedRun<T extends LedgerTier, R> {
    readonly tier: T;
    readonly result: R;
    readonly [EXEC_BRAND]: T;
}

/** Tag a run's result with the mode it ran under.  (The runner calls this; here it is the seam.) */
export function tagRun<T extends LedgerTier, R>(mode: ExecMode<T>, result: R): TaggedRun<T, R> {
    return { tier: mode.tier, result } as unknown as TaggedRun<T, R>;
}

// --- the ledger gate: `tier` is DERIVED from the type, never free-form -------------------------------------

/** A {@link BlockClaim} minus its `tier` — the transition fields; the tier is supplied by the run's tag. */
export type ClaimBody = Omit<BlockClaim, 'tier'>;

/** Build a `BlockClaim` from a run — `tier` is taken from the run's compile-time tag, so it CANNOT be
 *  mislabelled: a `gpu-f32` run yields `tier:'gpu-f32'`, a `wasm-f64` run yields `tier:'wasm-f64'`.  Use this
 *  for the statistical (mass) tier; use {@link auditTierClaim} when a bit-exact claim is required. */
export function claimFromRun<T extends LedgerTier>(run: TaggedRun<T, unknown>, body: ClaimBody): BlockClaim & { tier: T } {
    return { ...body, tier: run.tier } as BlockClaim & { tier: T };
}

/**
 * The AUDIT-tier gate: only a bit-exact (`wasm-f64`) run can produce a bit-exactly-verifiable claim.
 *
 * A `TaggedRun<'gpu-f32'>` is a different, non-assignable type and will NOT compile here — GPU chains are
 * statically barred from the bit-exact ledger (they flow through {@link claimFromRun} into the statistical /
 * quorum tier instead).  This is the compile-time distinction: "a GPU chain cannot reach the audit ledger."
 */
export function auditTierClaim(run: TaggedRun<'wasm-f64', unknown>, body: ClaimBody): BlockClaim & { tier: 'wasm-f64' } {
    return claimFromRun(run, body);
}

// --- INC-O0c: the 3-value SEMANTIC execution mode (Phase-2 plan) -------------------------------------------
//
// This is DISTINCT from the branded {@link ExecMode}`<T>` above (which is the 2-value compile-time
// ledger-TRUST tag).  `ExecModeKind` is the RUST engine's `exec_mode::ExecMode` (`rust/src/numerics/exec_mode.rs`):
// the 3-value SEMANTIC mode the Phase-2 parity gate pins to.  `LedgerTier` is its 2-value TRUST projection,
// via the many-to-one {@link execModeToLedgerTier}.  `LedgerTier` stays binary — a reordered CPU-f64
// ('throughput') run is no more cross-engine bit-reproducible than a GPU run, so both project to the
// statistical 'gpu-f32' trust class; only 'audit' is bit-exact ('wasm-f64').  Widening `LedgerTier` to 3
// values was rejected (it ripples into block signing / storage / quorum).

/** The engine's semantic execution mode (mirrors Rust `exec_mode::ExecMode`): `'audit'` = bit-identical
 *  native⇔wasm⇔TS (the parity gate pins here, the DEFAULT); `'throughput'` = CPU-f64 reordered for speed
 *  (INC-O3+, not cross-engine reproducible); `'gpu-f32'` = f32 on-device (INC-O6, throughput-only). */
export type ExecModeKind = 'audit' | 'throughput' | 'gpu-f32';

/** Project the 3-value semantic mode to the 2-value ledger TRUST tier (many-to-one): only `'audit'` keeps
 *  the bit-identical / re-runnable `'wasm-f64'` trust; `'throughput'` (reordered CPU-f64) and `'gpu-f32'`
 *  are both the statistical / quorum-checked `'gpu-f32'` class.  The worker's gpuPolicy-only derivation
 *  (`gpuPolicy==='neither' ? 'wasm-f64' : 'gpu-f32'`) cannot tell audit from a throughput CPU run — this
 *  closes that gap once the active ExecMode is threaded through (P3 wire-format work). */
export function execModeToLedgerTier(k: ExecModeKind): LedgerTier {
    return k === 'audit' ? 'wasm-f64' : 'gpu-f32';
}
