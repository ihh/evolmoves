/**
 * Program-wide GPU dispatch policy — ONE switch deciding which DP engines may
 * use the GPU.
 *
 * Replaces the previous tangle of `forceCpuForward` (which only set
 * `gpuMinGeoMean = Infinity`, and was *silently bypassed* by the linear-space
 * Forward path — so a "forceCpuForward" run could still land the Forward on the
 * GPU), plus three duplicated `EVOLMOVES_DISABLE_WGSL` env checks.  That mess
 * made it impossible to cleanly benchmark Forward-on-GPU vs not; this single
 * policy gives three well-defined points on one box.
 *
 *   - `'neither'`     — all CPU (WASM/TS).  No engine touches the GPU.
 *   - `'felsenstein'` — Felsenstein (and the triad-gap block DP) may use the
 *                       GPU; the SMIDE Forward stays on the CPU.
 *   - `'both'`        — additionally the SMIDE Forward uses the GPU,
 *                       UNCONDITIONALLY (subject only to the full-envelope
 *                       capability gate).  There is no length cutoff: the
 *                       single-call GPU win starts at √(Lx·Ly)≈64 (negligible),
 *                       and the swarm — the only regime where a higher cutoff
 *                       would help — selects `'felsenstein'` instead.
 *                       (`gpuMinGeoMean` abolished 2026-06-08.)
 *
 * Triad-gap is grouped WITH Felsenstein: historically both were gated only by
 * `EVOLMOVES_DISABLE_WGSL` (the Forward was the one with the separate, broken
 * `forceCpuForward`).  If the triad-gap block ever wants to track the Forward
 * instead, split it out here.
 *
 * Run-scoped, like `setForwardThresholds` / `setForwardMemoryBudget`: the MCMC
 * runners snapshot the policy, apply `config.gpuPolicy`, and restore in a
 * `finally`.
 *
 * The GPU is disabled program-wide with `setGpuPolicy('neither')` (the set-once
 * replacement for the former `EVOLMOVES_DISABLE_WGSL=1` env kill-switch — the
 * kernel reads no ambient environment).
 */

export type GpuPolicy = 'neither' | 'felsenstein' | 'both';

export const GPU_POLICIES: readonly GpuPolicy[] = ['neither', 'felsenstein', 'both'];

/** Library default.  Faithful to the pre-refactor *intent*: the GPU is eligible
 *  (subject to per-engine thresholds) unless a caller opts out.  The SBC swarm
 *  harness overrides this to `'felsenstein'` (Forward forced to CPU — a swarm of
 *  small chains can't beat N CPU cores with one shared GPU). */
const DEFAULT_POLICY: GpuPolicy = 'both';

let current: GpuPolicy = DEFAULT_POLICY;

/** The active policy.  Set-once at the boundary; disable the GPU program-wide with
 *  `setGpuPolicy('neither')` (the former `EVOLMOVES_DISABLE_WGSL` env kill-switch). */
export function getGpuPolicy(): GpuPolicy {
    return current;
}

/** Set the program-wide policy.  Run-scoped: callers that change it for a region
 *  should snapshot via {@link getGpuPolicyRaw} and restore in a `finally`. */
export function setGpuPolicy(p: GpuPolicy): void {
    current = validateGpuPolicy(p);
}

/** The configured policy — for snapshot/restore so a `finally` puts back exactly
 *  what was set.  (Now identical to {@link getGpuPolicy}; retained as the stable
 *  snapshot/restore entry point.) */
export function getGpuPolicyRaw(): GpuPolicy {
    return current;
}

/** Restore the library default. */
export function resetGpuPolicy(): void {
    current = DEFAULT_POLICY;
}

/** Validate / normalise a policy string that may have come from a JSON config. */
export function validateGpuPolicy(p: GpuPolicy): GpuPolicy {
    if (p !== 'neither' && p !== 'felsenstein' && p !== 'both') {
        throw new Error(
            `invalid gpuPolicy: ${JSON.stringify(p)} (expected 'neither' | 'felsenstein' | 'both')`);
    }
    return p;
}

// --- per-engine derived gates (the dispatchers consult these) ---------------

/** Forward DP on GPU?  Only under `'both'` (full-envelope gate in the
 *  dispatcher; no length cutoff). */
export function forwardGpuEnabled(): boolean {
    return getGpuPolicy() === 'both';
}

/** Felsenstein on GPU?  Under `'felsenstein'` or `'both'` (still subject to the
 *  dispatcher's workload heuristic). */
export function felsensteinGpuEnabled(): boolean {
    return getGpuPolicy() !== 'neither';
}

/** Triad-gap block DP on GPU?  Grouped with Felsenstein. */
export function triadGapGpuEnabled(): boolean {
    return getGpuPolicy() !== 'neither';
}

// --- GPU boundary settings (translated from the former EVOLMOVES_GPU / EVOLMOVES_DISABLE_SUBGROUPS
//     env vars — set-once at the CLI/host boundary, never read from process.env in library code;
//     enforced by ts/__tests__/kernel-firewall-guard.test.ts) --------------------------------------

let subgroupsDisabledFlag = false;
/** Disable the WGSL subgroup-optimised kernel variant (falls back to the portable variant).
 *  Set at the boundary; was `EVOLMOVES_DISABLE_SUBGROUPS=1`. */
export function setSubgroupsDisabled(v: boolean): void { subgroupsDisabledFlag = v; }
export function subgroupsDisabled(): boolean { return subgroupsDisabledFlag; }

let gpuExplicitlyRequestedFlag = false;
/** Did the user EXPLICITLY request the GPU (so a failure to reach it should warn loudly)?  Set at the
 *  boundary; was `EVOLMOVES_GPU=1`. */
export function setGpuExplicitlyRequested(v: boolean): void { gpuExplicitlyRequestedFlag = v; }
export function gpuExplicitlyRequested(): boolean { return gpuExplicitlyRequestedFlag; }
