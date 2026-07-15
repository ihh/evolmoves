/**
 * Central registry of the kernel's MODULE-LEVEL (process-global) caches.
 *
 * WHY (the checkpoint-resume-safety bug class — [[checkpoint-resume-safety-class]]): a hidden global
 * cache is exactly the kind of hidden state that can make a run non-reproducible if its keys are not a
 * pure function of chain-state CONTENT (an order-dependent or colliding key returns a stale value).
 * The caches here are all CONTENT-keyed by construction (a `paramsHash`, a canonical column descriptor,
 * a content object identity), which is what makes them correct — but "trust the keys" is not enough on
 * its own.  This registry adds the three properties the resume-safety review demanded of every global
 * cache:
 *
 *   1. FLUSH — `resetAllKernelCaches()` clears every registered cache in one call, so a caller that
 *      wants a guaranteed-clean slate (a resume boundary, a test, a reused web worker, a new family in
 *      a multi-family run) can get one without knowing each cache's private reset function.
 *   2. TRACE — `kernelCacheStats()` reports every cache's size (+ optional hit/miss stats), so cache
 *      state is OBSERVABLE instead of hidden.
 *   3. VISIBILITY — a global cache that registers here is greppable and enumerable; the companion guard
 *      (`ts/__tests__/cache-registry-guard.test.ts`) fails the build if a kernel module declares a
 *      top-level cache without registering it, so a new hidden global cache cannot land unnoticed.
 *
 * Registration happens at module load (each cache module calls `registerKernelCache` at import time),
 * so only caches in the actually-imported closure are registered — which is exactly the set that can
 * hold live state.  This does NOT eliminate global caches (they are a deliberate, content-addressed
 * performance choice — `exp(Q·ℓ)` is expensive and pure); it makes them MANAGED and OBSERVABLE.
 */

/** A registered module-global cache: a name plus flush + size (+ optional stats) hooks. */
export interface KernelCacheHandle {
    /** Unique, stable identifier (module-qualified, e.g. `felsenstein.expByParams`). */
    readonly name: string;
    /** Clear all entries.  MUST leave the cache usable (empty), never broken. */
    reset(): void;
    /** Current entry count, or `-1` if not enumerable (a `WeakMap` has no size). */
    size(): number;
    /** Optional richer counters (hits/misses/…) for the trace. */
    stats?(): Record<string, number>;
}

const _registry = new Map<string, KernelCacheHandle>();

/**
 * Register a module-global cache.  Call once at module load.  Idempotent by NAME: re-registering the
 * same name (e.g. under a jest module reset) replaces the prior handle rather than throwing, so a
 * re-imported module doesn't fail — but a DIFFERENT cache reusing an existing name is a bug the caller
 * should catch by choosing a unique name.
 */
export function registerKernelCache(handle: KernelCacheHandle): void {
    _registry.set(handle.name, handle);
}

/** Flush EVERY registered kernel cache.  Content-keyed caches are always safe to flush (a flush only
 *  costs recomputation, never correctness); use at resume boundaries / between in-process runs. */
export function resetAllKernelCaches(): void {
    for (const h of _registry.values()) h.reset();
}

/** TRACE: every registered cache's name + size (+ stats).  `size` is `-1` for non-enumerable WeakMaps. */
export function kernelCacheStats(): Array<{ name: string; size: number; stats?: Record<string, number> }> {
    return [..._registry.values()]
        .sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))
        .map((h) => {
            const s = h.stats?.();
            return s ? { name: h.name, size: h.size(), stats: s } : { name: h.name, size: h.size() };
        });
}

/** The registered cache names (sorted).  Used by the guard to check coverage. */
export function listKernelCaches(): string[] {
    return [..._registry.keys()].sort();
}
