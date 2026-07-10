/**
 * F2.8 parallel `FamilyWorkerPool` — the pure config-transport helpers.
 *
 * Kept in a SEPARATE module (no `worker_threads` / `import.meta`) so the
 * multi-family runner can decide whether a config is pool-eligible — and the fast
 * test suite can exercise these decisions — WITHOUT loading the worker machinery.
 * `ts/family-worker-pool.ts` (main-thread pool) and `ts/family-worker.ts` (worker)
 * consume the same helpers.
 */
import { MCMCConfig } from './mcmc-runner';

/** The structured-clone-safe scalar/object subset of MCMCConfig transported to a
 *  worker (numbers, strings, booleans, plain objects, arrays, Maps). */
export type FamilyScalarConfig = Record<string, unknown>;

/** Config fields that cannot cross the worker boundary AND affect results (or are
 *  observer hooks the pool cannot fire).  If any is set, the caller must run the
 *  serial path instead; the returned string names the offender (for a note),
 *  `null` ⇒ the config is pool-eligible. */
export function familyPoolIncompatibility(config: MCMCConfig): string | null {
    if (config.finalTarget) return 'finalTarget (pluggable target is function-valued)';
    if (config.proposeEnvCoords || config.logEnvCoordsProposalProb) return 'proposeEnvCoords (function-valued)';
    if (config.onProposal) return 'onProposal (per-iteration observer cannot cross the worker boundary)';
    if (config.onThinnedSample) return 'onThinnedSample (observer cannot cross the worker boundary)';
    if (config.cooperativeYield) return 'cooperativeYield (function-valued)';
    if (config.checkpointStore) return 'checkpointStore (function-valued)';
    if (config.snapshotPath) return 'snapshotPath (per-family snapshot paths would collide)';
    if (config.errorSnapshotPath) return 'errorSnapshotPath (per-family paths would collide)';
    if (config.referenceHistory) return 'referenceHistory (trace-distance reference not transported)';
    return null;
}

/** Build the structured-clone-safe subset of a config: strip the fields supplied
 *  out-of-band (params/priorTerms/seed/resumeExtra/alphabet), the function-valued
 *  hooks (already gated by {@link familyPoolIncompatibility}), and the per-run
 *  file paths.  Everything left (numIterations, moveWeights, bandWidth, thinning,
 *  burnIn, caps, gpuPolicy, reattach/slide/bmtr tunables, adapt knobs, resume
 *  RNG/move state, …) is structured-clone-safe. */
export function cloneableFamilyConfig(config: MCMCConfig): FamilyScalarConfig {
    const {
        // supplied out-of-band per worker / per task:
        params: _params, priorTerms: _priorTerms, priorTermSpecs: _pts,
        seed: _seed, resumeExtra: _resumeExtra, alphabet: _alphabet,
        // gated function hooks (never present on the pool path):
        finalTarget: _ft, shouldStop: _ss, cooperativeYield: _cy,
        proposeEnvCoords: _pec, logEnvCoordsProposalProb: _lep,
        onProposal: _op, onThinnedSample: _ots, checkpointStore: _cs,
        referenceHistory: _rh,
        // per-run file paths (dropped — pure observability, would collide):
        snapshotPath: _sp, errorSnapshotPath: _esp,
        ...rest
    } = config as MCMCConfig & { priorTermSpecs?: unknown };
    return rest as FamilyScalarConfig;
}
