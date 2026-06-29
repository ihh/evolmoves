/**
 * F2.8 hierarchical linkage — multi-family MCMC runner (`\secref{linkage}`).
 *
 * Runs one model jointly over a COLLECTION of histories (families/loci).  This
 * is the Inc-2 skeleton: it handles the **uncoupled** case — families with no
 * shared (`'global'`-scoped) state are mutually independent, so each is run as
 * its own chain.  At N=1 with an empty `globalExtra` this reduces to a single
 * `runMCMC(history, config)` call, byte-for-byte the present single-`History`
 * behaviour (the bit-identicality invariant pinned by
 * `ts/__tests__/multifamily-n1-bit-identical.test.ts`).
 *
 * Cross-family coupling — global-parameter moves whose acceptance sums the
 * per-family likelihood change across all families, with shared priors counted
 * once (`\eqref{linkage-target}`) — is F2.8 Inc 3 and throws here for now.
 * Per-family-parallel evaluation via a worker pool is Inc 4.
 */
import { runMCMC, MCMCConfig, MCMCResult } from './mcmc-runner';
import { CollectionState, StateSlot } from './priors';
import { Real } from './mathutil';

export interface MultiFamilyResult {
    /** Per-family chain results, in the input family order. */
    families: MCMCResult[];
    /** The shared global state (echoed back; empty until Inc 3 samples it). */
    globalExtra: Map<string, StateSlot>;
}

/** Golden-ratio odd constant: decorrelates per-family LCG seed streams without
 *  the adjacent-seed correlation a `seed + f` stride would risk.  Family 0 keeps
 *  the original seed (so N=1 stays bit-identical). */
const FAMILY_SEED_STRIDE = 0x9e3779b9;

export async function runMultiFamilyMCMC(
    collection: CollectionState,
    config: MCMCConfig,
): Promise<MultiFamilyResult> {
    const { families, globalExtra } = collection;
    if (families.length === 0) {
        throw new Error('runMultiFamilyMCMC: empty family collection');
    }
    if (globalExtra.size > 0) {
        throw new Error(
            'runMultiFamilyMCMC: cross-family (global) linkage is not yet implemented (F2.8 Inc 3). ' +
            'Provide an empty globalExtra to run the families as independent chains.',
        );
    }

    // N=1, empty extra, original seed ⇒ delegate with the ORIGINAL config object
    // (no spread) so the call is a literal pass-through to runMCMC — the
    // bit-identical guarantee.
    if (families.length === 1 && families[0].extra.size === 0) {
        return { families: [await runMCMC(families[0].history, config)], globalExtra };
    }

    // No global coupling ⇒ families are independent; run each as its own chain.
    // (Serial here; Inc 4 parallelises this loop over the worker pool.)
    const results: MCMCResult[] = [];
    for (let f = 0; f < families.length; f++) {
        const fam = families[f];
        const seed = f === 0 ? config.seed : (config.seed + f * FAMILY_SEED_STRIDE) >>> 0;
        const famConfig: MCMCConfig = fam.extra.size === 0
            ? { ...config, seed }
            : { ...config, seed, resumeExtra: fam.extra };
        results.push(await runMCMC(fam.history, famConfig));
    }
    return { families: results, globalExtra };
}

// ============================================================================
// F2.8 Inc 3 — cross-family coupling: the global-parameter Metropolis step.
// ============================================================================

/**
 * The collection-level target a global-parameter move scores against, with the
 * per-family histories and local state held FIXED (a Metropolis-within-Gibbs
 * block: resample the shared global parameters given everything else).
 *
 * Both methods take the candidate `globalExtra`; the caller supplies a target
 * built from the real likelihood machinery (`makeTargetLogLikelihood` over each
 * family's history with `mergedExtra(globalExtra, familyExtra)`), or — for
 * isolated validation — a tractable analytic target. */
export interface GlobalMoveTarget {
    /** Per-family DATA log-likelihood under the candidate global state.  The
     *  returned array length equals the number of families.  Only the data
     *  likelihood — local priors are unchanged by a global-parameter move (they
     *  depend on the fixed local state) and cancel in the acceptance ratio. */
    familyDataLogLik(globalExtra: Map<string, StateSlot>): Promise<Real[]> | Real[];
    /** The SHARED global prior log-density.  Counted ONCE for the whole
     *  collection (`\eqref{linkage-target}`) — this is what distinguishes a
     *  shared global parameter from `F` independent copies of it. */
    globalLogPrior(globalExtra: Map<string, StateSlot>): Real;
}

/** A proposed global state plus the move's log proposal-Hastings ratio
 *  `log q(cur|prop)/q(prop|cur)` (including any deterministic-map Jacobian); `0`
 *  for a symmetric proposal.  `null` ⇒ the proposal declined (auto-reject). */
export type GlobalProposal = { proposed: Map<string, StateSlot>; logHR: Real } | null;

export interface GlobalMoveResult {
    accepted: boolean;
    globalExtra: Map<string, StateSlot>;
    /** Per-family data log-likelihood under the resulting global state (updated
     *  on accept, unchanged on reject) — caller threads this as the new cache. */
    currentLL: Real[];
    logAccept: Real;
}

/**
 * One Metropolis update of the shared global parameters with all families'
 * histories and local state held fixed.  The acceptance log-ratio is
 *
 *     Σ_f [ LL_f(proposed) − LL_f(current) ]              (per-family data likelihood)
 *   + [ globalPrior(proposed) − globalPrior(current) ]    (the shared prior, ONCE)
 *   + logHR                                               (proposal Hastings ratio)
 *
 * exactly `\eqref{linkage-target}` differenced in the global block.  The global
 * prior enters as a single difference — never summed over families — which is
 * the load-bearing "counted once" property (counting it `F` times would target
 * `globalPrior^F` and skew the stationary distribution; the DB gate checks this).
 *
 * `currentLL` must be the cached per-family data log-likelihoods under
 * `currentGlobal` (so the difference is exact and no redundant re-evaluation of
 * the current state is needed). */
export async function globalMetropolisStep(
    rng: () => number,
    currentGlobal: Map<string, StateSlot>,
    currentLL: Real[],
    proposal: GlobalProposal,
    target: GlobalMoveTarget,
): Promise<GlobalMoveResult> {
    if (proposal === null) {
        return { accepted: false, globalExtra: currentGlobal, currentLL, logAccept: -Infinity };
    }
    const propLL = await target.familyDataLogLik(proposal.proposed);
    if (propLL.length !== currentLL.length) {
        throw new Error(
            `globalMetropolisStep: familyDataLogLik returned ${propLL.length} values for ` +
            `${currentLL.length} families.`,
        );
    }
    let dData = 0;
    for (let f = 0; f < currentLL.length; f++) dData += propLL[f] - currentLL[f];
    // The shared global prior is counted ONCE (a single difference) — NOT summed
    // over families.  This is the eq:linkage-target single-counting.
    const dPrior = target.globalLogPrior(proposal.proposed) - target.globalLogPrior(currentGlobal);
    const logAccept = dData + dPrior + proposal.logHR;
    if (Number.isNaN(logAccept)) {
        throw new Error('globalMetropolisStep: NaN logAccept (likelihood/prior bug).');
    }
    if (Math.log(rng()) < logAccept) {
        return { accepted: true, globalExtra: proposal.proposed, currentLL: [...propLL], logAccept };
    }
    return { accepted: false, globalExtra: currentGlobal, currentLL, logAccept };
}
