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
