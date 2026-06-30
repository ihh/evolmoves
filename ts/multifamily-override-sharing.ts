/**
 * F2.8 Seam-1 (last gap) — CROSS-FAMILY SHARING of the factor-OVERRIDE plugins
 * (MixFrag, MixDom, TKF-DP) under `--families`.
 *
 * The Seam-1 composition kernel (operator-stripped block override + once-counted
 * global prior + Σ_f global accept) already exists in {@link
 * import('./multifamily-mcmc').runCoupledMultiFamilyMCMC}.  This module is the
 * SHARING-POLICY adapter that prepares an override-plugin's term(s) for it:
 *
 *   model PARAMETER slots are GLOBAL (pooled across families);
 *   each family keeps its OWN latent structure LOCAL (alignment, tree, and any
 *   per-family ψ ordering / column partition).
 *
 * Two shapes occur (`{@link splitTermsByLinkage}` requires each term to be
 * UNIFORMLY scoped):
 *
 *  - UNIFORM (MixFrag): the sampling term owns ONE parameter slot
 *    (`mixfrag.mixture`) and no per-family latent slot.  Marking that slot
 *    `'global'` is enough — no term split.  A FIXED-mixture MixFrag (and a
 *    fixed-parameter `--mixdom`) owns NO parameter slot at all, so it is a plain
 *    LOCAL override term applied identically per family (no sharing to do).
 *
 *  - MIXED (MixDom-train, TKF-DP): one term owns BOTH the global parameter slots
 *    AND a per-family latent slot (ψ `indel.ordering` / `column.partition`), plus
 *    the data-likelihood overrides, `onHistoryProposed` reconciliation,
 *    `realignDecoupledFactors`, and (TKF-DP) `proposeRealignAnchors`.  Because the
 *    plugin params are NOT canonical TKF92 slots, they cannot ride the params-
 *    channel (`tkf92ParamsFromState` ignores them); they MUST ride the OVERRIDE
 *    channel — i.e. live on a GLOBAL term that carries the overrides, so Seam-1
 *    merges their slots into each block's bound extra.  We therefore split the
 *    single term into:
 *
 *      • a GLOBAL term — the parameter slots (`scope:'global'`), their operators,
 *        the parameter PRIOR, and ALL the data-coupling hooks (overrides,
 *        onHistoryProposed, realignDecoupledFactors, proposeRealignAnchors).  Its
 *        param prior is a per-block CONSTANT (params held fixed in the block) and
 *        is counted ONCE in the global sweep (`globalLogPrior`); the overrides +
 *        onHistoryProposed fire in BOTH the block (operator-stripped copy) and the
 *        sweep, reading the merged (global params + per-family latent) extra.
 *
 *      • a PER-FAMILY (local) term — the latent slot(s), their operator(s)
 *        (resampleOrdering / reassign + alphaZ-slice), and the LATENT prior (ψ /
 *        CRP).  No overrides (they live on the global term ⇒ each factor override
 *        is applied EXACTLY once in every targetConfig — the indel-ordering
 *        double-count failure class is avoided because exactly one term carries it).
 *
 * DB SAFETY — the once-counted-prior hazard.  The global sweep accepts on
 * `Σ_f Δ(data-LL) + Δ(globalPrior counted once)`; any PER-FAMILY prior that
 * depends on a GLOBAL param would change `Σ_f` when that param moves, but
 * `globalMetropolisStep` does NOT sum per-family priors — so a global param whose
 * prior couples per-family would be accepted on the WRONG ratio.  Concretely the
 * TKF-DP CRP concentration `α_z` enters the per-family partition prior
 * `crpLogDensity(C_f | α_z)`; sharing it would need `Σ_f` of that delta in the
 * accept, which the kernel does not provide.  We therefore keep `α_z` PER-FAMILY
 * (each family's own CRP concentration) and share ONLY the Potts H, which enters
 * the global accept solely through the data-likelihood override (its `N(0,σ_H)`
 * prior is a pure function of the single global slot, correctly counted once).
 * MixDom's ψ prior is identically 0 (the indel-ordering term contributes nothing
 * to the target — ψ's weight is carried entirely by the data likelihood), so its
 * latent prior cannot couple to the shared params; every MixDom parameter slot is
 * safely global.
 *
 * The DB-load-bearing invariant (pinned per-plugin, mirroring
 * `multifamily-override-seam1.test.ts`): for a fixed (family history, shared
 * params, per-family latent) the per-family BLOCK data-LL EQUALS the family's
 * contribution to the GLOBAL SWEEP data-LL.  If they differed, block and sweep
 * would target different distributions.
 */
import { LogTargetTerm, ChainState } from './priors';
import { Real } from './mathutil';

import { MIXFRAG_SLOT } from './substmodels/mixfrag';
import {
    MIXDOM_SLOT_FREQ, MIXDOM_SLOT_EXCH, MIXDOM_SLOT_INDEL, MIXDOM_SLOT_KAPPA, MIXDOM_SLOT_NU,
} from './substmodels/mixdom';
import { INDEL_ORDERING_SLOT } from './indel-ordering';

/** Canonical slot keys (kept here so the policy reads in one place). */
const TKFDP_POTTS_SLOT = 'cluster.pottsMatrix';
const TKFDP_ALPHAZ_SLOT = 'cluster.alphaZ';
const TKFDP_PARTITION_SLOT = 'column.partition';

/** The GLOBAL (shareable) parameter slots of each override plugin.  Everything a
 *  plugin owns that is NOT in this set is per-family latent structure. */
const MIXDOM_PARAM_SLOTS = new Set<string>([
    MIXDOM_SLOT_FREQ, MIXDOM_SLOT_EXCH, MIXDOM_SLOT_INDEL, MIXDOM_SLOT_KAPPA, MIXDOM_SLOT_NU,
]);
const MIXDOM_LATENT_SLOTS = new Set<string>([INDEL_ORDERING_SLOT]);
/** TKF-DP: ONLY the Potts H is global (see "DB SAFETY" above — α_z stays per-family). */
const TKFDP_PARAM_SLOTS = new Set<string>([TKFDP_POTTS_SLOT]);
const TKFDP_LATENT_SLOTS = new Set<string>([TKFDP_PARTITION_SLOT, TKFDP_ALPHAZ_SLOT]);
/** TKF-DP operator names that act on the PER-FAMILY latent slots (the partition
 *  reassign sweep + the α_z slice).  The Potts slide (`cluster.pottsSlide`) is the
 *  global param op.  The reassign (`cluster.reassignColumns`, effectClass
 *  'partition') is already routed by effectClass; the α_z slice declares
 *  effectClass:'param' yet writes the per-family `cluster.alphaZ`, so its name is
 *  listed explicitly here.  (The reassign name is kept for documentation/robustness.) */
const TKFDP_LATENT_OP_NAMES = new Set<string>(['cluster.reassignColumns', 'cluster.alphaZSlice']);

/** Result of preparing the override-plugin terms for the multi-family runner. */
export interface OverrideSharingResult {
    /** The terms to feed `runMultiFamilyMCMC` (mixed-scope terms split in two). */
    terms: LogTargetTerm[];
    /** The global parameter slots to mark `'global'` in the linkage. */
    globalSlots: string[];
    /** Human-readable per-plugin notes for the CLI banner. */
    notes: string[];
}

/**
 * Split a single MIXED-scope override term into a GLOBAL parameter term + a
 * PER-FAMILY latent term, per the module-header policy.
 *
 * @param term         the single-family plugin term (mixed scope).
 * @param paramSlots   the global parameter slot names this term owns.
 * @param latentSlots  the per-family latent slot names this term owns.
 * @param latentLogProb  the part of the term's `logProb` that is the LATENT
 *                       (ψ/CRP) prior; the global term's prior is `logProb −
 *                       latentLogProb`.  (May read a per-family latent slot AND a
 *                       per-family param slot — e.g. TKF-DP's `crpDensity` reads
 *                       both `column.partition` and the per-family `cluster.alphaZ`
 *                       — but must NOT read any GLOBAL slot, or the once-counted
 *                       global prior would be wrong; see "DB SAFETY".)
 * @param latentOpNames extra operator names (beyond the effectClass
 *                       'ordering'/'partition' default) to route to the latent term.
 */
export function splitOverrideTerm(
    term: LogTargetTerm,
    paramSlots: Set<string>,
    latentSlots: Set<string>,
    latentLogProb: (state: ChainState) => Real,
    latentOpNames: Set<string> = new Set(),
): { globalTerm: LogTargetTerm; latentTerm: LogTargetTerm } {
    const ownsParam = (s: string) => paramSlots.has(s);
    const ownsLatent = (s: string) => latentSlots.has(s);

    const paramSchema = term.stateSchema.filter((s) => ownsParam(s.slotName));
    const latentSchema = term.stateSchema.filter((s) => ownsLatent(s.slotName));
    const unrouted = term.stateSchema.filter((s) => !ownsParam(s.slotName) && !ownsLatent(s.slotName));
    if (unrouted.length > 0) {
        throw new Error(
            `splitOverrideTerm(${term.name}): slot(s) [${unrouted.map((s) => s.slotName).join(', ')}] are ` +
            `neither declared param nor latent — extend the plugin's slot policy in multifamily-override-sharing.ts.`,
        );
    }

    // Route operators to the LATENT term if they touch a latent slot — detected by
    // a latent effectClass ('ordering'/'partition') OR an explicit name override
    // (the α_z slice declares effectClass:'param' yet writes a per-family slot).
    const isLatentOp = (op: { name: string; effectClass?: string[] }): boolean =>
        latentOpNames.has(op.name) || (op.effectClass ?? []).some((e) => e === 'ordering' || e === 'partition');
    const latentOps = (term.operators ?? []).filter(isLatentOp);
    const paramOps = (term.operators ?? []).filter((op) => !isLatentOp(op));

    // The GLOBAL term: param slots + param ops + ALL data-coupling hooks.  Its
    // prior is the param prior (= total − latent).  sampleInitial seeds the param
    // slots only (drop the latent slots it would otherwise also seed).
    const globalTerm: LogTargetTerm = {
        ...term,
        name: `${term.name}.params`,
        stateSchema: paramSchema.map((s) => ({ ...s, scope: 'global' as const })),
        operators: paramOps,
        collectionOperators: term.collectionOperators,
        logProb: (state: ChainState): Real => term.logProb(state) - latentLogProb(state),
        sampleInitial: (rng, partial) => {
            const m = term.sampleInitial(rng, partial);
            for (const k of [...m.keys()]) if (!ownsParam(k)) m.delete(k);
            return m;
        },
    };

    // The PER-FAMILY term: latent slot(s) + latent op(s) + latent prior ONLY.  No
    // overrides / onHistoryProposed / realignDecoupledFactors / proposeRealignAnchors
    // (those live on the global term — exactly one carrier per factor override).
    const latentTerm: LogTargetTerm = {
        name: `${term.name}.latent`,
        requiredConstraints: term.requiredConstraints,
        stateSchema: latentSchema.map((s) => ({ ...s, scope: 'perFamily' as const })),
        operators: latentOps,
        logProb: latentLogProb,
        sampleInitial: (rng, partial) => {
            const m = term.sampleInitial(rng, partial);
            for (const k of [...m.keys()]) if (!ownsLatent(k)) m.delete(k);
            return m;
        },
    };
    return { globalTerm, latentTerm };
}

/**
 * Detect which override-plugin (if any) a term belongs to, by its owned slots.
 * Returns the plugin tag, or `undefined` for a non-override term. */
function overridePluginOf(term: LogTargetTerm): 'mixfrag' | 'mixfrag-fixed' | 'mixdom' | 'mixdom-fixed' | 'tkfdp' | undefined {
    const slots = new Set(term.stateSchema.map((s) => s.slotName));
    const hasOverride = (term.likelihoodFactorOverrides?.size ?? 0) > 0;
    if (slots.has(MIXFRAG_SLOT)) return 'mixfrag';
    if ([...MIXDOM_PARAM_SLOTS].some((s) => slots.has(s))) return 'mixdom';
    if ([...TKFDP_PARAM_SLOTS].some((s) => slots.has(s)) || slots.has(TKFDP_PARTITION_SLOT)) return 'tkfdp';
    // Fixed-mixture MixFrag / fixed-param MixDom: an override term whose only owned
    // slot (if any) is the per-family latent ψ — pure local, no global param.
    if (hasOverride && slots.has(INDEL_ORDERING_SLOT)) return 'mixdom-fixed';
    if (hasOverride && slots.size === 0) return 'mixfrag-fixed';
    return undefined;
}

/**
 * Prepare the override-plugin terms for the multi-family runner.  Walks the
 * single-family prior terms; for each override plugin it either (UNIFORM) marks
 * its parameter slot global, or (MIXED) splits the term into a global + a
 * per-family term.  Non-override terms pass through unchanged.
 *
 * The latent (ψ/CRP) prior used to split a MIXED term comes from the term's own
 * {@link LogTargetTerm.multiFamilyLatentLogProb} (single source of truth — no
 * re-implementation of the density here); absent ⇒ a zero latent prior (correct
 * for an auxiliary latent variable like MixDom's ψ).
 *
 * @param priorTerms the single-family prior terms (already built by the CLI).
 */
export function prepareOverrideSharing(priorTerms: LogTargetTerm[]): OverrideSharingResult {
    const terms: LogTargetTerm[] = [];
    const globalSlots: string[] = [];
    const notes: string[] = [];

    for (const term of priorTerms) {
        const plugin = overridePluginOf(term);
        const latent: (state: ChainState) => Real = term.multiFamilyLatentLogProb ?? (() => 0);
        switch (plugin) {
            case 'mixfrag': {
                // Uniform: the single mixfrag.mixture slot becomes global.
                terms.push(term);
                globalSlots.push(MIXFRAG_SLOT);
                notes.push(`MixFrag mixture pooled across families (global ${MIXFRAG_SLOT}); each family keeps its own alignment + tree.`);
                break;
            }
            case 'mixfrag-fixed': {
                // No parameter slot — a stateless override applied identically per
                // family.  Stays LOCAL (each family scores the same fixed mixture).
                terms.push(term);
                notes.push('MixFrag (fixed mixture): the indel override is applied per family with the SAME fixed mixture (nothing to pool); each family keeps its own alignment + tree.');
                break;
            }
            case 'mixdom-fixed': {
                // Fixed-parameter MixDom: owns both factors + per-family ψ only (no
                // global param slot).  Stays LOCAL — each family samples its own ψ +
                // alignment under the SAME fixed MixDom params.
                terms.push(term);
                notes.push('MixDom (fixed parameters): the substitution+indel override is applied per family with the SAME fixed params; each family samples its own within-gap ordering ψ + alignment.');
                break;
            }
            case 'mixdom': {
                // MixDom-train: ψ prior is identically 0 (indel-ordering contributes
                // nothing to the target), so the latent prior is the zero function.
                const { globalTerm, latentTerm } = splitOverrideTerm(term, MIXDOM_PARAM_SLOTS, MIXDOM_LATENT_SLOTS, latent);
                terms.push(globalTerm, latentTerm);
                globalSlots.push(...MIXDOM_PARAM_SLOTS);
                notes.push('MixDom parameters pooled across families (global per-domain π/S/λ/μ, ν, κ_main); each family keeps its own within-gap ordering ψ + alignment (topology fixed per family).');
                break;
            }
            case 'tkfdp': {
                const { globalTerm, latentTerm } = splitOverrideTerm(
                    term, TKFDP_PARAM_SLOTS, TKFDP_LATENT_SLOTS, latent, TKFDP_LATENT_OP_NAMES);
                terms.push(globalTerm, latentTerm);
                globalSlots.push(...TKFDP_PARAM_SLOTS);
                notes.push('TKF-DP Potts H pooled across families (global); each family keeps its own column partition + CRP concentration α_z (α_z stays per-family to keep the global accept ratio exact — see DB SAFETY).');
                break;
            }
            default:
                terms.push(term);
        }
    }
    return { terms, globalSlots, notes };
}
