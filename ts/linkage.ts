/**
 * F2.8 hierarchical linkage — the LINKAGE SPECIFICATION (`\secref{linkage}`).
 *
 * A first-class, config-driven object that decides, for each sampled-state slot,
 * whether it is SHARED across families (`'global'`) or private to each family
 * (`'perFamily'`).  This is deliberately NOT a property baked into a term's
 * `stateSchema` by the plugin author: the SAME plugin must be shareable or not
 * depending on the analysis (e.g. a codon model with substitution params shared
 * but ω per-family, or indel rates shared only).  Making linkage a runtime spec
 * means an arbitrary partition of parameters between shared/per-family is a
 * configuration choice, never a code change.
 *
 * Scope resolution has a single source of truth, {@link resolveScope}, so the two
 * consumers of scope — WHERE a slot lives (shared `globalExtra` vs per-family
 * extra) and WHETHER its prior is counted once — cannot silently diverge.
 *
 * The term-declared `stateSchema[].scope` (if any) is at most a DEFAULT hint; the
 * spec wins.  Absent both, a slot defaults to `'perFamily'` (so single-family and
 * legacy behaviour are unchanged, and a plugin must be explicitly opted IN to
 * sharing).
 */
import { LogTargetTerm } from './priors';

export type SlotScope = 'global' | 'perFamily';

export interface LinkageSpec {
    /** Per-slot scope, keyed by slot name; WINS over a term's declared scope. */
    scopeBySlot: Map<string, SlotScope>;
    /** Fallback for a slot present in neither `scopeBySlot` nor a term's declared
     *  `stateSchema[].scope`.  Defaults to `'perFamily'`. */
    defaultScope?: SlotScope;
}

/**
 * The effective scope of `slotName`: the spec's explicit per-slot scope if set,
 * else the term-declared `stateSchema[].scope`, else the spec default, else
 * `'perFamily'`.  The ONE place scope is decided. */
export function resolveScope(
    slotName: string,
    declaredScope: SlotScope | undefined,
    spec?: LinkageSpec,
): SlotScope {
    const explicit = spec?.scopeBySlot.get(slotName);
    if (explicit !== undefined) return explicit;
    return declaredScope ?? spec?.defaultScope ?? 'perFamily';
}

/** Linkage spec: nothing shared — every slot per-family (≡ N independent chains). */
export function linkUnlinked(): LinkageSpec {
    return { scopeBySlot: new Map(), defaultScope: 'perFamily' };
}

/** Linkage spec: the given slots shared (global), everything else per-family.
 *  The all-shared default builds this from the canonical parameter slots. */
export function linkShared(globalSlots: Iterable<string>): LinkageSpec {
    const m = new Map<string, SlotScope>();
    for (const s of globalSlots) m.set(s, 'global');
    return { scopeBySlot: m, defaultScope: 'perFamily' };
}

/**
 * Partition prior terms into global (owns ≥1 slot resolved to `'global'`) and
 * local (everything else), resolving each slot's scope through `spec`.
 *
 * A term must be UNIFORMLY scoped after resolution — all its slots resolve to the
 * same scope.  A term whose slots resolve to a MIX throws: such a plugin (e.g. a
 * coupling model with global params + per-family latent state) must currently be
 * authored as two terms (a global-model term + a per-family-state term).  Per-slot
 * intra-term scope is a deferred framework extension; this throw is where it would
 * later relax.  Terms with no slots are local. */
export function splitTermsByLinkage(
    terms: LogTargetTerm[],
    spec?: LinkageSpec,
): { globalTerms: LogTargetTerm[]; localTerms: LogTargetTerm[] } {
    const globalTerms: LogTargetTerm[] = [];
    const localTerms: LogTargetTerm[] = [];
    for (const t of terms) {
        if (t.stateSchema.length === 0) { localTerms.push(t); continue; }
        const scopes = new Set(t.stateSchema.map((e) => resolveScope(e.slotName, e.scope, spec)));
        if (scopes.size > 1) {
            const detail = t.stateSchema
                .map((e) => `${e.slotName}:${resolveScope(e.slotName, e.scope, spec)}`)
                .join(', ');
            throw new Error(
                `LinkageSpec: term '${t.name}' has slots resolving to MIXED scopes (${detail}); ` +
                `a term must be uniformly scoped. Author it as two terms (a global-model term + a ` +
                `per-family-state term), or wait for per-slot intra-term scope.`,
            );
        }
        (scopes.has('global') ? globalTerms : localTerms).push(t);
    }
    return { globalTerms, localTerms };
}

/** The set of slot names a term owns (for routing extra between global/per-family). */
export function termSlotNames(term: LogTargetTerm): string[] {
    return term.stateSchema.map((e) => e.slotName);
}
