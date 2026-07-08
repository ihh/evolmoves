/**
 * plugin-provenance — resolve the {@link PluginProvenance} of the non-standard code that took part in a
 * run, from the active plugin IDs.  A bare kernel {@link CodeProvenance} `hash` dead-ends when a run used
 * a plugin/extension; naming the active plugins (with their versions where known) makes that honest.
 *
 * This is a PURE helper: it takes the active plugin IDs as input and looks each up in the in-repo plugin
 * registry, returning one {@link PluginProvenance} per known ID.  It deliberately does NOT read the run
 * config or wire itself into the ledger client — the caller (a separate change) decides which IDs are
 * active and folds the result into `CodeProvenance.plugins`.
 *
 * BESPOKE / THIRD-PARTY PLUGINS: the real value of `plugins` is the code that ISN'T in the built-in
 * registry.  A boundary self-registration registry ({@link registerPluginProvenance}) lets such a plugin
 * declare itself at load time (id + optional flagKey / exclusiveGroup / version / hash); both
 * {@link activePluginIdsFromOptions} and {@link activePluginProvenance} then consult it alongside the
 * built-in registry.  This is LEDGER / BOUNDARY code (not the deterministic MCMC kernel closure), so
 * module-level mutable state is fine here — it never enters a hashed transition.
 */
import type { PluginProvenance } from './block';
import { allPlugins } from '../plugin-registry-index';
import type { PluginDescriptor } from '../plugin-registry';
import { isOptionActive } from './ledger-safe';

/** A fresh `name → descriptor` index over {@link allPlugins}.  Built per-call (not memoised): this is
 *  boundary code invoked once per block assembly, not a hot path, and building fresh avoids any staleness
 *  if the registry is ever adjusted at runtime (e.g. a test fixture). */
function descriptorIndex(): Map<string, PluginDescriptor> {
    return new Map(allPlugins().map((p) => [p.name, p]));
}

/** A self-registered (bespoke / third-party) plugin's provenance declaration.  `id` names it; `flagKey`
 *  (if given) is the manifest-options key that turns it on; `exclusiveGroup` (if given) lets it take part
 *  in the exclusive-group precedence rule; `version`/`hash` pin its code. */
export interface RegisteredPluginProvenance {
    id: string;
    flagKey?: string;
    exclusiveGroup?: string;
    version?: string;
    hash?: string;
}

/** Module-level self-registration registry — a bespoke plugin calls {@link registerPluginProvenance} at
 *  load to declare itself.  Insertion order is preserved (Map iteration order) for deterministic output. */
const registered = new Map<string, RegisteredPluginProvenance>();

/** Declare a bespoke / third-party plugin's provenance so it is picked up by the ledger attestation.
 *  Idempotent by `id` (a later call for the same id replaces the earlier one). */
export function registerPluginProvenance(entry: RegisteredPluginProvenance): void {
    registered.set(entry.id, entry);
}

/** Clear all self-registered plugin provenance (test isolation). */
export function clearRegisteredPluginProvenance(): void {
    registered.clear();
}

/** One candidate plugin (built-in descriptor OR self-registered entry), normalised to the fields the
 *  active-inference + precedence logic needs. */
interface Candidate {
    id: string;
    flagKey?: string;
    exclusiveGroup?: string;
    builtin: boolean;
}

/** The ordered candidate list: built-in descriptors (registry order) first, then self-registered entries
 *  (insertion order) whose id does NOT collide with a built-in name (the built-in owns the id slot). */
function allCandidates(): Candidate[] {
    const out: Candidate[] = [];
    const seen = new Set<string>();
    for (const d of allPlugins()) {
        if (seen.has(d.name)) continue;
        seen.add(d.name);
        out.push({ id: d.name, flagKey: d.flagKey, exclusiveGroup: d.exclusiveGroup, builtin: true });
    }
    for (const r of registered.values()) {
        if (seen.has(r.id)) continue;
        seen.add(r.id);
        out.push({ id: r.id, flagKey: r.flagKey, exclusiveGroup: r.exclusiveGroup, builtin: false });
    }
    return out;
}

/** Is a candidate DELIBERATELY ACTIVE in `options`?  A built-in reuses the shared {@link isOptionActive}
 *  notion (spec-aware: boolean → only when `true`; valued → set AND off its coerced default).  A
 *  self-registered flagKey is NOT in the mcmc spec, so it falls back to a plain truthiness test (the
 *  volunteer explicitly turned it on).  A candidate with no flagKey can never be activated by options. */
function isCandidateActive(c: Candidate, options: Record<string, unknown>): boolean {
    if (!c.flagKey) return false;
    if (c.builtin) return isOptionActive(c.flagKey, options[c.flagKey]);
    const v = options[c.flagKey];
    return v !== undefined && v !== null && v !== false && v !== '';
}

/**
 * Infer which plugins a run turned ON, from its manifest `options` bag — consulting BOTH the built-in
 * plugin registry ({@link allPlugins}) AND the self-registered bespoke entries ({@link registerPluginProvenance}).
 * A plugin is included when its `flagKey` is DELIBERATELY ACTIVE in `options` (see {@link isCandidateActive}).
 *
 * EXCLUSIVE-GROUP PRECEDENCE: within an `exclusiveGroup`, when more than one member is active, keep only
 * the WINNER — the member selected by its OWN SPECIFIC flag, dropping any member active merely via a
 * BROAD / DEFAULT gate.  "Broad gate" is derived structurally: a `flagKey` shared by ≥2 candidate
 * descriptors is a shared/default gate (e.g. `timeTree` gates BOTH the default `constant-coalescent`
 * tree prior AND the UCLN clock), whereas a `flagKey` unique to one descriptor is that plugin's own
 * specific flag (`yule`, `bdsky`, …).  So `{timeTree, yule}` yields `yule` ALONE (the default coalescent
 * is dropped — it was active only because `--time-tree` is on); `{timeTree}` alone keeps the default
 * coalescent.  If a group's active members are all broad-gated (or there is exactly one), keep them all.
 * Groupless plugins (no `exclusiveGroup`) are never dropped.
 *
 * Deterministic (candidate order) and de-duplicated by id.  Feed the result to {@link activePluginProvenance}
 * to populate `CodeProvenance.plugins`.
 */
export function activePluginIdsFromOptions(options: Record<string, unknown>): string[] {
    const candidates = allCandidates();

    // A flagKey shared by ≥2 candidate descriptors is a broad/default gate; a unique flagKey is specific.
    const flagKeyCount = new Map<string, number>();
    for (const c of candidates) {
        if (c.flagKey) flagKeyCount.set(c.flagKey, (flagKeyCount.get(c.flagKey) ?? 0) + 1);
    }
    const isBroadGate = (flagKey: string | undefined): boolean =>
        flagKey !== undefined && (flagKeyCount.get(flagKey) ?? 0) >= 2;

    // Deliberately-active candidates, in candidate order.
    const active = candidates.filter((c) => isCandidateActive(c, options));

    // Exclusive-group precedence: within a group with ≥2 active members, if any is specific-flagged, drop
    // the broad-gated ones.
    const dropped = new Set<string>();
    const byGroup = new Map<string, Candidate[]>();
    for (const c of active) {
        if (!c.exclusiveGroup) continue;
        const list = byGroup.get(c.exclusiveGroup);
        if (list) list.push(c);
        else byGroup.set(c.exclusiveGroup, [c]);
    }
    for (const members of byGroup.values()) {
        if (members.length <= 1) continue;
        const hasSpecific = members.some((m) => !isBroadGate(m.flagKey));
        if (!hasSpecific) continue; // all broad-gated → no winner to prefer, keep them all
        for (const m of members) if (isBroadGate(m.flagKey)) dropped.add(m.id);
    }

    return active.filter((c) => !dropped.has(c.id)).map((c) => c.id);
}

/**
 * Map the active plugin IDs (the descriptor `name`s / self-registered ids, e.g. `'bdsky-tree-prior'`) to
 * their provenance.  For each ID found in EITHER the self-registration registry OR the built-in descriptor
 * index, emit `{ id, version?, hash? }`.  `version`/`hash` are preferred from a self-registered entry (a
 * bespoke plugin knows its own code best), falling back to the built-in descriptor's `version` /
 * `provenanceHash` when present; a plugin that declares neither yields just `{ id }`.  IDs known to NEITHER
 * source are SKIPPED (no discoverable plugin ⇒ no provenance to attest).  Order + de-duplication follow the
 * input; the result is safe to place in `CodeProvenance.plugins`.
 */
export function activePluginProvenance(activePluginIds: string[]): PluginProvenance[] {
    const index = descriptorIndex();
    const out: PluginProvenance[] = [];
    const seen = new Set<string>();
    for (const id of activePluginIds) {
        if (seen.has(id)) continue;
        seen.add(id);
        const reg = registered.get(id);
        const d = index.get(id);
        if (!reg && !d) continue; // unknown id → no discoverable plugin → skip
        const entry: PluginProvenance = { id };
        const version = reg?.version ?? d?.version;
        const hash = reg?.hash ?? d?.provenanceHash;
        if (typeof version === 'string' && version.length > 0) entry.version = version;
        if (typeof hash === 'string' && hash.length > 0) entry.hash = hash;
        out.push(entry);
    }
    return out;
}
