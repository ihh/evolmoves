/**
 * plugin-provenance — resolve the {@link PluginProvenance} of the non-standard code that took part in a
 * run, from the active plugin IDs.  A bare kernel {@link CodeProvenance} `hash` dead-ends when a run used
 * a plugin/extension; naming the active plugins (with their versions where known) makes that honest.
 *
 * This is a PURE helper: it takes the active plugin IDs as input and looks each up in the in-repo plugin
 * registry, returning one {@link PluginProvenance} per known ID.  It deliberately does NOT read the run
 * config or wire itself into the ledger client — the caller (a separate change) decides which IDs are
 * active and folds the result into `CodeProvenance.plugins`.
 */
import type { PluginProvenance } from './block';
import { allPlugins } from '../plugin-registry-index';
import type { PluginDescriptor } from '../plugin-registry';
import { isOptionActive } from './ledger-safe';

/** Lazy, memoised `name → descriptor` index over {@link allPlugins} (built once on first use). */
let byName: Map<string, PluginDescriptor> | undefined;
function descriptorIndex(): Map<string, PluginDescriptor> {
    if (!byName) byName = new Map(allPlugins().map((p) => [p.name, p]));
    return byName;
}

/**
 * Map the active plugin IDs (the descriptor `name`s, e.g. `'bdsky-tree-prior'`) to their provenance.
 * For each ID found in the registry, emit `{ id, version?, hash? }` — `version`/`hash` are included only
 * when the descriptor carries them (a plain descriptor with no version yields just `{ id }`).  IDs not in
 * the registry are SKIPPED (they name no discoverable plugin, so there is no provenance to attest).
 * Order + de-duplication follow the input; the result is safe to place in `CodeProvenance.plugins`.
 */
export function activePluginProvenance(activePluginIds: string[]): PluginProvenance[] {
    const index = descriptorIndex();
    const out: PluginProvenance[] = [];
    const seen = new Set<string>();
    for (const id of activePluginIds) {
        if (seen.has(id)) continue;
        seen.add(id);
        const d = index.get(id);
        if (!d) continue; // unknown id → no discoverable plugin → skip
        const entry: PluginProvenance = { id };
        if (typeof d.version === 'string' && d.version.length > 0) entry.version = d.version;
        // A descriptor MAY carry a content hash of its plugin code; include it when present.
        const withHash = d as { hash?: string };
        if (typeof withHash.hash === 'string' && withHash.hash.length > 0) entry.hash = withHash.hash;
        out.push(entry);
    }
    return out;
}

/**
 * Infer which BUILT-IN plugins a run turned ON, from its manifest `options` bag.  Walks the in-repo plugin
 * registry ({@link allPlugins}) in REGISTRY ORDER and includes a descriptor's `name` when its activating
 * option — the descriptor's `flagKey` (the camelCase `opts` key that selects the plugin, e.g. `sampleCat`,
 * `mixfrag`, `branchOmega`, `yule`) — is DELIBERATELY ACTIVE in `options`.  "Deliberately active" reuses the
 * one {@link isOptionActive} notion (shared with the ledger-safe pre-flight): a boolean flag counts only
 * when `true`; a valued flag (string/file/enum) counts when it is set AND moved off its coerced default —
 * so a manifest builder emitting every option at its default never spuriously activates a plugin.
 *
 * Deterministic (registry order) and de-duplicated by name.  Feed the result to {@link activePluginProvenance}
 * to populate `CodeProvenance.plugins`.
 *
 * KNOWN LIMITATION — this sees ONLY built-in plugins that were toggled on via a registry `flagKey`.  A truly
 * bespoke / third-party plugin is NOT in the registry, so it will NOT appear here; capturing that would need
 * plugin self-registration of provenance (a larger mechanism, the remaining seam of `CodeProvenance.plugins`).
 * In the meantime the attestation's `commit` + `dirty` fields already flag a modified / non-standard build.
 */
export function activePluginIdsFromOptions(options: Record<string, unknown>): string[] {
    const out: string[] = [];
    const seen = new Set<string>();
    for (const d of allPlugins()) {
        if (seen.has(d.name)) continue;
        if (!isOptionActive(d.flagKey, options[d.flagKey])) continue;
        seen.add(d.name);
        out.push(d.name);
    }
    return out;
}
