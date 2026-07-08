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
