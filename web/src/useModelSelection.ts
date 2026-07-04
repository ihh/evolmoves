/**
 * useModelSelection — the ONE source of truth for the model the form is building.
 *
 * Holds the `selected` plugin-name set + the `optValues` bag and exposes the generic mutators every
 * panel shares.  Conflicts (radios, cross-panel exclusivity) are all derived from each plugin's
 * exclusive groups (`exclusiveGroupsOf`), never hard-coded per category — the ONE rule that makes
 * radios single-select and MixDom↔MixFrag / MASCO↔Lemey mutually exclusive with no per-category code.
 *
 * Panels receive this object (or the specific slices they need) and NEVER hold their own copy of the
 * selection — so the manifest is always built from a single, consistent state.
 */
import { useMemo, useState } from 'react';
import { exclusiveGroupsOf } from '../../ts/plugin-registry';
import type { RegistryFile, PluginDescriptor } from './registry';
import { SPEC_BY_KEY, enforceRequirements, type OptValues, type SetOpt } from './panels/model-helpers';

export interface ModelSelection {
    /** The active plugin names (radios + compositional checkboxes). */
    selected: Set<string>;
    /** Raw form values keyed by OptionSpec key (what a form yields; coerced later by the builder). */
    optValues: OptValues;
    /** `[...selected]`, memoised (stable ref until the selection changes) — the builder's input. */
    activePlugins: string[];
    /** Every registered plugin by name. */
    descByName: Map<string, PluginDescriptor>;
    /** Write one option value. */
    setOpt: SetOpt;
    /** Select/deselect a plugin — selecting clears any already-selected plugin sharing an exclusive group. */
    selectPlugin: (name: string, on: boolean) => void;
    /** Clear whichever plugin currently occupies a group (a radio's "none" option). */
    clearGroup: (group: string) => void;
    /** The plugin currently occupying a group (a radio's selected value), '' if none. */
    selectedInGroup: (group: string) => string;
    /** The exclusive groups a plugin name belongs to. */
    groupsOfName: (name: string) => string[];
    /** Whether a sampled quantity is being inferred — its move weight (value, else spec default) > 0. */
    isSampled: (key: string) => boolean;
}

export function useModelSelection(registry: RegistryFile | null): ModelSelection {
    const [selected, setSelected] = useState<Set<string>>(new Set());
    const [optValues, setOptValues] = useState<OptValues>({});

    const descByName = useMemo(() => {
        const m = new Map<string, PluginDescriptor>();
        for (const p of registry?.plugins ?? []) m.set(p.name, p);
        return m;
    }, [registry]);

    const groupsOfName = (name: string) => { const d = descByName.get(name); return d ? exclusiveGroupsOf(d) : []; };

    // Select/deselect a plugin. Selecting clears any already-selected plugin sharing an exclusive group
    // — the ONE generic rule that makes radios single-select, clocks/phylogeography single-select, and
    // MixDom↔MixFrag / MASCO↔Lemey mutually exclusive, with no per-category code.  (M5) After any change,
    // `enforceRequirements` drops any plugin whose `requiresGroup` is now empty (an orphaned clock).
    const selectPlugin = (name: string, on: boolean) => setSelected((prev) => {
        const next = new Set(prev);
        if (on) {
            const g = new Set(groupsOfName(name));
            for (const other of prev) if (groupsOfName(other).some((x) => g.has(x))) next.delete(other);
            next.add(name);
        } else {
            next.delete(name);
        }
        return enforceRequirements(next, descByName);
    });
    // Clear whichever plugin currently occupies a group (a radio's "none" option).
    const clearGroup = (group: string) => setSelected((prev) => {
        const next = new Set(prev);
        for (const n of prev) if (groupsOfName(n).includes(group)) next.delete(n);
        return enforceRequirements(next, descByName);
    });
    // The plugin currently occupying a group (a radio's selected value), '' if none.
    const selectedInGroup = (group: string) => { for (const n of selected) if (groupsOfName(n).includes(group)) return n; return ''; };

    const activePlugins = useMemo(() => [...selected], [selected]);

    const setOpt: SetOpt = (key, value) => setOptValues((v) => ({ ...v, [key]: value }));

    // A sampled quantity is being inferred iff its move weight (current value, else the spec default)
    // is > 0.  A plugin whose sampled quantities are ALL off is fully FIXED.
    const isSampled = (key: string): boolean => {
        const v = optValues[key];
        const raw = v === undefined ? (SPEC_BY_KEY.get(key)?.default ?? '0') : v;
        return typeof raw === 'boolean' ? raw : parseFloat(String(raw)) > 0;
    };

    return {
        selected, optValues, activePlugins, descByName,
        setOpt, selectPlugin, clearGroup, selectedInGroup, groupsOfName, isSampled,
    };
}
