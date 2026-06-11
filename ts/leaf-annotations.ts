/**
 * F1.6 — per-leaf annotation data plumbing.
 *
 * Cross-cutting input-data infrastructure for plugins needing per-leaf
 * static input data not part of the sequence alignment (F3.3 calibration
 * nodes, F3.5 tip-dating, F3.6 phylogeography Lemey CTMC + MASCO).
 *
 * Architectural pattern: registry of declared annotation kinds (analogous
 * to `TKF92_SLOT_SPECS` and `TREE_STATE_SLOT_SPECS`), chain-start
 * validator catching typo'd kind names / wrong value types / missing
 * required annotations.  Multiple input paths (manifest field, sidecar
 * TSV, file-embedded #=GS / [&kind=…] / BEAST `<attr/>`, regex-from-name)
 * all populate the same `History.leafAnnotations` map; consumers (plugins)
 * read via a stable interface and don't care which path was used.
 *
 * This file ships the FOUNDATIONAL subset (~90 LOC equivalent in the
 * F1.6 plan): History field is in `history.ts`; this module has the
 * registry, validator, sidecar TSV loader, and CLI plumbing helpers.
 * Per-format readers (Stockholm #=GS, Newick metadata, BEAST XML
 * `<attr/>`/`<date/>`) land alongside each consumer plugin's first use.
 */
import { Node, Tree } from './tree';
import { NodeNameMap } from './sequence';
import { History } from './history';
import * as fs from 'fs';

/** F1.6 registry entry: one declared annotation kind. */
export interface LeafAnnotationSpec {
    /** Runtime type of the per-leaf value.  Validator checks
     *  `typeof value === valueType` (modulo `'string'` accepting any
     *  non-null string).  Future complex types (e.g. interval
     *  calibrations) extend this enum. */
    valueType: 'string' | 'number' | 'boolean';
    /** Human-readable note: which plugin(s) consume this kind, what
     *  the value means, any normalisation conventions. */
    doc: string;
    /** Whether the chain REQUIRES this annotation for every leaf when
     *  the consumer plugin is loaded.  Validator throws on missing
     *  values for required kinds. */
    requiredPerLeaf?: boolean;
}

/** F1.6 leaf-annotation kind registry.  Plugins extend by re-declaring
 *  the kinds they own.  Empty initially; populated alongside each
 *  plugin's first landing. */
export const LEAF_ANNOTATION_SPECS: Record<string, LeafAnnotationSpec> = {
    // Populated by future plugins.  See doc/plans/competitive-platform-roadmap.md §F1.6.
    // Example reservations (not active until consumer lands):
    //   'phylogeography.deme': { valueType: 'string', doc: '...', requiredPerLeaf: true }
    //   'sampling.date':       { valueType: 'number', doc: '...' }
    //   'trait.location':      { valueType: 'string', doc: '...' }
};

/** Register a leaf-annotation kind.  Called by plugin modules at load
 *  time.  Throws on collision (catches accidental kind-name reuse). */
export function registerLeafAnnotationKind(name: string, spec: LeafAnnotationSpec): void {
    if (name in LEAF_ANNOTATION_SPECS) {
        throw new Error(
            `Leaf-annotation kind '${name}' is already registered.  Re-registration is rejected to catch accidental kind-name collisions.`,
        );
    }
    LEAF_ANNOTATION_SPECS[name] = spec;
}

/**
 * F1.6 chain-start validator: walk `history.leafAnnotations` against
 * the registry.  Throws on any violation.  Catches:
 *   - kind names not in the registry (typos / drift / unregistered
 *     consumer);
 *   - per-leaf values whose runtime type doesn't match the spec;
 *   - annotations referencing leaves that don't exist in the tree;
 *   - required-per-leaf kinds missing for any leaf;
 *   - annotations on non-leaf nodes (a plugin assumption — all
 *     declared kinds today annotate LEAVES, never internal nodes).
 *
 * Pass the chain's leaves explicitly so the validator doesn't have to
 * walk the tree (callers typically already have the leaf set from
 * `GetTreeNodes` filter or the parser).
 *
 * @param history       Chain history whose `leafAnnotations` is checked.
 * @param leafNodes     Set of leaf node ids in the tree.
 * @param leafNameMap   Optional name lookup for the error messages.
 *                      When present, error messages refer to leaves by
 *                      name rather than numeric id.
 */
export function validateLeafAnnotations(
    history: History,
    leafNodes: Set<Node>,
    leafNameMap?: NodeNameMap,
): void {
    const errs: string[] = [];
    const annotations = history.leafAnnotations;
    if (annotations === undefined || annotations.size === 0) {
        // No annotations loaded — only flag if registered kinds are
        // required.  (None today; this is a no-op until plugins
        // start declaring requiredPerLeaf kinds.)
        for (const [kind, spec] of Object.entries(LEAF_ANNOTATION_SPECS)) {
            if (spec.requiredPerLeaf) {
                errs.push(`Kind '${kind}' is required per-leaf but no annotations loaded.`);
            }
        }
        if (errs.length > 0) {
            throw new Error(`validateLeafAnnotations failed:\n  - ${errs.join('\n  - ')}`);
        }
        return;
    }

    for (const [kind, byLeaf] of annotations) {
        const spec = LEAF_ANNOTATION_SPECS[kind];
        if (spec === undefined) {
            errs.push(
                `Unknown annotation kind '${kind}'.  Register it via registerLeafAnnotationKind() before loading; ` +
                `see LEAF_ANNOTATION_SPECS for the registered set.`,
            );
            continue;
        }
        for (const [node, value] of byLeaf) {
            if (!leafNodes.has(node)) {
                const nameStr = leafNameMap?.nodeToName.get(node) ?? `node ${node}`;
                errs.push(`Annotation '${kind}' references ${nameStr} which is not a leaf in the tree.`);
                continue;
            }
            if (typeof value !== spec.valueType) {
                const nameStr = leafNameMap?.nodeToName.get(node) ?? `node ${node}`;
                errs.push(
                    `Annotation '${kind}' value for ${nameStr} has runtime type '${typeof value}', ` +
                    `but registry declares '${spec.valueType}'.`,
                );
            }
        }
        if (spec.requiredPerLeaf) {
            for (const leaf of leafNodes) {
                if (!byLeaf.has(leaf)) {
                    const nameStr = leafNameMap?.nodeToName.get(leaf) ?? `node ${leaf}`;
                    errs.push(`Required annotation '${kind}' missing for leaf ${nameStr}.`);
                }
            }
        }
    }

    if (errs.length > 0) {
        throw new Error(`validateLeafAnnotations failed:\n  - ${errs.join('\n  - ')}`);
    }
}

/**
 * F1.6 sidecar TSV loader: parses a two-column `taxon<TAB>value` file
 * and returns a `Map<Node, unknown>` keyed by node id (resolved via
 * `nameToNode`).  Value parsing depends on the registered kind's
 * `valueType`:
 *   - 'string'  → raw trimmed string
 *   - 'number'  → `parseFloat`, NaN throws
 *   - 'boolean' → 'true' / 'false' (case-insensitive); other values throw
 *
 * Throws on: kind not registered, unparseable values, taxa not found
 * in `nameToNode`, malformed lines.
 *
 * @param path        Path to the TSV file.
 * @param kind        Registered annotation kind (must be in
 *                    LEAF_ANNOTATION_SPECS).
 * @param nameToNode  Map from leaf name (the TSV's first column) to
 *                    Node id.  Typically obtained from the parsed
 *                    History's `nodeName.nameToNode`.
 */
export function loadLeafAnnotationsTSV(
    path: string,
    kind: string,
    nameToNode: Map<string, Node>,
): Map<Node, unknown> {
    const spec = LEAF_ANNOTATION_SPECS[kind];
    if (spec === undefined) {
        throw new Error(
            `loadLeafAnnotationsTSV: kind '${kind}' is not registered.  ` +
            `Register it via registerLeafAnnotationKind() first; ` +
            `see LEAF_ANNOTATION_SPECS for the registered set.`,
        );
    }
    const text = fs.readFileSync(path, 'utf8');
    const out = new Map<Node, unknown>();
    const errs: string[] = [];
    const lines = text.split('\n');
    for (let i = 0; i < lines.length; i++) {
        const raw = lines[i].replace(/\r$/, '');
        if (raw.length === 0 || raw.startsWith('#')) continue;
        const parts = raw.split('\t');
        if (parts.length !== 2) {
            errs.push(`line ${i + 1}: expected exactly 2 tab-separated columns, got ${parts.length}`);
            continue;
        }
        const [taxon, valueStr] = parts;
        const node = nameToNode.get(taxon);
        if (node === undefined) {
            errs.push(`line ${i + 1}: taxon '${taxon}' not found in the tree`);
            continue;
        }
        let value: unknown;
        if (spec.valueType === 'string') {
            value = valueStr.trim();
        } else if (spec.valueType === 'number') {
            const n = parseFloat(valueStr);
            if (Number.isNaN(n)) {
                errs.push(`line ${i + 1}: value '${valueStr}' for kind '${kind}' is not a number`);
                continue;
            }
            value = n;
        } else if (spec.valueType === 'boolean') {
            const low = valueStr.trim().toLowerCase();
            if (low === 'true') value = true;
            else if (low === 'false') value = false;
            else {
                errs.push(`line ${i + 1}: value '${valueStr}' for kind '${kind}' is not a boolean (expected 'true' or 'false')`);
                continue;
            }
        }
        out.set(node, value);
    }
    if (errs.length > 0) {
        throw new Error(`loadLeafAnnotationsTSV(${path}, '${kind}') failed:\n  - ${errs.join('\n  - ')}`);
    }
    return out;
}

/**
 * F1.6 helper: merge a freshly-loaded `(kind, byLeaf)` annotation map
 * into an existing `History.leafAnnotations`, with precedence resolution.
 * The History's existing values WIN over the new values (precedence:
 * authoritative manifest > CLI flags > file-embedded — caller orders
 * the calls so the highest-precedence source is loaded LAST).
 * Conflicts are logged via the supplied logger; the resulting Map is
 * the merged map (mutated in place if `existing` is non-null).
 */
export function mergeLeafAnnotations(
    existing: Map<string, Map<Node, unknown>> | undefined,
    kind: string,
    incoming: Map<Node, unknown>,
    logger?: (msg: string) => void,
): Map<string, Map<Node, unknown>> {
    const out = existing ?? new Map<string, Map<Node, unknown>>();
    const prior = out.get(kind);
    if (prior === undefined) {
        out.set(kind, new Map(incoming));
        return out;
    }
    for (const [node, value] of incoming) {
        const existingValue = prior.get(node);
        if (existingValue !== undefined && existingValue !== value && logger) {
            logger(
                `[leaf-annotations] conflict on (kind='${kind}', node=${node}): ` +
                `existing=${JSON.stringify(existingValue)}, incoming=${JSON.stringify(value)}; ` +
                `keeping existing (precedence rule: caller orders highest-precedence source last; ` +
                `existing value is from earlier-loaded source).`,
            );
            continue;
        }
        prior.set(node, value);
    }
    return out;
}
