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
import { Node } from './tree';
import { NodeNameMap } from './msa';
import { History } from './history';
import type { Metadata } from './io/newick-meta';
import type { BeastTaxon } from './io/beast-xml';
// `loadLeafAnnotationsTSV` (below) reads its TSV through an injected
// {@link FileResolver} (default {@link fsFileResolver} = Node `fs`).  The `fs`
// dependency now lives entirely in `ts/io/file-resolver.ts`, so a browser/Worker
// bundle that supplies a `mapFileResolver` never pulls a node builtin in here.
import { FileResolver, fsFileResolver } from './io/file-resolver';
import { parseSamplingDate } from './io/decimal-year';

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
    // Populated by future plugins.  See doc/plans/roadmap.md §F1.6.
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
 * F1.6 shared value coercion: parse one raw string `valueStr` into the
 * runtime type a registered kind declares.  Returns the coerced value,
 * or an `{ error }` describing why it could not be coerced (the caller
 * decides whether that is fatal or collected).  When `kind` is NOT in
 * the registry, the raw trimmed string is returned unchanged — the
 * file-embedded readers (Stockholm #=GS, Newick `[&…]`, BEAST `<attr/>`)
 * capture UNREGISTERED features as raw strings so nothing is silently
 * dropped; the chain-start {@link validateLeafAnnotations} is the gate
 * that rejects unknown kinds a consumer plugin actually needs.
 */
export function coerceLeafAnnotationValue(
    kind: string,
    valueStr: string,
): { value: unknown } | { error: string } {
    const spec = LEAF_ANNOTATION_SPECS[kind];
    // Unregistered feature → keep raw (validate-only-against-registered rule).
    if (spec === undefined || spec.valueType === 'string') {
        return { value: valueStr.trim() };
    }
    if (spec.valueType === 'number') {
        // F3.5: the tip-date feature accepts a CALENDAR date string (YYYY-MM-DD / YYYY-MM / YYYY)
        // in addition to a bare decimal year; a bare number stays byte-identical to `parseFloat`.
        if (kind === 'sampling.date') {
            const r = parseSamplingDate(valueStr);
            if ('error' in r) return { error: `value '${valueStr}' for kind '${kind}': ${r.error}` };
            return { value: r.value };
        }
        const n = parseFloat(valueStr);
        if (Number.isNaN(n)) return { error: `value '${valueStr}' for kind '${kind}' is not a number` };
        return { value: n };
    }
    // boolean
    const low = valueStr.trim().toLowerCase();
    if (low === 'true') return { value: true };
    if (low === 'false') return { value: false };
    return { error: `value '${valueStr}' for kind '${kind}' is not a boolean (expected 'true' or 'false')` };
}

/**
 * F1.6 single coercion pass: walk a merged annotation map and coerce any
 * RAW-STRING value belonging to a feature that is (now) registered as
 * `number`/`boolean` into that runtime type.  Run this AFTER every source
 * is merged and every ad-hoc kind is registered, so parse-order no longer
 * matters: a `#=GS` value read as a string before its feature was
 * registered numeric (e.g. by a later `--dates`) is coerced correctly here
 * rather than left as a mismatched string that trips
 * {@link validateLeafAnnotations}.
 *
 * Only RAW STRINGS are touched — a value already coerced to number/boolean
 * (e.g. one loaded via {@link loadLeafAnnotationsTSV} after its kind was
 * registered) is left untouched, so this pass is idempotent.  Unregistered
 * features and features registered as `string` are left as-is (the
 * capture-unregistered-features-raw rule).  Coercion failures are collected
 * and thrown as a single error listing every offending (feature, node).
 * Mutates `merged` in place and returns it.
 */
export function coerceRegisteredAnnotations(
    merged: Map<string, Map<Node, unknown>>,
    leafNameMap?: NodeNameMap,
): Map<string, Map<Node, unknown>> {
    const errs: string[] = [];
    for (const [feature, byLeaf] of merged) {
        const spec = LEAF_ANNOTATION_SPECS[feature];
        if (spec === undefined || spec.valueType === 'string') continue;
        for (const [node, value] of byLeaf) {
            if (typeof value !== 'string') continue;   // already coerced — idempotent
            const coerced = coerceLeafAnnotationValue(feature, value);
            if ('error' in coerced) {
                const nameStr = leafNameMap?.nodeToName.get(node) ?? `node ${node}`;
                errs.push(`feature '${feature}' at ${nameStr}: ${coerced.error}`);
                continue;
            }
            byLeaf.set(node, coerced.value);
        }
    }
    if (errs.length > 0) {
        throw new Error(`coerceRegisteredAnnotations failed:\n  - ${errs.join('\n  - ')}`);
    }
    return merged;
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
    fileResolver: FileResolver = fsFileResolver,
): Map<Node, unknown> {
    const spec = LEAF_ANNOTATION_SPECS[kind];
    if (spec === undefined) {
        throw new Error(
            `loadLeafAnnotationsTSV: kind '${kind}' is not registered.  ` +
            `Register it via registerLeafAnnotationKind() first; ` +
            `see LEAF_ANNOTATION_SPECS for the registered set.`,
        );
    }
    const text = fileResolver(path);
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
        const coerced = coerceLeafAnnotationValue(kind, valueStr);
        if ('error' in coerced) {
            errs.push(`line ${i + 1}: ${coerced.error}`);
            continue;
        }
        out.set(node, coerced.value);
    }
    if (errs.length > 0) {
        throw new Error(`loadLeafAnnotationsTSV(${path}, '${kind}') failed:\n  - ${errs.join('\n  - ')}`);
    }
    return out;
}

/**
 * F1.6 helper: merge a freshly-loaded `(kind, byLeaf)` annotation map
 * into an existing `History.leafAnnotations`, with precedence resolution.
 * The INCOMING (later-merged) value WINS over any existing value on
 * conflict — the caller orders the merges so the HIGHEST-precedence
 * source is merged LAST (precedence: authoritative manifest > CLI-flag
 * sidecar > file-embedded `#=GS`, so the CLI merges `#=GS` first then
 * the `--leaf-annotations`/`--dates` sidecar, and the sidecar wins).
 *
 * Precedence is a property of merge ORDER alone — it is NOT gated on
 * whether a `logger` is supplied.  When a logger IS supplied a conflict
 * is logged (noting that the incoming value overrides), but the
 * override happens either way, so quiet and verbose runs resolve every
 * conflict identically.  The resulting Map is the merged map (mutated in
 * place if `existing` is non-null).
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
                `keeping incoming (precedence rule: caller merges the highest-precedence ` +
                `source last, so the later-merged value overrides the earlier one).`,
            );
        }
        // Incoming always wins — precedence is decided by merge order, never
        // by whether a logger is present.
        prior.set(node, value);
    }
    return out;
}

// ============================================================
// F1.6 file-embedded readers.
//
// Each turns one input format's per-taxon annotation carrier into the
// canonical `Map<feature, Map<Node, unknown>>` shape (the same nesting
// as `History.leafAnnotations`), so a caller merges every source with
// {@link mergeLeafAnnotations} and validates registered kinds with
// {@link validateLeafAnnotations}.  They CAPTURE unregistered features
// as raw strings (dropping nothing); coercion to number/boolean only
// happens for features that a plugin has registered a `valueType` for.
// None of these touch the substitution/indel likelihood — leaf
// annotations are static input data — so a chain given no annotations
// produces byte-identical output.
// ============================================================

/**
 * F1.6 — extract per-leaf annotations from Stockholm `#=GS` lines.
 *
 * Stockholm per-sequence generic markup is `#=GS <seqname> <feature> <value>`
 * (the feature is a single whitespace-delimited token; the value is the
 * remainder of the line, so multi-word values like `#=GS A location North America`
 * are preserved).  Each `(feature, seqname, value)` becomes
 * `out.get(feature).get(nameToNode[seqname]) = raw-trimmed-string`.
 *
 * Values are captured as RAW TRIMMED STRINGS here — coercion to
 * number/boolean is DEFERRED to a single pass ({@link coerceRegisteredAnnotations})
 * that the caller runs AFTER every `--dates`/`--leaf-annotations` ad-hoc
 * kind is registered.  Coercing at parse time would be order-dependent:
 * an embedded `#=GS a sampling.date 2003.5` read before `--dates`
 * registers `sampling.date` as numeric would be frozen as a string and
 * then fail validation against the (later) numeric spec.
 *
 * `#=GS` lines whose `seqname` is not a tree LEAF are skipped: Stockholm
 * files can carry `#=GS` for accessions not in this sub-alignment, and
 * `nameToNode` also resolves INTERNAL node names (from `#=GF NH`), whose
 * annotations the leaf-only validator would reject.  Pass `leafNodes`
 * to restrict capture to genuine leaves; omit it to keep the older
 * "any resolvable name" behaviour.  This reader is tolerant by design
 * and never throws — validation is deferred to
 * {@link validateLeafAnnotations} at chain start.
 *
 * @param stockholmText Raw Stockholm file text.
 * @param nameToNode    Name → Node map (from the parsed History's
 *                      `nodeName.nameToNode`; includes internal names).
 * @param leafNodes     Optional set of LEAF Node ids; when supplied,
 *                      `#=GS` rows resolving to a non-leaf node are
 *                      skipped.
 * @returns Canonical `Map<feature, Map<Node, unknown>>` of raw strings
 *          (possibly empty).
 */
export function leafAnnotationsFromStockholmGS(
    stockholmText: string,
    nameToNode: Map<string, Node>,
    leafNodes?: Set<Node>,
): Map<string, Map<Node, unknown>> {
    const out = new Map<string, Map<Node, unknown>>();
    for (const rawLine of stockholmText.split(/\r?\n/)) {
        const m = rawLine.match(/^#=GS\s+(\S+)\s+(\S+)\s+(.*)$/);
        if (!m) continue;
        const [, seqname, feature, value] = m;
        const node = nameToNode.get(seqname);
        if (node === undefined) continue;   // #=GS for a taxon not in this alignment — skip
        if (leafNodes !== undefined && !leafNodes.has(node)) continue;  // internal-node #=GS — skip
        if (!out.has(feature)) out.set(feature, new Map<Node, unknown>());
        out.get(feature)!.set(node, value.trim());   // raw string; coerced later
    }
    return out;
}

/**
 * F1.6 — thread Newick `[&key=value,…]` leaf-node metadata (parsed by
 * {@link import('./io/newick-meta').parseNewickWithMetadata}) into the
 * canonical annotation shape.  Only metadata on LEAF nodes is kept
 * (internal-node clade support / age HPDs are branch/clade metadata,
 * not per-leaf input data); each metadata key becomes a feature.
 *
 * Values are captured as RAW TRIMMED STRINGS (as `parseNewickWithMetadata`
 * already produces them); coercion to number/boolean is deferred to the
 * single {@link coerceRegisteredAnnotations} pass the caller runs after all
 * kinds are registered, matching the `#=GS` reader's parse/coerce split.
 *
 * @param nodeMetadata Per-node metadata map (the `nodeMetadata` field of
 *                     `parseNewickWithMetadata`), keyed by Node.
 * @param leafNodes    Set of leaf Node ids (metadata on non-leaves is
 *                     ignored here).
 * @returns Canonical `Map<feature, Map<Node, unknown>>` of raw strings
 *          (possibly empty).
 */
export function leafAnnotationsFromNewickMetadata(
    nodeMetadata: Map<Node, Metadata>,
    leafNodes: Set<Node>,
): Map<string, Map<Node, unknown>> {
    const out = new Map<string, Map<Node, unknown>>();
    for (const [node, meta] of nodeMetadata) {
        if (!leafNodes.has(node)) continue;
        for (const [feature, value] of meta) {
            if (!out.has(feature)) out.set(feature, new Map<Node, unknown>());
            out.get(feature)!.set(node, value.trim());   // raw string; coerced later
        }
    }
    return out;
}

/**
 * F1.6 — map BEAST `<taxon>` children onto per-leaf annotations.  Reads
 * the `<date value=…/>` child (surfaced as `BeastTaxon.date`) under the
 * feature `sampling.date`, and every `<attr name=… value=…/>` child
 * (surfaced as `BeastTaxon.attrs`) under the attr's `name` as its
 * feature.  Taxa whose id is not a tree leaf are skipped.
 *
 * The `<date>` value is already a parsed number (`BeastTaxon.date`); the
 * `<attr>` values are captured as RAW STRINGS and coercion is deferred to
 * the single {@link coerceRegisteredAnnotations} pass, matching the other
 * readers.  (Library-only for now — consumed by the future BEAST importer,
 * not the F1.6 CLI path.)
 *
 * @param taxa       Parsed BEAST taxa (from `parseBeastXML`).
 * @param nameToNode Taxon-id → Node map.
 * @param dateFeature Feature name for the `<date>` value (default
 *                    `'sampling.date'`, the tip-dating convention).
 * @returns Canonical `Map<feature, Map<Node, unknown>>` (possibly empty).
 */
export function leafAnnotationsFromBeastTaxa(
    taxa: BeastTaxon[],
    nameToNode: Map<string, Node>,
    dateFeature = 'sampling.date',
): Map<string, Map<Node, unknown>> {
    const out = new Map<string, Map<Node, unknown>>();
    const put = (feature: string, node: Node, value: unknown) => {
        if (!out.has(feature)) out.set(feature, new Map<Node, unknown>());
        out.get(feature)!.set(node, value);
    };
    for (const t of taxa) {
        const node = nameToNode.get(t.id);
        if (node === undefined) continue;
        if (t.date !== undefined) put(dateFeature, node, t.date);
        for (const [name, value] of t.attrs ?? new Map<string, string>()) {
            put(name, node, value.trim());   // raw string; coerced later
        }
    }
    return out;
}
