/** Apply browser-provided TSVs through the same coercion/merge rules as CLI sidecars.
 * Called both during form validation and by the worker. Preserves the supplied history and
 * annotation maps, but registers unknown annotation kinds in the global LEAF_ANNOTATION_SPECS. */
import type { History } from '../../ts/history';
import { GetTreeNodes, degree } from '../../ts/tree';
import {
    LEAF_ANNOTATION_SPECS, registerLeafAnnotationKind, loadLeafAnnotationsTSV,
    mergeLeafAnnotations, coerceRegisteredAnnotations, validateLeafAnnotations,
} from '../../ts/leaf-annotations';

export function withInlineAnnotations(history: History, entries: { feature: string; content: string }[]): History {
    if (!entries.length) return history;
    const leaves = new Set([...GetTreeNodes(history.tree)].filter((n) => degree(n, history.tree) <= 1));
    const names = history.nodeName;
    let merged = new Map([...history.leafAnnotations ?? []].map(([kind, values]) => [kind, new Map(values)]));
    for (const { feature, content } of entries) {
        if (!(feature in LEAF_ANNOTATION_SPECS)) registerLeafAnnotationKind(feature, {
            valueType: feature === 'sampling.date' ? 'number' : 'string', doc: `per-leaf annotation (${feature})`,
        });
        const incoming = loadLeafAnnotationsTSV(`inline ${feature}`, feature, names.nameToNode, () => content);
        merged = mergeLeafAnnotations(merged, feature, incoming);
    }
    coerceRegisteredAnnotations(merged, names);
    const result = { ...history, leafAnnotations: merged };
    const registered = new Map([...merged].filter(([kind]) => kind in LEAF_ANNOTATION_SPECS));
    validateLeafAnnotations({ ...result, leafAnnotations: registered }, leaves, names);
    if (entries.some((e) => e.feature === 'sampling.date')) {
        const dates = merged.get('sampling.date');
        for (const leaf of leaves) {
            if (!dates?.has(leaf)) throw new Error(`Tip dates: leaf '${names.nodeToName.get(leaf)}' has no sampling date.`);
        }
    }
    return result;
}
