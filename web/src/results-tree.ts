/**
 * results-tree.ts — a small recursive-descent Newick parser that RETAINS the FigTree/TreeAnnotator
 * extended-Newick metadata (`[&prob=…,length_mean=…,height_95%_HPD={lo,hi}]`) that the plain
 * `TreeGlyph` parser discards.  The Results view's consensus-tree renderer uses it to label each
 * internal branch with its posterior clade support (and, for dated runs, a node-age interval).
 *
 * Pure + dependency-free, so it unit-tests directly.  Distinct from `ts/io/newick-meta.ts` (a
 * heavier general parser): this keeps only what the renderer needs and mirrors `TreeGlyph`'s tiny
 * hand-rolled parser, so the two stay easy to reason about side by side.
 */

/** One parsed node.  `support` = the `prob` metadatum (posterior clade support) if present;
 *  `heightRange` = a `[lo,hi]` node-age interval if a `*_HPD={lo,hi}` / `*_range={lo,hi}` metadatum is
 *  present (dated time-tree runs); `meta` is the full key→raw-value map for anything else. */
export interface SupportTreeNode {
    name: string;
    length: number;
    support?: number;
    heightRange?: [number, number];
    meta: Record<string, string>;
    children: SupportTreeNode[];
}

/** Split a `[&…]` metadata body on TOP-LEVEL commas (a `{a,b}` HPD range must not split). */
function splitMeta(body: string): string[] {
    const parts: string[] = [];
    let depth = 0, cur = '';
    for (const c of body) {
        if (c === '{') { depth++; cur += c; }
        else if (c === '}') { depth--; cur += c; }
        else if (c === ',' && depth === 0) { parts.push(cur); cur = ''; }
        else cur += c;
    }
    if (cur.trim()) parts.push(cur);
    return parts;
}

/** Parse a `[&key=val,…]` body (already stripped of the surrounding `[&` `]`) into a key→raw map. */
function parseMeta(body: string): Record<string, string> {
    const map: Record<string, string> = {};
    for (const kv of splitMeta(body)) {
        const eq = kv.indexOf('=');
        if (eq < 0) continue;
        map[kv.slice(0, eq).trim()] = kv.slice(eq + 1).trim();
    }
    return map;
}

/** Extract a `{lo,hi}` pair from a raw metadatum value, or null if it is not a 2-number range. */
function rangeOf(raw: string | undefined): [number, number] | null {
    if (!raw) return null;
    const m = raw.match(/\{\s*([-\d.eE+]+)\s*,\s*([-\d.eE+]+)\s*\}/);
    if (!m) return null;
    const lo = parseFloat(m[1]), hi = parseFloat(m[2]);
    return Number.isFinite(lo) && Number.isFinite(hi) ? [lo, hi] : null;
}

/**
 * Parse an extended Newick into a {@link SupportTreeNode} tree, or null if it does not parse.  Handles
 * `[&…]` metadata after any node (leaf name or `)`), `:length`, and nested groups.  Never throws.
 */
export function parseSupportTree(newick: string): SupportTreeNode | null {
    const s = newick;
    let i = 0;
    const isDelim = (c: string) => c === '(' || c === ')' || c === ',' || c === ':' || c === ';' || c === '[';

    function readMeta(): Record<string, string> | null {
        if (s[i] !== '[') return null;
        const end = s.indexOf(']', i);
        if (end < 0) { i = s.length; return null; }
        const body = s.slice(i + 1, end).replace(/^&/, '');
        i = end + 1;
        return parseMeta(body);
    }

    function node(): SupportTreeNode {
        const children: SupportTreeNode[] = [];
        if (s[i] === '(') {
            i++;
            for (;;) {
                children.push(node());
                if (s[i] === ',') { i++; continue; }
                if (s[i] === ')') { i++; }
                break;
            }
        }
        let name = '';
        while (i < s.length && !isDelim(s[i])) name += s[i++];
        const meta = readMeta() ?? {};
        let length = 0;
        if (s[i] === ':') {
            i++;
            let l = '';
            while (i < s.length && !isDelim(s[i])) l += s[i++];
            length = parseFloat(l) || 0;
            // a `:length[&…]` metadata block (some writers put it here) — merge it in.
            const m2 = readMeta();
            if (m2) Object.assign(meta, m2);
        }
        const support = meta.prob !== undefined ? parseFloat(meta.prob) : undefined;
        const heightRange =
            rangeOf(meta['height_95%_HPD']) ?? rangeOf(meta.height_range) ?? rangeOf(meta.age_range) ?? undefined;
        return {
            name: name.trim(),
            length,
            support: support !== undefined && Number.isFinite(support) ? support : undefined,
            heightRange: heightRange ?? undefined,
            meta,
            children,
        };
    }

    try {
        const r = node();
        return r.children.length === 0 && r.name === '' ? null : r;
    } catch {
        return null;
    }
}
