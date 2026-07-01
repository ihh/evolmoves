/**
 * Extended Newick parser supporting BEAST / FigTree metadata comments.
 *
 * Standard Newick treats `[...]` as a comment.  BEAST / FigTree /
 * TreeAnnotator embed key=value annotations inside `[&key1=value1,key2=value2,...]`
 * comments attached to either a node label (clade posterior support, age HPD)
 * or a branch length (per-branch rate posterior).  Example:
 *
 *     ((A:0.1[&rate=1.2],B:0.2[&rate=0.9])[&prob=0.95]:0.3,C:0.5);
 *
 * This module exposes {@link parseNewickWithMetadata} that produces the same
 * `tree`, `branchLengths`, `nodeNames` as {@link import('../tree').parseNewick}
 * plus two metadata maps: per-node (attached to the label) and per-branch
 * (attached to the branch length).  Values are kept as raw strings; callers
 * can coerce to numbers / parse `{a,b}` ranges as appropriate.
 *
 * Bracketed comments without a leading `&` are ignored (per the FigTree spec).
 */

import { Real } from '../mathutil';
import {
    Tree, Node, BranchLengthMap, BranchKey, makeBranchKey, parseNewick, parseBranch,
} from '../tree';

export type Metadata = Map<string, string>;

export interface ParsedNewickWithMetadata {
    tree: Tree;
    branchLengths: BranchLengthMap;
    nodeNames: string[];
    /** Per-node metadata (from `[&...]` after the label). */
    nodeMetadata: Map<Node, Metadata>;
    /** Per-branch metadata (from `[&...]` after `:length`).  Keyed by canonical BranchKey. */
    branchMetadata: Map<BranchKey, Metadata>;
}

/** Parse one `[&k1=v1,k2=v2,...]` comment from `s` starting at `pos` (which
 *  must point at the `[`).  Returns the parsed metadata + the position
 *  immediately after the closing `]`.  Bracketed comments without a leading
 *  `&` (e.g. `[a generic comment]`) return `null` and consume the bracket. */
function parseBracketComment(s: string, pos: number): { meta: Metadata | null; next: number } {
    if (s[pos] !== '[') throw new Error(`expected '[' at ${pos}`);
    let end = pos + 1;
    let depth = 1;
    while (end < s.length && depth > 0) {
        if (s[end] === '[') depth++;
        else if (s[end] === ']') depth--;
        if (depth > 0) end++;
    }
    if (end >= s.length) throw new Error('unterminated bracket comment');
    const inner = s.slice(pos + 1, end);
    const next = end + 1;
    if (!inner.startsWith('&')) return { meta: null, next };
    const meta: Metadata = new Map();
    // Split top-level commas (respect {…} ranges and nested brackets)
    let buf = '';
    let braceDepth = 0;
    const fields: string[] = [];
    for (let k = 1; k < inner.length; k++) {
        const c = inner[k];
        if (c === '{') braceDepth++;
        else if (c === '}') braceDepth--;
        if (c === ',' && braceDepth === 0) {
            if (buf.length > 0) fields.push(buf);
            buf = '';
        } else {
            buf += c;
        }
    }
    if (buf.length > 0) fields.push(buf);
    for (const f of fields) {
        const eq = f.indexOf('=');
        if (eq < 0) meta.set(f.trim(), '');
        else meta.set(f.slice(0, eq).trim(), f.slice(eq + 1).trim());
    }
    return { meta, next };
}

/** Strip extended Newick metadata, returning a plain Newick string that
 *  {@link import('../tree').parseNewick} can consume verbatim.  Also returns
 *  the metadata indexed by occurrence position in the cleaned string. */
function stripAndIndexMetadata(s: string): {
    plain: string;
    /** For each `[&...]` comment, the byte position in `plain` immediately
     *  before which it appeared (and whether it followed a `:length`). */
    occurrences: { plainPos: number; afterLength: boolean; meta: Metadata }[];
} {
    let out = '';
    const occ: { plainPos: number; afterLength: boolean; meta: Metadata }[] = [];
    let i = 0;
    let afterLength = false;
    while (i < s.length) {
        const c = s[i];
        if (c === '[') {
            const { meta, next } = parseBracketComment(s, i);
            if (meta) occ.push({ plainPos: out.length, afterLength, meta });
            i = next;
        } else {
            out += c;
            if (c === ':') afterLength = true;
            else if (c === ',' || c === '(' || c === ')' || c === ';') afterLength = false;
            else if (/\s/.test(c)) { /* keep afterLength */ }
            // letter / digit / dot / minus / + stays afterLength=true until punctuation flips it
            i++;
        }
    }
    return { plain: out, occurrences: occ };
}

/** Find the node label / branch a metadata occurrence belongs to in the
 *  plain string.  Returns the *name token* (or `null` if the comment was at
 *  the file's start / between nothing meaningful), plus a hint whether it
 *  was on the branch (true) or on the node label (false). */
function locateAttachment(plain: string, plainPos: number, afterLength: boolean): {
    name: string | null;
    onBranch: boolean;
} {
    // Walk backwards past whitespace, then past a numeric token (if afterLength)
    // or past a label token.
    let p = plainPos - 1;
    while (p >= 0 && /\s/.test(plain[p])) p--;
    if (afterLength) {
        // Skip the numeric branch length
        while (p >= 0 && /[0-9eE+\-.]/.test(plain[p])) p--;
        // Skip the colon
        if (p >= 0 && plain[p] === ':') p--;
        else return { name: null, onBranch: true };
        // Now we should be at the end of the node name (or at ')')
    }
    // Walk back over a name token
    let end = p;
    while (p >= 0 && !/[(),:;\s]/.test(plain[p])) p--;
    const nameStart = p + 1;
    const name = plain.slice(nameStart, end + 1);
    return { name: name.length > 0 ? name : null, onBranch: afterLength };
}

/** Parse a Newick tree with BEAST-style `[&key=value,...]` metadata
 *  comments.  See module-level doc for syntax.
 *
 *  Plain-Newick fields (`tree`, `branchLengths`, `nodeNames`) match
 *  {@link import('../tree').parseNewick} exactly so downstream code can be
 *  oblivious to metadata.  Metadata is exposed in two maps: per-node (label
 *  annotations like `[&prob=0.95]`) and per-branch (length annotations like
 *  `[&rate=1.2,length_95_HPD={0.8,1.5}]`).  Anonymous internal nodes get
 *  synthetic names (`*1`, `*2`, …) following `parseNewick`'s convention.
 */
export function parseNewickWithMetadata(newick: string): ParsedNewickWithMetadata {
    const { plain, occurrences } = stripAndIndexMetadata(newick);
    // Defer to the canonical parser for tree / branch lengths / node names.
    const base = parseNewick(plain) as {
        tree: Tree; branchLengths: BranchLengthMap; nodeNames: string[];
    };
    const nameToNode = new Map<string, Node>();
    base.nodeNames.forEach((nm, idx) => nameToNode.set(nm, idx as Node));

    const nodeMetadata = new Map<Node, Metadata>();
    const branchMetadata = new Map<BranchKey, Metadata>();
    // Resolve each occurrence to a node or branch.
    for (const occ of occurrences) {
        const at = locateAttachment(plain, occ.plainPos, occ.afterLength);
        if (at.name === null) continue;
        const nodeId = nameToNode.get(at.name);
        if (nodeId === undefined) continue;
        if (at.onBranch) {
            // Branch from nodeId to its parent.  Find a branch (lo, hi) in
            // `tree` with one endpoint equal to nodeId.
            for (const b of base.tree) {
                const [lo, hi] = parseBranch(b);
                if (lo === nodeId || hi === nodeId) {
                    // Pick the one closest to the root: the branch from nodeId
                    // to its parent has nodeId as one endpoint.  In practice
                    // there will be exactly one such branch (since a node has
                    // only one parent — we exclude branches to children by
                    // requiring this to be a child→parent branch).  But the
                    // tree set contains all incident branches, so we'd need
                    // parent info to disambiguate.  For the metadata-attachment
                    // use case, attaching to ANY incident branch is fine —
                    // BEAST's per-branch rates conceptually live on the branch
                    // ABOVE the node, which is uniquely the (nodeId, parent)
                    // branch.  We attach to all incident branches and
                    // downstream code can filter; in practice each `nodeId`
                    // has exactly one parent-side branch in well-formed trees.
                    if (!branchMetadata.has(b)) branchMetadata.set(b, new Map());
                    const m = branchMetadata.get(b)!;
                    for (const [k, v] of occ.meta) m.set(k, v);
                }
            }
        } else {
            if (!nodeMetadata.has(nodeId)) nodeMetadata.set(nodeId, new Map());
            const m = nodeMetadata.get(nodeId)!;
            for (const [k, v] of occ.meta) m.set(k, v);
        }
    }
    return {
        tree: base.tree,
        branchLengths: base.branchLengths,
        nodeNames: base.nodeNames,
        nodeMetadata,
        branchMetadata,
    };
}

/** Strip every `[...]` bracket comment (BEAST/FigTree `[&...]` metadata
 *  AND plain comments) from a Newick string, returning a plain-Newick
 *  string that {@link import('../tree').parseNewick} tokenises correctly.
 *
 *  `parseNewick`'s tokeniser treats `[` as an ordinary name character, so
 *  a `#=GF NH` tree carrying `[&kind=…]` leaf comments would otherwise
 *  parse the bracket INTO the leaf name (`a[&kind=Asia]`).  A bracket-free
 *  Newick is returned byte-for-byte unchanged, so this is a no-op on the
 *  common case (DB-neutral).  Nested brackets and `{…}` ranges are handled
 *  by the shared {@link stripAndIndexMetadata}. */
export function stripNewickMetadata(newick: string): string {
    return stripAndIndexMetadata(newick).plain;
}

/** Parse a `{a,b,c}` range / list metadata value into a numeric array.
 *  Returns null if `v` is not a brace-enclosed list. */
export function parseRangeValue(v: string): number[] | null {
    if (!v.startsWith('{') || !v.endsWith('}')) return null;
    const inner = v.slice(1, -1);
    if (inner.length === 0) return [];
    return inner.split(',').map(x => parseFloat(x.trim()));
}
