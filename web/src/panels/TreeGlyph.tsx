/**
 * TreeGlyph — a tiny live SVG of the current sampled tree, decoded from the Newick the sampler Worker
 * streams each `msa` message.  A rectangular phylogram (x ∝ cumulative branch length; leaves evenly
 * spaced) with a cladogram (x = topological depth) fallback when branch lengths are ~0.  Pure + cheap:
 * a handful of taxa, re-rendered per animation frame alongside the MsaOverview.
 */
import { useMemo } from 'react';

interface TNode { name: string; length: number; children: TNode[]; x: number; y: number; depth: number; }

/** Minimal recursive-descent Newick parser — topology + branch lengths only (ignores comments/support). */
function parseNewick(s: string): TNode | null {
    let i = 0;
    const isDelim = (c: string) => c === '(' || c === ')' || c === ',' || c === ':' || c === ';';
    function node(): TNode {
        const children: TNode[] = [];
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
        let length = 0;
        if (s[i] === ':') { i++; let l = ''; while (i < s.length && !isDelim(s[i])) l += s[i++]; length = parseFloat(l) || 0; }
        return { name, length, children, x: 0, y: 0, depth: 0 };
    }
    try { const r = node(); return r; } catch { return null; }
}

export function TreeGlyph({ newick, width = 150, height = 118 }: { newick: string; width?: number; height?: number }) {
    const root = useMemo(() => parseNewick(newick), [newick]);
    if (!root) return null;

    const leaves: TNode[] = [];
    let maxLen = 0, maxDepth = 0;
    (function walk(n: TNode, cumLen: number, depth: number) {
        n.x = cumLen + n.length; n.depth = depth;
        maxLen = Math.max(maxLen, n.x); maxDepth = Math.max(maxDepth, depth);
        if (n.children.length === 0) leaves.push(n);
        else n.children.forEach((c) => walk(c, n.x, depth + 1));
    })(root, 0, 0);
    if (leaves.length === 0) return null;

    const usePhylo = maxLen > 1e-9;
    leaves.forEach((l, i) => { l.y = leaves.length === 1 ? 0.5 : i / (leaves.length - 1); });
    (function meanY(n: TNode): number { return n.children.length ? (n.y = n.children.reduce((a, c) => a + meanY(c), 0) / n.children.length) : n.y; })(root);

    const pad = 6, xExtent = usePhylo ? maxLen : Math.max(1, maxDepth);
    const sx = (n: TNode) => pad + ((usePhylo ? n.x : n.depth) / xExtent) * (width - 2 * pad);
    const sy = (y: number) => pad + y * (height - 2 * pad);

    const segs: [number, number, number, number][] = [];
    (function draw(n: TNode, parent: TNode | null) {
        if (parent) segs.push([sx(parent), sy(n.y), sx(n), sy(n.y)]);          // horizontal branch
        if (n.children.length) {
            const ys = n.children.map((c) => sy(c.y));
            segs.push([sx(n), Math.min(...ys), sx(n), Math.max(...ys)]);       // vertical connector
        }
        n.children.forEach((c) => draw(c, n));
    })(root, null);

    return (
        <svg width={width} height={height} className="tree-glyph" role="img" aria-label="sampled tree">
            <g stroke="var(--accent)" strokeWidth={1.3} strokeLinecap="round" fill="none">
                {segs.map(([x1, y1, x2, y2], k) => <line key={k} x1={x1} y1={y1} x2={x2} y2={y2} />)}
            </g>
        </svg>
    );
}
