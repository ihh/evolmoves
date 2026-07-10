/**
 * ConsensusTreeView — the maximum-clade-credibility consensus tree rendered as a labelled SVG
 * phylogram (cladogram fallback when branch lengths are ~0), with each internal branch annotated by
 * its posterior clade support and, when the run is a dated time-tree, a node-age interval.  Parses the
 * annotated Newick with {@link parseSupportTree} (which keeps the `[&prob,…]` metadata the live glyph
 * discards).  Bigger + labelled where {@link TreeGlyph} is a tiny live thumbnail.
 */
import { useMemo } from 'react';
import { parseSupportTree, type SupportTreeNode } from '../results-tree';

interface Laid extends SupportTreeNode { x: number; y: number; depth: number; laidChildren: Laid[]; }

export function ConsensusTreeView({ newick, width = 460, height }: { newick: string; width?: number; height?: number }) {
    const root = useMemo(() => parseSupportTree(newick), [newick]);

    const laid = useMemo(() => {
        if (!root) return null;
        const leaves: Laid[] = [];
        let maxLen = 0, maxDepth = 0;
        const lay = (n: SupportTreeNode, cum: number, depth: number): Laid => {
            const x = cum + n.length;
            const laidChildren = n.children.map((c) => lay(c, x, depth + 1));
            const node: Laid = { ...n, x, y: 0, depth, laidChildren };
            maxLen = Math.max(maxLen, x); maxDepth = Math.max(maxDepth, depth);
            if (laidChildren.length === 0) leaves.push(node);
            return node;
        };
        const r = lay(root, 0, 0);
        leaves.forEach((l, i) => { l.y = leaves.length === 1 ? 0.5 : i / (leaves.length - 1); });
        const meanY = (n: Laid): number => (n.laidChildren.length
            ? (n.y = n.laidChildren.reduce((a, c) => a + meanY(c), 0) / n.laidChildren.length) : n.y);
        meanY(r);
        return { r, leaves, maxLen, maxDepth };
    }, [root]);

    if (!laid || laid.leaves.length === 0) return <p className="small muted">Consensus tree unavailable.</p>;

    const { r, leaves, maxLen, maxDepth } = laid;
    const usePhylo = maxLen > 1e-9;
    const H = height ?? Math.max(120, leaves.length * 18 + 24);
    const padX = 8, padY = 12, labelW = 120;
    const plotW = width - padX - labelW;
    const xExtent = usePhylo ? maxLen : Math.max(1, maxDepth);
    const sx = (n: Laid) => padX + ((usePhylo ? n.x : n.depth) / xExtent) * plotW;
    const sy = (y: number) => padY + y * (H - 2 * padY);

    const segs: { x1: number; y1: number; x2: number; y2: number }[] = [];
    const labels: { x: number; y: number; text: string }[] = [];
    const supports: { x: number; y: number; text: string; sub?: string }[] = [];
    const walk = (n: Laid, parent: Laid | null) => {
        if (parent) segs.push({ x1: sx(parent), y1: sy(n.y), x2: sx(n), y2: sy(n.y) });
        if (n.laidChildren.length) {
            const ys = n.laidChildren.map((c) => sy(c.y));
            segs.push({ x1: sx(n), y1: Math.min(...ys), x2: sx(n), y2: Math.max(...ys) });
            if (n.support !== undefined) {
                supports.push({
                    x: sx(n), y: sy(n.y),
                    text: n.support.toFixed(2),
                    sub: n.heightRange ? `${n.heightRange[0].toPrecision(3)}–${n.heightRange[1].toPrecision(3)}` : undefined,
                });
            }
        } else {
            labels.push({ x: sx(n) + 4, y: sy(n.y), text: n.name });
        }
        n.laidChildren.forEach((c) => walk(c, n));
    };
    walk(r, null);

    return (
        <svg width={width} height={H} role="img" aria-label="consensus tree with clade support"
            style={{ display: 'block', background: '#fff', border: '1px solid var(--border)', borderRadius: 8 }}>
            <g stroke="var(--accent)" strokeWidth={1.4} strokeLinecap="round" fill="none">
                {segs.map((s, k) => <line key={k} x1={s.x1} y1={s.y1} x2={s.x2} y2={s.y2} />)}
            </g>
            {supports.map((s, k) => (
                <g key={k}>
                    <text x={s.x - 3} y={s.y - 2} textAnchor="end" fontSize={9} fill="var(--text-3, #667)" fontVariant="tabular-nums">{s.text}</text>
                    {s.sub && <text x={s.x - 3} y={s.y + 8} textAnchor="end" fontSize={7.5} fill="var(--text-3, #99a)">{s.sub}</text>}
                </g>
            ))}
            {labels.map((l, k) => (
                <text key={k} x={l.x} y={l.y + 3} fontSize={11} fill="var(--text, #222)">{l.text}</text>
            ))}
        </svg>
    );
}
