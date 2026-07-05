/**
 * LiveMsaCanvas — the dashboard's LIVE alignment view, animated by recency of change (Ian, 2026-07-05).
 *
 * The canvas has a FIXED total width × height (fills the slot; it does not grow/shrink with activity).
 * Within it:
 *   - each COLUMN's width is proportional to exp(-R·Δt_col)  (Δt = wall-clock seconds since last change),
 *   - each ROW's height is proportional to exp(-R·Δt_row),
 * both allocated to the fixed total with a ≥1 px floor, so a just-changed column/row is widest/tallest and
 * decays back toward uniform as it settles.
 *   - each CELL's colour brightness is `C + (1-C)·exp(-R·Δt_cell)`, C=0.4: a just-updated cell shows its
 *     full residue colour and fades to 40 % brightness as it ages (per-cell Δt).
 * Redrawn EVERY animation frame, so all three decays are continuous, not stepped at the MSA cadence.
 *
 * Change detection is client-side: each incoming matrix is diffed cell-by-cell vs the previous, and a
 * changed cell stamps its column, its row, AND itself as just-modified.
 */
import { useEffect, useRef } from 'react';
import { buildColorTable, GAP_COLOR, UNKNOWN_COLOR } from './msa-palette';

const R = 1;          // decay rate (Hz)
const C = 0.4;        // cell brightness floor (fully aged)
const FIXED_H = 160;  // fixed total canvas height (px); width fills the slot
const OLD = -1e12;    // "never modified" ⇒ Δt huge ⇒ min weight / floor brightness

/** Split `total` px among `weights` proportionally, each ≥ 1 px, summing to EXACTLY `total`. */
function allocate(weights: number[], total: number): number[] {
    const n = weights.length;
    if (n === 0) return [];
    if (total < n) total = n;                          // guarantee ≥ 1 px each
    const sum = weights.reduce((a, b) => a + b, 0) || 1;
    const base = total - n;                            // px above the 1-per-cell floor
    const raw = weights.map((w) => (w / sum) * base);
    const px = raw.map((x) => 1 + Math.floor(x));
    const order = raw.map((x, i) => ({ i, f: x - Math.floor(x) })).sort((a, b) => b.f - a.f);
    let rem = total - px.reduce((a, b) => a + b, 0);
    for (let k = 0; k < order.length && rem > 0; k++, rem--) px[order[k].i]++;
    return px;
}

export function LiveMsaCanvas({ symbols, matrix }: { names?: string[]; symbols: string[]; matrix: number[][] }) {
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const boxRef = useRef<HTMLDivElement>(null);
    const slotWRef = useRef(600);
    const matrixRef = useRef(matrix);
    const tableRef = useRef(buildColorTable(symbols));
    const prevRef = useRef<number[][] | null>(null);
    const lastColRef = useRef<number[]>([]);
    const lastRowRef = useRef<number[]>([]);
    const lastCellRef = useRef<number[][]>([]);   // per-cell last-modified timestamp
    const rafRef = useRef<number | null>(null);

    // On each new matrix: diff vs the previous one, stamping every changed cell's column, row AND itself.
    useEffect(() => {
        matrixRef.current = matrix;
        tableRef.current = buildColorTable(symbols);
        const now = performance.now();
        const nSeqs = matrix.length, nCols = nSeqs ? matrix[0].length : 0;
        const lc = lastColRef.current, lr = lastRowRef.current, lcell = lastCellRef.current;
        while (lc.length < nCols) lc.push(OLD);
        lc.length = nCols;
        while (lr.length < nSeqs) lr.push(OLD);
        lr.length = nSeqs;
        while (lcell.length < nSeqs) lcell.push([]);
        lcell.length = nSeqs;
        for (let r = 0; r < nSeqs; r++) { const cr = lcell[r]; while (cr.length < nCols) cr.push(OLD); cr.length = nCols; }
        const prev = prevRef.current;
        if (prev) {                                     // skip the first frame (nothing to diff against)
            for (let r = 0; r < nSeqs; r++) {
                const row = matrix[r], prow = prev[r], cr = lcell[r];
                const pn = prow ? prow.length : 0;
                for (let c = 0; c < nCols; c++) {
                    if (!prow || c >= pn || row[c] !== prow[c]) { lc[c] = now; lr[r] = now; cr[c] = now; }
                }
            }
        }
        prevRef.current = matrix.map((row) => row.slice());
    }, [matrix, symbols]);

    // Continuous animation: recompute the proportional column widths / row heights + per-cell brightness.
    useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas) return;
        const ctx = canvas.getContext('2d');
        if (!ctx) return;
        const draw = () => {
            const m = matrixRef.current;
            const nSeqs = m.length, nCols = nSeqs ? m[0].length : 0;
            if (nSeqs && nCols) {
                const now = performance.now();
                const lc = lastColRef.current, lr = lastRowRef.current, lcell = lastCellRef.current, table = tableRef.current;
                const wcol = new Array<number>(nCols), wrow = new Array<number>(nSeqs);
                for (let c = 0; c < nCols; c++) wcol[c] = Math.exp(-R * (now - (lc[c] ?? OLD)) / 1000);
                for (let r = 0; r < nSeqs; r++) wrow[r] = Math.exp(-R * (now - (lr[r] ?? OLD)) / 1000);
                const fixedW = Math.max(nCols, slotWRef.current);
                const fixedH = Math.max(nSeqs, FIXED_H);
                const w = allocate(wcol, fixedW);
                const h = allocate(wrow, fixedH);
                if (canvas.width !== fixedW) canvas.width = fixedW;
                if (canvas.height !== fixedH) canvas.height = fixedH;
                ctx.fillStyle = `rgb(${GAP_COLOR[0]},${GAP_COLOR[1]},${GAP_COLOR[2]})`;
                ctx.fillRect(0, 0, fixedW, fixedH);
                let y = 0;
                for (let r = 0; r < nSeqs; r++) {
                    const row = m[r], rh = h[r], cr = lcell[r] ?? [];
                    let x = 0;
                    for (let c = 0; c < nCols; c++) {
                        const code = row[c], cw = w[c];
                        if (code >= 0) {
                            const rgb = table[code] ?? UNKNOWN_COLOR;
                            const br = C + (1 - C) * Math.exp(-R * (now - (cr[c] ?? OLD)) / 1000);
                            ctx.fillStyle = `rgb(${Math.round(rgb[0] * br)},${Math.round(rgb[1] * br)},${Math.round(rgb[2] * br)})`;
                            ctx.fillRect(x, y, cw, rh);
                        }
                        x += cw;
                    }
                    y += rh;
                }
            }
            rafRef.current = requestAnimationFrame(draw);
        };
        rafRef.current = requestAnimationFrame(draw);
        return () => { if (rafRef.current != null) cancelAnimationFrame(rafRef.current); };
    }, []);

    // Track the available display width (the fixed total width) so the layout is responsive.
    useEffect(() => {
        const box = boxRef.current;
        if (!box) return;
        const update = () => { slotWRef.current = Math.max(1, box.clientWidth - 8); };
        update();
        const ro = new ResizeObserver(update);
        ro.observe(box);
        return () => ro.disconnect();
    }, []);

    const nSeqs = matrix.length, nCols = nSeqs ? matrix[0].length : 0;
    if (!nSeqs || !nCols) return null;
    return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
            <div ref={boxRef} style={{ border: '1px solid var(--border)', borderRadius: 8, background: '#fff', padding: 4 }}>
                <canvas ref={canvasRef} style={{ display: 'block', width: '100%', imageRendering: 'pixelated' }} />
            </div>
            <div className="small muted" style={{ fontVariantNumeric: 'tabular-nums' }}>
                {nSeqs.toLocaleString()} sequences × {nCols.toLocaleString()} columns · size + brightness ∝ recency of change
            </div>
        </div>
    );
}
