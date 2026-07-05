/**
 * LiveMsaCanvas — the dashboard's LIVE alignment view, animated by recency of change.
 *
 * Ian's spec (2026-07-05): every column gets a WIDTH of `ceil(A·exp(-R·Δt_col))` px and every row a
 * HEIGHT of `ceil(B·exp(-R·Δt_row))` px, where Δt is the wall-clock seconds since that column / row was
 * last modified, A=10, B=4, R=1 Hz.  So a just-changed column is 10 px wide (its row 4 px tall) and both
 * decay smoothly back to 1 px over a few seconds.  Redrawn EVERY animation frame, so the decay is
 * continuous (not stepped at the ~10-sample MSA cadence).
 *
 * Change detection is client-side: each incoming `matrix` is compared cell-by-cell to the previous one;
 * a changed cell stamps `lastModified[col] = lastModified[row] = now`.  (No worker-side activity math.)
 */
import { useEffect, useRef } from 'react';
import { buildColorTable, GAP_COLOR, UNKNOWN_COLOR } from './msa-palette';

const A = 10;   // just-modified column width (px)
const B = 4;    // just-modified row height (px)
const R = 1;    // decay rate (Hz)
const OLD = -1e12;   // "never modified" timestamp ⇒ Δt huge ⇒ width/height floors at 1 px

const MAX_DISPLAY_H = 200;   // px — the alignment slot's height budget

export function LiveMsaCanvas({ symbols, matrix }: { names?: string[]; symbols: string[]; matrix: number[][] }) {
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const boxRef = useRef<HTMLDivElement>(null);
    const slotWRef = useRef(600);   // available display width (px), tracked via ResizeObserver
    const matrixRef = useRef(matrix);
    const tableRef = useRef(buildColorTable(symbols));
    const prevRef = useRef<number[][] | null>(null);
    const lastColRef = useRef<number[]>([]);
    const lastRowRef = useRef<number[]>([]);
    const rafRef = useRef<number | null>(null);

    // On each new matrix: diff vs the previous one, stamping every changed cell's column + row as
    // just-modified.  Also grows/trims the timestamp arrays on an indel-driven width change.
    useEffect(() => {
        matrixRef.current = matrix;
        tableRef.current = buildColorTable(symbols);
        const now = performance.now();
        const nSeqs = matrix.length, nCols = nSeqs ? matrix[0].length : 0;
        const lc = lastColRef.current, lr = lastRowRef.current;
        while (lc.length < nCols) lc.push(OLD);
        lc.length = nCols;
        while (lr.length < nSeqs) lr.push(OLD);
        lr.length = nSeqs;
        const prev = prevRef.current;
        if (prev) {                                     // skip the first frame (nothing to diff against)
            for (let r = 0; r < nSeqs; r++) {
                const row = matrix[r], prow = prev[r];
                const pn = prow ? prow.length : 0;
                for (let c = 0; c < nCols; c++) {
                    if (!prow || c >= pn || row[c] !== prow[c]) { lc[c] = now; lr[r] = now; }
                }
            }
        }
        prevRef.current = matrix.map((row) => row.slice());
    }, [matrix, symbols]);

    // Continuous animation loop: recompute per-column width + per-row height from time-since-modified.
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
                const lc = lastColRef.current, lr = lastRowRef.current, table = tableRef.current;
                const w = new Array<number>(nCols), h = new Array<number>(nSeqs);
                let totalW = 0, totalH = 0;
                for (let c = 0; c < nCols; c++) { w[c] = Math.max(1, Math.ceil(A * Math.exp(-R * (now - (lc[c] ?? OLD)) / 1000))); totalW += w[c]; }
                for (let r = 0; r < nSeqs; r++) { h[r] = Math.max(1, Math.ceil(B * Math.exp(-R * (now - (lr[r] ?? OLD)) / 1000))); totalH += h[r]; }
                if (canvas.width !== totalW) canvas.width = totalW;
                if (canvas.height !== totalH) canvas.height = totalH;
                // Rescale the DISPLAY to fit the slot (the pixel-precise resolution above is unchanged, so
                // the per-column/row recency RATIOS are preserved; imageRendering:pixelated keeps it crisp).
                const scale = Math.min(slotWRef.current / totalW, MAX_DISPLAY_H / totalH);
                canvas.style.width = `${Math.max(1, Math.round(totalW * scale))}px`;
                canvas.style.height = `${Math.max(1, Math.round(totalH * scale))}px`;
                ctx.fillStyle = `rgb(${GAP_COLOR[0]},${GAP_COLOR[1]},${GAP_COLOR[2]})`;
                ctx.fillRect(0, 0, totalW, totalH);
                let y = 0;
                for (let r = 0; r < nSeqs; r++) {
                    const row = m[r], rh = h[r];
                    let x = 0;
                    for (let c = 0; c < nCols; c++) {
                        const code = row[c], cw = w[c];
                        if (code >= 0) {
                            const rgb = table[code] ?? UNKNOWN_COLOR;
                            ctx.fillStyle = `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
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

    // Track the available display width (the slot) so the draw loop can rescale the canvas to fit it.
    useEffect(() => {
        const box = boxRef.current;
        if (!box) return;
        const update = () => { slotWRef.current = Math.max(1, box.clientWidth - 8); };   // minus padding
        update();
        const ro = new ResizeObserver(update);
        ro.observe(box);
        return () => ro.disconnect();
    }, []);

    const nSeqs = matrix.length, nCols = nSeqs ? matrix[0].length : 0;
    if (!nSeqs || !nCols) return null;
    return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
            <div ref={boxRef} style={{ overflow: 'auto', maxHeight: 220, border: '1px solid var(--border)', borderRadius: 8, background: '#fff', padding: 4 }}>
                <canvas ref={canvasRef} style={{ display: 'block', imageRendering: 'pixelated' }} />
            </div>
            <div className="small muted" style={{ fontVariantNumeric: 'tabular-nums' }}>
                {nSeqs.toLocaleString()} sequences × {nCols.toLocaleString()} columns · size ∝ recency of change
            </div>
        </div>
    );
}
