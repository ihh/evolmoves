/**
 * LiveHistoryView — the dashboard's LIVE tree + alignment, rendered in ONE rAF loop so the two track
 * each other frame-for-frame (Ian, 2026-07-05).
 *
 * The worker ships a {@link LiveSnapshot}: leaves AND internal (ancestral) nodes in one shared top-to-
 * bottom row order, with per-row `treeX` (phylogram x) and `parentRow` (tree topology).  This component
 * owns a single `requestAnimationFrame` that, each frame:
 *   1. computes the shared per-row HEIGHTS h[] (recency-animated: exp(-R·Δt_row), allocated to a fixed
 *      total) and per-column WIDTHS w[] (exp(-R·Δt_col)) — the row heights drive BOTH canvases;
 *   2. paints the alignment canvas: cell colour = residue colour · brightness(C+(1-C)·exp(-R·Δt_cell))
 *      · a per-column entropy SATURATION pulse (below);
 *   3. paints the tree canvas using the SAME h[]/yTop[], so every node's tree y equals its alignment
 *      row centre — a rectangular phylogram whose tips breathe in lockstep with the alignment.
 *
 * Saturation pulse (requirement 4): per column, S = colEntropyBits / (nUngappedLeaf · log2 A) over
 * UNGAPPED LEAF rows only; S=0 ⇒ full saturation always; else saturation = 1 − G·S·½(1−sin(2π·F·S·t)),
 * i.e. peak-anchored at full colour, dipping by up to G·S at frequency F·S Hz.  F=2, G=0.3.
 */
import { useEffect, useRef } from 'react';
import type { LiveSnapshot } from '../sampler-protocol';
import { buildColorTable, GAP_COLOR, UNKNOWN_COLOR } from './msa-palette';

const R = 1;            // recency decay rate (Hz)
const WARP = 8;         // size-fisheye pulse scale.  Weight = max(1, WARP·Δt·e^(−R·Δt)): baseline 1 (uniform),
                        // swelling to a peak of WARP/(R·e) at Δt=1/R, then fading back to 1.  The baseline is
                        // what lets `allocate` (proportional) render a SMOOTH per-column/row relaxation — a
                        // pure exp weight preserves ratios, so the fisheye would freeze between snapshots.
const C = 0.4;          // cell brightness floor (fully aged)
const F = 2;            // saturation pulse frequency scale (Hz per unit S)
const G = 0.3;          // saturation pulse amplitude scale
const FIXED_H = 160;    // fixed total height (px) — tree and alignment share it
const TREE_W = 150;     // tree canvas width (px)
const PAD = 6;          // tree horizontal padding (px)
const OLD = -1e12;      // "never modified" ⇒ Δt huge
const BOIL_HZ = 5;      // ancestral shimmer: how often each internal cell re-picks among the K draws

/** cheap 3-int hash → an unsigned int (per-cell, per-time-step draw selection for the boil). */
function hash3(a: number, b: number, c: number): number {
    return ((Math.imul(a, 73856093) ^ Math.imul(b, 19349663) ^ Math.imul(c, 83492791)) >>> 0);
}

/** Split `total` px among `weights` proportionally, each ≥ 1 px, summing to EXACTLY `total`. */
function allocate(weights: number[], total: number): number[] {
    const n = weights.length;
    if (n === 0) return [];
    if (total < n) total = n;
    const sum = weights.reduce((a, b) => a + b, 0) || 1;
    const base = total - n;
    const raw = weights.map((w) => (w / sum) * base);
    const px = raw.map((x) => 1 + Math.floor(x));
    const order = raw.map((x, i) => ({ i, f: x - Math.floor(x) })).sort((a, b) => b.f - a.f);
    let rem = total - px.reduce((a, b) => a + b, 0);
    for (let k = 0; k < order.length && rem > 0; k++, rem--) px[order[k].i]++;
    return px;
}

export function LiveHistoryView({ snapshot, running }: { snapshot: LiveSnapshot; running: boolean }) {
    // Read live inside the rAF: when the chain has STOPPED, freeze the ancestral "boil" (draw each internal
    // cell's actual sampled state instead of time-stepping through the K posterior draws) — the recency
    // decay keeps running so sizes settle to rest.  A ref (not state) so the rAF sees the latest without
    // re-subscribing.
    const runningRef = useRef(running);
    runningRef.current = running;
    const boxRef = useRef<HTMLDivElement>(null);
    const treeCanvasRef = useRef<HTMLCanvasElement>(null);
    const msaCanvasRef = useRef<HTMLCanvasElement>(null);
    const slotWRef = useRef(500);
    const snapRef = useRef(snapshot);
    const tableRef = useRef(buildColorTable(snapshot.symbols));
    const prevRef = useRef<number[][] | null>(null);
    const lastColRef = useRef<number[]>([]);
    const lastRowRef = useRef<number[]>([]);
    const lastCellRef = useRef<number[][]>([]);
    const entropyRef = useRef<number[]>([]);   // S per column (leaf-only)
    const boilIdxRef = useRef<number[]>([]);   // row → index into boilRows (-1 for leaves / no boil)
    const strokeRef = useRef('#3a86c8');
    const rafRef = useRef<number | null>(null);

    // On each new snapshot: diff vs the previous matrix (stamp changed cells' col/row/cell timestamps)
    // and recompute per-column leaf entropy S (cheap, only on snapshot change).
    useEffect(() => {
        snapRef.current = snapshot;
        tableRef.current = buildColorTable(snapshot.symbols);
        const { matrix, isLeaf, symbols } = snapshot;
        const now = performance.now();
        const nRows = matrix.length, nCols = nRows ? matrix[0].length : 0;
        const lc = lastColRef.current, lr = lastRowRef.current, lcell = lastCellRef.current;
        while (lc.length < nCols) lc.push(OLD); lc.length = nCols;
        while (lr.length < nRows) lr.push(OLD); lr.length = nRows;
        while (lcell.length < nRows) lcell.push([]); lcell.length = nRows;
        for (let r = 0; r < nRows; r++) { const cr = lcell[r]; while (cr.length < nCols) cr.push(OLD); cr.length = nCols; }
        const prev = prevRef.current;
        if (prev) {
            for (let r = 0; r < nRows; r++) {
                const row = matrix[r], prow = prev[r], cr = lcell[r];
                const pn = prow ? prow.length : 0;
                for (let c = 0; c < nCols; c++) {
                    if (!prow || c >= pn || row[c] !== prow[c]) { lc[c] = now; lr[r] = now; cr[c] = now; }
                }
            }
        } else {
            // FIRST snapshot: treat the whole initial alignment as just-created so it renders at full size
            // and resolves INTO the fisheye — rather than appearing as an all-1px "already settled" strip.
            for (let c = 0; c < nCols; c++) lc[c] = now;
            for (let r = 0; r < nRows; r++) { lr[r] = now; const cr = lcell[r]; for (let c = 0; c < nCols; c++) cr[c] = now; }
        }
        prevRef.current = matrix.map((row) => row.slice());

        // per-column compositional entropy over UNGAPPED LEAF rows only
        const A = symbols.length, log2A = Math.log2(Math.max(2, A));
        const S = new Array<number>(nCols).fill(0);
        for (let c = 0; c < nCols; c++) {
            const counts = new Map<number, number>(); let n = 0;
            for (let r = 0; r < nRows; r++) {
                if (!isLeaf[r]) continue;
                const code = matrix[r][c];
                if (code < 0) continue;                       // ungapped leaves only
                counts.set(code, (counts.get(code) ?? 0) + 1); n++;
            }
            if (n === 0) { S[c] = 0; continue; }
            let bits = 0;
            for (const k of counts.values()) { const p = k / n; bits -= p * Math.log2(p); }
            S[c] = bits / (n * log2A);                         // spec: entropyBits / (nUngappedLeaf · log2 A)
        }
        entropyRef.current = S;

        // row → boil-draw index (for the per-frame ancestral shimmer)
        const bi = new Array<number>(nRows).fill(-1);
        if (snapshot.boilRows) snapshot.boilRows.forEach((r, i) => { bi[r] = i; });
        boilIdxRef.current = bi;
    }, [snapshot]);

    // Single rAF loop drawing BOTH canvases against ONE shared h[]/yTop[] — guaranteed lockstep.
    useEffect(() => {
        const treeCanvas = treeCanvasRef.current, msaCanvas = msaCanvasRef.current;
        if (!treeCanvas || !msaCanvas) return;
        const tctx = treeCanvas.getContext('2d'), mctx = msaCanvas.getContext('2d');
        if (!tctx || !mctx) return;
        strokeRef.current = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim() || '#3a86c8';

        const draw = () => {
            const snap = snapRef.current;
            const { matrix, treeX, parentRow } = snap;
            const nRows = matrix.length, nCols = nRows ? matrix[0].length : 0;
            if (nRows && nCols) {
                const now = performance.now(), tSec = now / 1000;
                const lc = lastColRef.current, lr = lastRowRef.current, lcell = lastCellRef.current;
                const table = tableRef.current, S = entropyRef.current;

                // shared per-row heights (recency) + per-col widths
                const wrow = new Array<number>(nRows), wcol = new Array<number>(nCols);
                // Per-row/col recency PULSE: Δt·e^(−R·Δt) is 0 at the instant of change, swells to a peak at
                // Δt=1/R (value WARP/(R·e)), then fades — so a changed row/col swells UP smoothly out of the
                // uniform baseline (floored at 1) and settles back down, rather than jumping to max.
                const pulse = (t: number) => { const dt = (now - (t ?? OLD)) / 1000; return Math.max(1, WARP * dt * Math.exp(-R * dt)); };
                // Internal (ancestral) rows are frozen at the 1px floor — only LEAF rows get the recency pulse,
                // so the leaves (the data) own the vertical space and the tree's internals are thin connectors.
                for (let r = 0; r < nRows; r++) wrow[r] = snap.isLeaf[r] ? pulse(lr[r]) : 0;
                for (let c = 0; c < nCols; c++) wcol[c] = pulse(lc[c]);
                const fixedH = Math.max(nRows, FIXED_H);
                const fixedW = Math.max(nCols, slotWRef.current);
                const h = allocate(wrow, fixedH), w = allocate(wcol, fixedW);
                const yTop = new Array<number>(nRows); { let y = 0; for (let r = 0; r < nRows; r++) { yTop[r] = y; y += h[r]; } }

                // per-column saturation pulse (peak-anchored at full; amplitude G·S; frequency F·S Hz)
                const sat = new Array<number>(nCols);
                for (let c = 0; c < nCols; c++) {
                    const s = S[c] ?? 0;
                    sat[c] = s <= 0 ? 1 : 1 - G * s * 0.5 * (1 - Math.sin(2 * Math.PI * F * s * tSec));
                }

                // ---- alignment canvas ----
                if (msaCanvas.width !== fixedW) msaCanvas.width = fixedW;
                if (msaCanvas.height !== fixedH) msaCanvas.height = fixedH;
                mctx.fillStyle = `rgb(${GAP_COLOR[0]},${GAP_COLOR[1]},${GAP_COLOR[2]})`;
                mctx.fillRect(0, 0, fixedW, fixedH);
                const boilDraws = snap.boilDraws, bidx = boilIdxRef.current;
                // Freeze the boil once the chain stops (K→0 ⇒ internal cells render their actual sampled state).
                const K = (runningRef.current && boilDraws) ? boilDraws.length : 0, step = Math.floor(tSec * BOIL_HZ);
                for (let r = 0; r < nRows; r++) {
                    const row = matrix[r], rh = h[r], cr = lcell[r] ?? [], leaf = snap.isLeaf[r];
                    const bi = leaf ? -1 : bidx[r]; let x = 0;
                    for (let c = 0; c < nCols; c++) {
                        const cw = w[c];
                        // internal cells "boil": pick one of the K exact ancestral draws (per cell, time-stepped)
                        let code = row[c];
                        if (K > 0 && bi >= 0) code = boilDraws![hash3(r, c, step) % K][bi][c];
                        if (code >= 0) {
                            const rgb = table[code] ?? UNKNOWN_COLOR;
                            // leaves: per-cell recency brightness; internals: full (the boil IS their animation)
                            const br = leaf ? C + (1 - C) * Math.exp(-R * (now - (cr[c] ?? OLD)) / 1000) : 1;
                            const s = sat[c];
                            const L = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];   // luminance/grey
                            mctx.fillStyle = `rgb(${Math.round(br * (L + s * (rgb[0] - L)))},${Math.round(br * (L + s * (rgb[1] - L)))},${Math.round(br * (L + s * (rgb[2] - L)))})`;
                            mctx.fillRect(x, yTop[r], cw, rh);
                        }
                        x += cw;
                    }
                }

                // ---- tree canvas (same h[]/yTop[]) ----
                if (treeCanvas.width !== TREE_W) treeCanvas.width = TREE_W;
                if (treeCanvas.height !== fixedH) treeCanvas.height = fixedH;
                tctx.clearRect(0, 0, TREE_W, fixedH);
                const cx = (r: number) => PAD + treeX[r] * (TREE_W - 2 * PAD);
                const cy = (r: number) => yTop[r] + h[r] / 2;
                tctx.strokeStyle = strokeRef.current;
                tctx.lineWidth = 1.2; tctx.lineCap = 'round'; tctx.lineJoin = 'round';
                tctx.beginPath();
                for (let r = 0; r < nRows; r++) {
                    const p = parentRow[r];
                    if (p >= 0) { tctx.moveTo(cx(p), cy(p)); tctx.lineTo(cx(p), cy(r)); tctx.lineTo(cx(r), cy(r)); }
                }
                tctx.stroke();
                // leaf tips: a small dot at the right end
                tctx.fillStyle = strokeRef.current;
                for (let r = 0; r < nRows; r++) {
                    if (!snap.isLeaf[r]) continue;
                    tctx.beginPath(); tctx.arc(cx(r), cy(r), 1.4, 0, 2 * Math.PI); tctx.fill();
                }
            }
            rafRef.current = requestAnimationFrame(draw);
        };
        rafRef.current = requestAnimationFrame(draw);
        return () => { if (rafRef.current != null) cancelAnimationFrame(rafRef.current); };
    }, []);

    // Track the alignment box width (the fixed total alignment width) for a responsive layout.
    useEffect(() => {
        const box = boxRef.current;
        if (!box) return;
        const update = () => { slotWRef.current = Math.max(1, box.clientWidth - 8); };
        update();
        const ro = new ResizeObserver(update);
        ro.observe(box);
        return () => ro.disconnect();
    }, []);

    const nRows = snapshot.matrix.length, nCols = nRows ? snapshot.matrix[0].length : 0;
    const nLeaves = snapshot.isLeaf.filter(Boolean).length;
    if (!nRows || !nCols) return null;
    return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
            <div style={{ display: 'flex', gap: '0.4rem', alignItems: 'stretch' }}>
                <div style={{ flex: '0 0 auto', border: '1px solid var(--border)', borderRadius: 8, background: '#fff' }}>
                    <canvas ref={treeCanvasRef} style={{ display: 'block', width: TREE_W, height: FIXED_H }} />
                </div>
                <div ref={boxRef} style={{ flex: '1 1 180px', minWidth: 160, border: '1px solid var(--border)', borderRadius: 8, background: '#fff', padding: 4 }}>
                    <canvas ref={msaCanvasRef} style={{ display: 'block', width: '100%', height: FIXED_H, imageRendering: 'pixelated' }} />
                </div>
            </div>
            <div className="small muted" style={{ fontVariantNumeric: 'tabular-nums' }}>
                {nLeaves.toLocaleString()} leaves + {(nRows - nLeaves).toLocaleString()} ancestral × {nCols.toLocaleString()} columns · size ∝ recency · pulse ∝ column entropy
            </div>
        </div>
    );
}
