/**
 * MsaOverview — a lean, dependency-free "bird's-eye" alignment view: ONE pixel (scaled to 1–2 CSS px)
 * per residue, colour-coded, the whole MSA visible at a glance for input QC (conserved blocks, gappy
 * regions, ragged ends).  A single `ImageData` blit — fast for thousands of sequences × columns — no
 * react-msaview / MUI / MST.  (The heavy interactive viewer is reserved for a separate, lazy-loaded
 * results page on the consensus alignment.)
 *
 * Pure: it takes a residue-code MATRIX (`-1` = gap) + the alphabet symbols; the History→matrix bridge
 * lives at the call site.
 */
import { useEffect, useRef, useState } from 'react';
import { allocate, MAG_H, MAG_V } from '../msa-fisheye';

// Two sub-palettes because A/C/G/T mean different things in a nucleotide vs a protein alphabet.  Chosen
// per-alignment from the alphabet symbols (below).  Keyed by UPPERCASE symbol; gaps + unlisted fall back.
const NUC_PALETTE: Record<string, string> = { A: '#57a14a', C: '#3d78c3', G: '#e8a13a', T: '#d9503f', U: '#d9503f' };
// Amino acids grouped by property (Clustal-ish): hydrophobic / aromatic / positive / negative / polar / special.
const AA_PALETTE: Record<string, string> = {
    A: '#8cc78c', I: '#57a14a', L: '#57a14a', M: '#57a14a', V: '#57a14a',
    F: '#7a9e3a', W: '#7a9e3a', Y: '#7a9e3a',
    R: '#2f6fd0', K: '#2f6fd0', H: '#57a5c9',
    D: '#d9503f', E: '#d9503f',
    N: '#28a08a', Q: '#28a08a', S: '#28a08a', T: '#28a08a',
    C: '#e6b800', G: '#e08a3a', P: '#c97fb0',
};
// IUPAC nucleotide codes (incl. ambiguity) — a protein alphabet always contains E/F/I/L/P/Q, which are
// NOT here, so "every symbol is a nucleotide code" cleanly separates the two.
const NUC_CODES = new Set(['A', 'C', 'G', 'T', 'U', 'N', 'R', 'Y', 'S', 'W', 'K', 'M', 'B', 'D', 'H', 'V']);
const GAP_COLOR: [number, number, number] = [235, 235, 240];
const UNKNOWN_COLOR: [number, number, number] = [200, 200, 206];

function hexToRgb(hex: string): [number, number, number] {
    const n = parseInt(hex.slice(1), 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/** Precompute a code→RGB lookup (the per-pixel loop does no string work).  Nucleotide palette iff every
 *  symbol is an IUPAC nucleotide code, else the amino-acid palette (codons/other → the grey fallback). */
function buildColorTable(symbols: string[]): [number, number, number][] {
    const upper = symbols.map((s) => (s ?? '').toUpperCase());
    const isNuc = upper.every((s) => s === '' || NUC_CODES.has(s));
    const pal = isNuc ? NUC_PALETTE : AA_PALETTE;
    return upper.map((s) => { const hex = pal[s]; return hex ? hexToRgb(hex) : UNKNOWN_COLOR; });
}

export function MsaOverview({ names, symbols, matrix, pxPerResidue = 2, colActivity, rowActivity }: {
    names: string[];
    /** code → residue character (the observed alphabet). */
    symbols: string[];
    /** matrix[row][col] = residue code (≥0) or -1 for a gap. */
    matrix: number[][];
    pxPerResidue?: number;
    /** OPTIONAL per-column recency-of-change (see msa-fisheye).  When present (with `rowActivity`),
     *  columns/rows magnify by recent change — the "exponentially-decaying magnifying glass".  Absent ⇒
     *  the uniform ImageData blit (byte-identical to before; used by the input inspector + consensus). */
    colActivity?: number[];
    /** OPTIONAL per-row recency-of-change (see {@link colActivity}). */
    rowActivity?: number[];
}) {
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const [hover, setHover] = useState('');
    const nSeqs = matrix.length;
    const nCols = nSeqs ? matrix[0].length : 0;
    const fisheye = colActivity != null || rowActivity != null;

    useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas || nSeqs === 0 || nCols === 0) return;
        const ctx = canvas.getContext('2d');
        if (!ctx) return;
        const table = buildColorTable(symbols);

        if (!fisheye) {
            // Uniform bird's-eye: one ImageData pixel per residue (unchanged — the input inspector +
            // consensus panel render EXACTLY as before).
            canvas.width = nCols;
            canvas.height = nSeqs;
            const img = ctx.createImageData(nCols, nSeqs);
            const data = img.data;
            for (let r = 0; r < nSeqs; r++) {
                const row = matrix[r];
                let p = r * nCols * 4;
                for (let c = 0; c < nCols; c++) {
                    const code = row[c];
                    const rgb = code < 0 ? GAP_COLOR : (table[code] ?? UNKNOWN_COLOR);
                    data[p] = rgb[0]; data[p + 1] = rgb[1]; data[p + 2] = rgb[2]; data[p + 3] = 255;
                    p += 4;
                }
            }
            ctx.putImageData(img, 0, 0);
            return;
        }

        // 2D focus+context fisheye: a variable-width, variable-height grid whose column widths / row
        // heights are allocated proportionally to their recency-of-change activity.  Total width + height
        // stay constant, so the active region bulges at the expense of quiet columns/rows and returns to
        // uniform as activity → 0.  Columns magnify strongly (MAG_H); rows subtly (MAG_V, tempered).
        const totalW = nCols * pxPerResidue;
        const totalH = nSeqs * pxPerResidue;
        const wcol = new Array<number>(nCols);
        for (let c = 0; c < nCols; c++) wcol[c] = 1 + MAG_H * (colActivity?.[c] ?? 0);
        const wrow = new Array<number>(nSeqs);
        for (let r = 0; r < nSeqs; r++) wrow[r] = 1 + MAG_V * (rowActivity?.[r] ?? 0);
        const pxCol = allocate(wcol, totalW);
        const pxRow = allocate(wrow, totalH);
        const xOff = new Array<number>(nCols);
        for (let c = 0, x = 0; c < nCols; c++) { xOff[c] = x; x += pxCol[c]; }
        const yOff = new Array<number>(nSeqs);
        for (let r = 0, y = 0; r < nSeqs; r++) { yOff[r] = y; y += pxRow[r]; }

        canvas.width = totalW;
        canvas.height = totalH;
        // Gaps == background: fill the whole canvas with the gap colour, then draw only residue cells.
        ctx.fillStyle = `rgb(${GAP_COLOR[0]},${GAP_COLOR[1]},${GAP_COLOR[2]})`;
        ctx.fillRect(0, 0, totalW, totalH);
        for (let r = 0; r < nSeqs; r++) {
            const row = matrix[r];
            const ry = yOff[r], rh = pxRow[r];
            for (let c = 0; c < nCols; c++) {
                const code = row[c];
                if (code < 0) continue;                         // gap ⇒ leave background
                const rgb = table[code] ?? UNKNOWN_COLOR;
                ctx.fillStyle = `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
                ctx.fillRect(xOff[c], ry, pxCol[c], rh);
            }
        }
    }, [matrix, symbols, nSeqs, nCols, fisheye, colActivity, rowActivity, pxPerResidue]);

    const onMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
        const canvas = canvasRef.current;
        if (!canvas) return;
        const rect = canvas.getBoundingClientRect();
        const col = Math.floor(((e.clientX - rect.left) / rect.width) * nCols);
        const row = Math.floor(((e.clientY - rect.top) / rect.height) * nSeqs);
        if (row >= 0 && row < nSeqs && col >= 0 && col < nCols) {
            const code = matrix[row][col];
            setHover(`${names[row] ?? `seq ${row + 1}`} · col ${col + 1} · ${code < 0 ? 'gap' : symbols[code] ?? '?'}`);
        }
    };

    if (nSeqs === 0 || nCols === 0) return null;
    return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
            <div style={{ overflow: 'auto', maxHeight: 320, border: '1px solid var(--border)', borderRadius: 8, background: '#fff' }}>
                <canvas
                    ref={canvasRef}
                    style={{ display: 'block', imageRendering: 'pixelated', width: nCols * pxPerResidue, height: nSeqs * pxPerResidue }}
                    onMouseMove={onMove}
                    onMouseLeave={() => setHover('')}
                />
            </div>
            <div className="small muted" style={{ fontVariantNumeric: 'tabular-nums' }}>
                {nSeqs.toLocaleString()} sequences × {nCols.toLocaleString()} columns{hover ? ` — ${hover}` : ''}
            </div>
        </div>
    );
}
