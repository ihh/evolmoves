/**
 * MsaOverview — a lean, dependency-free "bird's-eye" alignment view: ONE pixel (scaled to 1–2 CSS px)
 * per residue, colour-coded, the whole MSA visible at a glance for input QC (conserved blocks, gappy
 * regions, ragged ends).  A single `ImageData` blit — fast for thousands of sequences × columns.
 *
 * STATIC / uniform — used by the input inspector and the post-run consensus panel.  The live dashboard's
 * animated (per-column/row recency-decayed) alignment is {@link LiveMsaCanvas}.
 *
 * Pure: it takes a residue-code MATRIX (`-1` = gap) + the alphabet symbols; the History→matrix bridge
 * lives at the call site.
 */
import { useEffect, useRef, useState } from 'react';
import { buildColorTable, GAP_COLOR, UNKNOWN_COLOR } from './msa-palette';

export function MsaOverview({ names, symbols, matrix, pxPerResidue = 2 }: {
    names: string[];
    /** code → residue character (the observed alphabet). */
    symbols: string[];
    /** matrix[row][col] = residue code (≥0) or -1 for a gap. */
    matrix: number[][];
    pxPerResidue?: number;
}) {
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const [hover, setHover] = useState('');
    const nSeqs = matrix.length;
    const nCols = nSeqs ? matrix[0].length : 0;

    useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas || nSeqs === 0 || nCols === 0) return;
        const ctx = canvas.getContext('2d');
        if (!ctx) return;
        const table = buildColorTable(symbols);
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
    }, [matrix, symbols, nSeqs, nCols]);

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
