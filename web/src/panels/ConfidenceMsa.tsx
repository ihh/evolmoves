/**
 * ConfidenceMsa — the MEA consensus alignment rendered as columns with a per-column posterior-support
 * track above it.  Two stacked canvases in ONE horizontally-scrollable container (so the support bars
 * stay column-aligned with the residues under any scroll), reusing the app's shared MSA colour table
 * ({@link buildColorTable}, the same palette {@link MsaOverview} uses).
 *
 * The support track is a per-column bar whose height + hue encode the MEA column reliability in [0,1]
 * (green = confidently homologous, amber/red = uncertain) — the `site-quantity`-style confidence
 * annotation the Results proposal calls for.  Pure: it takes the residue matrix + the reliabilities.
 */
import { useEffect, useRef, useState } from 'react';
import { buildColorTable, GAP_COLOR, UNKNOWN_COLOR } from './msa-palette';

const TRACK_H = 30;   // support-track canvas height (px, unscaled)

/** Green→amber→red for a reliability in [0,1] (1 = confident). */
function supportColor(p: number): [number, number, number] {
    const t = Math.max(0, Math.min(1, p));
    // interpolate red(0)→amber(0.5)→green(1)
    const r = t < 0.5 ? 210 : Math.round(210 - (t - 0.5) * 2 * 150);
    const g = t < 0.5 ? Math.round(120 + t * 2 * 90) : 180;
    return [r, g, 70];
}

export function ConfidenceMsa({ names, symbols, matrix, reliabilities, pxPerResidue = 5 }: {
    names: string[];
    symbols: string[];
    matrix: number[][];
    reliabilities?: number[];
    pxPerResidue?: number;
}) {
    const trackRef = useRef<HTMLCanvasElement>(null);
    const msaRef = useRef<HTMLCanvasElement>(null);
    const [hover, setHover] = useState('');
    const nSeqs = matrix.length;
    const nCols = nSeqs ? matrix[0].length : 0;

    // Residue matrix (one pixel per residue, then CSS-scaled — the MsaOverview technique).
    useEffect(() => {
        const canvas = msaRef.current;
        if (!canvas || nSeqs === 0 || nCols === 0) return;
        const ctx = canvas.getContext('2d');
        if (!ctx) return;
        const table = buildColorTable(symbols);
        canvas.width = nCols; canvas.height = nSeqs;
        const img = ctx.createImageData(nCols, nSeqs);
        const data = img.data;
        for (let r = 0; r < nSeqs; r++) {
            let p = r * nCols * 4;
            for (let c = 0; c < nCols; c++) {
                const code = matrix[r][c];
                const rgb = code < 0 ? GAP_COLOR : (table[code] ?? UNKNOWN_COLOR);
                data[p] = rgb[0]; data[p + 1] = rgb[1]; data[p + 2] = rgb[2]; data[p + 3] = 255;
                p += 4;
            }
        }
        ctx.putImageData(img, 0, 0);
    }, [matrix, symbols, nSeqs, nCols]);

    // Support track: a per-column bar, height + hue ∝ reliability.
    useEffect(() => {
        const canvas = trackRef.current;
        if (!canvas || nCols === 0) return;
        const ctx = canvas.getContext('2d');
        if (!ctx) return;
        canvas.width = nCols; canvas.height = TRACK_H;
        ctx.clearRect(0, 0, nCols, TRACK_H);
        for (let c = 0; c < nCols; c++) {
            const p = reliabilities?.[c] ?? 1;
            const [r, g, b] = supportColor(p);
            const h = Math.max(1, Math.round(p * TRACK_H));
            ctx.fillStyle = `rgb(${r},${g},${b})`;
            ctx.fillRect(c, TRACK_H - h, 1, h);
        }
    }, [reliabilities, nCols]);

    const onMove = (e: React.MouseEvent<HTMLCanvasElement>, isTrack: boolean) => {
        const canvas = e.currentTarget;
        const rect = canvas.getBoundingClientRect();
        const col = Math.floor(((e.clientX - rect.left) / rect.width) * nCols);
        if (col < 0 || col >= nCols) return;
        if (isTrack) {
            const p = reliabilities?.[col];
            setHover(`col ${col + 1} · support ${p === undefined ? 'n/a' : (p * 100).toFixed(0) + '%'}`);
        } else {
            const row = Math.floor(((e.clientY - rect.top) / rect.height) * nSeqs);
            if (row < 0 || row >= nSeqs) return;
            const code = matrix[row][col];
            setHover(`${names[row] ?? `seq ${row + 1}`} · col ${col + 1} · ${code < 0 ? 'gap' : symbols[code] ?? '?'}`);
        }
    };

    if (nSeqs === 0 || nCols === 0) return <p className="small muted">Consensus alignment is empty.</p>;
    const w = nCols * pxPerResidue;
    return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.35rem' }}>
            <div style={{ overflowX: 'auto', overflowY: 'hidden', border: '1px solid var(--border)', borderRadius: 8, background: '#fff' }}
                onMouseLeave={() => setHover('')}>
                <div style={{ width: w }}>
                    <div className="small muted" style={{ padding: '2px 4px 0' }}>per-column posterior support</div>
                    <canvas
                        ref={trackRef}
                        style={{ display: 'block', width: w, height: TRACK_H, imageRendering: 'pixelated' }}
                        onMouseMove={(e) => onMove(e, true)}
                    />
                    <canvas
                        ref={msaRef}
                        style={{ display: 'block', width: w, height: nSeqs * pxPerResidue, imageRendering: 'pixelated', maxHeight: 360 }}
                        onMouseMove={(e) => onMove(e, false)}
                    />
                </div>
            </div>
            <div className="small muted" style={{ fontVariantNumeric: 'tabular-nums' }}>
                {names.length.toLocaleString()} sequences × {nCols.toLocaleString()} columns{hover ? ` — ${hover}` : ''}
            </div>
        </div>
    );
}
