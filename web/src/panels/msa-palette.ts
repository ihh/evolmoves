/**
 * Shared MSA residue colour palette — used by both the static {@link MsaOverview} (input inspector +
 * consensus) and the live animated {@link LiveMsaCanvas} (dashboard).  Nucleotide vs amino-acid sub-palette
 * is chosen per-alignment from the alphabet symbols.
 */

// A/C/G/T mean different things in nucleotide vs protein alphabets, so two sub-palettes.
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
// IUPAC nucleotide codes (incl. ambiguity); a protein alphabet always contains E/F/I/L/P/Q which are NOT
// here, so "every symbol is a nucleotide code" cleanly separates the two.
const NUC_CODES = new Set(['A', 'C', 'G', 'T', 'U', 'N', 'R', 'Y', 'S', 'W', 'K', 'M', 'B', 'D', 'H', 'V']);

export const GAP_COLOR: [number, number, number] = [235, 235, 240];
export const UNKNOWN_COLOR: [number, number, number] = [200, 200, 206];

function hexToRgb(hex: string): [number, number, number] {
    const n = parseInt(hex.slice(1), 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/**
 * Green→amber→red for a per-site quantity in [0,1] (1 = confident / high) — the shared confidence ramp
 * used by BOTH the MSA support track ({@link import('./ConfidenceMsa').ConfidenceMsa}) AND the linked
 * 3-D structure view, so the alignment column colour and the painted residue MATCH.  Lives here (not
 * inside ConfidenceMsa) precisely so the two surfaces read one source of truth.
 */
export function supportColor(p: number): [number, number, number] {
    const t = Math.max(0, Math.min(1, p));
    // interpolate red(0)→amber(0.5)→green(1)
    const r = t < 0.5 ? 210 : Math.round(210 - (t - 0.5) * 2 * 150);
    const g = t < 0.5 ? Math.round(120 + t * 2 * 90) : 180;
    return [r, g, 70];
}

/** Pack an [r,g,b] tuple (0–255) into a 0xRRGGBB integer — the form NGL's colormaker `atomColor` wants. */
export function rgbToInt(rgb: [number, number, number]): number {
    return ((rgb[0] & 255) << 16) | ((rgb[1] & 255) << 8) | (rgb[2] & 255);
}

/** Precompute a residue-code → RGB lookup so the per-cell draw loop does no string work.  Nucleotide
 *  palette iff every symbol is an IUPAC nucleotide code, else the amino-acid palette (codons/other → grey). */
export function buildColorTable(symbols: string[]): [number, number, number][] {
    const upper = symbols.map((s) => (s ?? '').toUpperCase());
    const isNuc = upper.every((s) => s === '' || NUC_CODES.has(s));
    const pal = isNuc ? NUC_PALETTE : AA_PALETTE;
    return upper.map((s) => { const hex = pal[s]; return hex ? hexToRgb(hex) : UNKNOWN_COLOR; });
}
