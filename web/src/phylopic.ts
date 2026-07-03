/**
 * Shared PhyloPic → critter-markup helper.  Normalises a PhyloPic vector SVG into inline markup
 * centred on (0,0) at ~±20 units, with `fill` stripped so the critter's `color` (currentColor)
 * recolours it.  Returns null on a parse failure.  Used by the evolmoves logo; the 404 scene keeps its
 * own copy for now so it stays byte-for-byte unchanged.
 */
export function phylopicToMarkup(svgText: string): string | null {
    try {
        const doc = new DOMParser().parseFromString(svgText, 'image/svg+xml');
        const svg = doc.querySelector('svg');
        if (!svg || doc.querySelector('parsererror')) return null;
        let w = 100, h = 100;
        const vb = svg.getAttribute('viewBox');
        if (vb) {
            const p = vb.trim().split(/[\s,]+/).map(Number);
            if (p.length === 4 && p[2] > 0 && p[3] > 0) { w = p[2]; h = p[3]; }
        }
        svg.querySelectorAll('[fill]').forEach((el) => el.removeAttribute('fill'));
        const s = 40 / Math.max(w, h);
        return `<g fill="currentColor" transform="scale(${s.toFixed(5)}) translate(${(-w / 2).toFixed(1)},${(-h / 2).toFixed(1)})">${svg.innerHTML}</g>`;
    } catch {
        return null;
    }
}
