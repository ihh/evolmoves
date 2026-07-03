/**
 * Shared PhyloPic → critter-markup helper.  Normalises a PhyloPic vector SVG into inline markup
 * centred on (0,0) at ~±20 units, with `fill` stripped so the critter's `color` (currentColor)
 * recolours it.  Returns null on a parse failure.  Used by the evolmoves logo; the 404 scene keeps its
 * own copy for now so it stays byte-for-byte unchanged.
 */
export function phylopicToMarkup(svgText: string, opts?: { stroke?: string; strokeWidth?: number }): string | null {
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
        let strokeAttrs = '';
        if (opts?.stroke) {
            // A constant-width outline: `vector-effect="non-scaling-stroke"` as an ATTRIBUTE on each
            // shape (CSS vector-effect proved unreliable), so the nested scale transforms don't shrink
            // the stroke to nothing; colour/width are inherited from the wrapper.
            svg.querySelectorAll('path, polygon, polyline, circle, ellipse, rect, line')
                .forEach((el) => el.setAttribute('vector-effect', 'non-scaling-stroke'));
            strokeAttrs = ` stroke="${opts.stroke}" stroke-width="${opts.strokeWidth ?? 2.5}" stroke-linejoin="round"`;
        }
        const s = 40 / Math.max(w, h);
        return `<g fill="currentColor"${strokeAttrs} transform="scale(${s.toFixed(5)}) translate(${(-w / 2).toFixed(1)},${(-h / 2).toFixed(1)})">${svg.innerHTML}</g>`;
    } catch {
        return null;
    }
}
