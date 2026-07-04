/**
 * A "fail-whale" 404 page built from the procedural spooky-cauldron scene (`spookyCauldron.ts`):
 * a gnarled tree behind a green-mouthed cauldron flanked by a witch + wizard, with the actual
 * PhyloPic silhouettes raining into the pot in random bright (non-green) hues.  Fresh seed + colours
 * per load.  Falls back to the scene's built-in critters (also recoloured) while the SVGs load.
 */
import { useEffect, useState } from 'react';
import { makeSpookyCauldronSVG, defaultCritters, CritterSpec } from './spookyCauldron';
import { loadLogo, pickRandom } from './logo';

const BASE = import.meta.env.BASE_URL;
const PALETTE = { ink: '#1d1d1f', paper: null, opening: '#25c274', detail: '#f5f5f7', tree: '#cccccc' };

/** A random bright, saturated hue that avoids the green band (so it reads apart from the potion). */
function brightHue(): string {
    let h = Math.random() * 360;
    if (h > 70 && h < 165) h = (h + 130) % 360; // dodge green
    return `hsl(${h.toFixed(0)}, 88%, 54%)`;
}

/** Normalise a PhyloPic vector SVG into critter markup: centred on (0,0), ~±20 units, fill stripped
 *  so the critter's `color` (currentColor) recolours it.  Returns null on a parse failure. */
function phylopicToMarkup(svgText: string): string | null {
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

/** The scene's own toad/butterfly/worm (first three), recoloured — only a fallback if the PhyloPic
 *  pool fails to load, never the initial paint (which starts with an empty pot to avoid a flash). */
function builtinColoured(): CritterSpec[] {
    return defaultCritters().slice(0, 3).map((c) => {
        const spec: CritterSpec = typeof c === 'string' ? { svg: c } : c;
        return { ...spec, color: brightHue() };
    });
}

/** The 404 is shared across evolbrew.org and evolmoves.org; only the exit link differs. Defaults
 *  reproduce the evolbrew page exactly, so its behaviour is unchanged. */
export function NotFound({ homeLabel = '← Back to the brew', homeHref = BASE }: { homeLabel?: string; homeHref?: string } = {}) {
    const [seed] = useState(() => Math.floor(Math.random() * 1e9));
    // Start with an EMPTY cauldron (no critters) so there is no flash of the scene's defaults; the
    // three PhyloPic critters then animate in once loaded.
    const [svg, setSvg] = useState(() => makeSpookyCauldronSVG({ seed, critters: [], palette: PALETTE }));

    useEffect(() => {
        let cancelled = false;
        loadLogo().then(async (m) => {
            let critters: CritterSpec[] = [];
            if (m && m.pool.length > 0) {
                const picks = pickRandom(m.pool, 3);
                const texts = await Promise.all(
                    picks.map((p) => fetch(`${BASE}${p.file}`).then((r) => (r.ok ? r.text() : null)).catch(() => null)),
                );
                const marks = texts.map((t) => (t ? phylopicToMarkup(t) : null)).filter((mk): mk is string => !!mk);
                // Three critters clustered over the cauldron (dx pulls the outer two inward), each given a
                // class so CSS can drive the load move + colour pulse (like the main logo, per index).
                const dx = [46, 0, -46];
                critters = marks.map((mk, i) => {
                    // Directional load spin, matching the header logo: left (0) anticlockwise 10–15°,
                    // right (2) clockwise 10–15°, centre (1) a random ±10°.
                    const spin = i === 0 ? 10 + Math.round(Math.random() * 5)
                        : i === 2 ? -(10 + Math.round(Math.random() * 5))
                        : Math.round(Math.random() * 20 - 10);
                    return {
                        svg: `<g class="nf-critter nf-critter-${i}" style="--spin: ${spin}deg">${mk}</g>`,
                        color: brightHue(),
                        scale: 0.9,
                        dx: dx[i] ?? 0,
                        dy: -10,   // lift the whole cluster 10px higher over the cauldron
                    };
                });
            }
            if (cancelled) return;
            // PhyloPic critters when available; the recoloured built-ins only if the pool failed.
            setSvg(makeSpookyCauldronSVG({ seed, critters: critters.length ? critters : builtinColoured(), palette: PALETTE }));
        });
        return () => { cancelled = true; };
    }, [seed]);

    return (
        <div className="notfound">
            <div className="nf-scene" dangerouslySetInnerHTML={{ __html: svg }} />
            <div className="nf-code">404</div>
            <p className="nf-msg">Just a midnight picnic, Officer.</p>
            <a className="nf-home" href={homeHref}>{homeLabel}</a>
        </div>
    );
}
