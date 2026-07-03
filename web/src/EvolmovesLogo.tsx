/**
 * The evolmoves.org logo: the fixed-seed spooky tree with several canopy limbs lifted out to sway in
 * the wind on load, three of them carrying a black PhyloPic critter that rides the sway.  The tree is
 * stable (fixed seed); the three critters are picked from the synced pool per load (black for now).
 * Falls back to a bare tree (no critters) until the pool loads.
 */
import { useEffect, useState } from 'react';
import { makeSwayingTreeScene } from './spookyCauldron';
import { loadLogo, pickRandom } from './logo';
import { phylopicToMarkup } from './phylopic';

const BASE = import.meta.env.BASE_URL;
const PALETTE = { ink: '#1d1d1f', paper: null, tree: '#1d1d1f', moon: '#1d1d1f' };

/** A random bright, saturated hue — the same picker the 404 uses (green-dodged) so the critters read
 *  vividly when the pulse flashes them to full saturation. */
function brightHue(): string {
    let h = Math.random() * 360;
    if (h > 70 && h < 165) h = (h + 130) % 360;
    return `hsl(${h.toFixed(0)}, 88%, 54%)`;
}

export function EvolmovesLogo({ seed: seedProp }: { seed?: number | string } = {}) {
    // Procedural: a fresh random tree each load, unless a seed is pinned (the chooser passes one).
    const [seed] = useState<number | string>(() => seedProp ?? Math.floor(Math.random() * 1e9));
    const [svg, setSvg] = useState(() => makeSwayingTreeScene({ seed, moon: true, treeOpacity: 0.6, palette: PALETTE, critters: [] }));

    useEffect(() => {
        let cancelled = false;
        loadLogo().then(async (m) => {
            if (!m || m.pool.length === 0) return;
            const picks = pickRandom(m.pool, 3);
            const texts = await Promise.all(
                picks.map((p) => fetch(`${BASE}${p.file}`).then((r) => (r.ok ? r.text() : null)).catch(() => null)),
            );
            const marks = texts.map((t) => (t ? phylopicToMarkup(t, { stroke: '#1d1d1f', strokeWidth: 2.5 }) : null)).filter((mk): mk is string => !!mk);
            if (cancelled || marks.length === 0) return;
            // Math.random for the critter branch pick → a little per-load variety within each region.
            setSvg(makeSwayingTreeScene({ seed, moon: true, treeOpacity: 0.6, palette: PALETTE, critters: marks.map((s) => ({ svg: s, color: brightHue() })), critterRng: Math.random }));
        });
        return () => { cancelled = true; };
    }, [seed]);

    return <div className="evolmoves-logo" dangerouslySetInnerHTML={{ __html: svg }} />;
}
