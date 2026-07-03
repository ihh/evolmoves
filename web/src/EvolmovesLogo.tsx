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
const PALETTE = { ink: '#1d1d1f', paper: null, tree: '#1d1d1f', moon: '#c9c9cf', ground: '#1d1d1f' };

export function EvolmovesLogo() {
    const [svg, setSvg] = useState(() => makeSwayingTreeScene({ palette: PALETTE, critters: [] }));

    useEffect(() => {
        let cancelled = false;
        loadLogo().then(async (m) => {
            if (!m || m.pool.length === 0) return;
            const picks = pickRandom(m.pool, 3);
            const texts = await Promise.all(
                picks.map((p) => fetch(`${BASE}${p.file}`).then((r) => (r.ok ? r.text() : null)).catch(() => null)),
            );
            const marks = texts.map((t) => (t ? phylopicToMarkup(t) : null)).filter((mk): mk is string => !!mk);
            if (cancelled || marks.length === 0) return;
            setSvg(makeSwayingTreeScene({ palette: PALETTE, critters: marks }));
        });
        return () => { cancelled = true; };
    }, []);

    return <div className="evolmoves-logo" dangerouslySetInnerHTML={{ __html: svg }} />;
}
