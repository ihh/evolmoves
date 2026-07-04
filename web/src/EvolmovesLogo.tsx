/**
 * The evolmoves.org logo: a procedural spooky tree with several canopy limbs that sway in the wind on
 * load, three of them carrying a PhyloPic critter (three distinct bright hues) that rides the sway.
 * A fresh random tree + critters per load; falls back to a bare tree until the pool loads.
 */
import { useEffect, useState } from 'react';
import { makeSwayingTreeScene } from './spookyCauldron';
import { loadLogo, pickRandom } from './logo';
import { phylopicToMarkup } from './phylopic';

const BASE = import.meta.env.BASE_URL;
// The moon is a yellow base so its CSS saturation pulse (em-moon-glow) reads as yellow; a saturate(0)
// filter (its resting state) desaturates it back to a neutral grey outline.
const PALETTE = { ink: '#1d1d1f', paper: null, tree: '#1d1d1f', moon: 'hsl(46, 90%, 45%)' };

/** Three fairly DISTINCT bright hues (~120° apart, random rotation + jitter). Hues near yellow read
 *  almost white on the page, so darken the lightness across the yellow band so every critter stays
 *  legible. */
function distinctHues(n: number): string[] {
    const base = Math.random() * 360;
    return Array.from({ length: n }, (_, i) => {
        const h = (base + (i * 360) / n + (Math.random() - 0.5) * 36 + 360) % 360;
        const dist = Math.min(Math.abs(h - 62), 360 - Math.abs(h - 62));   // 0 at yellow (~62)
        const dip = Math.max(0, 1 - dist / 55);                            // 1 at yellow → 0 beyond ±55°
        const L = 55 - 24 * dip;                                           // darken yellows to ~31%
        const S = 82 + 6 * dip;
        return `hsl(${Math.round(h)}, ${Math.round(S)}%, ${Math.round(L)}%)`;
    });
}

export function EvolmovesLogo({ seed: seedProp }: { seed?: number | string } = {}) {
    // Procedural: a fresh random tree each load, unless a seed is pinned (the chooser passes one).
    const [seed] = useState<number | string>(() => seedProp ?? Math.floor(Math.random() * 1e9));
    // TEMP (Ian is evaluating the look): a RANDOM moon phase each load.  Remove this `moonPhase` to fall
    // back to the real phase for today — the scene defaults to moonPhaseFromDate() when moonPhase is omitted.
    const [moonPhase] = useState(() => Math.random());
    const [svg, setSvg] = useState(() => makeSwayingTreeScene({ seed, moon: true, moonPhase, palette: PALETTE, critters: [] }));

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
            // Each critter is present with an independent 50% probability — the logo shows a random subset
            // (0–3) of the loaded critters; an empty subset just leaves the bare tree.
            const present = marks.filter(() => Math.random() < 0.5);
            const hues = distinctHues(present.length);
            // Math.random for the critter branch pick → a little per-load variety within each region.
            setSvg(makeSwayingTreeScene({ seed, moon: true, moonPhase, palette: PALETTE, critters: present.map((s, i) => ({ svg: s, color: hues[i] })), critterRng: Math.random }));
        });
        return () => { cancelled = true; };
    }, [seed]);

    return <div className="evolmoves-logo" dangerouslySetInnerHTML={{ __html: svg }} />;
}
