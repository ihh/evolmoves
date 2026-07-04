/**
 * gen-logo-keyframes.ts — generate the EvolBrew header-logo critter animations FROM PHYSICS.
 *
 * Each critter's motion is an explicit equation of motion, converted to CSS ALGEBRAICALLY (no hand-tuned
 * easing, no dense keyframe sampling):
 *
 *   Vertical (the load "throw"/"fall") — constant gravity ⇒ a parabola  y(t) = y0 + vy0·t + ½g·t², solved
 *   from y(0)=y0, y(1)=0.  A CSS animation of a property from V0 to V1 renders  V0 + e(t)·(V1−V0), so to
 *   make translate-y trace the parabola the easing must be  e(t) = (y(t)−y0)/(0−y0) = α·t + (1−α)·t²  with
 *   α = −vy0/y0.  A QUADRATIC easing is represented EXACTLY by a cubic-bezier: fixing the x-controls at
 *   1/3, 2/3 makes the bezier's X(s)=s, so Y collapses to  3·y1·t + (1−3·y1)·t²  — matching e(t) when
 *     y1 = α/3,   y2 = α/3 + 1/3.
 *   (y-controls may exceed 1; that overshoot IS the apex above the rest point, which CSS permits.)  So the
 *   entire rise-overshoot-fall is ONE `translate: -50% y0 → -50% 0` animation with a computed bezier — no
 *   keyframe stack.  The −50% is the x centre-anchor, carried in the INDIVIDUAL `translate` (applied
 *   outside `rotate`, so it is NOT spun — the bug that skewed the earlier version's positions).
 *
 *   Rotation — constant angular velocity, on the INDIVIDUAL `rotate` property with `linear` timing, so it
 *   is decoupled from the translational trajectory (never halts at the apex):  θ(t)=restAngle+spin·(1−t).
 *
 * Run from the repo root:  npx tsx scripts/gen-logo-keyframes.ts
 * Writes: web/src/logo-keyframes.generated.css   (imported by web/src/main.tsx, AFTER styles.css so its
 * rest states + `animation` win, and its trailing reduced-motion override re-wins).
 */
import { writeFileSync } from 'node:fs';

const DUR = '800ms';

type VerticalMode =
    // overshoot to a target apex HEIGHT above rest (subtle "hint"); the apex TIME follows from y0.  This is
    // the right control for the rise-overshoot-fall: a single parabola from a fixed start has only 2 free
    // params, so pin the overshoot height and let staggered start depths (y0) spread the peak times.
    | { kind: 'apexHeight'; apexY: number }
    | { kind: 'launch'; vy0: number };  // …or a monotonic fall from a given initial (downward) velocity

interface Critter {
    key: '0' | '1' | '2';
    restAngle: number;  // resting rotation (deg); the spin offset decays to 0 here
    y0: number;         // initial vertical offset (px, + = below rest); animates along the parabola to 0
    vertical: VerticalMode;
    driftX?: number;    // horizontal start offset (px, + = right of rest) → drifts linearly to 0 (constant
                        // horizontal velocity = the projectile's x).  On `margin-left` (px, NOT rotated by
                        // the spin, own linear track — folding it into `translate` would make x overshoot).
}

/** Parabola coefficients a=½g, b=vy0 (c=y0) from y(0)=y0, y(1)=0 and the chosen mode. */
function parabola(c: Critter): { a: number; b: number } {
    const y0 = c.y0;
    if (c.vertical.kind === 'apexHeight') {
        // y(t)=at²+bt+y0, y(1)=0 ⇒ a+b=−y0; apexY = y0 − b²/(4a).  Eliminating a=−y0−b:
        //   b² + 4k·b + 4k·y0 = 0,  k = y0 − apexY ⇒ b = −2k − 2√(k·(−apexY))  (root with apex in (0,1)).
        const k = y0 - c.vertical.apexY;
        const b = -2 * k - 2 * Math.sqrt(k * -c.vertical.apexY);
        return { a: -y0 - b, b };
    }
    // launch speed given: y(1)=y0+vy0+a=0 ⇒ a=−(y0+vy0).
    return { a: -(y0 + c.vertical.vy0), b: c.vertical.vy0 };
}

const r = (x: number, d = 4) => +x.toFixed(d);

/** The EXACT cubic-bezier for the vertical parabola (see header): x-controls 1/3, 2/3; y from α. */
function verticalEase(c: Critter): string {
    const { b } = parabola(c);
    const alpha = -b / c.y0;                 // e(t) = α·t + (1−α)·t²
    return `cubic-bezier(0.3333, ${r(alpha / 3)}, 0.6667, ${r(alpha / 3 + 1 / 3)})`;
}

const DRIFT_EASE = 'cubic-bezier(0.25, 0.46, 0.45, 0.94)'; // easeOutQuad — a smooth horizontal settle

/** A place these critters render: which keyframe-name prefix + CSS selectors + anchoring they use. */
interface Scene {
    kf: string;         // keyframe-name prefix: '' desktop, 'm' mobile, 'nf-' the 404 page
    sel: string;        // critter selector base, e.g. '.logo .critter' or '.nf-critter'
    anchorX: string;    // x centre-anchor carried in the vertical translate ('-50%' for the width:auto logo
                        // imgs; '0' for the 404 SVG groups, which the scene already positions)
    trackSel?: string;  // horizontal-drift track selector base — only where a wrapper element exists (desktop)
    extraAnim?: string; // an extra animation appended verbatim (the 404's colour-saturation pulse)
}

/** One critter → the IMG/group rule (vertical parabola + constant spin), the optional TRACK rule (horizontal
 *  drift on a wrapping element, composited + un-spun), plus all keyframes.  Same physics for every scene. */
function critterCSS(s: Scene, c: Critter): { imgRule: string; trackRule: string; keyframes: string } {
    const yName = `${s.kf}fall-y-${c.key}`;
    const sName = `${s.kf}spin-${c.key}`;
    const anims = [`${yName} ${DUR} ${verticalEase(c)}`, `${sName} ${DUR} linear`];
    if (s.extraAnim) anims.push(s.extraAnim);
    const imgRule = `${s.sel}-${c.key} { translate: ${s.anchorX} 0; rotate: ${c.restAngle}deg; animation: ${anims.join(', ')}; }`;
    let keyframes =
        `@keyframes ${yName} { from { translate: ${s.anchorX} ${r(c.y0, 2)}px; } to { translate: ${s.anchorX} 0; } }\n` +
        `@keyframes ${sName} { from { rotate: calc(${c.restAngle}deg + var(--spin, 0deg)); } to { rotate: ${c.restAngle}deg; } }`;
    let trackRule = '';
    if (c.driftX && s.trackSel) {
        const dName = `${s.kf}drift-${c.key}`;
        // The track is a full-overlay wrapper; drifting IT (one transform, one smooth curve) slides the
        // critter horizontally with no layout reflow and no rotation coupling.
        trackRule = `${s.trackSel}-${c.key} { animation: ${dName} ${DUR} ${DRIFT_EASE}; }`;
        keyframes += `\n@keyframes ${dName} { from { translate: ${c.driftX}px 0; } to { translate: 0 0; } }`;
    }
    return { imgRule, trackRule, keyframes };
}

// --- the six critters -------------------------------------------------------------------------------
// Desktop fan (left / centre / right): each rises (decelerating) to the SAME subtle 3px overshoot apex,
// then falls (accelerating) to rest — one parabola.  Equal overshoot; the peak TIMES stagger via start
// depth: the CENTRE starts deepest ⇒ most upward launch velocity ⇒ peaks LAST (subtly), the two sides
// (equal, shallower) peak together a touch earlier.  The sides also drift outward from a slight inward
// start (±8px on margin-left, a separate constant-velocity track); the centre goes straight up.
const DESKTOP: Critter[] = [
    { key: '0', restAngle: 54, y0: 17, vertical: { kind: 'apexHeight', apexY: -3 }, driftX: 8 },
    { key: '1', restAngle: -3, y0: 28, vertical: { kind: 'apexHeight', apexY: -3 } },
    { key: '2', restAngle: -54, y0: 22, vertical: { kind: 'apexHeight', apexY: -3 }, driftX: -8 },
];
// Mobile stack (top / middle / bottom): start compressed near the top (each begins higher above its rest
// row) and fall under gravity to their spread rows, with increasing launch velocity down the stack
// (0 → 15 → 35) so they separate as they descend.
const MOBILE: Critter[] = [
    { key: '0', restAngle: 7, y0: -10, vertical: { kind: 'launch', vy0: 0 } },
    { key: '1', restAngle: -5, y0: -36, vertical: { kind: 'launch', vy0: 15 } },
    { key: '2', restAngle: 4, y0: -62, vertical: { kind: 'launch', vy0: 35 } },
];

// 404-page critters (colour SVG groups): the SAME rise-overshoot-fall + constant spin as the logo, scaled
// up to the 404's larger entrance; they rest upright (no base rotation) and don't drift (the SVG scene
// already positions them).  A separate colour-saturation pulse (nf-pulse, in styles.css) rides along.
const NF_CRITTERS: Critter[] = [
    { key: '0', restAngle: 0, y0: 18, vertical: { kind: 'apexHeight', apexY: -4 } },
    { key: '1', restAngle: 0, y0: 28, vertical: { kind: 'apexHeight', apexY: -4 } },  // deepest ⇒ peaks last
    { key: '2', restAngle: 0, y0: 22, vertical: { kind: 'apexHeight', apexY: -4 } },
];

const DESKTOP_SCENE: Scene = { kf: '', sel: '.logo .critter', anchorX: '-50%', trackSel: '.logo .critter-track' };
const MOBILE_SCENE: Scene = { kf: 'm', sel: '.logo .critter', anchorX: '-50%' };
const NF_SCENE: Scene = { kf: 'nf-', sel: '.nf-critter', anchorX: '0', extraAnim: 'nf-pulse 800ms ease-out' };

const desktop = DESKTOP.map((c) => critterCSS(DESKTOP_SCENE, c));
const mobile = MOBILE.map((c) => critterCSS(MOBILE_SCENE, c));
const nf = NF_CRITTERS.map((c) => critterCSS(NF_SCENE, c));
const desktopTracks = desktop.map((d) => d.trackRule).filter(Boolean);

const css =
    `/* GENERATED by scripts/gen-logo-keyframes.ts — DO NOT EDIT BY HAND.\n` +
    `   Every critter (header logo + 404 page) moves by the SAME physics: the element carries a vertical\n` +
    `   gravity parabola (ONE exact cubic-bezier — constant acceleration ⇒ quadratic easing) + a separate\n` +
    `   constant-rate (linear) spin; a wrapping track (desktop logo only) carries the horizontal drift.\n` +
    `   Positions/sizes + the 404 colour pulse stay in styles.css.  Regenerate after editing the params here. */\n\n` +
    `/* desktop logo fan — img = vertical parabola + spin; track = horizontal drift */\n` +
    desktop.map((d) => d.imgRule).join('\n') + '\n' +
    desktopTracks.join('\n') + '\n\n' +
    desktop.map((d) => d.keyframes).join('\n') + '\n\n' +
    `@media (max-width: 560px) {\n` +
    mobile.map((d) => '    ' + d.imgRule).join('\n') + '\n}\n\n' +
    mobile.map((d) => d.keyframes).join('\n') + '\n\n' +
    `/* 404-page critters — rise-overshoot-fall + constant spin (SVG groups; no drift) + colour pulse */\n` +
    nf.map((d) => d.imgRule).join('\n') + '\n\n' +
    nf.map((d) => d.keyframes).join('\n') + '\n\n' +
    `/* reduced motion: emitted last so it wins over the animation rules above */\n` +
    `@media (prefers-reduced-motion: reduce) {\n` +
    `    .logo .critter, .logo .critter-track { animation: none; }\n` +
    `    .nf-critter { animation: none; filter: none; }\n` +
    `}\n`;

writeFileSync('web/src/logo-keyframes.generated.css', css);

// Physics + easing summary (the record).
for (const [label, list] of [['desktop', DESKTOP], ['mobile', MOBILE], ['nf-404', NF_CRITTERS]] as const) {
    for (const c of list) {
        const { a, b } = parabola(c);
        const apexT = -b / (2 * a);   // parabola vertex (apex time); may be <0 for a monotonic mobile fall
        const apexY = a * apexT * apexT + b * apexT + c.y0;
        console.log(
            `${label} critter-${c.key}: g=${r(2 * a, 2)} vy0=${r(b, 2)} apexT=${r(apexT, 3)} ` +
                `apexY=${r(apexY, 2)}px rest=${c.restAngle}° ease=${verticalEase(c)}`,
        );
    }
}
console.log('Wrote web/src/logo-keyframes.generated.css');
