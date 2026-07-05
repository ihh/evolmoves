/**
 * spookyCauldron.ts
 *
 * Generates a black-and-white (or recolorable) silhouette scene:
 *   a procedurally-grown gnarled tree behind a cauldron, flanked by a witch
 *   and a wizard, with caller-supplied "critters" raining into the pot.
 *
 * The whole scene is authored in a fixed 820 x 620 coordinate space and
 * returned as a single self-contained <svg> string. Nothing here touches the
 * DOM, so it works in the browser, in Node, or at build time.
 */

// ----------------------------------------------------------------------------
// Public types
// ----------------------------------------------------------------------------

export interface ScenePalette {
  /** Main silhouette colour for everything not overridden below. Default '#111'. */
  ink?: string;
  /** Background fill. Pass null / 'transparent' / 'none' to omit the backdrop. Default '#fff'. */
  paper?: string | null;
  /** Colour of the small light cut-outs (eyes, wing-spots, hat stars). Default '#fff'. */
  detail?: string;
  /** Per-part overrides (all default to `ink`). */
  tree?: string;
  witch?: string;
  wizard?: string;
  cauldron?: string;
  ground?: string;
  moon?: string;
  /** Colour of the cauldron's mouth. Defaults to `paper` (or `detail` if paper is transparent). */
  opening?: string;
}

export interface CritterSpec {
  /**
   * Inner SVG markup for one critter (paths, shapes — no <svg> wrapper).
   * Author it centred on (0,0) at roughly +/-20 units; it is translated,
   * rotated and scaled into a slot above the cauldron.
   *
   * Markup that uses fill="currentColor" (or no fill at all) is recoloured by
   * `color`; markup with explicit fills keeps them.
   */
  svg: string;
  /** Fill / currentColor for this critter. Defaults to the scene ink colour. */
  color?: string;
  /** Uniform scale. Default 1. */
  scale?: number;
  /** Absolute rotation in degrees. If omitted, the critter is fanned along the arc. */
  rotate?: number;
  /** Nudge from the auto-computed slot. */
  dx?: number;
  dy?: number;
}

export type Critter = string | CritterSpec;

export interface SpookySceneOptions {
  /** Any number or string; identical seeds reproduce the identical tree + arrangement. Default 1. */
  seed?: number | string;
  /** Critters to drop above the cauldron. Omit for a default toad/butterfly/worm mix. */
  critters?: Critter[];
  /** Colour overrides; omit for pure black-and-white. */
  palette?: ScenePalette;
  /** Draw the moon. Default true. */
  moon?: boolean;
  /** Optional width/height attributes; otherwise the SVG scales to its container via viewBox. */
  width?: number | string;
  height?: number | string;
}

// ----------------------------------------------------------------------------
// Geometry constants (the scene is authored in this space)
// ----------------------------------------------------------------------------

const VIEW_W = 820;
const VIEW_H = 620;

// ----------------------------------------------------------------------------
// Seeded PRNG (mulberry32 + a tiny string hash), so seeds are portable.
// ----------------------------------------------------------------------------

function hashString(str: string): number {
  let h = 1779033703 ^ str.length;
  for (let i = 0; i < str.length; i++) {
    h = Math.imul(h ^ str.charCodeAt(i), 3432918353);
    h = (h << 13) | (h >>> 19);
  }
  return h >>> 0;
}

function makeRng(seed: number | string) {
  let s = (typeof seed === "number" ? seed >>> 0 : hashString(seed)) || 1;
  const next = () => {
    s |= 0;
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return {
    next,
    range: (a: number, b: number) => a + (b - a) * next(),
    pick: <T,>(arr: T[]) => arr[Math.floor(next() * arr.length)],
  };
}

type Rng = ReturnType<typeof makeRng>;

// compact number formatting for path data
const f = (x: number) => String(Math.round(x * 10) / 10);

// ----------------------------------------------------------------------------
// Procedural tree
// ----------------------------------------------------------------------------

interface TreeParams {
  base: [number, number];
  trunkAngle: number;
  trunkLen: number;
  trunkW: number;
  depth: number;
  spread: number;
  decayLen: number;
  decayW: number;
  canopyY: number;
  drift: number;
}

const DEFAULT_TREE: TreeParams = {
  base: [342, 566],
  trunkAngle: -84,
  trunkLen: 70,
  trunkW: 40,
  depth: 13,
  spread: 38,
  decayLen: 0.82,
  decayW: 0.7,
  canopyY: 330,
  drift: 0,
};

/** One grown branch segment: a quadratic bezier (start → control → end) of a given width, plus the
 *  index of its parent segment (−1 for the trunk root) and the remaining growth depth `d`.  The start
 *  `(x1,y1)` is the ATTACHMENT POINT to the parent — the natural pivot for a wind-sway rotation. */
export interface TreeSegment {
  x1: number; y1: number; cx: number; cy: number; x2: number; y2: number; w: number;
  parent: number; depth: number;
}

/**
 * Grow the procedural tree and return its segment geometry (the render-independent part of
 * {@link treeMarkup}, factored out so the swaying-branch logo can pull individual limbs out as
 * separately-animated nodes).  The RNG call order is identical to the pre-refactor `treeMarkup`, so a
 * given seed reproduces the identical tree — the 404 scene is byte-for-byte unchanged.
 */
export function buildTreeSegments(rng: Rng, params: TreeParams = DEFAULT_TREE): { base: [number, number]; segs: TreeSegment[] } {
  const p = params;
  const segs: TreeSegment[] = [];

  const grow = (x: number, y: number, ang: number, length: number, width: number, d: number, parent: number) => {
    if (d <= 0 || width < 0.6) return;
    const rad = (ang * Math.PI) / 180;
    const rising = y > p.canopyY; // still climbing to the canopy, keep one clean trunk
    const curl = rising ? rng.range(-0.22, 0.22) : rng.range(-0.4, 0.4);
    const mx = x + Math.cos(rad) * length * 0.5;
    const my = y + Math.sin(rad) * length * 0.5;
    const cx = mx + Math.cos(rad + Math.PI / 2) * length * curl;
    const cy = my + Math.sin(rad + Math.PI / 2) * length * curl;
    const ex = x + Math.cos(rad) * length;
    const ey = y + Math.sin(rad) * length;
    const idx = segs.length;
    segs.push({ x1: x, y1: y, cx, cy, x2: ex, y2: ey, w: width, parent, depth: d });

    if (rising) {
      grow(ex, ey, ang + rng.range(-10, 10), length * 0.96, width * 0.9, d - 1, idx);
    } else {
      const n = d > 4 ? rng.pick([2, 3]) : rng.pick([1, 2]);
      for (let i = 0; i < n; i++) {
        const frac = n > 1 ? i / (n - 1) - 0.5 : 0;
        const da = frac * p.spread * 2 + rng.range(-18, 18) + p.drift;
        grow(
          ex,
          ey,
          ang + da,
          length * p.decayLen * rng.range(0.8, 1.06),
          width * p.decayW * rng.range(0.78, 1.0),
          d - 1,
          idx
        );
      }
    }
  };

  grow(p.base[0], p.base[1], p.trunkAngle, p.trunkLen, p.trunkW, p.depth, -1);
  return { base: p.base, segs };
}

/** Render one segment as an SVG quadratic-bezier `<path>` (the shared branch look). */
export function segmentPath(s: TreeSegment, color: string): string {
  return `<path d="M ${f(s.x1)} ${f(s.y1)} Q ${f(s.cx)} ${f(s.cy)} ${f(s.x2)} ${f(s.y2)}" ` +
    `stroke="${color}" stroke-width="${f(s.w)}" fill="none" stroke-linecap="round"/>`;
}

function treeMarkup(rng: Rng, color: string, params: TreeParams = DEFAULT_TREE): string {
  const { base, segs } = buildTreeSegments(rng, params);
  const [bx, by] = base;
  const roots =
    `<path d="M ${bx - 26} ${by + 6} Q ${bx - 8} ${by - 14} ${bx} ${by - 30} ` +
    `Q ${bx + 8} ${by - 14} ${bx + 30} ${by + 8}" stroke="${color}" stroke-width="30" ` +
    `fill="none" stroke-linecap="round"/>`;

  const branches = segs.map((s) => segmentPath(s, color)).join("");

  return `<g>${roots}${branches}</g>`;
}

// ----------------------------------------------------------------------------
// Fixed silhouette pieces
// ----------------------------------------------------------------------------

function starPoints(cx: number, cy: number, r: number): string {
  const pts: string[] = [];
  for (let i = 0; i < 10; i++) {
    const ang = -Math.PI / 2 + (i * Math.PI) / 5;
    const rad = i % 2 === 0 ? r : r * 0.42;
    pts.push(`${f(cx + Math.cos(ang) * rad)},${f(cy + Math.sin(ang) * rad)}`);
  }
  return pts.join(" ");
}
const star = (cx: number, cy: number, r: number, fill: string) =>
  `<polygon points="${starPoints(cx, cy, r)}" fill="${fill}"/>`;

/** The current lunar phase as a fraction in [0,1): 0 = new moon, 0.25 = first quarter, 0.5 = full,
 *  0.75 = last quarter — from a known new-moon epoch (2000-01-06 18:14 UTC) + the mean synodic month.
 *  Accurate to ~a few hours, which is plenty for a decorative logo. */
export function moonPhaseFromDate(date: Date = new Date()): number {
  const KNOWN_NEW_MOON = Date.UTC(2000, 0, 6, 18, 14);
  const SYNODIC = 29.53058867 * 86400000;   // mean synodic month, ms
  return ((((date.getTime() - KNOWN_NEW_MOON) % SYNODIC) + SYNODIC) % SYNODIC) / SYNODIC;
}

/** SVG path for the LIT part of a moon at `phase` (0=new … 0.5=full … →1=new): the lit-limb semicircle
 *  (right when waxing, left when waning) closed by the terminator semi-ellipse (horizontal radius
 *  r·|cos 2π·phase|, so a straight line at the quarters and a full circle at new/full). */
function moonPhasePath(cx: number, cy: number, r: number, phase: number): string {
  const cos = Math.cos(phase * 2 * Math.PI);
  const rx = Math.abs(r * cos);
  const gibbous = cos < 0;         // > half lit
  const waxing = phase < 0.5;      // lit on the right
  const limbSweep = waxing ? 1 : 0;
  const termSweep = gibbous ? (waxing ? 1 : 0) : (waxing ? 0 : 1);
  return `M${f(cx)},${f(cy - r)} A${f(r)},${f(r)} 0 0 ${limbSweep} ${f(cx)},${f(cy + r)} ` +
    `A${f(rx)},${f(r)} 0 0 ${termSweep} ${f(cx)},${f(cy - r)} Z`;
}

function moonMarkup(color: string, cx = 660, cy = 140, r = 58, filled = false, phase?: number): string {
  const craters: Array<[number, number, number]> = [
    [-14, -8, 6],
    [10, 6, 9],
    [-4, 18, 4],
    [18, -14, 3],
  ];
  // The crater offsets/radii were authored for r=58; scale them so the moon looks the SAME at any
  // radius (s=1 ⇒ byte-identical to the original — e.g. the 404 scene, which always uses r=58).
  const s = r / 58;
  if (filled && phase !== undefined) {
    // Phased moon: a faint full disc (the whole moon stays subtly visible) + the illuminated part, with
    // craters clipped to the lit region.  Everything is `color`, so the em-moon-glow saturation pulse
    // (a filter on the wrapping .em-moon group) applies unchanged.
    const lit = moonPhasePath(cx, cy, r, phase);
    const clipId = `moonclip-${Math.round(cx)}-${Math.round(cy)}`;
    const litCraters = craters
      .map(([dx, dy, rr]) => `<circle cx="${f(cx + dx * s)}" cy="${f(cy + dy * s)}" r="${f(rr * s)}" fill="rgba(0,0,0,0.22)"/>`)
      .join("");
    return (
      `<circle cx="${f(cx)}" cy="${f(cy)}" r="${f(r)}" fill="${color}" opacity="0.16"/>` +
      `<clipPath id="${clipId}"><path d="${lit}"/></clipPath>` +
      `<path d="${lit}" fill="${color}"/>` +
      `<g clip-path="url(#${clipId})">${litCraters}</g>`
    );
  }
  if (filled) {
    // Solid disc with darker crater spots — the evolmoves logo (its fill takes the em-moon-glow pulse).
    return (
      `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${color}"/>` +
      craters
        .map(([dx, dy, rr]) => `<circle cx="${f(cx + dx * s)}" cy="${f(cy + dy * s)}" r="${f(rr * s)}" fill="rgba(0,0,0,0.22)"/>`)
        .join("")
    );
  }
  return (
    `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="${color}" stroke-width="3"/>` +
    craters
      .map(([dx, dy, rr]) => `<circle cx="${f(cx + dx * s)}" cy="${f(cy + dy * s)}" r="${f(rr * s)}" fill="none" stroke="${color}" stroke-width="2"/>`)
      .join("")
  );
}

const groundMarkup = (color: string) =>
  `<path d="M 0,620 L 0,548 C 130,532 250,556 370,548 C 500,540 610,560 720,544 ` +
  `C 760,540 800,552 820,548 L 820,620 Z" fill="${color}"/>`;

function cauldronMarkup(body: string, opening: string): string {
  const legs = [344, 410, 476]
    .map((lx) => `<path d="M ${lx - 9},548 L ${lx + 9},548 L ${lx + 6},568 L ${lx - 6},568 Z" fill="${body}"/>`)
    .join("");
  const bubbles = [
    [388, 442, 7],
    [414, 436, 5],
    [400, 446, 4],
  ]
    .map(([bx, by, br]) => `<circle cx="${bx}" cy="${by}" r="${br}" fill="${body}"/>`)
    .join("");
  return (
    `<path d="M 316,458 C 298,490 306,524 332,542 C 360,560 460,560 488,542 C 514,524 522,490 504,458 Z" fill="${body}"/>` +
    legs +
    `<ellipse cx="410" cy="456" rx="100" ry="21" fill="${body}"/>` +
    `<ellipse cx="410" cy="452" rx="82" ry="13" fill="${opening}"/>` +
    `<path d="M 336,452 C 360,462 460,462 484,452" stroke="${body}" stroke-width="2" fill="none"/>` +
    bubbles
  );
}

function witchMarkup(color: string): string {
  return (
    `<g stroke-linejoin="round">` +
    // gown (shoulders raised to meet the head)
    `<path d="M 252,564 C 246,500 256,430 270,398 C 282,372 328,372 342,402 C 356,432 360,500 356,564 ` +
    `C 334,556 320,558 304,560 C 288,562 272,558 252,564 Z" fill="${color}"/>` +
    // neck
    `<path d="M 299,358 L 319,358 L 321,390 L 297,390 Z" fill="${color}"/>` +
    // arm reaching toward the cauldron
    `<path d="M 332,406 C 352,410 368,424 378,438 C 372,446 360,444 354,436 C 346,426 336,418 324,414 Z" fill="${color}"/>` +
    // head with hooked nose (profile right)
    `<path d="M 292,352 C 284,340 292,324 308,324 C 322,324 330,334 328,346 L 351,357 L 341,363 L 331,361 ` +
    `C 331,373 306,377 298,367 C 292,362 290,358 292,352 Z" fill="${color}"/>` +
    // brim + leaning cone
    `<path d="M 274,338 C 298,327 322,327 348,336 C 324,349 298,349 274,338 Z" fill="${color}"/>` +
    `<path d="M 288,336 L 308,296 C 312,286 322,282 334,292 C 326,298 320,308 316,318 L 322,336 Z" fill="${color}"/>` +
    `</g>`
  );
}

function wizardMarkup(color: string, detail: string): string {
  return (
    `<g stroke-linejoin="round">` +
    // staff
    `<path d="M 588,566 L 584,360" stroke="${color}" stroke-width="6" fill="none" stroke-linecap="round"/>` +
    `<circle cx="584" cy="352" r="10" fill="none" stroke="${color}" stroke-width="4"/>` +
    star(584, 352, 5, detail) +
    // robe + arm reaching left
    `<path d="M 470,564 C 466,500 476,432 492,404 C 508,384 542,384 558,404 C 574,432 584,500 580,564 ` +
    `C 558,556 542,558 526,560 C 510,562 492,558 470,564 Z" fill="${color}"/>` +
    `<path d="M 498,410 C 480,414 464,426 454,440 C 460,448 472,446 478,438 C 486,428 496,420 506,416 Z" fill="${color}"/>` +
    // head (profile left) + flowing beard
    `<path d="M 540,352 C 548,342 542,326 526,326 C 512,326 504,336 506,348 L 488,357 L 507,362 C 508,368 520,372 528,366 Z" fill="${color}"/>` +
    `<path d="M 507,362 C 500,382 496,410 502,440 C 508,452 516,452 520,440 C 526,414 524,384 528,366 C 520,372 512,370 507,362 Z" fill="${color}"/>` +
    // hat + stars
    `<path d="M 500,338 C 522,330 546,330 566,338 C 542,346 522,346 500,338 Z" fill="${color}"/>` +
    `<path d="M 512,336 L 528,286 C 530,276 536,272 544,280 C 548,300 546,318 548,336 Z" fill="${color}"/>` +
    star(532, 312, 4, detail) +
    star(540, 326, 3, detail) +
    `</g>`
  );
}

// ----------------------------------------------------------------------------
// Built-in critters (authored around origin, using currentColor so they recolor)
// ----------------------------------------------------------------------------

export function toadSVG(detail = "#fff"): string {
  return (
    `<ellipse cx="0" cy="0" rx="13" ry="9" fill="currentColor"/>` +
    `<ellipse cx="0" cy="-7" rx="9" ry="6" fill="currentColor"/>` +
    `<path d="M -11,3 C -20,6 -22,14 -16,16 C -18,10 -12,8 -8,7 Z" fill="currentColor"/>` +
    `<path d="M 11,3 C 20,6 22,14 16,16 C 18,10 12,8 8,7 Z" fill="currentColor"/>` +
    `<path d="M -8,7 C -12,12 -12,16 -9,17 C -9,13 -6,11 -4,9 Z" fill="currentColor"/>` +
    `<path d="M 8,7 C 12,12 12,16 9,17 C 9,13 6,11 4,9 Z" fill="currentColor"/>` +
    `<circle cx="-4" cy="-11" r="2.4" fill="currentColor"/><circle cx="4" cy="-11" r="2.4" fill="currentColor"/>` +
    `<circle cx="-4" cy="-11" r="1" fill="${detail}"/><circle cx="4" cy="-11" r="1" fill="${detail}"/>`
  );
}

export function butterflySVG(detail = "#fff"): string {
  return (
    `<path d="M 0,0 C -18,-16 -26,-6 -20,4 C -14,12 -4,8 0,2 Z" fill="currentColor"/>` +
    `<path d="M 0,0 C 18,-16 26,-6 20,4 C 14,12 4,8 0,2 Z" fill="currentColor"/>` +
    `<path d="M 0,2 C -14,4 -18,14 -12,18 C -6,20 -2,10 0,4 Z" fill="currentColor"/>` +
    `<path d="M 0,2 C 14,4 18,14 12,18 C 6,20 2,10 0,4 Z" fill="currentColor"/>` +
    `<circle cx="-14" cy="-4" r="3" fill="${detail}"/><circle cx="14" cy="-4" r="3" fill="${detail}"/>` +
    `<circle cx="-9" cy="12" r="2" fill="${detail}"/><circle cx="9" cy="12" r="2" fill="${detail}"/>` +
    `<ellipse cx="0" cy="1" rx="2.2" ry="9" fill="currentColor"/>` +
    `<path d="M 0,-7 C -3,-13 -6,-15 -8,-15 M 0,-7 C 3,-13 6,-15 8,-15" stroke="currentColor" stroke-width="1.4" fill="none"/>`
  );
}

export function wormSVG(detail = "#fff"): string {
  return (
    `<path d="M -16,-2 C -10,-12 -2,8 6,-2 C 12,-9 16,-2 18,2 C 15,6 12,1 6,6 ` +
    `C -2,14 -10,-6 -16,4 C -19,2 -19,0 -16,-2 Z" fill="currentColor"/>` +
    `<circle cx="17" cy="0" r="1.4" fill="${detail}"/>`
  );
}

/** The default critter mix used when none is supplied. */
export const defaultCritters = (): Critter[] => [
  toadSVG(),
  wormSVG(),
  butterflySVG(),
  wormSVG(),
  butterflySVG(),
  toadSVG(),
];

// ----------------------------------------------------------------------------
// Critter placement: fan them along an arc above the cauldron mouth.
// ----------------------------------------------------------------------------

function placeCritters(critters: Critter[], rng: Rng, ink: string): string {
  const n = critters.length;
  if (n === 0) return "";
  return critters
    .map((c, i) => {
      const spec: CritterSpec = typeof c === "string" ? { svg: c } : c;
      const t = n === 1 ? 0.5 : i / (n - 1);
      const arc = Math.sin(Math.PI * t); // 0 at the ends, 1 in the middle
      const x = 322 + t * 176 + rng.range(-8, 8) + (spec.dx ?? 0);
      const y = 434 - arc * 46 + rng.range(-6, 6) + (spec.dy ?? 0);
      const rot = spec.rotate ?? (t - 0.5) * 34 + rng.range(-8, 8);
      const s = spec.scale ?? 1;
      const color = spec.color ?? ink;
      return (
        `<g transform="translate(${f(x)},${f(y)}) rotate(${f(rot)}) scale(${s})" ` +
        `fill="${color}" color="${color}">${spec.svg}</g>`
      );
    })
    .join("");
}

// ----------------------------------------------------------------------------
// Main entry point
// ----------------------------------------------------------------------------

export function makeSpookyCauldronSVG(options: SpookySceneOptions = {}): string {
  const { seed = 26, critters, palette = {}, moon = true, width, height } = options;

  const ink = palette.ink ?? "#111";
  const paper = palette.paper === undefined ? "#fff" : palette.paper;
  const hasPaper = !!paper && paper !== "transparent" && paper !== "none";
  const detail = palette.detail ?? "#fff";
  const treeColor = palette.tree ?? ink;
  const witchColor = palette.witch ?? ink;
  const wizardColor = palette.wizard ?? ink;
  const cauldronColor = palette.cauldron ?? ink;
  const groundColor = palette.ground ?? ink;
  const moonColor = palette.moon ?? ink;
  const openingColor = palette.opening ?? (hasPaper ? (paper as string) : detail);

  const rng = makeRng(seed);
  const list = critters ?? defaultCritters();

  // Tree is grown first so its RNG draws are independent of critter count,
  // keeping the tree stable when you add or remove critters.
  const tree = treeMarkup(rng, treeColor);
  const crittersMarkup = placeCritters(list, rng, ink);

  const sizeAttrs =
    (width !== undefined ? ` width="${width}"` : "") +
    (height !== undefined ? ` height="${height}"` : "");

  return (
    `<svg viewBox="0 0 ${VIEW_W} ${VIEW_H}" xmlns="http://www.w3.org/2000/svg"${sizeAttrs}>` +
    (hasPaper ? `<rect width="${VIEW_W}" height="${VIEW_H}" fill="${paper}"/>` : "") +
    (moon ? moonMarkup(moonColor) : "") +
    tree +
    groundMarkup(groundColor) +
    cauldronMarkup(cauldronColor, openingColor) +
    witchMarkup(witchColor) +
    wizardMarkup(wizardColor, detail) +
    crittersMarkup +
    `</svg>`
  );
}

// ----------------------------------------------------------------------------
// Swaying-tree scene (evolmoves.org logo)
// ----------------------------------------------------------------------------

export interface SwayingTreeOptions {
  /** FIXED seed — the evolmoves logo is a stable tree, not a fresh one per load. Default 7. */
  seed?: number | string;
  palette?: ScenePalette;
  /** Critters that ride the sway limbs (authored around the origin; each recoloured to its `color`,
   *  default ink).  Placed one per LEFT/MIDDLE/RIGHT region. */
  critters?: Array<{ svg: string; color?: string }>;
  /** How many canopy limbs sway (default 6). */
  swayBranches?: number;
  /** Show the moon (default false — the logo is just the tree). */
  moon?: boolean;
  /** Moon phase 0..1 (0 = new, 0.5 = full).  Omitted ⇒ the real phase for today ({@link moonPhaseFromDate}). */
  moonPhase?: number;
  /** Show the ground line (default false). */
  ground?: boolean;
  /** Fraction of the tree height (from the base up) to trim off + fade out (default 1/3). */
  trimFraction?: number;
  /** Overall opacity of the tree + moon linework (default 1). Lower it (e.g. 0.6) to let the
   *  full-opacity critters read against the branches. */
  treeOpacity?: number;
  /** Random source for the small per-load choice of which branch each critter sits on (2–3 options per
   *  region).  Defaults to the tree's seeded RNG (deterministic per seed). */
  critterRng?: () => number;
  width?: number;
  height?: number;
}

/**
 * The evolmoves.org logo: the same procedural spooky tree at a FIXED seed, but with several canopy
 * limbs lifted out as separate, higher-z `<g>` nodes that rotate a few degrees about their attachment
 * point on load (a wind-sway settle, like the falling critters) — and the first few carry a critter
 * that rides along.  Shares the tree/critter/palette vocabulary of {@link makeSpookyCauldronSVG}; the
 * cauldron/witch/wizard/moon/ground are omitted by default (that's the "brew" scene), and the viewBox
 * is cropped to the tree so the mark is compact.
 *
 * The pivot trick: each limb is drawn RELATIVE to its attachment point inside an outer
 * `<g transform="translate(A)">`, so the inner `.em-branch` group's local origin sits at the
 * attachment — CSS `rotate()` on it then swings the limb about that point (the `.nf-critter` idiom).
 */
export function makeSwayingTreeScene(options: SwayingTreeOptions = {}): string {
  const { seed = 7, palette = {}, critters = [], swayBranches = 10, moon = false, moonPhase, ground = false, trimFraction = 1 / 3, treeOpacity = 1, width, height } = options;
  const ink = palette.ink ?? "#111";
  const paper = palette.paper === undefined ? "#fff" : palette.paper;
  const hasPaper = !!paper && paper !== "transparent" && paper !== "none";
  const moonColor = palette.moon ?? ink;
  const groundColor = palette.ground ?? ink;
  const uid = String(seed).replace(/[^a-zA-Z0-9]/g, "") || "s";

  const rng = makeRng(seed);
  // A shallower tree than the 404 (fewer, cleaner branches) — the per-segment gradient strokes are the
  // expensive part on Safari, so keep the element count down. (Does NOT touch DEFAULT_TREE / the 404.)
  const { segs } = buildTreeSegments(rng, { ...DEFAULT_TREE, depth: 10 });
  const critterRng = options.critterRng ?? (() => rng.range(0, 1));

  const children: number[][] = segs.map(() => []);
  segs.forEach((s, i) => { if (s.parent >= 0) children[s.parent].push(i); });
  const subtreeOf = (root: number): number[] => {
    const out: number[] = [];
    const stack = [root];
    while (stack.length) { const i = stack.pop()!; out.push(i); for (const c of children[i]) stack.push(c); }
    return out;
  };

  // Critter spot: well out toward the tip of the limb (further than the join), on a real segment end.
  const critterSpot = (root: number): { x: number; y: number } => {
    const A = segs[root];
    const ends = subtreeOf(root)
      .map((j) => ({ x: segs[j].x2, y: segs[j].y2, d: Math.hypot(segs[j].x2 - A.x1, segs[j].y2 - A.y1) }))
      .sort((a, b) => a.d - b.d);
    return ends[Math.min(ends.length - 1, Math.floor(ends.length * 0.7))];
  };

  // Candidate limbs: attachment up in the canopy, moderate width; each with its tip-ward critter spot.
  const cand = segs
    .map((s, i) => ({ i, s }))
    .filter(({ s }) => s.y1 < DEFAULT_TREE.canopyY && s.w >= 3 && s.w <= 14)
    .map(({ i, s }) => ({ i, w: s.w, spot: critterSpot(i) }));

  const used = new Set<number>();
  const overlaps = (i: number) => subtreeOf(i).some((j) => used.has(j));
  const reserve = (i: number) => subtreeOf(i).forEach((j) => used.add(j));

  // Three critter limbs spread LEFT / MIDDLE / RIGHT — a small random pick among the sturdiest limbs in
  // each horizontal third. Because the branches are fractally crinkly, region alone doesn't stop two
  // spots ending up on top of each other, so also REJECT a pick whose spot is within `minCritterDist`
  // of an already-placed critter and retry among the region's candidates; if the whole region is
  // crowded, fall back to whichever candidate sits furthest from the others.
  const xsAll = cand.map((c) => c.spot.x);
  const xMin = cand.length ? Math.min(...xsAll) : 0;
  const xMax = cand.length ? Math.max(...xsAll) : 1;
  const third = (xMax - xMin) / 3 || 1;
  const regionOf = (x: number) => (x < xMin + third ? 0 : x < xMin + 2 * third ? 1 : 2);
  const minCritterDist = 71;   // critters are ~92u across at scale 2.33 — keep their centres apart
  const critterLimbs: number[] = [];
  const placedSpots: Array<{ x: number; y: number }> = [];
  const minGap = (sp: { x: number; y: number }) =>
    placedSpots.length ? Math.min(...placedSpots.map((p) => Math.hypot(sp.x - p.x, sp.y - p.y))) : Infinity;
  for (const region of [0, 1, 2]) {
    if (critterLimbs.length >= critters.length) break;
    const pool = cand.filter((c) => regionOf(c.spot.x) === region && !overlaps(c.i)).sort((a, b) => b.w - a.w);
    if (!pool.length) continue;
    // Randomise the sturdiest few for variety; take the first that clears the separation guard, else
    // (crowded region) the best-separated candidate anywhere in the region.
    const top = pool.slice(0, 5);
    for (let i = top.length - 1; i > 0; i--) { const j = Math.floor(critterRng() * (i + 1)); [top[i], top[j]] = [top[j], top[i]]; }
    const choice = top.find((c) => minGap(c.spot) >= minCritterDist)
      ?? pool.reduce((best, c) => (minGap(c.spot) > minGap(best.spot) ? c : best), pool[0]);
    critterLimbs.push(choice.i);
    placedSpots.push(choice.spot);
    reserve(choice.i);
  }

  // Fill the rest of the sway set with sturdy, non-overlapping limbs (they sway but carry no critter).
  const swayLimbs = [...critterLimbs];
  for (const c of [...cand].sort((a, b) => b.w - a.w)) {
    if (swayLimbs.length >= swayBranches) break;
    if (overlaps(c.i)) continue;
    swayLimbs.push(c.i);
    reserve(c.i);
  }

  const animated = new Set<number>();
  swayLimbs.forEach((r) => subtreeOf(r).forEach((j) => animated.add(j)));
  const spotOf = new Map<number, { x: number; y: number }>(critterLimbs.map((i) => [i, critterSpot(i)]));

  // Bounding box of the tree (+ critter spots).
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const s of segs) {
    const hw = s.w / 2;
    for (const [px, py] of [[s.x1, s.y1], [s.cx, s.cy], [s.x2, s.y2]] as Array<[number, number]>) {
      minX = Math.min(minX, px - hw); minY = Math.min(minY, py - hw);
      maxX = Math.max(maxX, px + hw); maxY = Math.max(maxY, py + hw);
    }
  }
  for (const sp of spotOf.values()) { const r = 51; minX = Math.min(minX, sp.x - r); minY = Math.min(minY, sp.y - r); maxX = Math.max(maxX, sp.x + r); maxY = Math.max(maxY, sp.y + r); }

  // Trim the bottom `trimFraction` of the tree and fade the cut out with a gradient (like the cauldron).
  // Computed from the TREE bbox, before the moon grows it.
  const treeH = maxY - minY;
  const cutY = maxY - trimFraction * treeH;                        // new visible bottom
  const fadeLen = Math.min(0.16 * treeH, Math.max(1, cutY - DEFAULT_TREE.canopyY));  // fade the trunk, not the canopy
  const fadeTop = cutY - fadeLen;

  // Moon low in the upper-right canopy, BEHIND the branches (partially obscured). Placed to sit WITHIN
  // the tree bbox so it doesn't grow the logo's height.
  let moonSvg = "";
  if (moon) {
    const mr = 0.15 * (maxX - minX);
    // Centre just past the tree's right edge so only ~1/3 of the moon overlaps the canopy; the rest
    // sits in open space to the right. Grow the bbox RIGHT only (width) — the height is unchanged.
    const mcx = maxX + 0.15 * mr, mcy = minY + 1.5 * mr;
    // Phased moon: the caller's `moonPhase`, else today's real phase.  (evolmoves logo)
    moonSvg = moonMarkup(moonColor, mcx, mcy, mr, true, moonPhase ?? moonPhaseFromDate());
    maxX = Math.max(maxX, mcx + mr);
  }

  const pad = 16;
  const vbX = minX - pad, vbY = minY - pad, vbW = maxX - minX + 2 * pad, vbH = cutY - vbY;
  const vb = `${f(vbX)} ${f(vbY)} ${f(vbW)} ${f(vbH)}`;

  // A mask: opaque over the canopy (generous margins so the sway never clips), gradient-fading the
  // lower trunk to nothing at the cut. Unique IDs per seed so several logos can coexist on one page.
  const mx = minX - 240, mw = maxX - minX + 480, mTop = minY - 240;
  const fade =
    `<defs>` +
    `<linearGradient id="em-grad-${uid}" x1="0" y1="${f(fadeTop)}" x2="0" y2="${f(cutY)}" gradientUnits="userSpaceOnUse">` +
    `<stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#000"/></linearGradient>` +
    `<mask id="em-fade-${uid}" maskUnits="userSpaceOnUse" x="${f(mx)}" y="${f(mTop)}" width="${f(mw)}" height="${f(cutY - mTop)}">` +
    `<rect x="${f(mx)}" y="${f(mTop)}" width="${f(mw)}" height="${f(fadeTop - mTop)}" fill="#fff"/>` +
    `<rect x="${f(mx)}" y="${f(fadeTop)}" width="${f(mw)}" height="${f(fadeLen)}" fill="url(#em-grad-${uid})"/>` +
    `</mask></defs>`;

  // Colour: a fade value ACCUMULATES along each root→tip path (a segment starts at its parent's end
  // value), and each segment is drawn as a GRADIENT stroke start→end. So the grey is EXACTLY continuous
  // across every hinge — a limb's base equals the branch it grows from. Non-critter segments add fade
  // FAST (light twigs); the critter lineage (each critter's subtree + its ancestry to the trunk) adds
  // fade SLOW (stays dark). The two only diverge AFTER a hinge, never at it. Trunk black; full opacity.
  const twig = [150, 150, 152];
  const darkSegs = new Set<number>();
  for (const r of critterLimbs) {
    for (const j of subtreeOf(r)) darkSegs.add(j);
    for (let cur = segs[r].parent; cur >= 0; cur = segs[cur].parent) darkSegs.add(cur);
  }
  const CRIT_RATE = 0.035, NONCRIT_RATE = 0.11;
  const fadeStart: number[] = new Array(segs.length).fill(0);
  const fadeEnd: number[] = new Array(segs.length).fill(0);
  for (let i = 0; i < segs.length; i++) {
    const p = segs[i].parent;                          // segs are DFS-ordered ⇒ parent before child
    fadeStart[i] = p >= 0 ? fadeEnd[p] : 0;
    fadeEnd[i] = fadeStart[i] + (darkSegs.has(i) ? CRIT_RATE : NONCRIT_RATE);
  }
  const colorOf = (v: number): string => {
    const k = Math.min(1, Math.max(0, v));
    // 30% less black: mix 30% white into the black→twig ramp so even the trunk is a dark grey, not pure
    // black (the whole tree reads lighter).
    const ch = (c: number) => { const base = c * k; return Math.round(base + (255 - base) * 0.3); };
    return `rgb(${ch(twig[0])},${ch(twig[1])},${ch(twig[2])})`;
  };
  const gradDefs: string[] = [];
  const gradPath = (i: number, ox: number, oy: number): string => {
    const s = segs[i];
    const d = `M ${f(s.x1 - ox)} ${f(s.y1 - oy)} Q ${f(s.cx - ox)} ${f(s.cy - oy)} ${f(s.x2 - ox)} ${f(s.y2 - oy)}`;
    const withStroke = (stroke: string) => `<path d="${d}" stroke="${stroke}" stroke-width="${f(s.w)}" fill="none" stroke-linecap="round"/>`;
    if (fadeStart[i] >= 0.999) return withStroke(colorOf(1));   // fully faded ⇒ solid light twig (no gradient needed)
    const id = `g${uid}_${i}`;                                  // one gradient per still-fading segment
    gradDefs.push(
      `<linearGradient id="${id}" gradientUnits="userSpaceOnUse" x1="${f(s.x1 - ox)}" y1="${f(s.y1 - oy)}" x2="${f(s.x2 - ox)}" y2="${f(s.y2 - oy)}">` +
      `<stop offset="0" stop-color="${colorOf(fadeStart[i])}"/><stop offset="1" stop-color="${colorOf(fadeEnd[i])}"/></linearGradient>`);
    return withStroke(`url(#${id})`);
  };
  const baseBranches = segs.map((_s, i) => (animated.has(i) ? "" : gradPath(i, 0, 0))).join("");

  // Four random limbs sway (from the whole sway set, so some critter limbs and some bare branches
  // move); the rest are still. `critterRng` (Math.random in production) ⇒ a fresh random four each load.
  const breezePool = [...swayLimbs];
  for (let i = breezePool.length - 1; i > 0; i--) { const j = Math.floor(critterRng() * (i + 1)); [breezePool[i], breezePool[j]] = [breezePool[j], breezePool[i]]; }
  const breezeSet = new Set(breezePool.slice(0, 7));

  const limbInfo = swayLimbs.map((root) => ({
    root, ax: segs[root].x1, ay: segs[root].y1,
    breeze: breezeSet.has(root),
    amp: (3 + critterRng() * 3) * (critterRng() < 0.5 ? -1 : 1),   // 3–6°, random direction
    delay: Math.round(critterRng() * 300),                         // stagger so the two limbs read out of sync
  }));
  const swayAttrs = (li: typeof limbInfo[number]) => li.breeze
    ? `class="em-branch em-breeze" style="--em-amp:${f(li.amp)}deg;--em-bdelay:${li.delay}ms"`
    : `class="em-branch"`;

  // Non-critter limbs first (lower z, faded), critter-bearing limbs last (on top, full ink).
  const branchLayer = [...limbInfo]
    .sort((a, b) => (critterLimbs.includes(a.root) ? 1 : 0) - (critterLimbs.includes(b.root) ? 1 : 0))
    .map((li) => {
      const { root, ax, ay } = li;
      const limb = subtreeOf(root).map((j) => gradPath(j, ax, ay)).join("");
      return `<g transform="translate(${f(ax)},${f(ay)})"><g ${swayAttrs(li)}>${limb}</g></g>`;
    }).join("");

  // Critters on their own layer ABOVE all branches — each in a matching breeze wrapper so it rides its
  // limb exactly while sitting in front of everything.
  const critterLayer = limbInfo.map((li) => {
    const { root, ax, ay } = li;
    const ci = critterLimbs.indexOf(root);
    if (ci < 0) return "";
    const c = critters[ci], sp = spotOf.get(root);
    if (!c || !sp) return "";
    // Nested so each CSS transform lives on its own element: the breeze wrapper rotates; the inner SVG
    // transforms position + base-scale the critter.  (em-critter carries only the colour pulse.)
    const col = c.color ?? ink;
    return `<g transform="translate(${f(ax)},${f(ay)})">` +
      `<g ${swayAttrs(li)}>` +
      `<g transform="translate(${f(sp.x - ax)},${f(sp.y - ay)})">` +
      `<g class="em-critter" style="--em-delay:${ci * 90}ms">` +
      `<g transform="scale(2.33)" fill="${col}" color="${col}">${c.svg}</g>` +
      `</g></g></g></g>`;
  }).join("");

  const sizeAttrs =
    (width !== undefined ? ` width="${width}"` : "") +
    (height !== undefined ? ` height="${height}"` : "");

  return (
    `<svg viewBox="${vb}" xmlns="http://www.w3.org/2000/svg"${sizeAttrs}>` +
    fade +
    `<defs>${gradDefs.join("")}</defs>` +
    (hasPaper ? `<rect x="${f(vbX)}" y="${f(vbY)}" width="${f(vbW)}" height="${f(vbH)}" fill="${paper}"/>` : "") +
    (moonSvg ? `<g class="em-moon">${moonSvg}</g>` : "") +
    `<g mask="url(#em-fade-${uid})"${treeOpacity !== 1 ? ` opacity="${f(treeOpacity)}"` : ""}>` +
    `<g>${baseBranches}</g>` +
    (ground ? groundMarkup(groundColor) : "") +
    branchLayer +
    `</g>` +
    critterLayer +
    `</svg>`
  );
}

export default makeSpookyCauldronSVG;
