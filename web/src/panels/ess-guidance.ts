/**
 * ess-guidance.ts — the pure "per-class ESS-per-second → plain-language guidance" derivation
 * (sampler-intent-redesign §2 layer 4 / increment 4, "Per-class ESS guidance").
 *
 * The kernel already tracks structure-ESS per move class (alignment / topology trace ESS) plus scalar
 * ESS for branch-lengths + parameters, and wall-clock per move type.  The worker combines them into a
 * per-class `{ ess, wallSeconds }` at the end of each epoch (see `RunSummary.classEss`); THIS module turns
 * that raw pair into an ESS-per-second rate table and a one-line "a class is starving — shift effort toward
 * it" suggestion that names the concrete `--class-weight-*` lever the Goals tier exposes.
 *
 * Everything here is pure + browser/node-safe (plain-number inputs, no History / DOM), so the
 * "which class lags + which lever to suggest" logic — the testable core — is unit-tested directly
 * (`web/src/__tests__/ess-guidance.test.ts`).
 */
import type { MoveClass } from '../../../ts/moves/move-descriptor';
import { CLASS_EFFORT_STRIP } from './model-helpers';

/** How much slower (in ESS/s) than the MEDIAN of the other classes a class must be before we flag it as
 *  lagging.  2 = "at least twice as slow as the typical class" — materially below, not just noise. */
export const LAG_RATIO = 2;

/** One move-class's mixing efficiency: its structure/scalar ESS over the wall-clock spent in its moves. */
export interface ClassEssRate {
    cls: MoveClass;
    /** Human label (from the class-effort strip, else the raw class name). */
    label: string;
    /** structure-trace ESS (alignment / topology) or scalar ESS (branch-length / param) for this class. */
    ess: number;
    /** total wall-clock (seconds) spent in this class's moves this run. */
    wallSeconds: number;
    /** ess / wallSeconds — effective samples per second (0 when wall-clock is 0 / non-finite). */
    essPerSec: number;
    /** the bound `--class-weight-*` option key the Goals tier exposes for this class (null if none). */
    leverKey: string | null;
    /** the class-effort lever's display label (null if the class has no lever). */
    leverLabel: string | null;
}

/** The dashboard-facing guidance: the rate table (worst→best) plus, when one class is materially behind,
 *  the plain-language nudge + the lever to raise. */
export interface EssGuidance {
    /** every class with a finite, positive ESS/s, sorted ASCENDING by essPerSec (the laggard first). */
    rates: ClassEssRate[];
    /** the materially-slow class, or null when the classes are reasonably balanced / too few to compare. */
    lagging: ClassEssRate | null;
    /** the plain-language guidance line (null when nothing is starving). */
    message: string | null;
}

const LABEL_OF = new Map<MoveClass, { label: string; key: string }>(
    CLASS_EFFORT_STRIP.map((l) => [l.cls, { label: l.label, key: l.key }]),
);

/**
 * Build the per-class ESS/s rate table from the raw `{ ess, wallSeconds }` maps the worker ships.
 * A class appears only when BOTH its ESS and its wall-clock are present + finite (a class with no moves
 * this run, or a frozen structure with no finite ESS, contributes no rate).  `essPerSec` is 0 when the
 * wall-clock is 0 (unmeasurable), which keeps it out of the lag comparison.
 */
export function buildClassEssRates(
    ess: Partial<Record<MoveClass, number>>,
    wallSeconds: Partial<Record<MoveClass, number>>,
): ClassEssRate[] {
    const rates: ClassEssRate[] = [];
    const classes = new Set<MoveClass>([
        ...(Object.keys(ess) as MoveClass[]),
        ...(Object.keys(wallSeconds) as MoveClass[]),
    ]);
    for (const cls of classes) {
        const e = ess[cls];
        const w = wallSeconds[cls];
        if (e === undefined || !Number.isFinite(e) || w === undefined || !Number.isFinite(w)) continue;
        const lever = LABEL_OF.get(cls);
        rates.push({
            cls,
            label: lever?.label ?? String(cls),
            ess: e,
            wallSeconds: w,
            essPerSec: w > 0 ? e / w : 0,
            leverKey: lever?.key ?? null,
            leverLabel: lever?.label ?? null,
        });
    }
    // slowest first — the laggard leads the table + is the one the guidance names.
    rates.sort((a, b) => a.essPerSec - b.essPerSec);
    return rates;
}

/** Median of a numeric list (0 for empty). */
function median(xs: number[]): number {
    if (xs.length === 0) return 0;
    const s = [...xs].sort((a, b) => a - b);
    const mid = s.length >> 1;
    return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

/**
 * Derive the plain-language "a class is starving" guidance from the rate table.  A class is flagged as
 * lagging when it has a measurable positive ESS/s that is at least {@link LAG_RATIO}× below the MEDIAN of
 * the OTHER measurable classes — i.e. it is materially the slowest to mix, not merely a hair behind.  The
 * suggestion names the class + points at its `--class-weight-*` effort lever (the one the Goals tier
 * exposes), matching the proposal's "one-click rebalance toward the starving class".
 */
export function deriveEssGuidance(rates: ClassEssRate[]): EssGuidance {
    // Only classes with a real, positive ESS/s can be compared (0 = unmeasurable this run).
    const measurable = rates.filter((r) => r.essPerSec > 0 && Number.isFinite(r.essPerSec));
    if (measurable.length < 2) return { rates, lagging: null, message: null };

    const worst = measurable[0];   // rates are sorted ascending, so [0] is the slowest measurable class
    const others = measurable.slice(1).map((r) => r.essPerSec);
    const med = median(others);
    if (med <= 0 || worst.essPerSec * LAG_RATIO > med) {
        return { rates, lagging: null, message: null };
    }

    const factor = med / worst.essPerSec;   // how many × slower than the typical class
    const lever = worst.leverLabel
        ? `raise the ${worst.leverLabel} effort lever`
        : 'give this class more effort';
    const message =
        `${worst.label} is mixing slowly (~${factor.toFixed(1)}× fewer effective samples per second than the ` +
        `other move kinds); try shifting effort toward it — ${lever} in Goals.`;
    return { rates, lagging: worst, message };
}
