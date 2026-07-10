/**
 * Increment 1 DB gate — the MASCO skyline per-interval-per-deme Ne slide (`\secref{mascoskyline}`).
 *
 * Methodology = the `mascot.test.ts` (6)/(7) analytic-target invariance DB check (the "mascot
 * methodology"): a correct Metropolis move leaves ANY target invariant, so we drive the skyline
 * `mascot.NeSlide` (a `PositiveVectorSlide` over the L·K flattened Ne slot) against a PRODUCT of
 * Gamma(3,2) marginals — one per (interval, deme) entry — and check every marginal converges to the
 * analytic mean 1.5.  The slide picks one entry at a time; its multiplicative-slide Hastings ratio
 * (logHR = z) must leave the product-Gamma invariant across all L·K components.  This gates the
 * exact move the skyline adds (per-interval-per-deme Ne resampling).
 *
 * SMOKE (low-iter) here for the fast statistical suite; the parent runs the full-length version.
 */
import { StateSlot } from '../priors';
import { mascotTerm, MASCOT_NE_SLOT } from '../phylogeo/mascot';
import { seededRNG } from '../rng';

const ITERS = Number(process.env.MASCO_SKYLINE_DB_ITERS ?? 60000);
const BURN = Math.floor(ITERS / 6);

describe('MASCO skyline Ne-slide leaves an analytic product-Gamma invariant (DB, SMOKE)', () => {
  test('every (interval, deme) Ne marginal → E[Gamma(3,2)] = 1.5', () => {
    // L=2 intervals × K=2 demes ⇒ a length-4 Ne slot; the slide covers all 4 entries.
    const term = mascotTerm({ demes: ['d0', 'd1'], neIntervals: 2 });
    const neSlide = term.operators!.find((o) => o.name === 'mascot.NeSlide')!;
    let extra = term.sampleInitial!(seededRNG(4), { history: undefined as any, extra: new Map() }) as Map<string, StateSlot>;
    const L4 = (extra.get(MASCOT_NE_SLOT)!.value as number[]).length;
    expect(L4).toBe(4);

    const logGamma = (x: number) => (3 - 1) * Math.log(x) - 2 * x;   // ∝ Gamma(3,2)
    const target = (e: Map<string, StateSlot>) => (e.get(MASCOT_NE_SLOT)!.value as number[]).reduce((s, x) => s + logGamma(x), 0);
    let cur = target(extra); const rng = seededRNG(909);
    const sums = [0, 0, 0, 0]; let cnt = 0;
    for (let i = 0; i < ITERS; i++) {
      const { proposed, logHR } = neSlide.propose({ history: undefined as any, extra }, rng);
      const nt = target(proposed.extra);
      if (Math.log(rng()) < logHR + (nt - cur)) { extra = proposed.extra; cur = nt; }
      if (i >= BURN) { const v = extra.get(MASCOT_NE_SLOT)!.value as number[]; for (let k = 0; k < 4; k++) sums[k] += v[k]; cnt++; }
    }
    for (let k = 0; k < 4; k++) expect(Math.abs(sums[k] / cnt - 1.5)).toBeLessThan(0.06);
  });
});
