/**
 * Reusable primitives for data-informed block-Gibbs moves (LaTeX
 * \secref{subparamgibbs}, \secref{subparamgibbsmix}).
 *
 * These are the family-agnostic pieces shared by the GTR substitution sampler
 * (`ts/substmodels/gtr-blockgibbs.ts`) and the forthcoming site-class mixture
 * sampler: the Marsaglia–Tsang Gamma sampler + its log-density, the partial
 * Fisher–Yates block pick, and a small reference-identity-keyed memo for the
 * (dominant-cost) Holmes–Rubin E-step.  Each is moved here VERBATIM from the GTR
 * file, so the GTR move stays byte-identical.
 *
 * The conditional FAMILIES (the Gamma-block and Dirichlet-sub-simplex-block
 * operators) and their per-element conditionals stay with each consumer for now:
 * the generic operator engine is best pinned once a second consumer (the
 * C-mixture weights / per-class profiles / shared exchangeabilities of
 * \secref{subparamgibbsmix}) exists, which reuses these same two families.
 */
import { Real } from '../mathutil';

/** Marsaglia–Tsang `Gamma(shape, rate)` sampler (Box–Muller normal inside). */
export function sampleGamma(shape: number, rate: number, rng: () => number): number {
  if (shape < 1) return sampleGamma(shape + 1, rate, rng) * Math.pow(rng(), 1 / shape);
  const d = shape - 1 / 3, c = 1 / Math.sqrt(9 * d);
  for (;;) {
    let x: number, v: number;
    do { const u1 = rng(), u2 = rng(); x = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2); v = 1 + c * x; } while (v <= 0);
    v = v * v * v; const u = rng();
    if (u < 1 - 0.0331 * x * x * x * x) return d * v / rate;
    if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v / rate;
  }
}

/** `log Γ(z)` via the Lanczos approximation. */
export function lgamma(z: number): number {
  const g = 7, c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - lgamma(1 - z);
  z -= 1; let x = c[0]; for (let i = 1; i < g + 2; i++) x += c[i] / (z + i); const t = z + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

/** `log` density of `Gamma(x | shape, rate)` (rate parameterisation). */
export const logGammaPdf = (x: number, sh: number, rt: number): Real => sh * Math.log(rt) - lgamma(sh) + (sh - 1) * Math.log(x) - rt * x;

/** Pick `K` distinct indices in `[0, n)` by a partial Fisher–Yates shuffle.
 *  Consumes exactly `K` `rng()` draws (the draw sequence the GTR operators relied
 *  on), so substituting this for the inline loop is byte-identical. */
export function pickBlock(n: number, K: number, rng: () => number): number[] {
  const idx = [...Array(n).keys()];
  for (let s = 0; s < K; s++) { const r = s + Math.floor(rng() * (n - s)); [idx[s], idx[r]] = [idx[r], idx[s]]; }
  return idx.slice(0, K);
}

/**
 * A small reference-identity-keyed LRU memo (default 4 entries).  Returns the
 * cached value when EVERY key matches by object identity (`===`); otherwise runs
 * `compute`, stores it at the front (evicting the oldest past `maxEntries`), and
 * returns it.  Used to memoise the Holmes–Rubin E-step by the identity of its
 * inputs (history + the slot arrays, all replaced — never mutated — on an accept),
 * so a hit means the inputs are byte-identical and the cached statistics exact.
 * Keeping a few entries lets BOTH the current and just-proposed state survive into
 * the next `propose()`, so a run of param-only moves pays ~1 fresh E-step/move.
 */
export function makeRefKeyedCache<V>(maxEntries = 4): (keys: readonly unknown[], compute: () => V) => V {
  const entries: Array<{ keys: readonly unknown[]; value: V }> = [];
  return (keys, compute) => {
    outer: for (const e of entries) {
      if (e.keys.length !== keys.length) continue;
      for (let i = 0; i < keys.length; i++) if (e.keys[i] !== keys[i]) continue outer;
      return e.value;
    }
    const value = compute();
    entries.unshift({ keys: [...keys], value });
    if (entries.length > maxEntries) entries.pop();
    return value;
  };
}
