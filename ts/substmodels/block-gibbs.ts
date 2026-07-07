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
 * operators) and their per-element conditionals are pinned HERE now that a
 * second consumer exists (the C-mixture weights / per-class profiles / shared
 * exchangeabilities of \secref{subparamgibbsmix}): both the GTR substitution
 * sampler and the site-class mixture sampler drive the same two families (the
 * `gammaBlock*` and `*FreqSubSimplex*` engine below).  Each engine function is
 * the GTR move's inline arithmetic moved out VERBATIM (same operation order,
 * same `rng()` draw sequence), so refactoring GTR onto them is byte-identical
 * (pinned by `substmodels-block-gibbs-engine.test.ts`).
 */
import { Real , Util } from '../mathutil';
import { sampleDirichlet, logDirichletDensity } from './gtr';

/** Marsaglia–Tsang `Gamma(shape, rate)` sampler (Box–Muller normal inside). */
export function sampleGamma(shape: number, rate: number, rng: () => number): number {
  if (shape < 1) return sampleGamma(shape + 1, rate, rng) * Util.pow(rng(), 1 / shape);
  const d = shape - 1 / 3, c = 1 / Math.sqrt(9 * d);
  for (;;) {
    let x: number, v: number;
    do { const u1 = rng(), u2 = rng(); x = Math.sqrt(-2 * Util.log(u1)) * Util.cos(2 * Math.PI * u2); v = 1 + c * x; } while (v <= 0);
    v = v * v * v; const u = rng();
    if (u < 1 - 0.0331 * x * x * x * x) return d * v / rate;
    if (Util.log(u) < 0.5 * x * x + d * (1 - v + Util.log(v))) return d * v / rate;
  }
}

/** `log Γ(z)` via the Lanczos approximation. */
export function lgamma(z: number): number {
  const g = 7, c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  if (z < 0.5) return Util.log(Math.PI / Util.sin(Math.PI * z)) - lgamma(1 - z);
  z -= 1; let x = c[0]; for (let i = 1; i < g + 2; i++) x += c[i] / (z + i); const t = z + g + 0.5;
  return 0.5 * Util.log(2 * Math.PI) + (z + 0.5) * Util.log(t) - t + Util.log(x);
}

/** `log` density of `Gamma(x | shape, rate)` (rate parameterisation). */
export const logGammaPdf = (x: number, sh: number, rt: number): Real => sh * Util.log(rt) - lgamma(sh) + (sh - 1) * Util.log(x) - rt * x;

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

// ============================================================================
// Data-informed block-conditional ENGINE — the two reusable conditional
// families of \secref{subparamgibbs}/\secref{subparamgibbsmix}, shared by the
// GTR substitution sampler and the site-class mixture sampler.  Each function
// is a verbatim lift of the GTR move's inline arithmetic, so the refactor is
// byte-identical (same arithmetic, same `rng()` order).
// ============================================================================

/** The subset of {@link import('./holmes-rubin').HolmesRubinStats} the block
 *  conditionals read — structural, so both single-class and per-class mixture
 *  stats satisfy it without importing the concrete type. */
export interface BlockGibbsStats { Nij: Real[][]; Ti: Real[]; rootOcc: Real[]; }

// ---- Gamma-block engine (exchangeabilities: GTR + shared-mixture) ----

/** Sample each block element from its forward `Gamma(shape, rate)` conditional,
 *  writing into `target[e]` for every `e` in `blk` order — one `sampleGamma`
 *  per element, the exact `rng()` sequence the inline GTR exch loop consumed. */
export function sampleGammaBlockInto(
  target: number[], blk: number[], condFwd: (e: number) => [number, number], rng: () => number,
): void {
  for (const e of blk) { const [sh, rt] = condFwd(e); target[e] = sampleGamma(sh, rt, rng); }
}

/** `Σ_{e∈blk} log Gamma(values[e] | cond(e))` — the forward (values=proposed,
 *  cond=current-stats) or reverse (values=current, cond=proposed-stats)
 *  proposal density of the Gamma-block move. */
export function gammaBlockLogQ(blk: number[], values: number[], cond: (e: number) => [number, number]): Real {
  let s = 0; for (const e of blk) { const [sh, rt] = cond(e); s += logGammaPdf(values[e], sh, rt); }
  return s;
}

// ---- Dirichlet sub-simplex engine (frequencies / per-class profiles) ----

/** Uniformization pseudocounts `α_x = a_π + rootOcc_x + N_·x + π_x(M − G_x)`,
 *  with `ρ_ij = Q_ij/π_j`, `G_x = Σ_i T_i ρ_ix`, `M = Σ_i T_i Σ_j ρ_ij`
 *  (\secref{subparamgibbs} frequency block).  `π_j` is floored to `1e-300` in
 *  the ρ-division ONLY (not in the sampled/stored π) — DB-safe (both forward
 *  and reverse use the floored ρ; the DB regime never hits the floor) and keeps
 *  α finite when a frequency drifts to ≈0 on a hot rung.  `Qget(i,j)` returns
 *  `Q_ij` of whichever (class) generator the caller scores against. */
export function uniformizationAlpha(
  A: number, aPi: number, st: BlockGibbsStats, Qget: (i: number, j: number) => number, pi: number[],
): number[] {
  const G = new Array(A).fill(0); let M = 0;
  for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (j !== i) { const rho = Qget(i, j) / Math.max(pi[j], 1e-300); G[j] += st.Ti[i] * rho; M += st.Ti[i] * rho; }
  const al = new Array(A);
  for (let x = 0; x < A; x++) { let Nd = 0; for (let i = 0; i < A; i++) Nd += st.Nij[i][x]; al[x] = aPi + st.rootOcc[x] + Nd + pi[x] * (M - G[x]); }
  return al;
}

/** Block restriction of `full` over indices `B`, renormalised to unit sum and
 *  scaled by concentration `S` (= the `S·α̂_B` of \secref{subparamgibbs}). */
export function subSimplexBlockAlpha(full: number[], B: number[], S: number): number[] {
  // Clamp each effective concentration (Dirichlet pseudocount + data count) to a tiny positive floor.
  // A SPARSE prior (pseudocount < 1, e.g. the dynfield archetype base 0.5) is DELIBERATE — it keeps the
  // archetype stationaries distinct — but a fractional/zero data count can drive `prior + count` to ≈0,
  // where sampleGamma/Dirichlet diverges.  We floor rather than throw (the earlier Laplace-only guard):
  // the clamp is applied IDENTICALLY in the forward and reverse proposal densities, so detailed balance
  // is preserved (both directions see the floored α̂), and the DB regime never actually hits the floor.
  const EPS = 1e-300;
  let z = 0; for (const x of B) z += Math.max(full[x], EPS);
  return B.map(x => (S * Math.max(full[x], EPS)) / z);
}

/** Propose a sub-simplex frequency block: resample the within-block proportions
 *  `q ~ Dirichlet(S·α̂_B(alphaFull))` and rebuild the full vector preserving the
 *  block total `s` and the complement (so the `s^{K-1}` Jacobians cancel).
 *  Returns the proposed full vector and the current/proposed within-block
 *  proportions.  Consumes exactly the one `sampleDirichlet` draw the inline GTR
 *  frequency move did. */
export function proposeFreqSubSimplex(
  piCur: number[], B: number[], S: number, alphaFull: number[], rng: () => number,
): { piNew: number[]; qCur: number[]; qNew: number[] } {
  const sMass = B.reduce((a, x) => a + piCur[x], 0);
  const qCur = B.map(x => piCur[x] / sMass);
  const aF = subSimplexBlockAlpha(alphaFull, B, S);
  const qNew = sampleDirichlet(aF, rng);
  const piNew = piCur.slice(); B.forEach((x, k) => piNew[x] = sMass * qNew[k]);
  return { piNew, qCur, qNew };
}

/** `log Dirichlet(q | S·α̂_B(alphaFull))` — the forward (q=qNew, alphaFull from
 *  current stats) / reverse (q=qCur, alphaFull from proposed stats) proposal
 *  density of {@link proposeFreqSubSimplex}. */
export function freqSubSimplexLogQ(q: number[], B: number[], S: number, alphaFull: number[]): Real {
  return logDirichletDensity(q, subSimplexBlockAlpha(alphaFull, B, S));
}
