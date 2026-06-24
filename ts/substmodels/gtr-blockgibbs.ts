/**
 * Data-informed block-Gibbs GTR move (`\secref{subparamgibbs}`, #161).  Proposes a
 * block of K exchangeabilities (or the frequency vector) from the Holmes-Rubin
 * conditional built from the expected-counts E-step ({@link holmesRubinEStep}):
 *   ρ_ij ~ Gamma(a_ρ + N_ij + N_ji, b_ρ + T_i π_j + T_j π_i),
 *   π    ~ Dirichlet(a_π + rootOccupancy).
 * The conditional is data-informed (its parameters use the E-step at the CURRENT
 * state), so the move is Metropolis-Hastings: the reverse density recomputes the
 * E-step at the proposed state, making it detailed-balance-exact for whatever target
 * the likelihood defines.  Exchangeabilities live in the un-normalised Gamma
 * parameterisation (the Q-fold's unit-rate normalisation makes the absolute scale
 * irrelevant; Gamma(1,·) iid ≡ Dirichlet(1) on the direction).  This is the GTR
 * substitution sampler (the single-component log-Gaussian simplex moves it once
 * shared a slot measure with were retired — see ts/experiments/diag-hr-essbench.ts).
 */
import { TKF92Params, tkf92ParamsFromState } from '../tkf';
import { LogTargetTerm, Operator, ChainState, StateSlot } from '../priors';
import { Real } from '../mathutil';
import { holmesRubinEStepAuto } from '../wasm/holmes-rubin-wasm';
import { HolmesRubinStats } from './holmes-rubin';
import { History } from '../history';
import { sampleDirichlet, logDirichletDensity } from './gtr';

function sampleGamma(shape: number, rate: number, rng: () => number): number {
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
function lgamma(z: number): number {
  const g = 7, c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - lgamma(1 - z);
  z -= 1; let x = c[0]; for (let i = 1; i < g + 2; i++) x += c[i] / (z + i); const t = z + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}
const logGammaPdf = (x: number, sh: number, rt: number): number => sh * Math.log(rt) - lgamma(sh) + (sh - 1) * Math.log(x) - rt * x;

/** Upper-triangular (i<j lexicographic) exchangeability index ↔ (i,j), matching the slot order. */
function exchPairs(A: number): [number, number][] { const P: [number, number][] = []; for (let i = 0; i < A; i++) for (let j = i + 1; j < A; j++) P.push([i, j]); return P; }

const NO_SLOT: Real[] = [];
type EStepCache = (h: History, exKey: Real[], frKey: Real[], sub: any) => HolmesRubinStats;
/**
 * Ref-keyed cache of the Holmes-Rubin E-step (the block move's dominant per-move
 * cost).  Keyed by the OBJECT IDENTITY of (history, exchangeabilities array,
 * frequencies array) — all three are replaced (never mutated in place) on any
 * accepted move, so a hit means the E-step inputs are byte-identical and the
 * memoised stats are exact.  Keeping the last few entries lets BOTH the current
 * and the just-proposed state's E-step survive into the next `propose()`: a run
 * of param-only moves then pays ~1 fresh E-step/move (the proposed one) instead
 * of 2, since the current-state E-step is a hit whether the prior move was
 * accepted (current == prior proposed) or rejected (current == prior current).
 * A history-changing move (alignment/tree) replaces `history` → correct miss.
 * Byte-identical to calling the E-step directly; the operators stay DB-exact.
 */
function makeEStepCache(maxEntries = 4): EStepCache {
  const entries: Array<{ h: History; ex: Real[]; fr: Real[]; stats: HolmesRubinStats }> = [];
  return (h, ex, fr, sub) => {
    for (const e of entries) if (e.h === h && e.ex === ex && e.fr === fr) return e.stats;
    const stats = holmesRubinEStepAuto(h, sub);
    entries.unshift({ h, ex, fr, stats });
    if (entries.length > maxEntries) entries.pop();
    return stats;
  };
}

export interface GtrBlockGibbsOpts {
  aRho?: Real; bRho?: Real;        // Gamma prior on exchangeabilities (default 1,1)
  aPi?: Real;                      // Dirichlet prior pseudocount on frequencies (default 1)
  blockSize?: number;              // initial K exchangeabilities per move (default 8)
  exchWeight?: Real;               // exchangeability block-Gibbs weight (default 0; weakly identified)
  freqWeight?: Real;               // frequency block-Gibbs weight (default 1)
  freqBlockSize?: Real;            // initial K frequencies per block move (default 4; adapts to throughput peak)
  freqConc?: Real;                 // initial within-block Dirichlet concentration S (default 80; adapts to ~0.30 accept)
  init?: { exchangeabilities: Real[]; frequencies: Real[] };
  /** seed normalisation as for the GTR slot (the E-step uses whatever Q the fold builds) */
  normalize?: boolean;
}

/** Block-Gibbs operator over K exchangeabilities, with K-adaptation toward the
 *  throughput peak.  A CLASS so the adaptive block size `K` is an explicit instance
 *  field, not state hidden in a closure (doc/plans/worker-term-serialization.md
 *  Phase 2).  The propose/adapt math is byte-identical to the prior closure form. */
class ExchBlockOperator implements Operator {
  readonly name = 'exchBlockGibbs';
  readonly constraints = { preserves: [] };
  private readonly PAIRS: [number, number][];
  private K: number;
  constructor(
    private readonly base: TKF92Params, A: number,
    private readonly aRho: Real, private readonly bRho: Real,
    K0: number, readonly weight: Real, private readonly eStep: EStepCache,
  ) {
    this.PAIRS = exchPairs(A);
    this.K = Math.max(1, Math.min(this.PAIRS.length, Math.round(K0)));
  }
  /** shape/rate of the conditional for pair e, given E-step stats + frequencies π */
  private cond(e: number, st: { Nij: Real[][]; Ti: Real[] }, pi: Real[]): [number, number] {
    const [i, j] = this.PAIRS[e];
    return [this.aRho + st.Nij[i][j] + st.Nij[j][i], this.bRho + st.Ti[i] * pi[j] + st.Ti[j] * pi[i]];
  }
  propose(state: ChainState, rng: () => number): { proposed: ChainState; logHR: Real } {
    const slot = state.extra.get('gtr.exchangeabilities');
    if (!slot) throw new Error('exchBlockGibbs: gtr.exchangeabilities slot absent');
    const exKey = slot.value as Real[];                                  // stored array = cache key (replaced on accept)
    const frKey = (state.extra.get('gtr.frequencies')?.value as Real[]) ?? NO_SLOT;
    const exch = exKey.slice();
    const subCur = tkf92ParamsFromState(state.extra, this.base).sub as any;   // folded Q (normalised iff slot set)
    const pi = subCur.getEqmProbs() as Real[];
    const stats = this.eStep(state.history, exKey, frKey, subCur);
    // pick K distinct pairs
    const idx = [...this.PAIRS.keys()];
    for (let s = 0; s < this.K; s++) { const r = s + Math.floor(rng() * (idx.length - s)); [idx[s], idx[r]] = [idx[r], idx[s]]; }
    const blk = idx.slice(0, this.K);
    const exchNew = exch.slice();
    for (const e of blk) { const [sh, rt] = this.cond(e, stats, pi); exchNew[e] = sampleGamma(sh, rt, rng); }
    const patched = new Map(state.extra);
    patched.set('gtr.exchangeabilities', { kind: 'RealArray', value: exchNew });
    const proposed: ChainState = { history: state.history, extra: patched };
    const subNew = tkf92ParamsFromState(patched, this.base).sub as any;
    const piNew = subNew.getEqmProbs() as Real[];
    const statsNew = this.eStep(state.history, exchNew, frKey, subNew);       // proposed exch; freq unchanged → hit next move if accepted
    let logQfwd = 0, logQrev = 0;
    for (const e of blk) {
      const [shF, rtF] = this.cond(e, stats, pi);
      const [shR, rtR] = this.cond(e, statsNew, piNew);
      logQfwd += logGammaPdf(exchNew[e], shF, rtF);
      logQrev += logGammaPdf(exch[e], shR, rtR);
    }
    // Mirror FreqBlockOperator: a sampleGamma underflow to exactly 0 makes
    // logGammaPdf's (sh−1)·log(0) = ±∞, and (+∞)−(+∞) = NaN — reject the un-scoreable
    // proposal (−∞) rather than emit NaN into the M-H test.
    const logHR = logQrev - logQfwd;
    return { proposed, logHR: Number.isFinite(logHR) ? logHR : -Infinity };
  }
  adapt(a: { acceptanceRate: number }): void {
    this.K = Math.max(1, Math.min(this.PAIRS.length, Math.round(this.K * Math.exp(0.5 * (a.acceptanceRate - 0.30)))));
  }
}

/**
 * Frequency block-Gibbs move via uniformization (LaTeX `\secref{subparamgibbs}`).
 * π enters Q twice (root distribution AND the per-target factor `Q_ij=ρ_ij π_j`), so a
 * conditional from root occupancy alone froze π (~0% accept).  The uniformization
 * confirmation construction restores the substitution-flux term, giving the conjugate
 *   α_x = a_π + rootOcc_x + N_·x + π_x(M − G_x),  G_x=Σ_i T_i ρ_ix,  M=Σ_i T_i Σ_j ρ_ij,
 * with ρ = Q/π.  A move resamples a K-block of frequencies on its SUB-SIMPLEX (block
 * total `s` and the complement held fixed) from `Dirichlet(S·α̂_B)` — the `s^{K-1}`
 * Jacobians cancel, so logHR = logDir(q_cur|α̂_B') − logDir(q_new|α̂_B).  K<A dodges the
 * all-frequency joint sensitivity; K and S adapt during burn-in (validated in
 * ts/experiments/diag-hr-freq-fix.ts: K≈4 → ~50% accept, ~2 params/move).
 */
class FreqBlockOperator implements Operator {
  readonly name = 'freqBlockGibbs';
  readonly constraints = { preserves: [] };
  private K: number;
  private S: number;
  private nAdapt = 0;
  private lastTput = -1;
  private kDir = 1;
  constructor(
    private readonly base: TKF92Params, private readonly A: number,
    private readonly aPi: Real, K0: number, S0: number,
    readonly weight: Real, private readonly eStep: EStepCache,
  ) {
    this.K = Math.max(2, Math.min(A, Math.round(K0)));
    this.S = Math.max(2, S0);
  }
  /** corrected uniformization pseudocounts α_x = a_π + rootOcc_x + N_·x + π_x(M − G_x). */
  private alphaVec(st: HolmesRubinStats, Q: any, pi: Real[]): Real[] {
    const A = this.A;
    const G = new Array(A).fill(0); let M = 0;
    // ρ_ij = Q_ij/π_j.  At a hot rung a frequency can drift to ≈0, and with the
    // matching Q_ij≈0 this is a 0/0 = NaN (then M−G_j = ∞−∞ also NaN, crashing the
    // run via the no-silent-reject guard).  Floor π_j in the DIVISION only (not in
    // the sampled/stored π) — DB-safe (forward + reverse both use the floored ρ; the
    // DB-test regime never hits the floor) and keeps α finite, so a degenerate state
    // yields a finite, very-negative logAccept that M-H rejects cleanly.
    for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (j !== i) { const rho = (Q.get([i, j]) as number) / Math.max(pi[j], 1e-300); G[j] += st.Ti[i] * rho; M += st.Ti[i] * rho; }
    const al = new Array(A);
    for (let x = 0; x < A; x++) { let Nd = 0; for (let i = 0; i < A; i++) Nd += st.Nij[i][x]; al[x] = this.aPi + st.rootOcc[x] + Nd + pi[x] * (M - G[x]); }
    return al;
  }
  private blockAlpha(full: Real[], B: number[]): Real[] { let z = 0; for (const x of B) z += full[x]; return B.map(x => this.S * full[x] / z); }
  propose(state: ChainState, rng: () => number): { proposed: ChainState; logHR: Real } {
    const frSlot = state.extra.get('gtr.frequencies');
    if (!frSlot) throw new Error('freqBlockGibbs: gtr.frequencies slot absent');
    const exKey = (state.extra.get('gtr.exchangeabilities')?.value as Real[]) ?? NO_SLOT;
    const piCur = (frSlot.value as Real[]).slice();
    const subCur = tkf92ParamsFromState(state.extra, this.base).sub as any;
    const stCur = this.eStep(state.history, exKey, frSlot.value as Real[], subCur);
    // pick K distinct frequency components (partial Fisher-Yates)
    const idx = [...Array(this.A).keys()]; for (let s = 0; s < this.K; s++) { const r = s + Math.floor(rng() * (this.A - s)); [idx[s], idx[r]] = [idx[r], idx[s]]; }
    const B = idx.slice(0, this.K);
    const sMass = B.reduce((a, x) => a + piCur[x], 0);
    const qCur = B.map(x => piCur[x] / sMass);
    const aF = this.blockAlpha(this.alphaVec(stCur, subCur.getMatrix(), piCur), B);
    const qNew = sampleDirichlet(aF, rng);
    const piNew = piCur.slice(); B.forEach((x, k) => piNew[x] = sMass * qNew[k]);   // block total preserved
    const patched = new Map(state.extra);
    patched.set('gtr.frequencies', { kind: 'RealArray', value: piNew });
    const proposed: ChainState = { history: state.history, extra: patched };
    const subNew = tkf92ParamsFromState(patched, this.base).sub as any;
    const stNew = this.eStep(state.history, exKey, piNew, subNew);
    const aR = this.blockAlpha(this.alphaVec(stNew, subNew.getMatrix(), piNew), B);
    const logHR = logDirichletDensity(qCur, aR) - logDirichletDensity(qNew, aF);
    // Belt-and-suspenders: a residual non-finite proposal density (e.g. a Dirichlet
    // sample component underflowing to exactly 0) is an un-scoreable proposal, not a
    // valid one — reject it (−∞), don't emit NaN into the M-H test.
    return { proposed, logHR: Number.isFinite(logHR) ? logHR : -Infinity };
  }
  // S → target acceptance (higher S ⇒ tighter ⇒ more accept); K → throughput (K·accept) hill-climb.
  adapt(a: { acceptanceRate: number }): void {
    this.S = Math.max(2, Math.min(5000, this.S * Math.exp(0.4 * (0.30 - a.acceptanceRate))));
    if (++this.nAdapt % 4 === 0) { const tput = this.K * a.acceptanceRate; if (tput < this.lastTput) this.kDir = -this.kDir; this.K = Math.max(2, Math.min(this.A, this.K + this.kDir)); this.lastTput = tput; }
  }
}

/**
 * GTR term using the data-informed block-Gibbs moves — the GTR substitution
 * sampler.  Owns the canonical `gtr.exchangeabilities` / `gtr.frequencies` slots
 * with a Gamma prior on exchangeabilities and a Dirichlet prior on frequencies.
 * Frequencies are sampled by default; exchangeabilities default to weight 0
 * (opt in via `exchWeight` — weakly identified for protein).
 */
export function gtrBlockGibbsPrior(base: TKF92Params, opts: GtrBlockGibbsOpts = {}): LogTargetTerm {
  const A = base.sub.getSize();
  const aRho = opts.aRho ?? 1, bRho = opts.bRho ?? 1, aPi = opts.aPi ?? 1;
  const K0 = opts.blockSize ?? 8;
  const normalize = opts.normalize ?? true;
  const numExch = (A * (A - 1)) / 2;
  const freqPriorAlpha = new Array(A).fill(aPi);
  const eStep = makeEStepCache();   // shared current-state E-step cache for both operators
  const stateSchema = [
    { slotName: 'gtr.exchangeabilities', kind: 'RealArray' as const },
    { slotName: 'gtr.frequencies', kind: 'RealArray' as const },
    { slotName: 'gtr.normalize', kind: 'RealArray' as const },
  ];
  return {
    name: 'gtrBlockGibbsPrior',
    stateSchema,
    requiredConstraints: {},
    sampleInitial: (rng: () => number) => {
      const m = new Map<string, StateSlot>();
      const seed = opts.init;
      m.set('gtr.exchangeabilities', { kind: 'RealArray', value: seed ? [...seed.exchangeabilities] : new Array(numExch).fill(1) });
      m.set('gtr.frequencies', { kind: 'RealArray', value: seed ? [...seed.frequencies] : new Array(A).fill(1 / A) });
      m.set('gtr.normalize', { kind: 'RealArray', value: [normalize ? 1 : 0] });
      return m;
    },
    logProb: (state: ChainState): Real => {
      const xch = state.extra.get('gtr.exchangeabilities'), fr = state.extra.get('gtr.frequencies');
      if (!xch || !fr) return 0;
      // Gamma(aRho,bRho) prior on each exchangeability + Dirichlet(aPi) on frequencies
      let lp = 0;
      for (const x of xch.value as Real[]) lp += logGammaPdf(x, aRho, bRho);
      lp += logDirichletDensity(fr.value as Real[], freqPriorAlpha);
      return lp;
    },
    operators: [
      // Exchangeabilities default to ZERO weight: protein exch are weakly
      // identified (the benchmark in ts/experiments/diag-hr-essbench.ts), so the
      // sensible default is to sample the well-identified frequencies only and
      // leave exch fixed at the model.  Opt in with a positive exchWeight.
      new ExchBlockOperator(base, A, aRho, bRho, K0, opts.exchWeight ?? 0, eStep),
      new FreqBlockOperator(base, A, aPi, opts.freqBlockSize ?? 4, opts.freqConc ?? 80, opts.freqWeight ?? 1, eStep),
    ],
  };
}
