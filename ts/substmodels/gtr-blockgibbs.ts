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
import { logDirichletDensity } from './gtr';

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
  freqWeight?: Real;               // frequency logit-RW weight (default 1)
  freqOpSigma?: Real;              // frequency logit-RW initial step size (default 0.4; adapts toward ~0.44)
  init?: { exchangeabilities: Real[]; frequencies: Real[] };
  /** seed normalisation as for the GTR slot (the E-step uses whatever Q the fold builds) */
  normalize?: boolean;
}

/** Block-Gibbs operator over K exchangeabilities, with K-adaptation toward the throughput peak. */
function makeExchBlockOperator(base: TKF92Params, A: number, aRho: Real, bRho: Real, K0: number, weight: Real, eStep: EStepCache): Operator {
  const PAIRS = exchPairs(A);
  let K = Math.max(1, Math.min(PAIRS.length, Math.round(K0)));
  // shape/rate of the conditional for pair e, given E-step stats + frequencies π
  const cond = (e: number, st: { Nij: Real[][]; Ti: Real[] }, pi: Real[]): [number, number] => {
    const [i, j] = PAIRS[e];
    return [aRho + st.Nij[i][j] + st.Nij[j][i], bRho + st.Ti[i] * pi[j] + st.Ti[j] * pi[i]];
  };
  return {
    name: 'exchBlockGibbs',
    weight,
    constraints: { preserves: [] },
    propose: (state: ChainState, rng: () => number) => {
      const slot = state.extra.get('gtr.exchangeabilities');
      if (!slot) throw new Error('exchBlockGibbs: gtr.exchangeabilities slot absent');
      const exKey = slot.value as Real[];                                  // stored array = cache key (replaced on accept)
      const frKey = (state.extra.get('gtr.frequencies')?.value as Real[]) ?? NO_SLOT;
      const exch = exKey.slice();
      const subCur = tkf92ParamsFromState(state.extra, base).sub as any;   // folded Q (normalised iff slot set)
      const pi = subCur.getEqmProbs() as Real[];
      const stats = eStep(state.history, exKey, frKey, subCur);
      // pick K distinct pairs
      const idx = [...PAIRS.keys()];
      for (let s = 0; s < K; s++) { const r = s + Math.floor(rng() * (idx.length - s)); [idx[s], idx[r]] = [idx[r], idx[s]]; }
      const blk = idx.slice(0, K);
      const exchNew = exch.slice();
      for (const e of blk) { const [sh, rt] = cond(e, stats, pi); exchNew[e] = sampleGamma(sh, rt, rng); }
      const patched = new Map(state.extra);
      patched.set('gtr.exchangeabilities', { kind: 'RealArray', value: exchNew });
      const proposed: ChainState = { history: state.history, extra: patched };
      const subNew = tkf92ParamsFromState(patched, base).sub as any;
      const piNew = subNew.getEqmProbs() as Real[];
      const statsNew = eStep(state.history, exchNew, frKey, subNew);       // proposed exch; freq unchanged → hit next move if accepted
      let logQfwd = 0, logQrev = 0;
      for (const e of blk) {
        const [shF, rtF] = cond(e, stats, pi);
        const [shR, rtR] = cond(e, statsNew, piNew);
        logQfwd += logGammaPdf(exchNew[e], shF, rtF);
        logQrev += logGammaPdf(exch[e], shR, rtR);
      }
      return { proposed, logHR: logQrev - logQfwd };
    },
    adapt: (a) => { K = Math.max(1, Math.min(PAIRS.length, Math.round(K * Math.exp(0.5 * (a.acceptanceRate - 0.30))))); },
  };
}

function sampleNormal(rng: () => number): Real { const u1 = Math.max(1e-300, rng()), u2 = rng(); return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2); }
const clampSigma = (s: Real): Real => Math.min(5, Math.max(1e-3, s));

/**
 * Frequency move: single-component log-Gaussian multiplier on the `gtr.frequencies`
 * simplex (LaTeX `\secref{subparam}`).  Pick a component `i`, draw `s~N(0,σ²)`, set
 * `π_i' = π_i e^s` (reject if `≥1`), rescale the rest proportionally to restore the
 * unit sum; Hastings log-ratio `s + (n-2)[log(1-π_i') - log(1-π_i)]`; σ adapts toward
 * ~0.44 acceptance.  This DIFFUSE, current-anchored random walk is what mixes π:
 * the data-informed Dirichlet-from-occupancy move it replaces accepted ~0% on real
 * protein, because π's dual role (root frequency AND substitution-rate factor
 * `Q_ij=ρ_ij π_j`) makes a concentrated independence proposal both biased (dropped
 * exit-rate penalty) and unable to reverse (over-concentration) — see
 * ts/experiments/diag-hr-freq-fix.ts.  Exchangeabilities, by contrast, ARE well
 * served by the block-Gibbs move above (their conditional is exact).
 */
function makeFreqLogitRWOperator(slotName: string, sigma0: Real, weight: Real): Operator {
  let sigma = sigma0;
  return {
    name: 'freqSlide',
    weight,
    constraints: { preserves: [] },
    propose: (state: ChainState, rng: () => number) => {
      const slot = state.extra.get(slotName);
      if (!slot) throw new Error(`freqSlide: slot '${slotName}' absent`);
      const x = (slot.value as Real[]).slice();
      const n = x.length;
      if (n < 2) return { proposed: state, logHR: -Infinity };   // 1-simplex is fixed at [1]
      const i = Math.min(n - 1, Math.floor(rng() * n));
      const xiOld = x[i];
      const s = sigma * sampleNormal(rng);
      const xiNew = xiOld * Math.exp(s);
      if (!(xiNew < 1)) return { proposed: state, logHR: -Infinity };   // out of support → reject
      const g = (1 - xiNew) / (1 - xiOld);
      for (let j = 0; j < n; j++) x[j] = j === i ? xiNew : x[j] * g;
      const patched = new Map(state.extra);
      patched.set(slotName, { kind: 'RealArray', value: x });
      return { proposed: { history: state.history, extra: patched }, logHR: s + (n - 2) * (Math.log(1 - xiNew) - Math.log(1 - xiOld)) };
    },
    adapt: (a) => { sigma = clampSigma(sigma * Math.exp(a.acceptanceRate - 0.44)); },
  };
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
      makeExchBlockOperator(base, A, aRho, bRho, K0, opts.exchWeight ?? 0, eStep),
      makeFreqLogitRWOperator('gtr.frequencies', opts.freqOpSigma ?? 0.4, opts.freqWeight ?? 1),
    ],
  };
}
