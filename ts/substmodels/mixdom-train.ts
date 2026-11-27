/**
 * MixDom parameter-training term (LaTeX `\secref{mixdomtrain}`, #240) — resamples ALL MixDom
 * parameters with proper priors, on top of the joint (H, ψ) MixDom target {@link mixdomOrderedTarget}.
 *
 * Five parameter groups, each an F5.5 {@link Operator} on a canonical `mixdom.*` slot
 * ({@link mixDomParamsFromSlots} folds the slots into the live {@link MixDomParams} the target's
 * factor override scores):
 *
 *   • per-domain equilibria  `π^{(d)}`  — uniformization-Dirichlet sub-simplex block move
 *     (`\secref{subparamgibbs}` frequency block), one domain per move;            data-informed M-H.
 *   • per-domain exchangeabilities `S^{(d)}` — the CONJUGATE Gamma-block move
 *     `S_ij ~ Gamma(a_S+N_ij+N_ji, b_S+T_iπ_j+T_jπ_i)` (\eqref{eq:mixdom-exch}; RAW `Q=S·π`, so the
 *     Gamma kernel is exact at native scale), one domain per move;                data-informed M-H.
 *   • per-domain TKF92 indel `(λ_d, μ_d)` — the two scalar Metropolis slides of `\secref{indelparam}`
 *     (the ratio κ_d=λ_d/μ_d and the overall rate), one domain per move;          prior-Metropolis.
 *   • top-level domain distribution ν — `ν ~ Dirichlet(1+E[n^dom])`;              data-informed M-H.
 *   • top-level κ_main — `κ_main ~ Beta(a_κ+E[D], b_κ+1)`;                         data-informed M-H.
 *
 * The data-informed conditionals are built from a single SEGMENTATION forward-backward
 * ({@link mixdomSegmentPosteriors}, the responsibilities γ_d(j) / E[D] / E[n^dom]) plus the per-domain
 * Holmes–Rubin substitution E-step ({@link holmesRubinMixDomEStep}, weighted by γ_d(j)).  Each is
 * Metropolis–Hastings: the proposal uses the E-step at the CURRENT state, the reverse density
 * recomputes it at the PROPOSED state (so all are detailed-balance-exact for the MixDom target — the
 * runner adds the target ratio `ℓ(H,ψ;θ')−ℓ(H,ψ;θ) + prior(θ')−prior(θ)`).  The per-domain indel
 * slides are prior-Metropolis (the TKF α,β,γ are transcendental ⇒ no conjugate form), returning only
 * the transform Jacobian; the runner adds the same target ratio.
 *
 * The (expensive) E-step is memoised by the OBJECT IDENTITY of (history, ordering slot, the five
 * `mixdom.*` slots) — all replaced (never mutated) on an accept — so the current-state E-step is
 * computed once per sweep and shared across the operators.
 *
 * PERFORMANCE NOTE (v1): the ν / κ_main moves rebuild the whole E-step at the proposed state although
 * neither changes the block table `G` (κ_main and ν enter the segmentation OUTSIDE `G`,
 * \eqref{eq:mixdom-backward}).  A `G`-cache keyed by (history, ordering, freq, exch, indel) would let
 * those two moves reuse `G`; deferred until profiling shows it matters (the DB gate runs on tiny
 * fixtures).
 */
import { Real , Util, kappaLogitSlideLogHR } from '../mathutil';
import { BuildMSA } from '../history';
import { MSAColumn } from '../msa';
import { TKF92Params } from '../tkf';
import { LogTargetTerm, Operator, ChainState, EffectClass } from '../priors';
import { type Move } from '../moves/move';
import { paramSlideDescriptor, type MoveDescriptor } from '../moves/move-descriptor';
import { orderingFromExtra, INDEL_ORDERING_SLOT } from '../indel-ordering';
import {
  MixDomParams, mixdomOrderedTarget, mixdomPrecompute, mixdomSegmentPosteriors,
  mixDomParamsFromSlots, mixDomSlotsFromParams,
  MIXDOM_SLOT_FREQ, MIXDOM_SLOT_EXCH, MIXDOM_SLOT_INDEL, MIXDOM_SLOT_KAPPA, MIXDOM_SLOT_NU,
  MIXDOM_INDEL_PER_DOMAIN,
} from './mixdom';
import { mixdomColumnOrder } from './mixdom-colorder';
import { holmesRubinMixDomEStep, HolmesRubinStats } from './holmes-rubin';
import { sampleDirichlet, logDirichletDensity } from './gtr';
import {
  lgamma, logGammaPdf, sampleGamma, pickBlock, makeRefKeyedCache,
  sampleGammaBlockInto, gammaBlockLogQ, uniformizationAlpha, proposeFreqSubSimplex, freqSubSimplexLogQ,
} from './block-gibbs';

// ============================================================================
// Small numerics shared by the operators.
// ============================================================================

const finiteOr = (x: Real): Real => (Number.isFinite(x) ? x : -Infinity);

/** Standard-normal variate (Box–Muller), as in `ts/substmodels/indel-rates.ts`. */
function sampleNormal(rng: () => number): Real {
  const u1 = Math.max(1e-300, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Util.log(u1)) * Util.cos(2 * Math.PI * u2);
}
const logit = (x: Real): Real => Util.log(x / (1 - x));
const expit = (y: Real): Real => 1 / (1 + Util.exp(-y));
const clampSigma = (s: Real): Real => Math.min(5, Math.max(1e-3, s));

/** `Beta(a, b)` sample via two Gammas (`G(a)/(G(a)+G(b))`), in `(0,1)`. */
function sampleBeta(a: Real, b: Real, rng: () => number): Real {
  const x = sampleGamma(a, 1, rng), y = sampleGamma(b, 1, rng);
  const s = x + y;
  return s > 0 ? x / s : 0.5;
}
/** `log Beta(x | a, b)` density. */
function logBetaPdf(x: Real, a: Real, b: Real): Real {
  if (!(x > 0 && x < 1)) return -Infinity;
  return lgamma(a + b) - lgamma(a) - lgamma(b) + (a - 1) * Util.log(x) + (b - 1) * Util.log(1 - x);
}

/** Inline {@link MoveDescriptor} for the data-informed MixDom-training M-H moves (the block-Gibbs /
 *  Dirichlet / Beta conditionals that are NOT plain scalar slides).  Fills the boilerplate the same way
 *  {@link paramSlideDescriptor} does for the scalar slides; all are plugin-tier, `samples:['param']`,
 *  kind:'mh' (they return a Hastings ratio and are accepted by the runner's M-H test, despite the
 *  historical `…Gibbs` operator names). */
function mixdomTrainDescriptor(o: { name: string; label: string; summary: string; adapts: boolean }): MoveDescriptor {
  return {
    name: o.name, cliFlag: `--weight-${o.name}`, weightKey: `weight_${o.name}`, label: o.label,
    tier: 'plugin', owner: 'mixdomTrain', summary: o.summary, samples: ['param'], preserves: [], kind: 'mh',
    policy: 'data-informed Metropolis-Hastings (E-step conditional; reverse density recomputed at the proposed state)',
    cost: { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'moderate' },
    gpuKernel: false, batchable: false, db: 'db-validated', adapts: o.adapts, specRef: '\\secref{mixdomtrain}',
    modes: ['free-branch-lengths', 'dated-time-tree'],
    chainTypes: ['single', 'replica', 'multi-family'],
    compat: [],
    whenToEnable: 'auto-enabled with the MixDom parameter-training model',
    fixes: `resamples the ${o.label}`,
    defaultOn: true, defaultWeight: 1,
  };
}

/** Upper-triangular (i<j) exchangeability index ↔ (i,j). */
function exchPairs(A: number): [number, number][] {
  const P: [number, number][] = [];
  for (let i = 0; i < A; i++) for (let j = i + 1; j < A; j++) P.push([i, j]);
  return P;
}

// ============================================================================
// Shared E-step: the segmentation forward-backward responsibilities + the
// per-domain Holmes–Rubin substitution statistics, at one chain state, under
// the folded MixDom params.  Memoised by slot identity (see file header).
// ============================================================================

interface MixDomTrainStats {
  /** The folded {@link MixDomParams} at this state (base + the `mixdom.*` slots). */
  params: MixDomParams;
  /** Per-column-per-domain responsibility γ_d(j) (`mixdomSegmentPosteriors`). */
  gamma: number[][];
  /** Expected number of domains E[D]. */
  eD: number;
  /** Expected per-class domain count E[n^dom_d]. */
  enDom: number[];
  /** Per-domain Holmes–Rubin substitution sufficient statistics (γ-weighted). */
  perDomain: HolmesRubinStats[];
}
type TrainEStep = (state: ChainState, base: MixDomParams) => MixDomTrainStats;

/** Build the memoised training E-step shared by all operators. */
function makeTrainEStepCache(): TrainEStep {
  const cache = makeRefKeyedCache<MixDomTrainStats>();
  return (state, base) => {
    const e = state.extra;
    const ord = e.get(INDEL_ORDERING_SLOT)?.value;
    const fr = e.get(MIXDOM_SLOT_FREQ)?.value;
    const ex = e.get(MIXDOM_SLOT_EXCH)?.value;
    const ind = e.get(MIXDOM_SLOT_INDEL)?.value;
    const kap = e.get(MIXDOM_SLOT_KAPPA)?.value;
    const nu = e.get(MIXDOM_SLOT_NU)?.value;
    return cache([state.history, ord, fr, ex, ind, kap, nu], () => {
      const params = mixDomParamsFromSlots(base, e);
      const ordering = orderingFromExtra(e);
      const msa: MSAColumn[] = ordering ? mixdomColumnOrder(state.history, ordering) : BuildMSA(state.history);
      const inp = mixdomPrecompute(msa, state.history, params);
      const seg = mixdomSegmentPosteriors(inp);
      const domainQs = params.domains.map((d) => d.rateMatrix);
      const hr = holmesRubinMixDomEStep(state.history, msa, domainQs, seg.gamma);
      return { params, gamma: seg.gamma, eD: seg.eD, enDom: seg.enDom, perDomain: hr.perDomain };
    });
  };
}

// ============================================================================
// Per-domain substitution operators (data-informed M-H; reverse recomputes the
// E-step at the proposed state).  Mirror the C-mixture operators of cmixture.ts.
// ============================================================================

/** Per-domain equilibrium move: pick a domain `d` uniformly (symmetric ⇒ no domain term in logHR),
 *  resample a `K`-block of `π^{(d)}` from the uniformization-Dirichlet conditional of
 *  `\secref{subparamgibbs}` with domain d's γ-weighted statistics (RAW `Q=S·π` ⇒ ρ_ij=S_ij). */
class MixDomFreqOperator implements Move {
  readonly name = 'mixdomFreqGibbs';
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly kind = 'mh' as const;
  readonly descriptor: MoveDescriptor = mixdomTrainDescriptor({
    name: 'mixdomFreqGibbs', label: "per-domain equilibrium π^(d)", adapts: true,
    summary: 'Per-domain equilibrium move: resample a K-block of π^(d) from the uniformization-Dirichlet conditional (data-informed M-H).',
  });
  private K: number;
  private S: number;
  private nAdapt = 0;
  private lastTput = -1;
  private kDir = 1;
  /** Explicit adaptation state (block size K, concentration S, and the K-tuning counters) — all mutated
   *  by adapt(), so all must be checkpoint-serializable to survive a bit-exact resume. */
  serializeState(): { K: number; S: number; nAdapt: number; lastTput: number; kDir: number } {
    return { K: this.K, S: this.S, nAdapt: this.nAdapt, lastTput: this.lastTput, kDir: this.kDir };
  }
  restoreState(state: unknown): void {
    const s = state as { K: number; S: number; nAdapt: number; lastTput: number; kDir: number };
    this.K = s.K; this.S = s.S; this.nAdapt = s.nAdapt; this.lastTput = s.lastTput; this.kDir = s.kDir;
  }
  constructor(
    private readonly base: MixDomParams, private readonly ndom: number, private readonly A: number,
    private readonly aPi: Real, K0: number, S0: number, readonly weight: Real, private readonly eStep: TrainEStep,
  ) {
    this.K = Math.max(2, Math.min(A, Math.round(K0)));
    this.S = Math.max(2, S0);
  }
  private domQget(params: MixDomParams, d: number): (i: number, j: number) => number {
    const M = params.domains[d].rateMatrix.getMatrix();
    return (i, j) => M.get([i, j]) as number;
  }
  propose(state: ChainState, rng: () => number): { proposed: ChainState; logHR: Real } {
    const A = this.A;
    const stCur = this.eStep(state, this.base);
    const d = Math.min(this.ndom - 1, Math.floor(rng() * this.ndom));
    const piCur = stCur.params.domains[d].rateMatrix.getEqmProbs();
    const B = pickBlock(A, this.K, rng);
    const alphaFwd = uniformizationAlpha(A, this.aPi, stCur.perDomain[d], this.domQget(stCur.params, d), piCur);
    const { piNew, qCur, qNew } = proposeFreqSubSimplex(piCur, B, this.S, alphaFwd, rng);
    const frFull = mixDomSlotsFromParams(stCur.params).frequencies;
    const fNew = frFull.slice(); for (let i = 0; i < A; i++) fNew[d * A + i] = piNew[i];
    const patched = new Map(state.extra); patched.set(MIXDOM_SLOT_FREQ, { kind: 'RealArray', value: fNew });
    const proposed: ChainState = { history: state.history, extra: patched };
    const stNew = this.eStep(proposed, this.base);
    const alphaRev = uniformizationAlpha(A, this.aPi, stNew.perDomain[d], this.domQget(stNew.params, d), piNew);
    return { proposed, logHR: finiteOr(freqSubSimplexLogQ(qCur, B, this.S, alphaRev) - freqSubSimplexLogQ(qNew, B, this.S, alphaFwd)) };
  }
  adapt(a: { acceptanceRate: number }): void {
    this.S = Math.max(2, Math.min(5000, this.S * Util.exp(0.4 * (0.30 - a.acceptanceRate))));
    if (++this.nAdapt % 4 === 0) { const tput = this.K * a.acceptanceRate; if (tput < this.lastTput) this.kDir = -this.kDir; this.K = Math.max(2, Math.min(this.A, this.K + this.kDir)); this.lastTput = tput; }
  }
}

/** Per-domain exchangeability move: pick a domain `d` uniformly, resample a `K`-block of `S^{(d)}`
 *  from the CONJUGATE Gamma conditional `S_ij ~ Gamma(a_S+N^d_ij+N^d_ji, b_S+T^d_iπ^d_j+T^d_jπ^d_i)`
 *  (\eqref{eq:mixdom-exch}; RAW per-domain Q ⇒ the Gamma kernel is exact at native scale, the prior
 *  pseudocounts adding directly to the Holmes–Rubin sufficient statistics). */
class MixDomExchOperator implements Move {
  readonly name = 'mixdomExchGibbs';
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly kind = 'mh' as const;
  readonly descriptor: MoveDescriptor = mixdomTrainDescriptor({
    name: 'mixdomExchGibbs', label: "per-domain exchangeabilities S^(d)", adapts: true,
    summary: 'Per-domain exchangeability move: resample a K-block of S^(d) from the conjugate Gamma conditional (data-informed M-H).',
  });
  private readonly PAIRS: [number, number][];
  private readonly nExch: number;
  private K: number;
  /** Explicit adaptation state (the block size K, mutated by adapt()) — checkpoint-serializable so it
   *  cannot silently escape a resume. */
  serializeState(): { K: number } { return { K: this.K }; }
  restoreState(state: unknown): void { this.K = (state as { K: number }).K; }
  constructor(
    private readonly base: MixDomParams, private readonly ndom: number, A: number,
    private readonly aS: Real, private readonly bS: Real, K0: number, readonly weight: Real, private readonly eStep: TrainEStep,
  ) {
    this.PAIRS = exchPairs(A);
    this.nExch = this.PAIRS.length;
    this.K = Math.max(1, Math.min(this.nExch, Math.round(K0)));
  }
  /** Gamma shape/rate for pair `e` from domain d's stats at its own π^{(d)}. */
  private cond(e: number, st: HolmesRubinStats, pi: number[]): [number, number] {
    const [i, j] = this.PAIRS[e];
    return [this.aS + st.Nij[i][j] + st.Nij[j][i], this.bS + st.Ti[i] * pi[j] + st.Ti[j] * pi[i]];
  }
  propose(state: ChainState, rng: () => number): { proposed: ChainState; logHR: Real } {
    const stCur = this.eStep(state, this.base);
    const d = Math.min(this.ndom - 1, Math.floor(rng() * this.ndom));
    const piCur = stCur.params.domains[d].rateMatrix.getEqmProbs();
    const exFull = mixDomSlotsFromParams(stCur.params).exchangeabilities;   // ndom·nExch
    const dOff = d * this.nExch;
    const blk = pickBlock(this.nExch, this.K, rng);
    const domExchNew = exFull.slice(dOff, dOff + this.nExch);
    sampleGammaBlockInto(domExchNew, blk, (idx) => this.cond(idx, stCur.perDomain[d], piCur), rng);
    const exNew = exFull.slice(); for (let k = 0; k < this.nExch; k++) exNew[dOff + k] = domExchNew[k];
    const patched = new Map(state.extra); patched.set(MIXDOM_SLOT_EXCH, { kind: 'RealArray', value: exNew });
    const proposed: ChainState = { history: state.history, extra: patched };
    const stNew = this.eStep(proposed, this.base);
    const piNew = stNew.params.domains[d].rateMatrix.getEqmProbs();
    const domExchCur = exFull.slice(dOff, dOff + this.nExch);
    const logQfwd = gammaBlockLogQ(blk, domExchNew, (idx) => this.cond(idx, stCur.perDomain[d], piCur));
    const logQrev = gammaBlockLogQ(blk, domExchCur, (idx) => this.cond(idx, stNew.perDomain[d], piNew));
    return { proposed, logHR: finiteOr(logQrev - logQfwd) };
  }
  adapt(a: { acceptanceRate: number }): void {
    this.K = Math.max(1, Math.min(this.nExch, Math.round(this.K * Util.exp(0.5 * (a.acceptanceRate - 0.30)))));
  }
}

// ============================================================================
// Per-domain indel slides (prior-Metropolis; the runner adds the target ratio).
// Mirror ts/substmodels/indel-rates.ts IndelSlideOperator but on the per-domain
// [λ_d, μ_d] slot, picking a domain uniformly (symmetric ⇒ no domain term).
// ============================================================================

class MixDomIndelSlide implements Move {
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly kind = 'mh' as const;
  readonly descriptor: MoveDescriptor;
  constructor(
    readonly name: string, readonly weight: Real, private readonly base: MixDomParams, private readonly ndom: number,
    private sigma: Real,
    private readonly step: (lam: Real, mu: Real, z: Real, sigma: Real) => { lamN: Real; muN: Real; logHR: Real },
  ) {
    this.descriptor = paramSlideDescriptor({
      name, cliFlag: `--weight-${name}`, weightKey: `weight_${name}`, label: name, owner: 'mixdomTrain',
      summary: `Per-domain prior-Metropolis slide resampling the '${name}' indel-parameter axis.`,
      specRef: '\\secref{indelparam}',
    });
  }
  /** Explicit adaptation state (the slide width `sigma`, mutated by adapt()) — checkpoint-serializable
   *  so it cannot silently escape a resume. */
  serializeState(): { sigma: number } { return { sigma: this.sigma }; }
  restoreState(state: unknown): void { this.sigma = (state as { sigma: number }).sigma; }
  propose(state: ChainState, rng: () => number): { proposed: ChainState; logHR: Real } {
    const ind = (state.extra.get(MIXDOM_SLOT_INDEL)?.value as Real[] | undefined) ?? mixDomSlotsFromParams(this.base).indel;
    const d = Math.min(this.ndom - 1, Math.floor(rng() * this.ndom));
    const P = MIXDOM_INDEL_PER_DOMAIN;
    const { lamN, muN, logHR } = this.step(ind[d * P], ind[d * P + 1], sampleNormal(rng), this.sigma);
    const indNew = ind.slice(); indNew[d * P] = lamN; indNew[d * P + 1] = muN;
    const extra = new Map(state.extra); extra.set(MIXDOM_SLOT_INDEL, { kind: 'RealArray', value: indNew });
    return { proposed: { history: state.history, extra }, logHR };
  }
  adapt(a: { acceptanceRate: number }): void {
    this.sigma = clampSigma(this.sigma * Util.exp(a.acceptanceRate - 0.44));
  }
}

// ============================================================================
// Top-level moves (data-informed M-H).
// ============================================================================

/** Domain-distribution move: full-simplex `ν ~ Dirichlet(α_ν + E[n^dom])` (data-informed ⇒ reverse
 *  recomputes E[n^dom] at the proposed ν). */
class MixDomNuOperator implements Move {
  readonly name = 'mixdomNuGibbs';
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly kind = 'mh' as const;
  readonly descriptor: MoveDescriptor = mixdomTrainDescriptor({
    name: 'mixdomNuGibbs', label: 'domain distribution ν', adapts: false,
    summary: 'Domain-distribution move: full-simplex ν ~ Dirichlet(α_ν + E[n^dom]) (data-informed M-H).',
  });
  constructor(private readonly base: MixDomParams, private readonly alphaNu: Real, readonly weight: Real, private readonly eStep: TrainEStep) {}
  propose(state: ChainState, rng: () => number): { proposed: ChainState; logHR: Real } {
    const stCur = this.eStep(state, this.base);
    const aF = stCur.enDom.map((n) => this.alphaNu + n);
    const nuNew = sampleDirichlet(aF, rng);
    const patched = new Map(state.extra); patched.set(MIXDOM_SLOT_NU, { kind: 'RealArray', value: nuNew });
    const proposed: ChainState = { history: state.history, extra: patched };
    const stNew = this.eStep(proposed, this.base);
    const aR = stNew.enDom.map((n) => this.alphaNu + n);
    const nuCur = stCur.params.domDist;
    return { proposed, logHR: finiteOr(logDirichletDensity(nuCur, aR) - logDirichletDensity(nuNew, aF)) };
  }
}

/** Top-level κ_main move: `κ_main ~ Beta(a_κ + E[D], b_κ + 1)` (the geometric domain-count
 *  conditional, \eqref{eq:mixdom-partition-sum}; data-informed ⇒ reverse recomputes E[D] at κ'). */
class MixDomKappaMainOperator implements Move {
  readonly name = 'mixdomKappaMainGibbs';
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly kind = 'mh' as const;
  readonly descriptor: MoveDescriptor = mixdomTrainDescriptor({
    name: 'mixdomKappaMainGibbs', label: 'top-level κ_main', adapts: false,
    summary: 'Top-level κ_main move: κ_main ~ Beta(a_κ + E[D], b_κ + 1) (data-informed M-H).',
  });
  constructor(private readonly base: MixDomParams, private readonly aKap: Real, private readonly bKap: Real, readonly weight: Real, private readonly eStep: TrainEStep) {}
  propose(state: ChainState, rng: () => number): { proposed: ChainState; logHR: Real } {
    const stCur = this.eStep(state, this.base);
    const aF = this.aKap + stCur.eD, bF = this.bKap + 1;
    const kapNew = sampleBeta(aF, bF, rng);
    const patched = new Map(state.extra); patched.set(MIXDOM_SLOT_KAPPA, { kind: 'RealArray', value: [kapNew] });
    const proposed: ChainState = { history: state.history, extra: patched };
    const stNew = this.eStep(proposed, this.base);
    const aR = this.aKap + stNew.eD, bR = this.bKap + 1;
    const kapCur = stCur.params.kappaMain;
    return { proposed, logHR: finiteOr(logBetaPdf(kapCur, aR, bR) - logBetaPdf(kapNew, aF, bF)) };
  }
}

// ============================================================================
// The term.
// ============================================================================

export interface MixDomTrainOpts {
  /** Exp rate `h` of the per-domain λ prior (λ_d ~ Exp(h); the spec `\treehyper`).  Default 1. */
  lambdaPriorRate?: Real;
  /** Dirichlet prior pseudocount on each domain's equilibrium π^{(d)} (default 1). */
  aPi?: Real;
  /** Gamma prior on each per-domain exchangeability S^{(d)}_ij (default 1, 1). */
  aS?: Real; bS?: Real;
  /** Dirichlet prior pseudocount on the domain distribution ν (default 1). */
  alphaNu?: Real;
  /** Beta prior on κ_main (default 2, 2). */
  aKappa?: Real; bKappa?: Real;
  /** Per-group operator selection weights (default 1; 0 omits the operator). */
  weightFreq?: Real; weightExch?: Real; weightIndelKappa?: Real; weightIndelRate?: Real;
  weightNu?: Real; weightKappaMain?: Real;
  /** Initial frequency-block size K / concentration S (adapt; defaults 4 / 80). */
  freqBlockSize?: number; freqConc?: Real;
  /** Initial exchangeability-block size K (adapts; default 8). */
  exchBlockSize?: number;
  /** Initial indel slide widths (adapt; default 0.3). */
  indelKappaSigma?: Real; indelRateSigma?: Real;
}

/**
 * The MixDom parameter-training term (`\secref{mixdomtrain}`).  Extends the joint (H, ψ) MixDom
 * target {@link mixdomOrderedTarget} (which owns both likelihood factors, carries/marginalises the
 * within-gap ordering ψ, and folds the `mixdom.*` parameter slots before scoring) with the five
 * parameter-group operators and their priors.
 *
 * @param params      the base MixDom model — also the per-state fold base (a chain seeds at `params`
 *                    and the slots replace its parameters).
 * @param baseParams  the base TKF92 model defining the ψ path proposal / decoupled realign (passed
 *                    straight through to {@link mixdomOrderedTarget}).
 */
export function mixdomTrainTarget(params: MixDomParams, baseParams: TKF92Params, opts: MixDomTrainOpts = {}): LogTargetTerm {
  const base = mixdomOrderedTarget(params, baseParams);
  const ndom = params.domains.length;
  const A = params.domains[0].rateMatrix.getSize();
  const h = opts.lambdaPriorRate ?? 1;
  if (!(h > 0)) throw new Error(`mixdomTrainTarget: lambdaPriorRate must be > 0, got ${h}`);
  const aPi = opts.aPi ?? 1, aS = opts.aS ?? 1, bS = opts.bS ?? 1, alphaNu = opts.alphaNu ?? 1;
  const aKap = opts.aKappa ?? 2, bKap = opts.bKappa ?? 2;
  const baseSlots = mixDomSlotsFromParams(params);          // seed + prior fallback (slot-absent)
  const freqAlpha = new Array(A).fill(aPi);
  const nuAlpha = new Array(ndom).fill(alphaNu);
  const eStep = makeTrainEStepCache();                      // shared across operators

  // κ-slide: resample κ_d=λ_d/μ_d holding μ_d.  logit-Gaussian; Jacobian κ'(1−κ')/[κ(1−κ)].
  const kappaStep = (lam: Real, mu: Real, z: Real, sigma: Real) => {
    const kappa = lam / mu;
    const kappaN = expit(logit(kappa) + sigma * z);
    // W6.A-13 (#198): the HR in LOGIT space — `1 − κ` is never materialised. See
    // `kappaLogitSlideLogHR` for the identity and the measured table.
    return { lamN: kappaN * mu, muN: mu, logHR: kappaLogitSlideLogHR(kappa, sigma * z) };
  };
  // rate-slide: scale λ_d,μ_d by s=e^{σz} (κ_d preserved).  2-param scaling ⇒ s².
  const rateStep = (lam: Real, mu: Real, z: Real, sigma: Real) => {
    const s = Util.exp(sigma * z);
    return { lamN: lam * s, muN: mu * s, logHR: 2 * Util.log(s) };
  };

  const operators: Operator[] = [
    ...(base.operators ?? []),       // the indel.resampleOrdering ψ operator
    new MixDomFreqOperator(params, ndom, A, aPi, opts.freqBlockSize ?? 4, opts.freqConc ?? 80, opts.weightFreq ?? 1, eStep),
    new MixDomExchOperator(params, ndom, A, aS, bS, opts.exchBlockSize ?? 8, opts.weightExch ?? 1, eStep),
    new MixDomIndelSlide('mixdomIndelKappaSlide', opts.weightIndelKappa ?? 1, params, ndom, opts.indelKappaSigma ?? 0.3, kappaStep),
    new MixDomIndelSlide('mixdomIndelRateScale', opts.weightIndelRate ?? 1, params, ndom, opts.indelRateSigma ?? 0.3, rateStep),
    new MixDomNuOperator(params, alphaNu, opts.weightNu ?? 1, eStep),
    new MixDomKappaMainOperator(params, aKap, bKap, opts.weightKappaMain ?? 1, eStep),
  ].filter((op) => (op.weight ?? 0) > 0);

  /** The MixDom parameter prior at a state's `mixdom.*` slots (absent ⇒ the base value). */
  const paramPrior = (state: ChainState): Real => {
    const e = state.extra;
    const fr = (e.get(MIXDOM_SLOT_FREQ)?.value as Real[] | undefined) ?? baseSlots.frequencies;
    const ex = (e.get(MIXDOM_SLOT_EXCH)?.value as Real[] | undefined) ?? baseSlots.exchangeabilities;
    const ind = (e.get(MIXDOM_SLOT_INDEL)?.value as Real[] | undefined) ?? baseSlots.indel;
    const kap = (e.get(MIXDOM_SLOT_KAPPA)?.value as Real[] | undefined) ?? baseSlots.kappaMain;
    const nu = (e.get(MIXDOM_SLOT_NU)?.value as Real[] | undefined) ?? baseSlots.nu;
    let lp = 0;
    const P = MIXDOM_INDEL_PER_DOMAIN;
    for (let d = 0; d < ndom; d++) {
      // indel: λ_d ~ Exp(h), κ_d=λ_d/μ_d ~ U(0,1); stored-coord density incl. the λ/μ² Jacobian.
      const lam = ind[d * P], mu = ind[d * P + 1], kappa = mu > 0 ? lam / mu : -1;
      if (!(lam > 0 && mu > 0 && kappa > 0 && kappa < 1)) return -Infinity;
      lp += Util.log(h) - h * lam + Util.log(lam) - 2 * Util.log(mu);
      // π^{(d)} ~ Dirichlet(1).
      lp += logDirichletDensity(fr.slice(d * A, (d + 1) * A), freqAlpha);
    }
    // S^{(d)}_ij ~ Gamma(aS, bS) (all domains, all pairs).
    for (const s of ex) lp += logGammaPdf(s, aS, bS);
    // top-level: ν ~ Dirichlet(αν); κ_main ~ Beta(aκ, bκ).
    lp += logDirichletDensity(nu, nuAlpha);
    lp += logBetaPdf(kap[0], aKap, bKap);
    return lp;
  };

  return {
    ...base,
    name: 'mixdomTrain',
    stateSchema: [
      ...(base.stateSchema ?? []),
      { slotName: MIXDOM_SLOT_FREQ, kind: 'RealArray' },
      { slotName: MIXDOM_SLOT_EXCH, kind: 'RealArray' },
      { slotName: MIXDOM_SLOT_INDEL, kind: 'RealArray' },
      { slotName: MIXDOM_SLOT_KAPPA, kind: 'RealArray' },
      { slotName: MIXDOM_SLOT_NU, kind: 'RealArray' },
    ],
    sampleInitial: (rng, partial) => {
      const m = base.sampleInitial(rng, partial);      // seeds the indel.ordering slot
      m.set(MIXDOM_SLOT_FREQ, { kind: 'RealArray', value: [...baseSlots.frequencies] });
      m.set(MIXDOM_SLOT_EXCH, { kind: 'RealArray', value: [...baseSlots.exchangeabilities] });
      m.set(MIXDOM_SLOT_INDEL, { kind: 'RealArray', value: [...baseSlots.indel] });
      m.set(MIXDOM_SLOT_KAPPA, { kind: 'RealArray', value: [...baseSlots.kappaMain] });
      m.set(MIXDOM_SLOT_NU, { kind: 'RealArray', value: [...baseSlots.nu] });
      return m;
    },
    logProb: (state: ChainState) => base.logProb(state) + paramPrior(state),
    operators,
  };
}
