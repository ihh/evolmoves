/**
 * Dynfield FIELD-PARAMETER moves (`\secref{tkfdp-dynfield}`, LF-7): resample the latent-field
 * parameters that were fixed at construction in v1 — the site-class probabilities `piClass`, the
 * per-(class,field) stationaries `piField`, the field-selector prior `rho` (via its stick-breaking
 * sticks `betas`), and the F81-on-DP field rate `rhoChain`.  Each lives in a `dynfield.*` slot
 * ({@link readDynfieldParams}/{@link writeDynfieldParamSlots} in `dynfield-moves.ts`); the override
 * threads the live values to the moment-matching ELBO scorer, so a move on a slot moves the
 * likelihood and the runner's `(ΔLL + Δprior)` accounts the accept.
 *
 * Conventions (matching `cluster-moves.ts`):
 *   - `piClass` is CONJUGATE: the site-classes `c_s ~ Categorical(piClass)` are observed given the
 *     sampled assignment and the ELBO does not depend on `piClass`, so its full conditional is
 *     `Dirichlet(α + counts)` — an exact Gibbs draw (`kind:'gibbs'`, deterministic accept).
 *   - `piField` / `rho` / `rhoChain` enter the ELBO ⇒ MH (`kind:'mh'`): the operator returns ONLY
 *     the proposal log-ratio (incl. Jacobian); the runner adds `(ΔLL + Δprior)`.  Each MH op
 *     `adapt`s its step toward the 0.44 1-D random-walk acceptance target (Extension F).
 *
 * The PRIORs live in the term's `logProb` via {@link dynfieldFieldParamLogPrior} (so `Δprior`
 * sees them): flat `Dir(1)` on `piClass` + each `piField` row, `Beta(a,b)` on each stick, and a
 * `Gamma(shape,rate)` on `rhoChain`.  `S`/`eta` are not sampled in v1 (no prior contribution).
 *
 * All four are OPT-IN (the term defaults their weights to 0): they are benchmark-then-LaTeX, so
 * they ship dark until the field-parameter-move LaTeX amendment is approved.
 */
import { Real, RandomNumberGenerator } from './../mathutil';
import { ChainState, StateSlot, Operator, EffectClass } from '../priors';
import { buildClusterContext } from './cluster-likelihood';
import { sampleDirichlet, logDirichletDensity } from '../substmodels/gtr';
import { logGammaPdf, lgamma } from '../substmodels/block-gibbs';
import {
  readSiteClass, readDynfieldParams,
  DYNFIELD_PICLASS_SLOT, DYNFIELD_PIFIELD_SLOT, DYNFIELD_RHOBETAS_SLOT, DYNFIELD_RHOCHAIN_SLOT, DYNFIELD_S_SLOT,
} from './dynfield-moves';

/** Box–Muller standard normal. */
function sampleNormal(rng: RandomNumberGenerator): Real {
  const u1 = Math.max(rng(), 1e-300), u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}
/** Clamp an adaptive step into a sane range. */
function clampStep(s: Real): Real { return Math.min(10, Math.max(1e-3, s)); }
const logit = (p: Real): Real => Math.log(p / (1 - p));
const sigmoid = (x: Real): Real => 1 / (1 + Math.exp(-x));
/** log density of `Beta(x | a, b)`. */
function logBetaPdf(x: Real, a: Real, b: Real): Real {
  if (x <= 0 || x >= 1) return -Infinity;
  return (a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x) - (lgamma(a) + lgamma(b) - lgamma(a + b));
}

/** Prior hyperparameters for the field parameters (see {@link dynfieldFieldParamLogPrior}). */
export interface DynfieldFieldPriors {
  /** Dir concentration on `piClass` (default 1 = flat). */
  piClassConc?: Real;
  /** Dir concentration on each `piField` row (default 1 = flat). */
  piFieldConc?: Real;
  /** `Beta(a,b)` on each stick-breaking β (default 1,1 = uniform). */
  rhoBetaA?: Real;
  rhoBetaB?: Real;
  /** `Gamma(shape,rate)` on `rhoChain` (default 2,1). */
  rhoChainShape?: Real;
  rhoChainRate?: Real;
}

const filled = (n: number, v: number): Real[] => new Array<Real>(n).fill(v);

/** The field-parameter log-prior (folded into the term's `logProb` so the MH moves' `Δprior` sees
 *  it).  `undefined` field-param slots ⇒ 0 (a non-sampling state).  Returns `-Infinity` for an
 *  out-of-support value (the runner then rejects). */
export function dynfieldFieldParamLogPrior(extra: Map<string, StateSlot>, priors: DynfieldFieldPriors = {}): Real {
  const p = readDynfieldParams(extra);
  if (!p) return 0;
  const aPc = priors.piClassConc ?? 1, aPf = priors.piFieldConc ?? 1;
  const aB = priors.rhoBetaA ?? 1, bB = priors.rhoBetaB ?? 1;
  const shR = priors.rhoChainShape ?? 2, rtR = priors.rhoChainRate ?? 1;
  const Kc = p.piClass.length, L = p.rho.length, A = p.S.length;
  let lp = logDirichletDensity(p.piClass, filled(Kc, aPc));
  for (let c = 0; c < Kc; c++) for (let th = 0; th < L; th++) lp += logDirichletDensity(p.piField[c][th], filled(A, aPf));
  const betas = extra.get(DYNFIELD_RHOBETAS_SLOT)!.value as number[];
  for (const b of betas) lp += logBetaPdf(b, aB, bB);
  lp += logGammaPdf((p.rhoChain ?? 1), shR, rtR);
  return lp;
}

/** Options shared by the field-parameter operators. */
export interface DynfieldFieldMoveConfig { weight?: Real; priors?: DynfieldFieldPriors; }

/**
 * `dynfield.piClassGibbs` (`kind:'gibbs'`): the EXACT conjugate full conditional
 * `piClass ~ Dirichlet(α_piClass + counts)`, where `counts[c]` = #{columns assigned site-class c}.
 * The ELBO conditions on the site-classes (does not depend on `piClass`), so this is a true Gibbs
 * draw — accepted deterministically.
 */
export function piClassGibbsOperator(cfg: DynfieldFieldMoveConfig = {}): Operator {
  const aPc = cfg.priors?.piClassConc ?? 1;
  return {
    name: 'dynfield.piClassGibbs',
    constraints: { preserves: [] },
    effectClass: ['param'] as EffectClass[],
    kind: 'gibbs',
    weight: cfg.weight ?? 0,
    propose: (state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } => {
      const cur = state.extra.get(DYNFIELD_PICLASS_SLOT)?.value as number[] | undefined;
      if (!cur) throw new Error('dynfield.piClassGibbs: dynfield.piClass slot absent');
      const Kc = cur.length;
      const ctx = buildClusterContext(state.history);
      const sc = readSiteClass(state.extra);
      const counts = new Array<number>(Kc).fill(0);
      for (const col of ctx.msa) { const c = sc.get(ctx.colHash.get(col)!) ?? 0; if (c >= 0 && c < Kc) counts[c]++; }
      const alpha = counts.map((n) => aPc + n);
      const next = sampleDirichlet(alpha, rng);
      const extra = new Map(state.extra);
      extra.set(DYNFIELD_PICLASS_SLOT, { kind: 'RealArray', value: next });
      return { proposed: { history: state.history, extra }, logHR: 0 };
    },
  };
}

/**
 * `dynfield.rhoChainSlide` (`kind:'mh'`): multiplicative log-scale random walk on `rhoChain`
 * (`ρ' = ρ·e^{σz}`, `z~N(0,1)`).  Proposal log-ratio (incl. the log-transform Jacobian) = `σz`.
 */
export class RhoChainSlideOperator implements Operator {
  readonly name = 'dynfield.rhoChainSlide';
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly kind = 'mh' as const;
  constructor(private sigma: Real, readonly weight: Real) {}
  propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
    const cur = state.extra.get(DYNFIELD_RHOCHAIN_SLOT)?.value as number[] | undefined;
    if (!cur) throw new Error('dynfield.rhoChainSlide: dynfield.rhoChain slot absent');
    const z = this.sigma * sampleNormal(rng);
    const next = cur[0] * Math.exp(z);
    const extra = new Map(state.extra);
    extra.set(DYNFIELD_RHOCHAIN_SLOT, { kind: 'RealArray', value: [next] });
    return { proposed: { history: state.history, extra }, logHR: z };   // log(ρ'/ρ) = z
  }
  adapt(a: { acceptanceRate: number }): void { this.sigma = clampStep(this.sigma * Math.exp(a.acceptanceRate - 0.44)); }
}

/**
 * `dynfield.rhoBetaSlide` (`kind:'mh'`): pick one stick `β_i`, logit random walk
 * (`logit β' = logit β + σz`).  Proposal log-ratio (Jacobian of the logit RW on (0,1)) =
 * `log[β'(1−β')] − log[β(1−β)]`.  `rho = stickBreakingToRho(betas)` then feeds the ELBO.
 */
export class RhoBetaSlideOperator implements Operator {
  readonly name = 'dynfield.rhoBetaSlide';
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly kind = 'mh' as const;
  constructor(private sigma: Real, readonly weight: Real) {}
  propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
    const cur = state.extra.get(DYNFIELD_RHOBETAS_SLOT)?.value as number[] | undefined;
    if (!cur) throw new Error('dynfield.rhoBetaSlide: dynfield.rhoBetas slot absent');
    if (cur.length === 0) return { proposed: state, logHR: 0 };   // L=1 ⇒ no sticks to move
    const i = Math.min(cur.length - 1, Math.floor(rng() * cur.length));
    const b = cur[i];
    const bNew = sigmoid(logit(b) + this.sigma * sampleNormal(rng));
    const next = cur.slice();
    next[i] = bNew;
    const extra = new Map(state.extra);
    extra.set(DYNFIELD_RHOBETAS_SLOT, { kind: 'RealArray', value: next });
    const logHR = (Math.log(bNew) + Math.log(1 - bNew)) - (Math.log(b) + Math.log(1 - b));
    return { proposed: { history: state.history, extra }, logHR };
  }
  adapt(a: { acceptanceRate: number }): void { this.sigma = clampStep(this.sigma * Math.exp(a.acceptanceRate - 0.44)); }
}

/**
 * `dynfield.piFieldSlide` (`kind:'mh'`): pick one `(class, field)` row of `piField` and propose a
 * new simplex from a Dirichlet centred on the current row, `π' ~ Dir(κ·π)`.  Proposal log-ratio =
 * `logDir(π; κπ') − logDir(π'; κπ)`.  Higher `κ` ⇒ smaller steps; `adapt` tunes `κ` toward 0.44.
 */
export class PiFieldSlideOperator implements Operator {
  readonly name = 'dynfield.piFieldSlide';
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly kind = 'mh' as const;
  constructor(private kappa: Real, readonly weight: Real) {}
  propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
    const flat = state.extra.get(DYNFIELD_PIFIELD_SLOT)?.value as number[] | undefined;
    if (!flat) throw new Error('dynfield.piFieldSlide: dynfield.piField slot absent');
    const Kc = (state.extra.get(DYNFIELD_PICLASS_SLOT)!.value as number[]).length;
    const A = Math.round(Math.sqrt((state.extra.get(DYNFIELD_S_SLOT)!.value as number[]).length));
    const nRows = Kc * (flat.length / (Kc * A));   // = Kc·L
    const row = Math.min(nRows - 1, Math.floor(rng() * nRows));
    const off = row * A;
    const piCur = flat.slice(off, off + A);
    const alphaF = piCur.map((x) => this.kappa * x);
    const piNew = sampleDirichlet(alphaF, rng);
    const alphaR = piNew.map((x) => this.kappa * x);
    const next = flat.slice();
    for (let a = 0; a < A; a++) next[off + a] = piNew[a];
    const extra = new Map(state.extra);
    extra.set(DYNFIELD_PIFIELD_SLOT, { kind: 'RealArray', value: next });
    const logHR = logDirichletDensity(piCur, alphaR) - logDirichletDensity(piNew, alphaF);
    return { proposed: { history: state.history, extra }, logHR };
  }
  // Dirichlet-proposal concentration: LOWER κ = bigger steps, so adapt INVERTED vs an additive σ.
  adapt(a: { acceptanceRate: number }): void { this.kappa = Math.min(1e4, Math.max(1, this.kappa * Math.exp(0.44 - a.acceptanceRate))); }
}
