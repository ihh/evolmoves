/**
 * Dynfield FIELD-PARAMETER moves (`\secref{tkfdp-dynfield}`, Increment A) — the ARCHETYPE-DP
 * parameter samplers.  The free per-(class,field) stationary tensor `piField` is now the
 * archetype indirection `piField[c][θ] = piArch[archAssign[c][θ]]`, so the sampled field params are:
 *
 *   - `piClass`   — CONJUGATE Dirichlet-Gibbs (`piClassGibbs`, unchanged; the site-classes are
 *                   observed given the assignment and the ELBO does not depend on piClass).
 *   - `piArch[k]` — the DB-EXACT TEMPERED BLOCK HR-GIBBS ({@link PiArchBlockGibbsOperator}): the
 *                   secret-destination augmentation gives the exact conjugate `π^(k)~Dir(α_prior +
 *                   N^(k))` with state-entry counts `N^(k)` from the closed-form HR E-step
 *                   (`dynfield-hr.ts`); the K-subset sub-simplex proposal is TEMPERED (fixed
 *                   data-size-independent concentration S) and METROPOLIZED — **`kind:'mh'`, NEVER
 *                   `kind:'gibbs'`** (landmine #1: tempering lives in the proposal Q; a Gibbs accept
 *                   would sample the wrong tempered target).  Reuses `block-gibbs.ts`
 *                   (`pickBlock`/`proposeFreqSubSimplex`/`freqSubSimplexLogQ`/`subSimplexBlockAlpha`).
 *   - `rhoChain`  — CONJUGATE Gamma-Gibbs ({@link rhoChainGibbsOperator}, `ρ_chain~Gamma(a+ΣN_θ,
 *                   b+ΣT)`, a pure jump-process Gamma-Poisson — no tempering needed); the
 *                   multiplicative slide ({@link RhoChainSlideOperator}) is kept available.
 *   - `arch(c,θ)` — counts-based categorical Gibbs sweep ({@link archReassignGibbsOperator}).
 *   - `ρ_arch`    — Beta-TSB conjugate Gibbs ({@link rhoArchTsbGibbsOperator}).
 *   - `rho` / betas — TSB-Beta MH ({@link RhoBetaSlideOperator}, unchanged, folds through the ELBO).
 *
 * The PRIORs live in the term's `logProb` via {@link dynfieldFieldParamLogPrior}: `Dir(α_piClass)`
 * on `piClass`, `Dir(α_prior)` on each ARCHETYPE `piArch[k]`, the archetype-assignment categorical
 * `Σ log ρ_arch[arch]`, the TSB `Beta(1,α_arch)` on the ρ_arch sticks, `Beta(a,b)` on the field
 * sticks, and `Gamma(shape,rate)` on `rhoChain`.  `S`/`eta` are not sampled (no prior contribution).
 */
import { Real, RandomNumberGenerator } from './../mathutil';
import { ChainState, StateSlot, Operator, EffectClass } from '../priors';
import { History } from '../history';
import { buildClusterContext } from './cluster-likelihood';
import { sampleDirichlet, logDirichletDensity } from '../substmodels/gtr';
import {
  logGammaPdf, lgamma, sampleGamma, pickBlock, makeRefKeyedCache,
  proposeFreqSubSimplex, freqSubSimplexLogQ,
} from '../substmodels/block-gibbs';
import {
  readSiteClass, readDynfieldParams, readArchState, DynfieldParams,
  DYNFIELD_PICLASS_SLOT, DYNFIELD_PIARCH_SLOT, DYNFIELD_ARCHASSIGN_SLOT, DYNFIELD_RHOARCH_SLOT,
  DYNFIELD_ALPHAARCH_SLOT, DYNFIELD_RHOBETAS_SLOT, DYNFIELD_RHOCHAIN_SLOT,
  DYNFIELD_FIELDRATE_SLOT, DYNFIELD_SITERATE_SLOT,
} from './dynfield-moves';
import { archStickBreakingToRho, archRow } from './dynfield-archetype';
import { collectBlockCherries, blockClusterCherry } from './dynfield-hr-accum';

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
  /** Dir concentration on each `piField`/archetype row `piArch[k]` (default 1 = flat).
   *  (Legacy alias `piFieldConc` still accepted for the SBC driver; `piArchConc` takes precedence.) */
  piFieldConc?: Real;
  piArchConc?: Real;
  /** `Beta(a,b)` on each field stick-breaking β (default 1,1 = uniform). */
  rhoBetaA?: Real;
  rhoBetaB?: Real;
  /** `Gamma(shape,rate)` on `rhoChain` (default 2,1). */
  rhoChainShape?: Real;
  rhoChainRate?: Real;
  /** Increment B — `Gamma(shape,rate)` on the field-flip-rate Γ shape `α_γ` (default 2,1) and
   *  `Beta(a,b)` on the invariant-atom mass `p_inv` (default 1,1 = uniform). */
  fieldRateAlphaShape?: Real;
  fieldRateAlphaRate?: Real;
  fieldRatePinvA?: Real;
  fieldRatePinvB?: Real;
  /** Increment C — `Gamma(shape,rate)` on the site-rate Γ shape `α_γ^site` (default 2,1) and
   *  `Beta(a,b)` on the witness-site invariant-atom mass `p_inv^site` (default 1,1 = uniform). */
  siteRateAlphaShape?: Real;
  siteRateAlphaRate?: Real;
  siteRatePinvA?: Real;
  siteRatePinvB?: Real;
}

const filled = (n: number, v: number): Real[] => new Array<Real>(n).fill(v);

/** The field-parameter log-prior (folded into the term's `logProb` so the MH/Gibbs moves' `Δprior`
 *  sees it).  `undefined` field-param slots ⇒ 0.  Returns `-Infinity` for an out-of-support value. */
export function dynfieldFieldParamLogPrior(extra: Map<string, StateSlot>, priors: DynfieldFieldPriors = {}): Real {
  const p = readDynfieldParams(extra);
  if (!p) return 0;
  const arch = p.arch!;
  const A = p.S.length;
  const Ka = Math.round(arch.piArchFlat.length / A);
  const aPc = priors.piClassConc ?? 1;
  const aPa = priors.piArchConc ?? priors.piFieldConc ?? 0.5;   // archetype-stationary Dirichlet base: SPARSE 0.5 (deliberate — keeps archetypes distinct; a flat/Laplace base blurs+collapses them). The α<1 fractional-count NaN hazard is handled by clamping α+count (subSimplexBlockAlpha + logDirichletDensity x-clamp), NOT by inflating α.
  const aB = priors.rhoBetaA ?? 1, bB = priors.rhoBetaB ?? 1;
  const shR = priors.rhoChainShape ?? 2, rtR = priors.rhoChainRate ?? 1;
  let lp = logDirichletDensity(p.piClass, filled(p.piClass.length, aPc));
  // Dir(α_prior) on each ARCHETYPE simplex (under the identity master reduction, K_a = K_c·L and
  // each row is used once, so this equals Σ_{c,θ} logDir(piField row) — bit-identical).
  for (let k = 0; k < Ka; k++) lp += logDirichletDensity(archRow(arch.piArchFlat, k, A), filled(A, aPa));
  // Archetype-assignment categorical prior Σ_{c,θ} log ρ_arch[arch(c,θ)].
  for (const k of arch.archAssignFlat) lp += Math.log(Math.max(arch.rhoArch[Math.round(k)], 1e-300));
  // TSB Beta(1, α_arch) prior on the ρ_arch sticks (reconstruct from ρ_arch).
  const archBetas = rhoArchToBetas(arch.rhoArch);
  for (const b of archBetas) lp += logBetaPdf(b, 1, arch.alphaArch);
  // Field sticks (rho) Beta prior + rhoChain Gamma.
  const betas = extra.get(DYNFIELD_RHOBETAS_SLOT)!.value as number[];
  for (const b of betas) lp += logBetaPdf(b, aB, bB);
  lp += logGammaPdf((p.rhoChain ?? 1), shR, rtR);
  // Increment B/C — the field-rate + site-rate Γ+I hyperparameter priors (α_γ Gamma + p_inv Beta).
  // Only scored when the AXIS IS ACTIVE (K>1 or p_inv>0): at the off default (K=1, p_inv=0) the
  // hyperparameters are fixed constants, so omitting their (constant) prior densities keeps the term's
  // logProb BIT-IDENTICAL to Increment A (the master reduction).  Once an axis is on, α_γ / p_inv are
  // sampled by their RW moves and their Δprior must be seen here.
  const fr = extra.get(DYNFIELD_FIELDRATE_SLOT)?.value as number[] | undefined;
  if (fr && (Math.round(fr[0]) > 1 || fr[2] > 0)) {
    lp += logGammaPdf(fr[1], priors.fieldRateAlphaShape ?? 2, priors.fieldRateAlphaRate ?? 1);
    if (fr[2] > 0 && fr[2] < 1) lp += logBetaPdf(fr[2], priors.fieldRatePinvA ?? 1, priors.fieldRatePinvB ?? 1);
  }
  const sr = extra.get(DYNFIELD_SITERATE_SLOT)?.value as number[] | undefined;
  if (sr && (Math.round(sr[0]) > 1 || sr[2] > 0)) {
    lp += logGammaPdf(sr[1], priors.siteRateAlphaShape ?? 2, priors.siteRateAlphaRate ?? 1);
    if (sr[2] > 0 && sr[2] < 1) lp += logBetaPdf(sr[2], priors.siteRatePinvA ?? 1, priors.siteRatePinvB ?? 1);
  }
  return lp;
}

/** Invert the archetype TSB: ρ_arch (length K_a) → the K_a−1 sticks. */
function rhoArchToBetas(rhoArch: Real[]): Real[] {
  const Ka = rhoArch.length, betas = new Array<Real>(Math.max(0, Ka - 1)).fill(0);
  let remaining = 1;
  for (let i = 0; i < Ka - 1; i++) { const b = remaining > 1e-300 ? rhoArch[i] / remaining : 0.5; betas[i] = Math.min(1 - 1e-12, Math.max(1e-12, b)); remaining -= rhoArch[i]; }
  return betas;
}

/** Options shared by the field-parameter operators. */
export interface DynfieldFieldMoveConfig { weight?: Real; priors?: DynfieldFieldPriors; }

/**
 * `dynfield.piClassGibbs` (`kind:'gibbs'`): the EXACT conjugate full conditional
 * `piClass ~ Dirichlet(α_piClass + counts)`, `counts[c]` = #{columns assigned site-class c}. */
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

// ── The tempered block HR-Gibbs on the archetype simplices π^(k) (DB-exact) ─────────────────────

/** The per-archetype pooled state-entry counts + P_obs from the closed-form HR E-step over every
 *  coupled cherry in the history (the multinomial vote of the secret-destination augmentation). */
type EStepCache = (h: History, piArchKey: Real[], archAssignKey: Real[], rhoKey: Real[], rhoChainKey: number,
                   siteClassKey: unknown, partitionKey: unknown) => Real[][];
/** Object-identity-keyed memo of the E-step counts `N^(k)` (all slot arrays replaced, never mutated,
 *  on an accept, so a hit means the inputs are byte-identical and the counts exact). */
function makeArchEStepCache(): (keys: readonly unknown[], compute: () => Real[][]) => Real[][] {
  return makeRefKeyedCache<Real[][]>();
}

/**
 * `dynfield.piArchBlockGibbs` (`kind:'mh'`): the DB-exact tempered block HR-Gibbs on the archetype
 * simplices `piArch[k]`.  Pick one archetype k (round-robin over K_a) and a K-subset of its A
 * components; the state-entry counts `N^(k)` from the closed-form HR E-step give the exact augmented
 * conditional `α^(k) = α_prior + N^(k)`.  Propose the within-block sub-simplex from `Dir(S·α̂_B)` and
 * METROPOLIZE via `logHR = logDir(q_cur | S·α̂_B(N_proposed)) − logDir(q_new | S·α̂_B(N_current))`,
 * the reverse E-step recomputed at the proposed state (block total + complement held fixed ⇒
 * Jacobians cancel).  **kind:'mh'** — tempering (the fixed concentration S) lives in the proposal Q.
 */
export class PiArchBlockGibbsOperator implements Operator {
  readonly name = 'dynfield.piArchBlockGibbs';
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly kind = 'mh' as const;
  private K: number;
  private S: number;
  private nAdapt = 0;
  private lastTput = -1;
  private kDir = 1;
  private nextArch = 0;
  private readonly eStep = makeArchEStepCache();
  constructor(private readonly A: number, private readonly alphaPrior: Real, K0: number, S0: number, readonly weight: Real) {
    this.K = Math.max(2, Math.min(A, Math.round(K0)));
    this.S = Math.max(2, S0);
  }

  /** Pooled per-archetype state-entry counts `N^(k)` over every coupled cherry (memoised). */
  private counts(state: ChainState): Real[][] {
    const arch = readArchState(state.extra)!;
    const p = readDynfieldParams(state.extra)!;
    const partSlot = state.extra.get('column.partition');
    const scSlot = state.extra.get('column.siteClass');
    return this.eStep([state.history, arch.piArchFlat, arch.archAssignFlat, p.rho, p.rhoChain, partSlot, scSlot],
      () => accumArchStateEntryCounts(state, p));
  }

  propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
    const arch = readArchState(state.extra);
    if (!arch) throw new Error('dynfield.piArchBlockGibbs: dynfield.piArch slot absent');
    const A = this.A;
    const Ka = Math.round(arch.piArchFlat.length / A);
    const k = this.nextArch % Ka; this.nextArch = (this.nextArch + 1) % Ka;
    const NcurAll = this.counts(state);
    const piCur = archRow(arch.piArchFlat, k, A);
    const alphaFwd = NcurAll[k].map((n) => this.alphaPrior + n);
    const B = pickBlock(A, this.K, rng);
    const { piNew, qCur, qNew } = proposeFreqSubSimplex(piCur, B, this.S, alphaFwd, rng);
    // Write the proposed archetype row.
    const piArchNew = arch.piArchFlat.slice();
    for (let a = 0; a < A; a++) piArchNew[k * A + a] = piNew[a];
    const extra = new Map(state.extra);
    extra.set(DYNFIELD_PIARCH_SLOT, { kind: 'RealArray', value: piArchNew });
    const proposed: ChainState = { history: state.history, extra };
    // Reverse E-step at the proposed state.
    const pNew = readDynfieldParams(extra)!;
    const NnewAll = this.eStep([proposed.history, piArchNew, arch.archAssignFlat, pNew.rho, pNew.rhoChain, extra.get('column.partition'), extra.get('column.siteClass')],
      () => accumArchStateEntryCounts(proposed, pNew));
    const alphaRev = NnewAll[k].map((n) => this.alphaPrior + n);
    const logHR = freqSubSimplexLogQ(qCur, B, this.S, alphaRev) - freqSubSimplexLogQ(qNew, B, this.S, alphaFwd);
    return { proposed, logHR: Number.isFinite(logHR) ? logHR : -Infinity };
  }
  // S → target 0.30 accept; K → throughput (K·accept) hill-climb (mirrors FreqBlockOperator).
  adapt(a: { acceptanceRate: number }): void {
    this.S = Math.max(2, Math.min(5000, this.S * Math.exp(0.4 * (0.30 - a.acceptanceRate))));
    if (++this.nAdapt % 4 === 0) { const tput = this.K * a.acceptanceRate; if (tput < this.lastTput) this.kDir = -this.kDir; this.K = Math.max(2, Math.min(this.A, this.K + this.kDir)); this.lastTput = tput; }
  }
}

/** Pooled per-archetype state-entry counts `N^(k)` (JOINT × P_obs summed over cherries, then
 *  normalised by the pooled P_obs) over the coupled blocks of the state.  A singleton block (m=1) is
 *  the covarion-like latent-field singleton and DOES contribute (every column casts its π-vote). */
export function accumArchStateEntryCounts(state: ChainState, p: DynfieldParams): Real[][] {
  const arch = p.arch!;
  const A = p.S.length;
  const Ka = Math.round(arch.piArchFlat.length / A);
  const piArch = Array.from({ length: Ka }, (_u, k) => archRow(arch.piArchFlat, k, A));
  const archAssign = materialiseArchAssign(arch.archAssignFlat, p.piClass.length, p.rho.length);
  const cherries = collectBlockCherries(state);
  const Nacc: Real[][] = Array.from({ length: Ka }, () => new Array<Real>(A).fill(0));
  let Pobs = 0;
  for (const ch of cherries) {
    const st = blockClusterCherry(ch, p.rho, p.rhoChain ?? 1, piArch, archAssign, p.S);
    if (!(st.Pobs > 0)) continue;
    Pobs += st.Pobs;
    for (let k = 0; k < Ka; k++) for (let a = 0; a < A; a++) {
      let colIn = 0; for (let i = 0; i < A; i++) colIn += st.U[k][i][a];
      Nacc[k][a] += st.V[k][a] + colIn;
    }
  }
  // Normalise by the pooled P_obs (the joint stats are × P_obs).
  if (Pobs > 0) for (let k = 0; k < Ka; k++) for (let a = 0; a < A; a++) Nacc[k][a] /= Pobs;
  return Nacc;
}

/** `(K_c·L)` flat integer archAssign → `(K_c)(L)` matrix. */
export function materialiseArchAssign(flat: Real[], Kc: number, L: number): number[][] {
  const out: number[][] = [];
  for (let c = 0; c < Kc; c++) { out.push([]); for (let th = 0; th < L; th++) out[c].push(Math.round(flat[c * L + th])); }
  return out;
}

// ── ρ_chain conjugate Gamma-Gibbs + the multiplicative slide ────────────────────────────────────

/** Pooled HR field-side statistics `Σ N_θ` (expected jumps) + `Σ T` (total field dwell = branch
 *  length per cherry), both normalised by the pooled P_obs, at the given (materialised) state. */
function rhoChainStats(state: ChainState, p: DynfieldParams): { N: Real; T: Real } {
  const arch = p.arch!;
  const A = p.S.length, Ka = Math.round(arch.piArchFlat.length / A);
  const piArch = Array.from({ length: Ka }, (_u, k) => archRow(arch.piArchFlat, k, A));
  const archAssign = materialiseArchAssign(arch.archAssignFlat, p.piClass.length, p.rho.length);
  const cherries = collectBlockCherries(state);
  let Pobs = 0, Nsum = 0, Tsum = 0;
  for (const ch of cherries) {
    const st = blockClusterCherry(ch, p.rho, p.rhoChain ?? 1, piArch, archAssign, p.S);
    if (!(st.Pobs > 0)) continue;
    Pobs += st.Pobs; Nsum += st.Ntheta; Tsum += st.Pobs * ch.t;
  }
  return { N: Pobs > 0 ? Nsum / Pobs : 0, T: Pobs > 0 ? Tsum / Pobs : 0 };
}

/**
 * `dynfield.rhoChainGibbs` (`kind:'mh'`): a DATA-INFORMED Gamma proposal for `ρ_chain`, METROPOLIZED.
 * The bridge-conditional HR gives the EXPECTED field-jump count `Σ N_θ(ρ)` and total dwell `Σ T`, so
 * the conjugate `Gamma(a + Σ N_θ(ρ), b + Σ T)` is the EM M-step's implied conditional — a good
 * PROPOSAL, but not the exact full conditional (it conditions on the current ρ to compute the
 * EXPECTED statistics; the true conditional needs the AUGMENTED trajectory).  So we treat it as an
 * MH proposal `q(ρ'|ρ) = Gamma(ρ'; a+Σ N_θ(ρ), b+Σ T)`, recompute the reverse E-step at ρ', and
 * return `logHR = log q(ρ|ρ') − log q(ρ'|ρ)`; the runner adds `(ΔLL + Δprior)`.  This is
 * DB-exact for the true `ρ_chain | data` posterior (the E-step-informed proposal only affects
 * mixing) — the same firewall as the π^(k) block move, NOT the biased `kind:'gibbs'` M-step draw.
 */
export function rhoChainGibbsOperator(cfg: { weight?: Real; priorShape?: Real; priorRate?: Real } = {}): Operator {
  const aR = cfg.priorShape ?? 2, bR = cfg.priorRate ?? 1;
  return {
    name: 'dynfield.rhoChainGibbs',
    constraints: { preserves: [] },
    effectClass: ['param'] as EffectClass[],
    kind: 'mh',
    weight: cfg.weight ?? 0,
    propose: (state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } => {
      const cur = state.extra.get(DYNFIELD_RHOCHAIN_SLOT)?.value as number[] | undefined;
      if (!cur) throw new Error('dynfield.rhoChainGibbs: dynfield.rhoChain slot absent');
      const pCur = readDynfieldParams(state.extra)!;
      const { N: Ncur, T } = rhoChainStats(state, pCur);
      const shFwd = aR + Ncur, rtFwd = bR + T;
      const next = Math.max(1e-12, sampleGamma(shFwd, rtFwd, rng));
      const extra = new Map(state.extra);
      extra.set(DYNFIELD_RHOCHAIN_SLOT, { kind: 'RealArray', value: [next] });
      const proposed: ChainState = { history: state.history, extra };
      const pNew = readDynfieldParams(extra)!;
      const { N: Nnew } = rhoChainStats(proposed, pNew);   // reverse E-step at ρ' (T is ρ-independent)
      const shRev = aR + Nnew, rtRev = bR + T;
      const logQfwd = logGammaPdf(next, shFwd, rtFwd);
      const logQrev = logGammaPdf(cur[0], shRev, rtRev);
      const logHR = logQrev - logQfwd;
      return { proposed, logHR: Number.isFinite(logHR) ? logHR : -Infinity };
    },
  };
}

/**
 * `dynfield.rhoChainSlide` (`kind:'mh'`): multiplicative log-scale random walk on `rhoChain`. */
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

// ── Archetype-assignment reassign Gibbs + ρ_arch TSB conjugate Gibbs ─────────────────────────────

/**
 * `dynfield.archReassignGibbs` (`kind:'gibbs'`): resample each `arch(c,θ)` from its counts-based
 * full conditional `q(arch=k) ∝ ρ_arch[k]·∏_a π^(k)[a]^{N[c,θ,a]}` (`archetypes.py:soft_arch_posterior`),
 * where `N[c,θ,a]` are the per-(c,θ) EXPECTED state-entry counts (the HR E-step, split per (c,θ)).
 *
 * SCOPE: like the ρ_chain / π^(k) M-steps, this categorical Gibbs conditions on the EXPECTED counts
 * at the current state, so it is an EXACT Gibbs draw only in the F81 limit (off-F81 it is a
 * counts-based approximation — L4).  It is OFF by default in the load-bearing gates (archAssign held
 * at identity), and OFF in the SBC (which fixes the archetype ↔ (c,θ) map).  A DB-exact off-F81
 * archetype reassignment (a marginal-consistent categorical, or a metropolized variant) is a named
 * follow-up alongside the Γ+I rate axes B/C. */
export function archReassignGibbsOperator(cfg: { weight?: Real } = {}): Operator {
  return {
    name: 'dynfield.archReassignGibbs',
    constraints: { preserves: [] },
    effectClass: ['param'] as EffectClass[],
    kind: 'gibbs',
    weight: cfg.weight ?? 0,
    propose: (state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } => {
      const arch = readArchState(state.extra);
      if (!arch) throw new Error('dynfield.archReassignGibbs: dynfield.piArch slot absent');
      const p = readDynfieldParams(state.extra)!;
      const A = p.S.length, Ka = Math.round(arch.piArchFlat.length / A);
      const Kc = p.piClass.length, L = p.rho.length;
      const piArch = Array.from({ length: Ka }, (_u, k) => archRow(arch.piArchFlat, k, A));
      const logRhoArch = arch.rhoArch.map((r) => Math.log(Math.max(r, 1e-300)));
      const logPiArch = piArch.map((row) => row.map((v) => Math.log(Math.max(v, 1e-300))));
      // Per-(c,θ) state-entry counts N[c,θ,a] under the CURRENT assignment.
      const Ncth = accumPerCthCounts(state, p);
      const newAssign = arch.archAssignFlat.slice();
      for (let c = 0; c < Kc; c++) for (let th = 0; th < L; th++) {
        const Nrow = Ncth[c][th];
        const logW = new Array<Real>(Ka);
        for (let k = 0; k < Ka; k++) { let ll = logRhoArch[k]; for (let a = 0; a < A; a++) ll += Nrow[a] * logPiArch[k][a]; logW[k] = ll; }
        newAssign[c * L + th] = drawCategoricalLogW(logW, rng);
      }
      const extra = new Map(state.extra);
      extra.set(DYNFIELD_ARCHASSIGN_SLOT, { kind: 'RealArray', value: newAssign });
      return { proposed: { history: state.history, extra }, logHR: 0 };
    },
  };
}

/**
 * `dynfield.rhoArchTsbGibbs` (`kind:'gibbs'`): the Beta-TSB conjugate posterior on the archetype
 * stick-breaking weights given the assignment counts `n_k = #{(c,θ): arch=k}`
 * (`archetypes.py:update_rho_arch_tsb`), sampling each stick `β_i ~ Beta(1 + n_i, α_arch + Σ_{j>i} n_j)`. */
export function rhoArchTsbGibbsOperator(cfg: { weight?: Real } = {}): Operator {
  return {
    name: 'dynfield.rhoArchTsbGibbs',
    constraints: { preserves: [] },
    effectClass: ['param'] as EffectClass[],
    kind: 'gibbs',
    weight: cfg.weight ?? 0,
    propose: (state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } => {
      const arch = readArchState(state.extra);
      if (!arch) throw new Error('dynfield.rhoArchTsbGibbs: dynfield.rhoArch slot absent');
      const Ka = arch.rhoArch.length;
      const counts = new Array<number>(Ka).fill(0);
      for (const k of arch.archAssignFlat) counts[Math.round(k)]++;
      const betas = new Array<Real>(Math.max(0, Ka - 1)).fill(0);
      const suffixArr = new Array<number>(Ka - 1).fill(0);   // suffixArr[i] = Σ_{j>i} n_j.
      let cumul = counts[Ka - 1];
      for (let i = Ka - 2; i >= 0; i--) { suffixArr[i] = cumul; cumul += counts[i]; }
      for (let i = 0; i < Ka - 1; i++) {
        const a = 1 + counts[i], b = arch.alphaArch + suffixArr[i];
        const x = sampleGamma(a, 1, rng), y = sampleGamma(b, 1, rng);
        betas[i] = Math.min(1 - 1e-12, Math.max(1e-12, x / (x + y)));
      }
      const rhoArch = archStickBreakingToRho(betas);
      const extra = new Map(state.extra);
      extra.set(DYNFIELD_RHOARCH_SLOT, { kind: 'RealArray', value: rhoArch });
      return { proposed: { history: state.history, extra }, logHR: 0 };
    },
  };
}

// ── The field-selector stick RW (unchanged: folds through the ELBO) ─────────────────────────────

/**
 * `dynfield.rhoBetaSlide` (`kind:'mh'`): pick one field stick `β_i`, logit random walk. */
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

// ── Increment B/C rate-mixture hyperparameter RW-MH moves (α_γ multiplicative, p_inv logit) ──────
//
// The field-rate (B) + site-rate (C) Γ+I mixtures are MARGINALISED in the block likelihood (a
// discrete sum), so the ONLY sampled degrees of freedom are the scalar hyperparameters α_γ (the Γ
// shape) and p_inv (the invariant-atom mass) — one pair per axis.  These are ordinary reversible
// scalar-RW MH moves (mirroring RhoChainSlide's multiplicative log-RW and RhoBetaSlide's logit-RW):
// the Δprior sits in the term's logProb ({@link dynfieldFieldParamLogPrior}) and ΔLL in the
// marginalised scorer, so DB is the standard scalar-RW-MH argument — NO augmentation (the RASER-ν
// analog).  All `kind:'mh'`, 1-D scalars; no tempering (only the simplex block move is tempered).
//
// A move is INERT (self-reject, logHR 0) when its axis' slot is absent — additive/off-by-default.

/** Multiplicative log-scale random walk on the Γ shape `α_γ` in a `dynfield.{field,site}Rate` slot
 *  (`[K, α_γ, p_inv]`).  `log α' = log α + σ·z` ⇒ Jacobian `log(α'/α) = z`. */
function rateAlphaSlide(name: string, slot: string, sigma0: Real, weight: Real): Operator {
  let sigma = sigma0;
  return {
    name,
    constraints: { preserves: [] },
    effectClass: ['param'] as EffectClass[],
    kind: 'mh',
    weight,
    propose: (state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } => {
      const cur = state.extra.get(slot)?.value as number[] | undefined;
      if (!cur) return { proposed: state, logHR: 0 };            // axis off ⇒ inert
      const z = sigma * sampleNormal(rng);
      const next = [cur[0], cur[1] * Math.exp(z), cur[2]];
      const extra = new Map(state.extra);
      extra.set(slot, { kind: 'RealArray', value: next });
      return { proposed: { history: state.history, extra }, logHR: z };   // log(α'/α)
    },
    adapt: (a: { acceptanceRate: number }): void => { sigma = clampStep(sigma * Math.exp(a.acceptanceRate - 0.44)); },
  };
}

/** Logit random walk on the invariant-atom mass `p_inv ∈ (0,1)` in a `dynfield.{field,site}Rate`
 *  slot.  `logit p' = logit p + σ·z` ⇒ Jacobian `log[p'(1−p')/(p(1−p))]`. */
function ratePinvSlide(name: string, slot: string, sigma0: Real, weight: Real): Operator {
  let sigma = sigma0;
  return {
    name,
    constraints: { preserves: [] },
    effectClass: ['param'] as EffectClass[],
    kind: 'mh',
    weight,
    propose: (state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } => {
      const cur = state.extra.get(slot)?.value as number[] | undefined;
      if (!cur) return { proposed: state, logHR: 0 };            // axis off ⇒ inert
      const p = cur[2];
      // A p_inv fixed at exactly 0 (axis running with NO invariant atom) has no logit — inert.
      if (!(p > 0 && p < 1)) return { proposed: state, logHR: 0 };
      const pNew = sigmoid(logit(p) + sigma * sampleNormal(rng));
      const next = [cur[0], cur[1], pNew];
      const extra = new Map(state.extra);
      extra.set(slot, { kind: 'RealArray', value: next });
      const logHR = (Math.log(pNew) + Math.log(1 - pNew)) - (Math.log(p) + Math.log(1 - p));
      return { proposed: { history: state.history, extra }, logHR };
    },
    adapt: (a: { acceptanceRate: number }): void => { sigma = clampStep(sigma * Math.exp(a.acceptanceRate - 0.44)); },
  };
}

/** `dynfield.fieldRateAlphaSlide` (Increment B): multiplicative log-RW on the field-flip-rate Γ shape. */
export function fieldRateAlphaSlideOperator(sigma = 0.3, weight = 0): Operator {
  return rateAlphaSlide('dynfield.fieldRateAlphaSlide', DYNFIELD_FIELDRATE_SLOT, sigma, weight);
}
/** `dynfield.fieldRatePinvSlide` (Increment B): logit-RW on the field-frozen invariant-atom mass. */
export function fieldRatePinvSlideOperator(sigma = 0.3, weight = 0): Operator {
  return ratePinvSlide('dynfield.fieldRatePinvSlide', DYNFIELD_FIELDRATE_SLOT, sigma, weight);
}
/** `dynfield.siteRateAlphaSlide` (Increment C): multiplicative log-RW on the site-rate Γ shape. */
export function siteRateAlphaSlideOperator(sigma = 0.3, weight = 0): Operator {
  return rateAlphaSlide('dynfield.siteRateAlphaSlide', DYNFIELD_SITERATE_SLOT, sigma, weight);
}
/** `dynfield.siteRatePinvSlide` (Increment C): logit-RW on the witness-site invariant-atom mass. */
export function siteRatePinvSlideOperator(sigma = 0.3, weight = 0): Operator {
  return ratePinvSlide('dynfield.siteRatePinvSlide', DYNFIELD_SITERATE_SLOT, sigma, weight);
}

// ── shared helpers ──────────────────────────────────────────────────────────────────────────────

/** Draw an index from unnormalised log-weights (subtractive cumulative). */
function drawCategoricalLogW(logW: Real[], rng: RandomNumberGenerator): number {
  let mx = -Infinity; for (const w of logW) if (w > mx) mx = w;
  let Z = 0; for (const w of logW) Z += Math.exp(w - mx);
  let u = rng() * Z;
  for (let i = 0; i < logW.length; i++) { u -= Math.exp(logW[i] - mx); if (u <= 0) return i; }
  return logW.length - 1;
}

/** Per-(class, field) expected state-entry counts `N[c][θ][a]` over the coupled blocks (the archetype
 *  reassign move needs the counts split by (c,θ), not aggregated by archetype).  Accumulated at the
 *  CURRENT assignment (the reassign move's conditional uses the observed per-(c,θ) counts). */
export function accumPerCthCounts(state: ChainState, p: DynfieldParams): Real[][][] {
  const arch = p.arch!;
  const A = p.S.length, Ka = Math.round(arch.piArchFlat.length / A);
  const Kc = p.piClass.length, L = p.rho.length;
  const piArch = Array.from({ length: Ka }, (_u, k) => archRow(arch.piArchFlat, k, A));
  const archAssign = materialiseArchAssign(arch.archAssignFlat, Kc, L);
  const cherries = collectBlockCherries(state);
  // N[c][θ][a]: sum over cherries of the state-entry counts attributed to (c,θ) → its current archetype.
  const Ncth: Real[][][] = Array.from({ length: Kc }, () => Array.from({ length: L }, () => new Array<Real>(A).fill(0)));
  let Pobs = 0;
  for (const ch of cherries) {
    const perCth = blockClusterCherryPerCth(ch, p.rho, p.rhoChain ?? 1, piArch, archAssign, p.S, Kc, L);
    if (!(perCth.Pobs > 0)) continue;
    Pobs += perCth.Pobs;
    for (let c = 0; c < Kc; c++) for (let th = 0; th < L; th++) for (let a = 0; a < A; a++) Ncth[c][th][a] += perCth.N[c][th][a];
  }
  if (Pobs > 0) for (let c = 0; c < Kc; c++) for (let th = 0; th < L; th++) for (let a = 0; a < A; a++) Ncth[c][th][a] /= Pobs;
  return Ncth;
}

// Re-export the per-(c,θ) accumulator implementation from the accum module for the reassign move.
import { blockClusterCherryPerCth } from './dynfield-hr-accum';
