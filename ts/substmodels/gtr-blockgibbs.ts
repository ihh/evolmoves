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
import { LogTargetTerm, Operator, ChainState, StateSlot, EffectClass } from '../priors';
import { type Move } from '../moves/move';
import { type MoveDescriptor } from '../moves/move-descriptor';
import { Real , Util } from '../mathutil';
import { holmesRubinEStepAuto, holmesRubinGtrMixtureEStepAuto } from '../wasm/holmes-rubin-wasm';
import { HolmesRubinStats } from './holmes-rubin';
import { DenseRateMatrix, BlockyRateMatrix, RateMatrix } from '../submat';
import { History } from '../history';
import { logDirichletDensity } from './gtr';
import {
  logGammaPdf, pickBlock, makeRefKeyedCache,
  sampleGammaBlockInto, gammaBlockLogQ,
  uniformizationAlpha, proposeFreqSubSimplex, freqSubSimplexLogQ,
} from './block-gibbs';

/** Upper-triangular (i<j lexicographic) exchangeability index ↔ (i,j), matching the slot order. */
function exchPairs(A: number): [number, number][] { const P: [number, number][] = []; for (let i = 0; i < A; i++) for (let j = i + 1; j < A; j++) P.push([i, j]); return P; }

const NO_SLOT: Real[] = [];
/** Rate-MIXTURE (+Γ / +I) slots folded ON TOP of the GTR generator by `tkf92ParamsFromState`.
 *  Stripping them yields the DENSE base GTR Q the shared-ρ/π conditionals of `\secref{gtrmixgibbs}`
 *  use (the block-diagonal augmented matrix is NOT what the base conditionals index). */
const RATE_MIX_SLOTS = ['rates.gammaAlpha', 'rates.gammaK', 'rates.invariantFraction'];

/** The cache is the {@link makeRefKeyedCache} primitive: `(keyParts, compute) → stats`, keyed by the
 *  OBJECT IDENTITY of the key parts (all slot arrays are replaced, never mutated, on an accepted move,
 *  so a hit means byte-identical inputs and exact cached stats).  Shared by both operators. */
type EStepCache = (keys: unknown[], compute: () => HolmesRubinStats) => HolmesRubinStats;
function makeEStepCache(): EStepCache {
  const cache = makeRefKeyedCache<HolmesRubinStats>();
  return (keys, compute) => cache(keys, compute);
}

/** Fold the state to `{ base GTR Q, Holmes–Rubin stats }` — mixture-aware (`\secref{gtrmixgibbs}`).
 *  Single class ⇒ the folded `params.sub` IS the dense base Q and the E-step is the ordinary
 *  single-class {@link holmesRubinEStepAuto} (byte-identical to the pre-mixture code path).  Under a
 *  rate MIXTURE (`params.sub` blocky, C>1) the base Q is recovered by stripping the rate-mixture slots
 *  and the stats are the POOLED per-class statistics of {@link holmesRubinGtrMixtureEStep}.  The
 *  conditionals always read π/Q off the returned `subBase` (the base generator), never the augmented
 *  block-diagonal matrix.  The E-step cache key includes the mixture slots so an interleaved
 *  pInvSlide/alphaSlide (which changes the mixture but not exch/freq) never returns stale stats. */
function foldedStats(h: History, extra: Map<string, StateSlot>, base: TKF92Params, eStep: EStepCache): { subBase: DenseRateMatrix; stats: HolmesRubinStats } {
  const subCur = tkf92ParamsFromState(extra, base).sub as RateMatrix;
  const exArr = (extra.get('gtr.exchangeabilities')?.value as Real[]) ?? NO_SLOT;
  const frArr = (extra.get('gtr.frequencies')?.value as Real[]) ?? NO_SLOT;
  if (subCur.getNumClasses() <= 1) {
    const subBase = subCur as DenseRateMatrix;
    return { subBase, stats: eStep([h, exArr, frArr], () => holmesRubinEStepAuto(h, subBase)) };
  }
  const stripped = new Map(extra);
  for (const k of RATE_MIX_SLOTS) stripped.delete(k);
  const subBase = tkf92ParamsFromState(stripped, base).sub as DenseRateMatrix;
  const ga = (extra.get('rates.gammaAlpha')?.value as Real[]) ?? NO_SLOT;
  const iv = (extra.get('rates.invariantFraction')?.value as Real[]) ?? NO_SLOT;
  const gk = (extra.get('rates.gammaK')?.value as Real[]) ?? NO_SLOT;
  // Route the mixture E-step to the WASM engine (bit-identical to the engine's move-time E-step; the TS-JS
  // orchestration differs by ~1e-14 — task #42 Class C).  Falls back to the TS reference when WASM absent.
  const alpha = ga.length ? ga[0] : 0, kClasses = gk.length ? gk[0] : 1, pInv = iv.length ? iv[0] : 0;
  const stats = eStep([h, exArr, frArr, ga, iv, gk], () => holmesRubinGtrMixtureEStepAuto(h, subCur as BlockyRateMatrix, subBase, alpha, kClasses, pInv));
  return { subBase, stats };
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
 *  field, not state hidden in a closure (doc/archive/worker-term-serialization.md
 *  Phase 2).  The propose/adapt math is byte-identical to the prior closure form. */
class ExchBlockOperator implements Move {
  readonly name = 'exchBlockGibbs';
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly descriptor: MoveDescriptor = {
    name: 'exchBlockGibbs', cliFlag: '--weight-gtr-exch', weightKey: 'exchWeight',
    label: 'GTR exchangeability block-Gibbs', tier: 'plugin', owner: 'gtr',
    summary: 'Data-informed Holmes-Rubin block-Gibbs resample of a K-block of GTR exchangeabilities.',
    samples: ['param'], preserves: [], kind: 'mh',
    policy: 'Holmes-Rubin data-informed Gamma-conditional block move (Metropolis-Hastings)',
    cost: { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'moderate' },
    gpuKernel: false, batchable: false,
    db: 'db-validated', adapts: true, specRef: '\\secref{subparamgibbs}',
    modes: ['free-branch-lengths', 'dated-time-tree'],
    chainTypes: ['single', 'replica', 'multi-family'], compat: [],
    whenToEnable: 'auto-enabled with the GTR block-Gibbs factor when exchangeabilities are sampled',
    fixes: 'resamples the GTR exchangeability parameters', defaultOn: false, defaultWeight: 0,
  };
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
  /** Explicit adaptation state — the adaptive block size `K` — exposed for checkpoint-serialisable resume. */
  serializeState(): { K: number } { return { K: this.K }; }
  restoreState(state: unknown): void { this.K = (state as { K: number }).K; }
  /** shape/rate of the conditional for pair e, given E-step stats + frequencies π */
  private cond(e: number, st: { Nij: Real[][]; Ti: Real[] }, pi: Real[]): [number, number] {
    const [i, j] = this.PAIRS[e];
    return [this.aRho + st.Nij[i][j] + st.Nij[j][i], this.bRho + st.Ti[i] * pi[j] + st.Ti[j] * pi[i]];
  }
  propose(state: ChainState, rng: () => number): { proposed: ChainState; logHR: Real } {
    const slot = state.extra.get('gtr.exchangeabilities');
    if (!slot) throw new Error('exchBlockGibbs: gtr.exchangeabilities slot absent');
    const exch = (slot.value as Real[]).slice();
    // Fold to the BASE GTR Q + (mixture-pooled, if a rate mixture is active) Holmes–Rubin stats.
    const cur = foldedStats(state.history, state.extra, this.base, this.eStep);
    const pi = cur.subBase.getEqmProbs() as Real[];                          // base π (never the augmented C·A)
    // pick K distinct pairs; sample each from its forward Gamma conditional
    const blk = pickBlock(this.PAIRS.length, this.K, rng);
    const exchNew = exch.slice();
    sampleGammaBlockInto(exchNew, blk, e => this.cond(e, cur.stats, pi), rng);
    const patched = new Map(state.extra);
    patched.set('gtr.exchangeabilities', { kind: 'RealArray', value: exchNew });
    const proposed: ChainState = { history: state.history, extra: patched };
    const nxt = foldedStats(state.history, patched, this.base, this.eStep);   // proposed exch; freq/mixture unchanged → hit next move if accepted
    const piNew = nxt.subBase.getEqmProbs() as Real[];
    const logQfwd = gammaBlockLogQ(blk, exchNew, e => this.cond(e, cur.stats, pi));
    const logQrev = gammaBlockLogQ(blk, exch, e => this.cond(e, nxt.stats, piNew));
    // Mirror FreqBlockOperator: a sampleGamma underflow to exactly 0 makes
    // logGammaPdf's (sh−1)·log(0) = ±∞, and (+∞)−(+∞) = NaN — reject the un-scoreable
    // proposal (−∞) rather than emit NaN into the M-H test.
    const logHR = logQrev - logQfwd;
    return { proposed, logHR: Number.isFinite(logHR) ? logHR : -Infinity };
  }
  adapt(a: { acceptanceRate: number }): void {
    this.K = Math.max(1, Math.min(this.PAIRS.length, Math.round(this.K * Util.exp(0.5 * (a.acceptanceRate - 0.30)))));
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
class FreqBlockOperator implements Move {
  readonly name = 'freqBlockGibbs';
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly descriptor: MoveDescriptor = {
    name: 'freqBlockGibbs', cliFlag: '--weight-gtr-freq', weightKey: 'freqWeight',
    label: 'GTR frequency block-Gibbs', tier: 'plugin', owner: 'gtr',
    summary: 'Uniformization sub-simplex Dirichlet block resample of a K-block of GTR frequencies.',
    samples: ['param'], preserves: [], kind: 'mh',
    policy: 'uniformization-Dirichlet sub-simplex block move (Metropolis-Hastings)',
    cost: { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'moderate' },
    gpuKernel: false, batchable: false,
    db: 'db-validated', adapts: true, specRef: '\\secref{subparamgibbs}',
    modes: ['free-branch-lengths', 'dated-time-tree'],
    chainTypes: ['single', 'replica', 'multi-family'], compat: [],
    whenToEnable: 'auto-enabled with the GTR block-Gibbs factor',
    fixes: 'resamples the GTR equilibrium frequencies', defaultOn: true, defaultWeight: 1,
  };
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
  /** Explicit adaptation state — block size `K`, concentration `S`, and the throughput hill-climb counters
   *  (`nAdapt`/`lastTput`/`kDir`) — exposed for checkpoint-serialisable bit-exact resume. */
  serializeState(): { K: number; S: number; nAdapt: number; lastTput: number; kDir: number } {
    return { K: this.K, S: this.S, nAdapt: this.nAdapt, lastTput: this.lastTput, kDir: this.kDir };
  }
  restoreState(state: unknown): void {
    const s = state as { K: number; S: number; nAdapt: number; lastTput: number; kDir: number };
    this.K = s.K; this.S = s.S; this.nAdapt = s.nAdapt; this.lastTput = s.lastTput; this.kDir = s.kDir;
  }
  // The uniformization pseudocounts (`uniformizationAlpha`) and the sub-simplex
  // block proposal (`proposeFreqSubSimplex`/`freqSubSimplexLogQ`) now live in the
  // block-gibbs engine — shared with the per-class profile move of the C-mixture
  // sampler (\secref{subparamgibbsmix}).
  propose(state: ChainState, rng: () => number): { proposed: ChainState; logHR: Real } {
    const frSlot = state.extra.get('gtr.frequencies');
    if (!frSlot) throw new Error('freqBlockGibbs: gtr.frequencies slot absent');
    const piCur = (frSlot.value as Real[]).slice();
    // Fold to the BASE GTR Q + (mixture-pooled, if a rate mixture is active) Holmes–Rubin stats;
    // the uniformization reads the base generator M and base π (`\secref{gtrmixgibbs}`).
    const cur = foldedStats(state.history, state.extra, this.base, this.eStep);
    // pick K distinct frequency components (partial Fisher-Yates), then resample
    // their within-block proportions from the uniformization-Dirichlet conditional
    const B = pickBlock(this.A, this.K, rng);
    const Mcur = cur.subBase.getMatrix();
    const alphaFwd = uniformizationAlpha(this.A, this.aPi, cur.stats, (i, j) => Mcur.get([i, j]) as number, piCur);
    const { piNew, qCur, qNew } = proposeFreqSubSimplex(piCur, B, this.S, alphaFwd, rng);   // block total preserved
    const patched = new Map(state.extra);
    patched.set('gtr.frequencies', { kind: 'RealArray', value: piNew });
    const proposed: ChainState = { history: state.history, extra: patched };
    const nxt = foldedStats(state.history, patched, this.base, this.eStep);
    const Mnew = nxt.subBase.getMatrix();
    const alphaRev = uniformizationAlpha(this.A, this.aPi, nxt.stats, (i, j) => Mnew.get([i, j]) as number, piNew);
    const logHR = freqSubSimplexLogQ(qCur, B, this.S, alphaRev) - freqSubSimplexLogQ(qNew, B, this.S, alphaFwd);
    // Belt-and-suspenders: a residual non-finite proposal density (e.g. a Dirichlet
    // sample component underflowing to exactly 0) is an un-scoreable proposal, not a
    // valid one — reject it (−∞), don't emit NaN into the M-H test.
    return { proposed, logHR: Number.isFinite(logHR) ? logHR : -Infinity };
  }
  // S → target acceptance (higher S ⇒ tighter ⇒ more accept); K → throughput (K·accept) hill-climb.
  adapt(a: { acceptanceRate: number }): void {
    this.S = Math.max(2, Math.min(5000, this.S * Util.exp(0.4 * (0.30 - a.acceptanceRate))));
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
    sampleInitial: (_rng: () => number) => {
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
