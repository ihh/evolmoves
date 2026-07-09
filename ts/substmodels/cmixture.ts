/**
 * Data-informed block-Gibbs sampler for an immutable site-class substitution
 * mixture (LaTeX `\secref{subparamgibbsmix}`) — the second consumer of the
 * block-Gibbs conditional engine (`./block-gibbs.ts`), after the GTR sampler.
 *
 * The substitution model is a {@link BlockyRateMatrix} of `C` classes sharing
 * one exchangeability matrix `ρ` and differing only in their equilibria — the
 * empirical profile-mixture (LG+C / CAT) form `Q_c = ρ_ij π^{(c)}_j`.  Three
 * parameter groups are resampled from the data-informed conditionals built from
 * the mixture Holmes–Rubin E-step ({@link holmesRubinMixtureEStep}):
 *
 *   - mixing weights  `w ~ Dirichlet(α_w + n_c)`            (full simplex);
 *   - per-class profiles `π^{(c)}` — the uniformization-Dirichlet sub-simplex
 *     block move of `\secref{subparamgibbs}`, run on ONE class per move;
 *   - shared exchangeabilities `ρ` — the Gamma-block move, pooling the dwell
 *     times and counts over classes (default weight 0; weakly identified).
 *
 * Each is Metropolis–Hastings (the conditional uses the E-step at the current
 * state; the reverse density recomputes it at the proposed state), so all are
 * detailed-balance-exact for the mixture target.  State lives in the canonical
 * `mix.*` slots, folded into `params.sub` by {@link tkf92ParamsFromState} via
 * {@link mixtureRateMatrixFromSlots} (the SAME builder the operators use to run
 * the E-step, so the model is identical on both paths).
 */
import { BlockyRateMatrix } from '../submat';
import { Real , Util } from '../mathutil';
import { History } from '../history';
import { TKF92Params, tkf92ParamsFromState } from '../tkf';
import { LogTargetTerm, Operator, ChainState, StateSlot, EffectClass } from '../priors';
import { type Move } from '../moves/move';
import { type MoveDescriptor } from '../moves/move-descriptor';
import { gtrParamsFromRateMatrix, sampleDirichlet, logDirichletDensity } from './gtr';
import { holmesRubinMixtureEStep, HolmesRubinMixtureStats } from './holmes-rubin';
import {
  logGammaPdf, pickBlock, makeRefKeyedCache,
  sampleGammaBlockInto, gammaBlockLogQ,
  uniformizationAlpha, proposeFreqSubSimplex, freqSubSimplexLogQ,
} from './block-gibbs';

/**
 * Decompose a {@link BlockyRateMatrix} site-class mixture into the canonical
 * `mix.*` slot form for SEEDING a C-mixture chain (so a chain starts at the
 * supplied model, e.g. LG+C10, not a uniform draw).  Returns the mixing
 * `weights` (`w_c = ` class weight), the flattened per-class `frequencies`
 * (`C·k`, class `c` at `[c·k, c·k+k)`), and the SHARED `exchangeabilities`
 * (taken from class 0 — in a profile mixture every class carries the same `ρ`;
 * `gtrParamsFromRateMatrix` returns it simplex-normalised, the scale being
 * absorbed by the per-class unit-rate fold exactly as in the GTR seed).
 */
export function mixtureParamsFromRateMatrix(
    blocky: BlockyRateMatrix,
): { weights: Real[]; frequencies: Real[]; exchangeabilities: Real[] } {
    const C = blocky.getNumClasses();
    const weights: Real[] = [];
    const frequencies: Real[] = [];
    let exchangeabilities: Real[] | null = null;
    for (let c = 0; c < C; c++) {
        weights.push(blocky.getClassWeight(c));
        const { exchangeabilities: exchC, frequencies: piC } = gtrParamsFromRateMatrix(blocky.getClassDense(c));
        if (c === 0) exchangeabilities = exchC;     // shared ρ — class 0 is canonical
        for (const p of piC) frequencies.push(p);
    }
    return { weights, frequencies, exchangeabilities: exchangeabilities! };
}

// ============================================================================
// The C-mixture block-Gibbs operators (\secref{subparamgibbsmix}).  Each reads
// the current `mix.*` slots, runs the mixture Holmes–Rubin E-step at the current
// state, proposes from the data-informed conditional, then recomputes the E-step
// at the proposed state for the reverse density — Metropolis–Hastings, DB-exact.
// ============================================================================

/** Upper-triangular (i<j lexicographic) exchangeability index ↔ (i,j). */
function exchPairs(A: number): [number, number][] { const P: [number, number][] = []; for (let i = 0; i < A; i++) for (let j = i + 1; j < A; j++) P.push([i, j]); return P; }

/** Memoise the (dominant-cost) mixture E-step by the OBJECT IDENTITY of
 *  (history, weights, frequencies, exchangeabilities) — all replaced (never
 *  mutated) on an accepted move, so a hit means byte-identical inputs and the
 *  cached stats exact.  Shared by all three operators (the current-state E-step
 *  is computed once per round and reused). */
type MixEStepCache = (h: History, wKey: Real[], fKey: Real[], eKey: Real[], blocky: BlockyRateMatrix) => HolmesRubinMixtureStats;
function makeMixEStepCache(): MixEStepCache {
  const cache = makeRefKeyedCache<HolmesRubinMixtureStats>();
  return (h, w, f, e, blocky) => cache([h, w, f, e], () => holmesRubinMixtureEStep(h, blocky));
}

/** Per-class equilibria `π^{(c)}` read off a folded mixture blocky. */
function perClassPi(blocky: BlockyRateMatrix, C: number): Real[][] {
  return Array.from({ length: C }, (_, c) => blocky.getClassDense(c).getEqmProbs());
}

/** Read the three sampled `mix.*` slot arrays + fold the current blocky. */
function readMixState(state: ChainState, base: TKF92Params): { w: Real[]; f: Real[]; e: Real[]; blocky: BlockyRateMatrix } {
  const w = state.extra.get('mix.weights')?.value as Real[] | undefined;
  const f = state.extra.get('mix.frequencies')?.value as Real[] | undefined;
  const e = state.extra.get('mix.exchangeabilities')?.value as Real[] | undefined;
  if (!w || !f || !e) throw new Error('cMixture operator: a mix.* slot is absent');
  return { w, f, e, blocky: tkf92ParamsFromState(state.extra, base).sub as BlockyRateMatrix };
}

const finiteOr = (x: Real): Real => (Number.isFinite(x) ? x : -Infinity);

/** Mixing-weight move: full-simplex Dirichlet draw from `w ~ Dirichlet(α_w + n_c)`
 *  (\secref{subparamgibbsmix}), the responsibility masses `n_c` being the
 *  E-step's class masses.  Data-informed ⇒ M-H (reverse recomputes `n_c`). */
class MixWeightOperator implements Move {
  readonly name = 'mixWeightGibbs';
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly descriptor: MoveDescriptor = {
    name: 'mixWeightGibbs', cliFlag: '--weight-mix-weights', weightKey: 'weightWeights',
    label: 'C-mixture class-weight Gibbs', tier: 'plugin', owner: 'cmixture',
    summary: 'Data-informed full-simplex Dirichlet resample of the site-class mixing weights.',
    samples: ['param'], preserves: [], kind: 'mh',
    policy: 'data-informed Dirichlet(alpha_w + n_c) draw (Metropolis-Hastings)',
    cost: { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'moderate' },
    gpuKernel: false, batchable: false,
    db: 'db-validated', adapts: false, specRef: '\\secref{subparamgibbsmix}',
    modes: ['free-branch-lengths', 'dated-time-tree'],
    chainTypes: ['single', 'replica', 'multi-family'], compat: [],
    whenToEnable: 'auto-enabled with the C-mixture block-Gibbs factor',
    fixes: 'resamples the site-class mixing weights', defaultOn: true, defaultWeight: 1,
  };
  constructor(private readonly base: TKF92Params, _C: number, private readonly alphaW: Real, readonly weight: Real, private readonly eStep: MixEStepCache) {}
  propose(state: ChainState, rng: () => number): { proposed: ChainState; logHR: Real } {
    const { w, f, e, blocky } = readMixState(state, this.base);
    const stCur = this.eStep(state.history, w, f, e, blocky);
    const aF = stCur.classMass.map(n => this.alphaW + n);
    const wNew = sampleDirichlet(aF, rng);
    const patched = new Map(state.extra);
    patched.set('mix.weights', { kind: 'RealArray', value: wNew });
    const proposed: ChainState = { history: state.history, extra: patched };
    const blockyNew = tkf92ParamsFromState(patched, this.base).sub as BlockyRateMatrix;
    const stNew = this.eStep(state.history, wNew, f, e, blockyNew);
    const aR = stNew.classMass.map(n => this.alphaW + n);
    return { proposed, logHR: finiteOr(logDirichletDensity(w, aR) - logDirichletDensity(wNew, aF)) };
  }
}

/** Per-class profile move: pick a class `c` uniformly, resample a `K`-block of
 *  its equilibrium `π^{(c)}` from the uniformization-Dirichlet conditional with
 *  that class's responsibility-weighted statistics (\secref{subparamgibbsmix}).
 *  The class pick is symmetric (1/C both directions) ⇒ no class term in logHR. */
class MixProfileOperator implements Move {
  readonly name = 'mixProfileGibbs';
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly descriptor: MoveDescriptor = {
    name: 'mixProfileGibbs', cliFlag: '--weight-mix-profiles', weightKey: 'weightProfiles',
    label: 'C-mixture per-class profile block-Gibbs', tier: 'plugin', owner: 'cmixture',
    summary: 'Uniformization sub-simplex Dirichlet block resample of one site-class equilibrium profile.',
    samples: ['param'], preserves: [], kind: 'mh',
    policy: 'uniformization-Dirichlet sub-simplex block move on a uniformly-picked class (Metropolis-Hastings)',
    cost: { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'moderate' },
    gpuKernel: false, batchable: false,
    db: 'db-validated', adapts: true, specRef: '\\secref{subparamgibbsmix}',
    modes: ['free-branch-lengths', 'dated-time-tree'],
    chainTypes: ['single', 'replica', 'multi-family'], compat: [],
    whenToEnable: 'auto-enabled with the C-mixture block-Gibbs factor',
    fixes: 'resamples the per-class equilibrium profiles', defaultOn: true, defaultWeight: 1,
  };
  private K: number;
  private S: number;
  private nAdapt = 0;
  private lastTput = -1;
  private kDir = 1;
  constructor(private readonly base: TKF92Params, private readonly C: number, private readonly A: number, private readonly aPi: Real, K0: number, S0: number, readonly weight: Real, private readonly eStep: MixEStepCache) {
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
  private classQget(blocky: BlockyRateMatrix, c: number): (i: number, j: number) => number {
    const M = blocky.getClassDense(c).getMatrix();
    return (i, j) => M.get([i, j]) as number;
  }
  propose(state: ChainState, rng: () => number): { proposed: ChainState; logHR: Real } {
    const { w, f, e, blocky } = readMixState(state, this.base);
    const stCur = this.eStep(state.history, w, f, e, blocky);
    const c = Math.min(this.C - 1, Math.floor(rng() * this.C));     // uniform class (symmetric)
    const A = this.A;
    const piCur = blocky.getClassDense(c).getEqmProbs();
    const B = pickBlock(A, this.K, rng);
    const alphaFwd = uniformizationAlpha(A, this.aPi, stCur.perClass[c], this.classQget(blocky, c), piCur);
    const { piNew, qCur, qNew } = proposeFreqSubSimplex(piCur, B, this.S, alphaFwd, rng);
    const fNew = f.slice(); for (let i = 0; i < A; i++) fNew[c * A + i] = piNew[i];
    const patched = new Map(state.extra);
    patched.set('mix.frequencies', { kind: 'RealArray', value: fNew });
    const proposed: ChainState = { history: state.history, extra: patched };
    const blockyNew = tkf92ParamsFromState(patched, this.base).sub as BlockyRateMatrix;
    const stNew = this.eStep(state.history, w, fNew, e, blockyNew);
    const alphaRev = uniformizationAlpha(A, this.aPi, stNew.perClass[c], this.classQget(blockyNew, c), piNew);
    return { proposed, logHR: finiteOr(freqSubSimplexLogQ(qCur, B, this.S, alphaRev) - freqSubSimplexLogQ(qNew, B, this.S, alphaFwd)) };
  }
  // S → target acceptance; K → throughput hill-climb (mirrors GTR FreqBlock).
  adapt(a: { acceptanceRate: number }): void {
    this.S = Math.max(2, Math.min(5000, this.S * Util.exp(0.4 * (0.30 - a.acceptanceRate))));
    if (++this.nAdapt % 4 === 0) { const tput = this.K * a.acceptanceRate; if (tput < this.lastTput) this.kDir = -this.kDir; this.K = Math.max(2, Math.min(this.A, this.K + this.kDir)); this.lastTput = tput; }
  }
}

/** Shared-exchangeability move: resample a `K`-block of the shared `ρ` from the
 *  POOLED Gamma conditional `ρ_ij ~ Gamma(a_ρ + Σ_c(N^c_ij+N^c_ji), b_ρ +
 *  Σ_c(T^c_i π^c_j + T^c_j π^c_i))` (\secref{subparamgibbsmix}), each class
 *  contributing its flux at its own π^{(c)}.  Default weight 0 (weakly
 *  identified, opt-in — the profile mixture's point is varying profiles at fixed
 *  exchangeabilities). */
class MixExchOperator implements Move {
  readonly name = 'mixExchGibbs';
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly descriptor: MoveDescriptor = {
    name: 'mixExchGibbs', cliFlag: '--weight-mix-exch', weightKey: 'weightExch',
    label: 'C-mixture shared-exchangeability block-Gibbs', tier: 'plugin', owner: 'cmixture',
    summary: 'Pooled Holmes-Rubin block-Gibbs resample of a K-block of the shared mixture exchangeabilities.',
    samples: ['param'], preserves: [], kind: 'mh',
    policy: 'pooled Holmes-Rubin Gamma-conditional block move over all classes (Metropolis-Hastings)',
    cost: { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'moderate' },
    gpuKernel: false, batchable: false,
    db: 'db-validated', adapts: true, specRef: '\\secref{subparamgibbsmix}',
    modes: ['free-branch-lengths', 'dated-time-tree'],
    chainTypes: ['single', 'replica', 'multi-family'], compat: [],
    whenToEnable: 'auto-enabled with the C-mixture block-Gibbs factor when exchangeabilities are sampled',
    fixes: 'resamples the shared mixture exchangeability parameters', defaultOn: false, defaultWeight: 0,
  };
  private readonly PAIRS: [number, number][];
  private K: number;
  constructor(private readonly base: TKF92Params, private readonly C: number, A: number, private readonly aRho: Real, private readonly bRho: Real, K0: number, readonly weight: Real, private readonly eStep: MixEStepCache) {
    this.PAIRS = exchPairs(A);
    this.K = Math.max(1, Math.min(this.PAIRS.length, Math.round(K0)));
  }
  /** Explicit adaptation state — the adaptive block size `K` — exposed for checkpoint-serialisable resume. */
  serializeState(): { K: number } { return { K: this.K }; }
  restoreState(state: unknown): void { this.K = (state as { K: number }).K; }
  /** pooled shape/rate for pair e: sum over classes of the per-class flux at π^{(c)}. */
  private cond(e: number, st: HolmesRubinMixtureStats, pis: Real[][]): [number, number] {
    const [i, j] = this.PAIRS[e];
    let sh = this.aRho, rt = this.bRho;
    for (let c = 0; c < this.C; c++) {
      sh += st.perClass[c].Nij[i][j] + st.perClass[c].Nij[j][i];
      rt += st.perClass[c].Ti[i] * pis[c][j] + st.perClass[c].Ti[j] * pis[c][i];
    }
    return [sh, rt];
  }
  propose(state: ChainState, rng: () => number): { proposed: ChainState; logHR: Real } {
    const { w, f, e, blocky } = readMixState(state, this.base);
    const stCur = this.eStep(state.history, w, f, e, blocky);
    const pisCur = perClassPi(blocky, this.C);
    const blk = pickBlock(this.PAIRS.length, this.K, rng);
    const exchNew = e.slice();
    sampleGammaBlockInto(exchNew, blk, idx => this.cond(idx, stCur, pisCur), rng);
    const patched = new Map(state.extra);
    patched.set('mix.exchangeabilities', { kind: 'RealArray', value: exchNew });
    const proposed: ChainState = { history: state.history, extra: patched };
    const blockyNew = tkf92ParamsFromState(patched, this.base).sub as BlockyRateMatrix;
    const stNew = this.eStep(state.history, w, f, exchNew, blockyNew);
    const pisNew = perClassPi(blockyNew, this.C);
    const logQfwd = gammaBlockLogQ(blk, exchNew, idx => this.cond(idx, stCur, pisCur));
    const logQrev = gammaBlockLogQ(blk, e, idx => this.cond(idx, stNew, pisNew));
    return { proposed, logHR: finiteOr(logQrev - logQfwd) };
  }
  adapt(a: { acceptanceRate: number }): void {
    this.K = Math.max(1, Math.min(this.PAIRS.length, Math.round(this.K * Util.exp(0.5 * (a.acceptanceRate - 0.30)))));
  }
}

/** Options for {@link cMixtureBlockGibbsPrior}. */
export interface CMixtureBlockGibbsOpts {
  alphaW?: Real;                   // symmetric Dirichlet prior conc on mixing weights (default 1)
  aPi?: Real;                      // Dirichlet prior pseudocount on each class's frequencies (default 1)
  aRho?: Real; bRho?: Real;        // Gamma prior on shared exchangeabilities (default 1, 1)
  weightWeights?: Real;            // mixing-weight move weight (default 1)
  weightProfiles?: Real;           // per-class profile move weight (default 1)
  weightExch?: Real;               // shared-exchangeability move weight (default 0; weakly identified)
  profileBlockSize?: number;       // initial K frequencies per profile block (default 4; adapts)
  profileConc?: Real;              // initial within-block Dirichlet concentration S (default 80; adapts)
  exchBlockSize?: number;          // initial K exchangeabilities per exch block (default 8; adapts)
  normalize?: boolean;             // per-class unit-rate normalisation (default true)
  init?: { weights: Real[]; frequencies: Real[]; exchangeabilities: Real[] };
}

/**
 * The site-class mixture data-informed block-Gibbs term (`\secref{subparamgibbsmix}`).
 * Owns the canonical `mix.*` slots with a symmetric Dirichlet prior on the
 * mixing weights, a Dirichlet prior on each class's equilibrium, and a Gamma
 * prior on the shared exchangeabilities.  Three operators resample the three
 * parameter groups; weights + profiles are sampled by default, the shared
 * exchangeabilities default to weight 0 (opt in via `weightExch`).  Requires a
 * {@link BlockyRateMatrix} base (an LG+C-style profile mixture).
 */
export function cMixtureBlockGibbsPrior(base: TKF92Params, opts: CMixtureBlockGibbsOpts = {}): LogTargetTerm {
  if (!(base.sub instanceof BlockyRateMatrix)) {
    throw new Error('cMixtureBlockGibbsPrior requires a BlockyRateMatrix substitution base (e.g. an LG+C10 profile mixture)');
  }
  const C = base.sub.getNumClasses();
  const A = base.sub.getRepresentativeDense().getSize();
  const alphaW = opts.alphaW ?? 1, aPi = opts.aPi ?? 1, aRho = opts.aRho ?? 1, bRho = opts.bRho ?? 1;
  const normalize = opts.normalize ?? true;
  const weightsPriorAlpha = new Array(C).fill(alphaW);
  const freqPriorAlpha = new Array(A).fill(aPi);
  const eStep = makeMixEStepCache();   // shared across the three operators
  const stateSchema = [
    { slotName: 'mix.weights', kind: 'RealArray' as const },
    { slotName: 'mix.frequencies', kind: 'RealArray' as const },
    { slotName: 'mix.exchangeabilities', kind: 'RealArray' as const },
    { slotName: 'mix.normalize', kind: 'RealArray' as const },
  ];
  return {
    name: 'cMixtureBlockGibbsPrior',
    stateSchema,
    requiredConstraints: {},
    sampleInitial: (_rng: () => number) => {
      const m = new Map<string, StateSlot>();
      const seed = opts.init ?? mixtureParamsFromRateMatrix(base.sub as BlockyRateMatrix);
      m.set('mix.weights', { kind: 'RealArray', value: [...seed.weights] });
      m.set('mix.frequencies', { kind: 'RealArray', value: [...seed.frequencies] });
      m.set('mix.exchangeabilities', { kind: 'RealArray', value: [...seed.exchangeabilities] });
      m.set('mix.normalize', { kind: 'RealArray', value: [normalize ? 1 : 0] });
      return m;
    },
    logProb: (state: ChainState): Real => {
      const wS = state.extra.get('mix.weights'), fS = state.extra.get('mix.frequencies'), eS = state.extra.get('mix.exchangeabilities');
      if (!wS || !fS || !eS) return 0;
      let lp = logDirichletDensity(wS.value as Real[], weightsPriorAlpha);
      const f = fS.value as Real[];
      for (let c = 0; c < C; c++) lp += logDirichletDensity(f.slice(c * A, c * A + A), freqPriorAlpha);
      for (const x of eS.value as Real[]) lp += logGammaPdf(x, aRho, bRho);
      return lp;
    },
    operators: [
      new MixWeightOperator(base, C, alphaW, opts.weightWeights ?? 1, eStep),
      new MixProfileOperator(base, C, A, aPi, opts.profileBlockSize ?? 4, opts.profileConc ?? 80, opts.weightProfiles ?? 1, eStep),
      new MixExchOperator(base, C, A, aRho, bRho, opts.exchBlockSize ?? 8, opts.weightExch ?? 0, eStep),
    ],
  };
}
