/**
 * DP-4 — the Potts-matrix slide + CRP-concentration slice of the cap-2 TKF-DP
 * model (LaTeX `\secref{tkfdp-other-moves}`).  Both operate on slots of the
 * `columnCRPCap2Prior` term (`cluster.pottsMatrix`, `cluster.alphaZ`) and are
 * wired into its `operators[]`.
 *
 * Both are `Move` classes (self-describing).  `PottsSlideOperator` ADAPTS its RW
 * step σ (F5.5 Extension F), so it exposes that state via serializeState/restoreState
 * (the Move contract — otherwise it would silently escape a checkpoint and break
 * bit-exact resume).  `AlphaZSliceOperator` is a stateless Gibbs slice ⇒ no state.
 */
import { Real, RandomNumberGenerator , Util } from './../mathutil';
import { ChainState, Operator, EffectClass } from '../priors';
import { buildClusterContext, blockSizesFromSlot } from './cluster-likelihood';
import { crpLogDensity } from './cap2-crp';
import { sliceSample } from '../slice';
import { type Move } from '../moves/move';
import { type MoveDescriptor } from '../moves/move-descriptor';

/** Standard-normal variate (Box-Muller), as in `ts/substmodels/gamma.ts`. */
function sampleNormal(rng: RandomNumberGenerator): Real {
  const u1 = Math.max(1e-300, rng()), u2 = rng();
  return Math.sqrt(-2 * Util.log(u1)) * Util.cos(2 * Math.PI * u2);
}
const clampSigma = (s: Real): Real => Math.min(10, Math.max(1e-3, s));

/**
 * Potts entry slide (`\secref{tkfdp-other-moves}`): pick a uniformly random
 * upper-triangular-incl-diagonal entry of H — i.e. a `cluster.pottsMatrix` slot
 * index, since the slot packs the unique entries (`pottsToSlot`) and the (b,a)
 * reflection is automatic on unpack — and add `N(0, σ²)`.  Symmetric proposal ⇒
 * proposal `logHR` 0; the runner adds the target ratio (the substitution LL via
 * the `'substitution-felsenstein'` override, which sees every `Q_pair` change,
 * plus the `N(0, σ_H²)` Potts prior via the term's `logProb`).  Adapts σ toward
 * the 0.44 1-D random-walk acceptance target (F5.5 Extension F).
 */
class PottsSlideOperator implements Move {
  readonly name = 'cluster.pottsSlide';
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly descriptor: MoveDescriptor;
  constructor(private sigma: Real, readonly weight: Real) {
    this.descriptor = {
      name: this.name, cliFlag: '--weight-cluster.pottsSlide', weightKey: 'weight_cluster.pottsSlide',
      label: this.name, tier: 'plugin', owner: 'sampleTkfdp',
      summary: 'Random-walk Metropolis slide of one Potts-matrix entry (adds N(0,σ²) to a random unique entry).',
      samples: ['param'], preserves: [], kind: 'mh',
      policy: 'Gaussian random-walk on one packed Potts-matrix entry (symmetric)',
      cost: { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'moderate' },
      gpuKernel: false, batchable: false,
      db: 'db-validated', adapts: true, specRef: '\\secref{tkfdp-other-moves}',
      modes: ['free-branch-lengths', 'dated-time-tree'],
      chainTypes: ['single', 'replica', 'multi-family'],
      compat: [],
      whenToEnable: 'auto-enabled with the TKF-DP column-clustering factor',
      fixes: 'resamples the Potts coupling matrix', defaultOn: true, defaultWeight: 1,
    };
  }
  /** Explicit adaptation state (the RW step σ) — serialized into a checkpoint so it can't silently
   *  escape on resume.  This is the whole point of the Move contract. */
  serializeState(): { sigma: number } { return { sigma: this.sigma }; }
  restoreState(state: unknown): void { this.sigma = (state as { sigma: number }).sigma; }
  propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
    const slot = state.extra.get('cluster.pottsMatrix');
    if (!slot) throw new Error('cluster.pottsSlide: cluster.pottsMatrix slot absent');
    const cur = slot.value as Real[];
    const idx = Math.min(cur.length - 1, Math.floor(rng() * cur.length));
    const next = cur.slice();
    next[idx] = cur[idx] + this.sigma * sampleNormal(rng);
    const extra = new Map(state.extra);
    extra.set('cluster.pottsMatrix', { kind: 'RealArray', value: next });
    return { proposed: { history: state.history, extra }, logHR: 0 };
  }
  adapt(a: { acceptanceRate: number }): void { this.sigma = clampSigma(this.sigma * Util.exp(a.acceptanceRate - 0.44)); }
}

/**
 * CRP-concentration slice (`\secref{tkfdp-other-moves}`): slice-sample
 * `t = log α_z` against the closed-form Ewens density
 * `crpCap2LogDensity(C | α_z)` + a `Gamma(a, b)` prior + the `+t` log-space
 * Jacobian — no Felsenstein (the conditional depends only on the partition
 * summary).  A Gibbs op (`kind:'gibbs'`): the slice draw IS the exact full
 * conditional, accepted deterministically.  Stateless ⇒ no serializeState.
 */
class AlphaZSliceOperator implements Move {
  readonly name = 'cluster.alphaZSlice';
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly kind = 'gibbs' as const;
  readonly descriptor: MoveDescriptor;
  constructor(private readonly a: Real, private readonly b: Real, private readonly w: Real, readonly weight: Real) {
    this.descriptor = {
      name: this.name, cliFlag: '--weight-cluster.alphaZSlice', weightKey: 'weight_cluster.alphaZSlice',
      label: this.name, tier: 'plugin',
      summary: 'Slice-sample log α_z against the closed-form Ewens partition density + a Gamma(a,b) prior.',
      samples: ['param'], preserves: [], kind: 'gibbs',
      policy: 'stepping-out slice sampler on log α_z (Ewens + Gamma prior + Jacobian)',
      cost: { total: 'C', span: '1', memory: 'C', class: 'cheap' },
      gpuKernel: false, batchable: false,
      db: 'gibbs-exact', adapts: false, specRef: '\\secref{tkfdp-other-moves}',
      modes: ['free-branch-lengths', 'dated-time-tree'],
      chainTypes: ['single', 'replica', 'multi-family'],
      compat: [],
      whenToEnable: 'auto-enabled with the TKF-DP / dynfield column-clustering factor',
      fixes: 'resamples the CRP concentration α_z', defaultOn: true, defaultWeight: 1,
    };
  }
  propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
    const slot = state.extra.get('cluster.alphaZ');
    if (!slot) throw new Error('cluster.alphaZSlice: cluster.alphaZ slot absent');
    const alphaZ = (slot.value as Real[])[0];
    const partition = (state.extra.get('column.partition')?.value as Map<string, string> | undefined) ?? new Map();
    // LF-5: general n-ary Ewens (== the cap-2 closed form at cap-2; the α-independent ΣlogΓ(|b|)
    // term is an additive constant that does not affect the slice draw).
    const blockSizes = blockSizesFromSlot(partition, buildClusterContext(state.history));
    const { a, b } = this;
    const logDensity = (t: Real): Real => {
      const al = Util.exp(t);
      return crpLogDensity(blockSizes, al) + (a - 1) * t - b * al + t;   // Ewens + Gamma(a,b) + Jacobian
    };
    const tNew = sliceSample({ logDensity }, Util.log(alphaZ), this.w, 50, rng);
    const extra = new Map(state.extra);
    extra.set('cluster.alphaZ', { kind: 'RealArray', value: [Util.exp(tNew)] });
    return { proposed: { history: state.history, extra }, logHR: 0 };
  }
}

/** The Potts entry slide operator (`\secref{tkfdp-other-moves}`). */
export function pottsSlideOperator(sigma: Real, weight: Real): Operator { return new PottsSlideOperator(sigma, weight); }
/** The CRP-concentration `log α_z` slice operator (Gibbs). */
export function alphaZSliceOperator(priorShape: Real, priorRate: Real, sliceWidth: Real, weight: Real): Operator {
  return new AlphaZSliceOperator(priorShape, priorRate, sliceWidth, weight);
}
