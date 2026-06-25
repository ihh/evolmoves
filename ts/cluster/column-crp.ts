/**
 * DP-2b — the cap-2 TKF-DP column-clustering term (LaTeX `\secref{tkfdp}`,
 * `\secref{tkfdp-crp-prior}` + `\secref{tkfdp-pair-ctmc}`): the `LogTargetTerm`
 * that owns the column partition + shared Potts matrix + CRP concentration, and
 * installs the cluster-aware `'substitution-felsenstein'` factor override.
 *
 * It is the "own-your-own-factor" plugin shape (the path the TKF92 slot-registry
 * prescribes for a factor-owning term, `ts/tkf.ts` fold-pattern note (2)): the
 * three slots are PRIVATE to this term (NOT in `TKF92_SLOT_SPECS`, NOT folded
 * into `TKF92Params`), and the override reads them from the bound `extra`.
 *
 *   - `column.partition`   (StringMap):  coord-hash → cluster-id.  A singleton is
 *      ABSENT (defaults to its own coord-hash); a pair's two columns both map to
 *      `sorted(h_i,h_j).join(':')`.  Empty map = all singletons.
 *   - `cluster.pottsMatrix` (RealArray): the shared symmetric k×k Potts coupling H,
 *      packed upper-triangular incl. diagonal ({@link pottsToSlot}); length k(k+1)/2.
 *   - `cluster.alphaZ`      (RealArray): length-1 CRP concentration α_z.
 *
 * `logProb` = the cap-2 CRP partition prior ({@link crpCap2LogDensity}) + an iid
 * `N(0, σ_H²)` prior over the unique Potts entries (the slot packing, so each free
 * parameter once).  The likelihood override scores singletons under `pSmarg` and
 * pairs under `pPmarg` ({@link clusterAwareSubstitutionLogL}).
 *
 * DP-2b gate: at the initial all-singleton partition the override reduces EXACTLY
 * to the production substitution factor `Σ_col ColumnLogProb(col, blocky)` (same
 * root, same per-column DP) — registering the term is a no-op on the likelihood.
 *
 * NO operators here (DP-2 is fixed-partition correctness).  The Gibbs column
 * re-assignment sweep (`kind:'gibbs'`, Extension E), the Potts slide, and the
 * α_z move land in DP-3 / DP-4; the column-changing repair in DP-6.
 */
import { Real, RandomNumberGenerator } from './../mathutil';
import { BlockyRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { LogTargetTerm, ChainState, StateSlot, LikelihoodFactorOverride } from '../priors';
import { crpCap2LogDensity } from './cap2-crp';
import {
  buildClusterContext, partitionSummaryFromSlot, clusterAwareSubstitutionLogL,
  pottsToSlot, slotToPotts,
} from './cluster-likelihood';
import { reassignColumnsOperator, reassignBookkeeping } from './reassign';
import { pottsSlideOperator, alphaZSliceOperator } from './cluster-moves';
import { logGammaPdf } from '../substmodels/block-gibbs';

/** Options for {@link columnCRPCap2Prior}. */
export interface ColumnCRPCap2Opts {
  /** CRP concentration α_z (the `cluster.alphaZ` slot's initial value).  Default 1. */
  alphaZ?: Real;
  /** Standard deviation σ_H of the iid `N(0, σ_H²)` prior on the Potts entries.  Default 1. */
  sigmaH?: Real;
  /** Initial shared Potts matrix H (k×k symmetric).  Default the all-zero (factorable-null)
   *  point — at H ≡ 0 every pair scores as two independent singletons. */
  initH?: number[][];
  /** Fraction of unflagged columns swept per `reassignColumns` Gibbs call (default
   *  0.01; a DB/ergodicity test sets 1.0 for a full systematic sweep). */
  reassignSubsample?: number;
  /** Move-selection weight of the `reassignColumns` Gibbs sweep (default 1). */
  reassignWeight?: Real;
  /** Potts entry-slide initial step size σ_slide (adapted toward 0.44; default 0.3). */
  pottsSlideSigma?: Real;
  /** Move-selection weight of the `cluster.pottsSlide` Potts entry slide (default 1). */
  pottsSlideWeight?: Real;
  /** `Gamma(shape, rate)` prior on the CRP concentration α_z (defaults 1, 1 ⇒ Exp(1)).
   *  Only active when `alphaZWeight > 0` (otherwise α_z is held fixed at its init). */
  alphaZPriorShape?: Real;
  alphaZPriorRate?: Real;
  /** Initial slice width for the `cluster.alphaZSlice` log-α_z slice (default 1). */
  alphaZSliceWidth?: Real;
  /** Move-selection weight of the `cluster.alphaZSlice` concentration slice.  Default 0
   *  (α_z held fixed — the spec's "if α_z is sampled"); set > 0 to sample it. */
  alphaZWeight?: Real;
}

const LOG_2PI = Math.log(2 * Math.PI);
/** `log N(x; mean, sd²)`. */
function normalLogPdf(x: number, mean: number, sd: number): Real {
  const z = (x - mean) / sd;
  return -0.5 * LOG_2PI - Math.log(sd) - 0.5 * z * z;
}

/** All-zero k×k matrix (the factorable-null Potts point). */
function zerosKxK(k: number): number[][] {
  return Array.from({ length: k }, () => new Array<number>(k).fill(0));
}

/**
 * The cap-2 TKF-DP column-clustering term (`\secref{tkfdp}`).  Requires a
 * {@link BlockyRateMatrix} substitution base (the host site-class mixture, K_c
 * classes) — the singleton/pair marginals sum over its classes.  Reads
 * `params.sub` at override time (so any folding of the sub model is honoured;
 * TKF-DP itself does not sample the sub model, so `params.sub === base.sub`).
 */
export function columnCRPCap2Prior(base: TKF92Params, opts: ColumnCRPCap2Opts = {}): LogTargetTerm {
  if (!(base.sub instanceof BlockyRateMatrix)) {
    throw new Error('columnCRPCap2Prior requires a BlockyRateMatrix substitution base (the host K_c site-class mixture)');
  }
  const k = base.sub.getRepresentativeDense().getSize();
  const alphaZ0 = opts.alphaZ ?? 1;
  const sigmaH = opts.sigmaH ?? 1;
  if (!(sigmaH > 0) || !Number.isFinite(sigmaH)) throw new Error(`columnCRPCap2Prior: sigmaH must be positive finite, got ${sigmaH}`);
  if (!(alphaZ0 > 0) || !Number.isFinite(alphaZ0)) throw new Error(`columnCRPCap2Prior: alphaZ must be positive finite, got ${alphaZ0}`);
  const initH = opts.initH ?? zerosKxK(k);
  const alphaZWeight = opts.alphaZWeight ?? 0;
  const alphaZShape = opts.alphaZPriorShape ?? 1, alphaZRate = opts.alphaZPriorRate ?? 1;

  // Per-class-pair pPmarg cache (DP-1), shared across the override's lifetime.
  // A plain Map structurally satisfies PairLikelihoodCache (get → V|undefined, set → void).
  const pairCache = new Map<string, number>();

  const readPartition = (extra: Map<string, StateSlot>): Map<string, string> =>
    (extra.get('column.partition')?.value as Map<string, string> | undefined) ?? new Map();
  const readPotts = (extra: Map<string, StateSlot>): number[][] => {
    const slot = extra.get('cluster.pottsMatrix')?.value as number[] | undefined;
    return slot ? slotToPotts(slot, k) : zerosKxK(k);
  };
  const readAlphaZ = (extra: Map<string, StateSlot>): Real =>
    (extra.get('cluster.alphaZ')?.value as number[] | undefined)?.[0] ?? alphaZ0;

  const overrides = new Map<string, LikelihoodFactorOverride>([
    ['substitution-felsenstein', async (history, params, extra) => {
      const blocky = (params as TKF92Params).sub as BlockyRateMatrix;
      return clusterAwareSubstitutionLogL(history, readPartition(extra), blocky, readPotts(extra), undefined, pairCache);
    }],
  ]);

  return {
    name: 'columnCRPCap2Prior',
    stateSchema: [
      { slotName: 'column.partition', kind: 'StringMap' },
      { slotName: 'cluster.pottsMatrix', kind: 'RealArray' },
      { slotName: 'cluster.alphaZ', kind: 'RealArray' },
    ],
    requiredConstraints: {},
    logProb: (state: ChainState): Real => {
      const partition = readPartition(state.extra);
      const alphaZ = readAlphaZ(state.extra);
      // CRP cap-2 partition prior (needs the current column count M + pair count).
      const ctx = buildClusterContext(state.history);
      let lp = crpCap2LogDensity(partitionSummaryFromSlot(partition, ctx), alphaZ);
      // iid N(0, σ_H²) over the unique Potts entries (the upper-tri slot packing).
      const slot = state.extra.get('cluster.pottsMatrix')?.value as number[] | undefined;
      if (slot) for (const x of slot) lp += normalLogPdf(x, 0, sigmaH);
      // Gamma(shape, rate) prior on α_z (only meaningful when α_z is sampled).
      if (alphaZWeight > 0) lp += logGammaPdf(alphaZ, alphaZShape, alphaZRate);
      return lp;
    },
    operators: [
      reassignColumnsOperator(base, pairCache, { subsampleFraction: opts.reassignSubsample, weight: opts.reassignWeight }),
      pottsSlideOperator(opts.pottsSlideSigma ?? 0.3, opts.pottsSlideWeight ?? 1),
      alphaZSliceOperator(alphaZShape, alphaZRate, opts.alphaZSliceWidth ?? 1, alphaZWeight),
    ],
    onHistoryProposed: (oldState, proposedHistory, _rng) => reassignBookkeeping(oldState, proposedHistory),
    sampleInitial: (_rng: RandomNumberGenerator): Map<string, StateSlot> => {
      const m = new Map<string, StateSlot>();
      m.set('column.partition', { kind: 'StringMap', value: new Map<string, string>() }); // all singletons
      m.set('cluster.pottsMatrix', { kind: 'RealArray', value: pottsToSlot(initH) });
      m.set('cluster.alphaZ', { kind: 'RealArray', value: [alphaZ0] });
      return m;
    },
    likelihoodFactorOverrides: overrides,
  };
}
