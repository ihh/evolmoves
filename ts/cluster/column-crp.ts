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
import { Real, RandomNumberGenerator , Util } from './../mathutil';
import { RateMatrix, BlockyRateMatrix } from '../submat';
import { TKF92Params, getTempCoup } from '../tkf';
import { LogTargetTerm, ChainState, StateSlot, LikelihoodFactorOverride } from '../priors';
import { crpLogDensity } from './cap2-crp';
import {
  buildClusterContext, blockSizesFromSlot, clusterAwareSubstitutionLogL,
  clusterFactorDecomposition, pottsToSlot, slotToPotts,
} from './cluster-likelihood';
import { reassignColumnsOperator, repairBookkeeping, annealedRepairBookkeeping, REASSIGN_SLOT } from './reassign';
import { makePottsCap2Model } from './covariation-model';
import { pottsSlideOperator, alphaZSliceOperator } from './cluster-moves';
import { BoundedPairLikelihoodCache } from './pair-marginal';
import { selectPinnedRealignSpan, nSpansForRegion, relabelCoupledPartitionByDelta } from './pinned-realign';
import { logGammaPdf } from '../substmodels/block-gibbs';
import { Node } from '../tree';
import { EnvelopeCoordinates, BuildMSA } from '../history';
import { MSA } from '../msa';

/** Default live-entry ceiling of the per-class-pair pPmarg memo cache (DP-1) — ~301 B/entry,
 *  so 1e6 ≈ 300 MB.  The cache memoises a deterministic key→f64, so this bound is purely a
 *  RAM cap; under-sizing it only costs recomputation (correctness-neutral). */
const DEFAULT_PAIR_CACHE_MAX_ENTRIES = 1_000_000;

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
  /** F2.5b "real S-1" pinned-pair realign (`\secref{tkfdp-column-changing}`, Extension H).
   *  Default `false` (off): `alignBranch` (if its weight is non-zero) uses the DP-6a RE-SEAT
   *  repair.  `true`: register the {@link LogTargetTerm.proposeRealignAnchors} hook so
   *  `alignBranch` instead realigns only the PARTITION-PRESERVING span between two coupled
   *  match-pins (no re-seat, no cap-2 decline).  Coexists with re-seat; opt-in until DB-gated. */
  pinnedRealign?: boolean;
  /** Live-entry ceiling of the per-class-pair pPmarg memo cache (DP-1).  Default
   *  {@link DEFAULT_PAIR_CACHE_MAX_ENTRIES} (1e6 ≈ 300 MB).  The cache is a deterministic
   *  key→f64 memo, so this is a pure RAM bound — eviction is correctness-neutral (a re-miss
   *  recomputes the identical value).  `Infinity` ⇒ unbounded (the old `new Map`); `0` ⇒
   *  caching disabled (recompute always).  Use a larger value for big protein families whose
   *  per-sweep working set (`candPairs·C²`) exceeds the default. */
  pairCacheMaxEntries?: number;
  /** DP-6b annealed column-changing repair (`\secref{tkfdp-column-changing}`, "Annealed repair";
   *  eq:tkfdp-annealed-R).  Number of Neal tempered-transition rungs along the coupling axis the
   *  repair anneals through.  Default 0 ⇒ the DP-6a single prior-draw repair ({@link
   *  repairBookkeeping}, bit-identical).  `> 0` routes to {@link annealedRepairBookkeeping}: melt
   *  the realigned region's couplings off (β: 1/T_coup → 0), realign decoupled, re-freeze them on
   *  (β: 0 → 1/T_coup) — trading cost for acceptance, NOT bias.  Opt-in until the n>0 exact-oracle
   *  DB gate confirms it (the residual cap-2-boundary risk, doc/plans/dp6b-annealed-repair.md). */
  annealRungs?: number;
}

const LOG_2PI = Util.log(2 * Math.PI);
/** `log N(x; mean, sd²)`. */
function normalLogPdf(x: number, mean: number, sd: number): Real {
  const z = (x - mean) / sd;
  return -0.5 * LOG_2PI - Util.log(sd) - 0.5 * z * z;
}

/** All-zero k×k matrix (the factorable-null Potts point). */
function zerosKxK(k: number): number[][] {
  return Array.from({ length: k }, () => new Array<number>(k).fill(0));
}

/**
 * The cap-2 TKF-DP column-clustering term (`\secref{tkfdp}`).  Works with ANY
 * {@link RateMatrix} substitution base: a multi-class {@link BlockyRateMatrix} (the
 * host site-class mixture, K_c classes) has the singleton/pair marginals sum over its
 * classes; a plain dense generator is the C=1 case.  Coevolution does NOT need a
 * mixture — the coupling is the alphabet-dimensional Potts `H` (k = |alphabet|),
 * independent of the site-class count.  Reads `params.sub` at override time (so any
 * folding of the sub model is honoured; TKF-DP itself does not sample the sub model,
 * so `params.sub === base.sub`).
 */
export function columnCRPCap2Prior(base: TKF92Params, opts: ColumnCRPCap2Opts = {}): LogTargetTerm {
  const k = base.sub.getRepresentativeDense().getSize();
  const alphaZ0 = opts.alphaZ ?? 1;
  const sigmaH = opts.sigmaH ?? 1;
  if (!(sigmaH > 0) || !Number.isFinite(sigmaH)) throw new Error(`columnCRPCap2Prior: sigmaH must be positive finite, got ${sigmaH}`);
  if (!(alphaZ0 > 0) || !Number.isFinite(alphaZ0)) throw new Error(`columnCRPCap2Prior: alphaZ must be positive finite, got ${alphaZ0}`);
  const initH = opts.initH ?? zerosKxK(k);
  const alphaZWeight = opts.alphaZWeight ?? 0;
  const alphaZShape = opts.alphaZPriorShape ?? 1, alphaZRate = opts.alphaZPriorRate ?? 1;

  // Per-class-pair pPmarg cache (DP-1), shared across the override's lifetime.  Memory-BOUNDED
  // (the unbounded `new Map` grew ~301 B/entry forever — reassign inserts |candPairs|·C² entries
  // per sweep and tHash/hHash turn over every iteration — OOMing long protein runs).  Eviction is
  // correctness-neutral: the value is a deterministic function of the key, so a re-miss recomputes
  // the identical f64 and every accept/reject decision is bit-identical.  Generational (not
  // delete-oldest) to dodge V8's Map-tombstone cliff — see BoundedPairLikelihoodCache.
  const pairCache = new BoundedPairLikelihoodCache(opts.pairCacheMaxEntries ?? DEFAULT_PAIR_CACHE_MAX_ENTRIES);

  // The covariation LIKELIHOOD is the cap-2 Potts {@link CovariationModel} (B-layer): the sampler
  // (reassign sweep + column-changing repair) and the factor overrides all score through it.  Holds
  // the cross-call p_smarg memo; shares `pairCache` for p_pmarg.  A future variant (latent dynamic
  // field, blocks > 2) is a different CovariationModel behind this same seam.
  const model = makePottsCap2Model(base);

  const readPartition = (extra: Map<string, StateSlot>): Map<string, string> =>
    (extra.get('column.partition')?.value as Map<string, string> | undefined) ?? new Map();
  const readPotts = (extra: Map<string, StateSlot>): number[][] => {
    const slot = extra.get('cluster.pottsMatrix')?.value as number[] | undefined;
    return slot ? slotToPotts(slot, k) : zerosKxK(k);
  };
  const readAlphaZ = (extra: Map<string, StateSlot>): Real =>
    (extra.get('cluster.alphaZ')?.value as number[] | undefined)?.[0] ?? alphaZ0;

  const overrides = new Map<string, LikelihoodFactorOverride>([
    // f_sub + f_coupExcess = `Σ_singletons pSmarg + Σ_pairs pPmarg` (DP-2b).  Kept
    // as the FULL coupling-aware value so a coevolving pair under non-zero H moves
    // this factor; the separable tempering (DP-7) re-splits it via the
    // 'coupling-excess' factor below (each tempered by its own axis).
    ['substitution-felsenstein', async (history, params, extra) => {
      const sub = (params as TKF92Params).sub;
      return clusterAwareSubstitutionLogL(history, readPartition(extra), model, sub, readPotts(extra), undefined, pairCache);
    }],
    // F2.5b DP-7: the coupling factor f_coup = `Σ_pairs Δ_coup` (\eqref{eq:tkfdp-fcoup}).
    // makeTargetLogLikelihood applies the coupling CORRECTION `(1/T_coup − 1/T_sub)`
    // to this (the 'substitution-felsenstein' value already carries it at 1/T_sub),
    // and the replica swap reads it untempered as f_coup.  ≡ 0 at H ≡ 0.
    ['coupling-excess', async (history, params, extra) => {
      const sub = (params as TKF92Params).sub;
      return clusterFactorDecomposition(history, readPartition(extra), model, sub, readPotts(extra), undefined, pairCache).fCoupExcess;
    }],
  ]);

  // F2.5b "real S-1" pinned-pair realign hook (Extension H, `\secref{tkfdp-column-changing}`),
  // OPT-IN via `opts.pinnedRealign` (default off ⇒ undefined ⇒ alignBranch keeps the DP-6a
  // RE-SEAT repair path, bit-identical to pre-S-1).  When on, a single-branch realign 𝒲={u,v}
  // is confined to a PARTITION-PRESERVING span (singleton interior between two coupled MATCH
  // pins); returns the AlignSubtree env-proposer pair, or null if the branch has no such span
  // (⇒ alignBranch is a no-op — it must NOT realign full-envelope, which would move a coupled
  // column).  `proposeEnvCoords` re-resolves the pins as columns of whatever MSA AlignSubtree
  // hands it (by `columnCoordsKey`, via a ClusterContext over that MSA with the SAME canon);
  // `logEnvCoordsProposalProb` recomputes the uniform −log(nSpans).  Pins preserved + partition
  // (hence nSpans) invariant ⇒ the env-proposal Hastings AlignSubtree folds cancels EXACTLY.
  const pinnedRealignHook: LogTargetTerm['proposeRealignAnchors'] = (state, region, rng) => {
    if (region.size < 2) return null;                           // need ≥1 branch to realign
    const partition = readPartition(state.extra);
    const ctx0 = buildClusterContext(state.history);            // current MSA
    // The realigned region is a single branch ({u,v}, alignBranch), a 3-star ({m,a,b,c},
    // alignNode), or a whole subtree (alignSubtree).  A pin is a coupled column present at
    // EVERY region node (so it anchors every pairwise alignment the realign touches) — see
    // `pinnedRealignSpans`.  The span between two adjacent pins is singleton-only, so the
    // realign maps singletons to singletons and the cap-2 partition is invariant regardless
    // of how many branches the region spans.
    const sel = selectPinnedRealignSpan(ctx0, partition, region, rng);
    if (!sel) return null;                                      // no realignable span on this region
    const keyL = ctx0.colHash.get(sel.anchors[0])!;
    const keyR = ctx0.colHash.get(sel.anchors[1])!;
    return {
      proposeEnvCoords: (_rng: RandomNumberGenerator, msa: MSA, _nodeset: Set<Node>): EnvelopeCoordinates => {
        const c = buildClusterContext(state.history, msa);      // same canon ⇒ keys hit the partition
        const cL = c.hashToCol.get(keyL), cR = c.hashToCol.get(keyR);
        if (!cL || !cR) throw new Error(`proposeRealignAnchors: anchor pin (${keyL} / ${keyR}) absent from the realigned MSA — the pins must be preserved (kernel bug).`);
        return [cL, cR];
      },
      logEnvCoordsProposalProb: (msa: MSA, _nodeset: Set<Node>, _envCoords: EnvelopeCoordinates): Real => {
        // Re-key the partition from the ORIGINAL MSA onto `msa` by the realign's per-node length
        // delta (the right pin `sel.anchors[1]` is the shift boundary), so a coupled column whose
        // seqpos-hash shifted under a length-changing realign (alignNode/alignSubtree) is still
        // recognised as a pin.  Identity for the current MSA (δ≡0) and for single-branch alignBranch
        // (no node length changes); only a length-changing proposed MSA is re-keyed.  Without this
        // the right pin's shifted hash reads as un-coupled ⇒ 0 spans ⇒ −∞ ⇒ the move's H-R is NaN.
        const relabeled = relabelCoupledPartitionByDelta(ctx0, msa, partition, sel.anchors[1]);
        const c = buildClusterContext(state.history, msa);
        const n = nSpansForRegion(c, relabeled, region);
        return n > 0 ? -Util.log(n) : -Infinity;                // uniform over spans; 0 spans ⇒ unreachable
      },
      // Accept-time partner of the env-density re-key: carry the cap-2 pairing onto the accepted
      // (post-realign) history's columns by the SAME per-node Δlength shift, instead of letting the
      // hash-based `reassignBookkeeping` drop the pin when its seqpos-hash moved.  The realign is
      // partition-PRESERVING, so nothing is pending for the reassign sweep (empty `REASSIGN_SLOT`).
      relabelPartition: (proposedHistory): Map<string, StateSlot> => {
        const newPartition = relabelCoupledPartitionByDelta(ctx0, BuildMSA(proposedHistory), partition, sel.anchors[1]);
        const patch = new Map<string, StateSlot>();
        patch.set('column.partition', { kind: 'StringMap', value: newPartition });
        patch.set(REASSIGN_SLOT, { kind: 'StringMap', value: new Map<string, string>() });
        return patch;
      },
    };
  };

  // The CRP partition prior.  Amendment 3 (`\secref{tkfdp-tempering}`) leaves it
  // UNTEMPERED — it is NOT part of f_coup (only Σ Δ_coup carries T_coup) — so it sits
  // on the `'default'` axis in `logProbDecomposed` and contributes 0 to the replica
  // swap's f_coup.  Factored out so `logProb` (full prior) and `logProbDecomposed`
  // agree on one definition.
  const crpDensity = (state: ChainState): Real => {
    const ctx = buildClusterContext(state.history);
    // LF-5: general n-ary Ewens density (== the cap-2 closed form when every block ≤ 2).
    return crpLogDensity(blockSizesFromSlot(readPartition(state.extra), ctx), readAlphaZ(state.extra));
  };
  // The iid N(0, σ_H²) prior over the unique Potts entries — the Potts-H prior `p(H)`,
  // a pure function of the `cluster.pottsMatrix` slot.  Factored out so the F2.8
  // override-sharing split (`multiFamilyLatentLogProb` below) can route it to the
  // GLOBAL term (counted once) and leave the α_z Gamma + CRP partition prior per-family.
  const pottsHPrior = (state: ChainState): Real => {
    let lp = 0;
    const slot = state.extra.get('cluster.pottsMatrix')?.value as number[] | undefined;
    if (slot) for (const x of slot) lp += normalLogPdf(x, 0, sigmaH);
    return lp;
  };
  // The optional Gamma(α_z) prior — a function of the (per-family) `cluster.alphaZ` slot.
  const alphaZGammaPrior = (state: ChainState): Real =>
    alphaZWeight > 0 ? logGammaPdf(readAlphaZ(state.extra), alphaZShape, alphaZRate) : 0;
  // The NON-coupling part of the term's prior: `p(H, α_z) = p(H)·p(α_z)`.  NOT tempered
  // (it sits on the 'default' axis).
  const pottsAlphaZPrior = (state: ChainState): Real => pottsHPrior(state) + alphaZGammaPrior(state);

  return {
    name: 'columnCRPCap2Prior',
    stateSchema: [
      { slotName: 'column.partition', kind: 'StringMap' },
      { slotName: 'cluster.pottsMatrix', kind: 'RealArray' },
      { slotName: 'cluster.alphaZ', kind: 'RealArray' },
    ],
    requiredConstraints: {},
    logProb: (state: ChainState): Real => crpDensity(state) + pottsAlphaZPrior(state),
    // F2.8 Seam-1 override-sharing: the PER-FAMILY (latent) part of this prior — the
    // CRP partition density + the α_z Gamma — leaving `pottsHPrior` as the GLOBAL
    // (shared, counted-once) Potts-H prior `logProb − multiFamilyLatentLogProb`.  α_z
    // stays per-family because the CRP partition prior depends on it, so a shared α_z
    // would make the global accept miss the Σ_f CRP-prior change (see DB SAFETY in
    // multifamily-override-sharing.ts).
    multiFamilyLatentLogProb: (state: ChainState): Real => crpDensity(state) + alphaZGammaPrior(state),
    // F2.5b DP-7 (F5.5 extension B): T_coup tempers ONLY the data-driven
    // coupling-excess Σ Δ_coup (carried by the `'coupling-excess'` likelihood-factor
    // override, NOT this prior).  The CRP partition prior and the Potts/α_z prior are
    // BOTH untempered (`\secref{tkfdp-tempering}`, Amendment 3) → the `'default'` axis
    // (T=1); the `'coup'` axis carries nothing from this term's `logProb`.  The sum
    // equals `logProb` exactly (the extension-B contract), so `sumTermLogProbsTempered`
    // is bit-identical to the scalar `logProb` on any chain whose `'default'` T=1.
    logProbDecomposed: (state: ChainState) => new Map<string, Real>([
      ['default', crpDensity(state) + pottsAlphaZPrior(state)],
    ]),
    operators: [
      reassignColumnsOperator(base, pairCache, model, { subsampleFraction: opts.reassignSubsample, weight: opts.reassignWeight }),
      pottsSlideOperator(opts.pottsSlideSigma ?? 0.3, opts.pottsSlideWeight ?? 1),
      alphaZSliceOperator(alphaZShape, alphaZRate, opts.alphaZSliceWidth ?? 1, alphaZWeight),
    ],
    // DP-6a column-changing repair (`\secref{tkfdp-column-changing}`): after the
    // deterministic relabel, RE-SEAT the changed/orphaned (W) columns from the cap-2
    // CRP conditional and return the move's repair Hastings term.  For a column-
    // PRESERVING move (W empty — every move that is live under fixed-alignment
    // `--sample-tkfdp` today) this is the relabel with logHR 0, bit-identical to the
    // old `reassignBookkeeping`.  The repair activates only once the alignment moves
    // are un-zeroed AND scored decoupled with a patched-extra priorDelta (see
    // `repairBookkeeping` and the align-move accept path).
    onHistoryProposed: (oldState, proposedHistory, rng, region, params) => {
      // DP-7 Amendment 3 (`\secref{tkfdp-tempering}`): on a HOT replica rung the coupling-excess
      // correction is tempered by 1/T_coup so the column-changing accept matches that rung's
      // tempered target.  Cold (no params / T_coup=1) ⇒ 1.
      const tCoup = params ? getTempCoup(params) : 1;
      const repairOpts = { base: base.sub, model, pairCache, k, alphaZ: readAlphaZ(oldState.extra), tCoup };
      // DP-6b: route to the annealed (Neal tempered-transition) repair when `annealRungs > 0`,
      // else the DP-6a single prior-draw repair (bit-identical at annealRungs=0).
      return (opts.annealRungs && opts.annealRungs > 0)
        ? annealedRepairBookkeeping(oldState, proposedHistory, rng, { ...repairOpts, nRungs: opts.annealRungs }, region)
        : repairBookkeeping(oldState, proposedHistory, rng, repairOpts, region);
    },
    // DP-6a: strip BOTH cluster factors so a realign is scored decoupled (ℓ_sing,
    // no orphan throw); `onHistoryProposed` re-adds the coupling + repair Hastings term.
    realignDecoupledFactors: ['substitution-felsenstein', 'coupling-excess'],
    // F2.5b "real S-1": pin alignBranch to a partition-preserving span — OPT-IN.  Off (default)
    // ⇒ the field is absent ⇒ alignBranch keeps the DP-6a re-seat path (bit-identical).
    ...(opts.pinnedRealign ? { proposeRealignAnchors: pinnedRealignHook } : {}),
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
