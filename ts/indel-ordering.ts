/**
 * The reusable **indel-ordering plugin** (route B of `doc/archive/proposals/indel-ordering-plugin.md`).
 *
 * A pairwise alignment encodes only the HOMOLOGY $H$ (which residues are aligned); the within-gap
 * insertion/deletion *ordering* $\psi$ — the specific state path through each gap region — is a
 * separate, sampleable object.  EvolMoves' standard indel target is **order-marginal**
 * (`logPairAlignGapProb` sums the closed-form $_2F_1$ over orderings, so it depends only on $H$).
 * An **order-sensitive** target (MixDom; future context-dependent indel models) scores ONE
 * ordering, so to sample alignments under it the ordering must persist as auxiliary state $\psi$
 * the chain marginalises.
 *
 * This is exactly an F5.5 stateful `LogTargetTerm` (TKF-DP-shaped): it owns the `'indel.ordering'`
 * slot ($BranchKey \to SmideStatePath$), seeds it by stochastic traceback, samples it with a
 * dedicated MH operator, and contributes NOTHING to the target itself (`logProb: () => 0`) — the
 * order-sensitive target's likelihood override reads the slot and scores the specific ordering.
 *
 * **Correctness of `indel.resampleOrdering` is structural, not a guess.**  The operator resamples a
 * whole branch's path by `SamplePaths` — a draw $\psi' \sim q(\cdot\mid H)$ **independent of the
 * current** $\psi$ (the standard TKF order-marginal-normalised path posterior, density
 * `logPathTransProb − logPairAlignGapProb`).  That makes it a textbook **independence sampler**: with
 * `opLogHR = log q(\psi_{old}) − log q(\psi_{new})` and the runner adding the order-sensitive target
 * ratio, the accept is `min(1, [π(ψ')q(ψ)]/[π(ψ)q(ψ')])`, whose flux
 * `π(ψ)q(ψ')·min(1, …)` is symmetric in (ψ, ψ′) ⇒ detailed balance holds for ANY target π and ANY
 * proposal q.  Validated by the exact-enumeration DB test (`indel-ordering.test.ts`).
 *
 * P0 (this file): the slot + codec + `sampleInitial` + the `indel.resampleOrdering` operator.
 * P1 (deferred): the `onHistoryProposed` carry/resample adapter for alignment/topology moves and the
 * `withIndelOrdering(targetTerm)` helper (`doc/archive/proposals/indel-ordering-plugin.md` §3a/§3).
 */
import { Real } from './mathutil';
import { History } from './history';
import { Tree, Node, BranchKey, parseBranch, GetTreeNodes } from './tree';
import { TKF92Params } from './tkf';
import { RandomNumberGenerator } from './mathutil';
import { SmideStatePath } from './smide';
import {
  ChainState, StateSlot, Operator, LogTargetTerm, LikelihoodFactorOverride, registerSlotCodec,
} from './priors';
import { BranchPaths, SamplePaths, logSampledPathsProb, makeTKFLogLikelihoodComponents } from './mcmc';

/** Canonical slot name for the within-gap insertion/deletion ordering auxiliary $\psi$. */
export const INDEL_ORDERING_SLOT = 'indel.ordering';
/** Slot `kind` tag for a {@link BranchPaths} value (BranchKey → SmideStatePath). */
export const BRANCH_PATHS_KIND = 'BranchPaths';

/** Codec for the `'indel.ordering'` slot value (a {@link BranchPaths}).  Serialises to a JSON-safe
 *  `{ [branchKeyString]: number[] }` over the canonical (smaller→larger) entries; deserialises back
 *  to a fresh `BranchPaths` so callers can mutate without aliasing the snapshot.  Branch keys are
 *  packed integers (`makeBranchKey`); `parseBranch` decodes each to `[lo, hi]` with `lo < hi`, so
 *  `set(lo, hi, path)` re-stores the canonical-direction path verbatim. */
registerSlotCodec(BRANCH_PATHS_KIND, {
  serialize: (v) => {
    const bp = v as BranchPaths;
    const out: Record<string, number[]> = {};
    for (const [key, path] of bp.entries()) out[String(key)] = path.slice();
    return out;
  },
  deserialize: (s) => {
    const obj = s as Record<string, number[]>;
    const bp = new BranchPaths();
    for (const ks of Object.keys(obj)) {
      const [lo, hi] = parseBranch(Number(ks) as BranchKey);
      bp.set(lo, hi, (obj[ks] as SmideStatePath).slice());
    }
    return bp;
  },
});

/** Deep-copy a {@link BranchPaths} (fresh inner map + per-branch path arrays). */
export function cloneBranchPaths(bp: BranchPaths): BranchPaths {
  const out = new BranchPaths();
  for (const [key, path] of bp.entries()) {
    const [lo, hi] = parseBranch(key);
    out.set(lo, hi, path.slice());
  }
  return out;
}

/** Read the `'indel.ordering'` slot as a {@link BranchPaths}, or `undefined` if unset. */
export function orderingFromExtra(extra: Map<string, StateSlot>): BranchPaths | undefined {
  const slot = extra.get(INDEL_ORDERING_SLOT);
  return slot === undefined ? undefined : (slot.value as BranchPaths);
}

/** The canonical root used to orient branches (ancestor/descendant) for the path proposal — the
 *  same `max(node)` convention `parseTreeAndMSA` uses for a parsed history.  Forward/reverse/seed all
 *  use it, so the orientation (hence the asymmetric joint-pair-HMM density) is self-consistent. */
function canonicalRoot(tree: Tree): Node {
  let root = -Infinity;
  for (const n of GetTreeNodes(tree)) if (n > root) root = n;
  return root;
}

/**
 * Resample the within-gap ordering $\psi_b$ on ONE branch by an independence draw from the standard
 * TKF path posterior (`SamplePaths` on the single-branch subtree).  Returns the proposed state (slot
 * patched on branch `b`) and the proposal Hastings ratio `log q(ψ_old) − log q(ψ_new)` (the runner
 * adds the order-sensitive target ratio).  Exposed for the DB test (drives a fixed branch).
 */
export function proposeResampleBranch(
  state: ChainState, branchKey: BranchKey, rng: RandomNumberGenerator, params: TKF92Params,
): { proposed: ChainState; logHR: Real } {
  const root = canonicalRoot(state.history.tree);
  const single: Tree = new Set<BranchKey>([branchKey]);
  const oldBP = orderingFromExtra(state.extra)!;
  // Reverse proposal density of the CURRENT ordering (rng-free) — computed before the forward draw so
  // the rng-consumption order is stable for replay.
  const logQold = logSampledPathsProb(single, root, state.history, oldBP, params);
  // Forward: draw a fresh ordering on this branch and its proposal density.
  const [drawnBP, logQnew] = SamplePaths(rng, single, root, state.history, params);
  const [lo, hi] = parseBranch(branchKey);
  const newBP = cloneBranchPaths(oldBP);
  newBP.set(lo, hi, drawnBP.get(lo, hi)!);
  const extra = new Map(state.extra);
  extra.set(INDEL_ORDERING_SLOT, { kind: BRANCH_PATHS_KIND, value: newBP });
  return { proposed: { history: state.history, extra }, logHR: logQold - logQnew };
}

/** True iff branch `(lo,hi)` has the SAME pairwise alignment (homology) and endpoint sequence
 *  lengths in both histories — i.e. its ordering can be carried unchanged.  Compared over the
 *  canonical `(lo,hi)` orientation in both. */
function sameBranchAlignment(oldH: History, newH: History, lo: Node, hi: Node): boolean {
  if (oldH.seqLen.get(lo) !== newH.seqLen.get(lo)) return false;
  if (oldH.seqLen.get(hi) !== newH.seqLen.get(hi)) return false;
  const a = oldH.pairwise.get(lo, hi), b = newH.pairwise.get(lo, hi);
  if (a === undefined || b === undefined) return false;
  const pa = a.getPairs(), pb = b.getPairs();
  if (pa.length !== pb.length) return false;
  for (let k = 0; k < pa.length; k++) if (pa[k][0] !== pb[k][0] || pa[k][1] !== pb[k][1]) return false;
  return true;
}

/**
 * Reconcile the `'indel.ordering'` slot when a core alignment/topology move proposes a new history —
 * the **carry / resample / drop** protocol (`doc/archive/proposals/indel-ordering-plugin.md` §3a).  For each
 * branch of the PROPOSED history: CARRY $\psi_b$ if the branch survives with an unchanged pairwise
 * alignment (no Hastings contribution — it cancels), else FRESH-sample $\psi'_b$ from the standard
 * TKF path posterior (`SamplePaths`) and subtract its forward density.  For each OLD branch not
 * carried (DESTROYED or REALIGNED): add the reverse density of its old ordering.  The returned
 * `logHR` is therefore
 *   `Σ_{destroyed ∪ realigned} log q(ψ_b^old | H)  −  Σ_{created ∪ realigned} log q(ψ'_b | H')`,
 * exactly the rjMCMC dimension-matching the joint $(H,\psi)$ detailed balance requires (the standard
 * "reverse density of destroyed auxiliary minus forward density of created auxiliary").  This is the
 * ψ-side of the hook's `logHR`; an order-sensitive target adds its `ℓ(H',ψ') − ℓ(H,ψ)` likelihood
 * delta on top (see the plugin doc §4 / the future `withIndelOrdering` helper).
 *
 * `oldState.extra` is never mutated; a fresh {@link BranchPaths} is returned.  Consumes `rng` (the
 * fresh draws), so the runner must call it in fixed registration order for replay determinism.
 */
export function reconcileOrdering(
  oldState: ChainState, proposedHistory: History, rng: RandomNumberGenerator, params: TKF92Params,
): { newOrdering: BranchPaths; logHR: Real } {
  const oldHistory = oldState.history;
  const oldBP = orderingFromExtra(oldState.extra);
  const oldRoot = canonicalRoot(oldHistory.tree);
  const newRoot = canonicalRoot(proposedHistory.tree);
  const newBP = new BranchPaths();
  let logHR = 0;

  const branchLogQ = (history: History, root: Node, bp: BranchPaths, branchKey: BranchKey): Real =>
    logSampledPathsProb(new Set<BranchKey>([branchKey]), root, history, bp, params);

  const carried = (bk: BranchKey): boolean => {
    if (oldBP === undefined || !oldHistory.tree.has(bk)) return false;
    const [lo, hi] = parseBranch(bk);
    return sameBranchAlignment(oldHistory, proposedHistory, lo, hi);
  };

  // CANONICAL (sorted-BranchKey) iteration order on BOTH loops.  The forward loop CONSUMES `rng`
  // (SamplePaths) per non-carried branch, and the reverse loop float-accumulates `logHR`; with ≥2
  // non-carried branches (an alignNode 3-star / alignSubtree realign) a `Tree`-Set insertion-order walk
  // would assign the rng draws — and float-sum the densities — in a build-history-dependent order,
  // breaking bit-identical checkpoint/resume AND ledger reproducibility (the kernel must be a pure
  // function of state CONTENT, not how the tree was built — the 2026-07-14 class, cf. the
  // `resampleOrdering` operator below + `canonicalizeTree`).  Sorting by the content-derived packed
  // `BranchKey` makes the rng→branch map and the summation order canonical.  (alignBranch realigns a
  // SINGLE branch ⇒ the sort is a no-op there ⇒ byte-identical to the pre-sort behaviour.)
  // Proposed branches: carry (free) or fresh-sample (subtract forward density).
  for (const bk of [...proposedHistory.tree].sort((a, b) => a - b)) {
    const [lo, hi] = parseBranch(bk);
    if (carried(bk)) {
      newBP.set(lo, hi, oldBP!.get(lo, hi)!.slice());
    } else {
      const [drawn, logQnew] = SamplePaths(rng, new Set<BranchKey>([bk]), newRoot, proposedHistory, params);
      newBP.set(lo, hi, drawn.get(lo, hi)!);
      logHR -= logQnew;
    }
  }
  // Old branches not carried (destroyed, or realigned survivors): add reverse density.
  if (oldBP !== undefined) {
    for (const bk of [...oldHistory.tree].sort((a, b) => a - b)) {
      if (!carried(bk)) logHR += branchLogQ(oldHistory, oldRoot, oldBP, bk);
    }
  }
  return { newOrdering: newBP, logHR };
}

/** Seed the `'indel.ordering'` slot for a history: a stochastic traceback ($\psi \sim q(\cdot\mid H)$)
 *  on every branch via `SamplePaths`.  Used by `sampleInitial` and (P1) by `onHistoryProposed` to
 *  fresh-sample created/realigned branches. */
export function sampleOrdering(history: History, rng: RandomNumberGenerator, params: TKF92Params): BranchPaths {
  const [bp] = SamplePaths(rng, history.tree, canonicalRoot(history.tree), history, params);
  return bp;
}

/**
 * The indel-ordering plugin term (route B).  Owns the `'indel.ordering'` slot, seeds it, and
 * provides the `indel.resampleOrdering` MH operator.  Contributes 0 to the log target — an
 * order-sensitive target's likelihood override is what reads the slot and scores the ordering.
 *
 * `params` is the base TKF92 model used to define the path proposal (the order-marginal TKF path
 * posterior); when the runner passes live per-iteration params to the operator (e.g. under indel
 * resampling), those take precedence so the proposal tracks the current indel model.
 */
export function indelOrderingTerm(params: TKF92Params, opts: { resampleWeight?: Real } = {}): LogTargetTerm {
  const resampleOrdering: Operator = {
    name: 'resampleOrdering',
    kind: 'mh',
    constraints: { preserves: [] },
    effectClass: ['ordering'],
    weight: opts.resampleWeight ?? 1,
    propose(state: ChainState, rng: RandomNumberGenerator, liveParams?: TKF92Params) {
      // CANONICAL (sorted-BranchKey) order: the resampled branch is rng-selected, so the list
      // must be a pure function of the tree's CONTENT, not Set insertion order — otherwise a
      // checkpoint/resume reconstruction of the same tree (rebuilt in a different insertion
      // order) picks a different branch and breaks bit-identical continuation (2026-07-14 class).
      const branches = [...state.history.tree].sort((p, q) => p - q);
      if (branches.length === 0 || orderingFromExtra(state.extra) === undefined) {
        return { proposed: state, logHR: 0 };   // nothing to resample
      }
      const branchKey = branches[Math.min(branches.length - 1, Math.floor(rng() * branches.length))];
      return proposeResampleBranch(state, branchKey, rng, liveParams ?? params);
    },
  };

  return {
    name: 'indelOrdering',
    stateSchema: [{ slotName: INDEL_ORDERING_SLOT, kind: BRANCH_PATHS_KIND }],
    requiredConstraints: {},
    logProb: () => 0,
    sampleInitial(rng: RandomNumberGenerator, partial: ChainState): Map<string, StateSlot> {
      const m = new Map<string, StateSlot>();
      m.set(INDEL_ORDERING_SLOT, { kind: BRANCH_PATHS_KIND, value: sampleOrdering(partial.history, rng, params) });
      return m;
    },
    operators: [resampleOrdering],
  };
}

/** Options for {@link withIndelOrdering}.  The target supplies ONE synchronous order-sensitive
 *  scorer; the helper derives both the steady-state factor override (async) and the move-time
 *  likelihood delta (in `onHistoryProposed`) from it, so there is a single source of truth. */
export interface WithIndelOrderingOpts {
  /** Term name (also the move-type label). */
  name: string;
  /** The likelihood factor the order-sensitive scorer is reported on (e.g. `'indel-pairhmm'`, or for
   *  MixDom `'substitution-felsenstein'` since its forward couples sub+indel into one value). */
  orderedFactorKey: string;
  /** `ℓ(H, ψ)` — the order-sensitive log-likelihood of a history given the ordering ψ.  SYNCHRONOUS
   *  (so `onHistoryProposed`, which is sync, can take the `ℓ(H',ψ')−ℓ(H,ψ)` delta); the steady-state
   *  async factor override is auto-derived from it by reading ψ from `extra`. */
  orderedLogLik: (history: History, ordering: BranchPaths, extra: Map<string, StateSlot>) => Real;
  /** Other likelihood factors this target OWNS but scores as 0 (e.g. MixDom owns `'indel-pairhmm'`
   *  and returns the whole joint on `'substitution-felsenstein'`).  Owned ⇒ stripped during realign
   *  and claimed for mutual-exclusivity with TKF-DP/MixFrag. */
  ownedZeroFactors?: string[];
  /** Selection weight of the `indel.resampleOrdering` operator (default 1). */
  resampleWeight?: Real;
}

/**
 * Compose the indel-ordering plugin (route B) onto an order-sensitive target — the construction
 * helper of `doc/archive/proposals/indel-ordering-plugin.md` §3.  Produces a single {@link LogTargetTerm}
 * that:
 *  - owns the `'indel.ordering'` slot, seeds it, and provides the `indel.resampleOrdering` operator;
 *  - installs the steady-state factor override (auto-derived from `orderedLogLik` reading ψ from
 *    `extra`) on `orderedFactorKey`, plus 0-overrides on `ownedZeroFactors`;
 *  - declares those factors as `realignDecoupledFactors`, so an alignment/topology move scores its
 *    realign DECOUPLED (base TKF, via the validated `stripFactorOverrides` machinery the TKF-DP
 *    cluster prior also uses) and AlignSubtree remains an exact M-H kernel for that base;
 *  - in `onHistoryProposed`, reconciles ψ ({@link reconcileOrdering}: carry/resample/drop +
 *    rjMCMC dimension-matching) AND re-adds the order-sensitive likelihood delta — but as the
 *    EXCESS over the base TKF92 contribution of the OWNED factors, because the realign was scored
 *    DECOUPLED (those factors fall back to their base TKF92 default, which the realign's
 *    `logHR_align(base)` already accounts for at both H and H').  Writing
 *    `ℓ̃(H,ψ) = ℓ(H,ψ) − Σ_{owned f} base_f(H)` (the owned-factor base subtracted), the runner's
 *    `acceptAlignProposal` accepts on
 *    `logHR_align(base) + priorDelta + [ℓ̃(H',ψ')−ℓ̃(H,ψ) + ψ-dimension-matching]`.
 *    Telescoping, the implied joint steady state is
 *    `π(H,ψ) ∝ exp( ℓ(H,ψ) + Σ_{non-owned f} base_f(H) )` — i.e. the order-sensitive ℓ REPLACES the
 *    base TKF92 contribution of the factors it owns (so a MixDom term that owns BOTH factors targets
 *    `exp(ℓ)` alone, the intended pure-MixDom posterior; without this subtraction the alignment move
 *    would carry a spurious `base TKF92(H)` weight — DB-clean but to the WRONG target.  Confirmed by
 *    the joint-(H,ψ) gate `ts/experiments/stat-indel-ordering-joint-db.ts` /
 *    `ts/__tests__/_stat_indel_ordering_joint_db.test.ts`: with the subtraction, empirical TV to the
 *    intended target is ~0.035-0.078 (MC floor) and ~0.22-0.27 to the un-fixed double-indel target;
 *    the bug was first exposed with a bare-reward ℓ where TV to intended was 0.92 vs 0.057 to the
 *    spurious base-weighted target).  This mirrors TKF-DP, whose
 *    `onHistoryProposed` adds only the coupling EXCESS over the decoupled base; the difference is
 *    that TKF-DP's owned base IS part of its target whereas an order-sensitive ℓ replaces it.
 *
 * Known limitation inherited from the hook: topology via the multiple-try (K>1) reattach workhorse
 * is not DB-validated with `realignDecoupledFactors` set (`mcmc-runner.ts` throws) — run topology
 * through K=1 reattach / NNI / PG / PGA, exactly as TKF-DP does.
 *
 * NOTE (cold-target correctness): the owned-factor base subtraction uses the untempered (T=1) base
 * TKF92 components ({@link makeTKFLogLikelihoodComponents}).  At T=1 (the cold/target rung, and any
 * single-chain run) this exactly cancels the base the decoupled realign reintroduced.  On a HOT
 * replica rung the base-indel result-vs-per-transition tempering divergence (CLAUDE.md "Conventions")
 * means the cancellation is only approximate; a tempering-consistent hot-rung treatment is deferred
 * (MixDom uses a single tempering axis, so the cold target is what the swap criterion reads).
 */
export function withIndelOrdering(params: TKF92Params, opts: WithIndelOrderingOpts): LogTargetTerm {
  const orderedOverride: LikelihoodFactorOverride = async (history, _params, extra) => {
    const ordering = orderingFromExtra(extra);
    if (ordering === undefined) {
      throw new Error(`withIndelOrdering(${opts.name}): the '${INDEL_ORDERING_SLOT}' slot is unset — the term must be loaded so sampleInitial seeds it.`);
    }
    return opts.orderedLogLik(history as History, ordering, extra);
  };
  const overrides = new Map<string, LikelihoodFactorOverride>([[opts.orderedFactorKey, orderedOverride]]);
  for (const k of opts.ownedZeroFactors ?? []) overrides.set(k, async () => 0);

  const base = indelOrderingTerm(params, { resampleWeight: opts.resampleWeight });

  // Base TKF92 contribution of the factors THIS term owns, at a given history — exactly what the
  // decoupled realign reintroduces when `realignDecoupledFactors` strips these overrides (and what
  // the realign's `logHR_align(base)` already scores).  Subtracting it from the order-sensitive
  // ℓ in the correction makes ℓ REPLACE (not stack on) the owned base in the joint steady state.
  // Factors with no base TKF92 default (e.g. a TKF-DP-style 'coupling-excess') contribute 0.
  const ownedFactors = [opts.orderedFactorKey, ...(opts.ownedZeroFactors ?? [])];
  const ownsIndel = ownedFactors.includes('indel-pairhmm');
  const ownsSub = ownedFactors.includes('substitution-felsenstein');
  const baseOwnedLL = (history: History, p: TKF92Params): Real => {
    if (!ownsIndel && !ownsSub) return 0;
    const { logIndel, logSub } = makeTKFLogLikelihoodComponents(p)(history);
    return (ownsIndel ? logIndel : 0) + (ownsSub ? logSub : 0);
  };

  return {
    ...base,
    name: opts.name,
    likelihoodFactorOverrides: overrides,
    realignDecoupledFactors: [opts.orderedFactorKey, ...(opts.ownedZeroFactors ?? [])],
    onHistoryProposed(oldState, proposedHistory, rng, _region, liveParams) {
      const p = liveParams ?? params;
      const { newOrdering, logHR: psiHR } = reconcileOrdering(oldState, proposedHistory, rng, p);
      const oldBP = orderingFromExtra(oldState.extra);
      // ℓ̃ = ℓ(H,ψ) − base TKF92 of the owned factors (see baseOwnedLL): the order-sensitive ℓ as an
      // EXCESS over the decoupled base, so the composed accept telescopes to the intended target.
      const losOld = (oldBP ? opts.orderedLogLik(oldState.history, oldBP, oldState.extra) : 0)
        - baseOwnedLL(oldState.history, p);
      const patch = new Map<string, StateSlot>([[INDEL_ORDERING_SLOT, { kind: BRANCH_PATHS_KIND, value: newOrdering }]]);
      const proposedExtra = new Map(oldState.extra); proposedExtra.set(INDEL_ORDERING_SLOT, patch.get(INDEL_ORDERING_SLOT)!);
      const losNew = opts.orderedLogLik(proposedHistory, newOrdering, proposedExtra)
        - baseOwnedLL(proposedHistory, p);
      return { extraPatch: patch, logHR: psiHR + (losNew - losOld) };
    },
  };
}
