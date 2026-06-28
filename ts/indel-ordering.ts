/**
 * The reusable **indel-ordering plugin** (route B of `doc/proposals/indel-ordering-plugin.md`).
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
 * `withIndelOrdering(targetTerm)` helper (`doc/proposals/indel-ordering-plugin.md` §3a/§3).
 */
import { Real } from './mathutil';
import { History } from './history';
import { Tree, Node, BranchKey, parseBranch, GetTreeNodes } from './tree';
import { TKF92Params } from './tkf';
import { RandomNumberGenerator } from './mathutil';
import { SmideStatePath } from './smide';
import {
  ChainState, StateSlot, Operator, LogTargetTerm, registerSlotCodec,
} from './priors';
import { BranchPaths, SamplePaths, logSampledPathsProb } from './mcmc';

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
    weight: opts.resampleWeight ?? 1,
    propose(state: ChainState, rng: RandomNumberGenerator, liveParams?: TKF92Params) {
      const branches = [...state.history.tree];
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
