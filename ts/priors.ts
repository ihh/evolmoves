/**
 * Prior architecture for evolmoves MCMC.
 *
 * The chain's log target is decomposed as
 *
 *     log target(state) = log likelihood(state.history)
 *                       + Σ_t  term[t].logProb(state)
 *
 * Each {@link LogTargetTerm} is a stateless model definition; the
 * sampled state it owns (if any) lives in {@link ChainState.extra},
 * a plain `Map<string, StateSlot>` keyed by slot name.  Operators
 * provided by a term propose changes to the term's declared slots;
 * the runner schedules them alongside the History-mutating moves
 * (AlignSubtree, PruneGraftAlign, etc.).
 *
 * Forward compatibility with `roadmap.md` F3
 * (Yule, birth-death, coalescent, FBD) and F3.4 (relaxed clock) is
 * the design driver — those terms own additional sampled state
 * (group sizes, rates, change points, ...) which lives in `extra`
 * without polluting the core `History` type.
 *
 * This module currently implements one concrete term:
 *   - {@link exponentialBranchLengthPrior}: iid Exp(rate) per branch
 *     length, no sampled state, no operators.  Equivalent to a
 *     Yule prior with birth rate λ conditioned on a fixed topology.
 *
 * Skyline / birth-death / FBD / relaxed-clock implementations will
 * land in a follow-up under the same interface.
 */

import { Integer, Real, RandomNumberGenerator , Util } from './mathutil';
import { ForkedRng } from './rng';
import { Tree, BranchLengthMap, BranchKey, Node } from './tree';
import { History, EnvelopeCoordinates } from './history';
import { MSA } from './msa';
// TKF92Params import was needed by the deleted paramsOverlay method.

// ============================================================================
// Tree constraints
// ============================================================================

/**
 * Structural properties a tree state can carry.  Each constraint
 * the tree currently satisfies must be preserved by every move
 * that touches the tree.  Empty means "no constraints active".
 */
export interface TreeConstraints {
    /** All tips at the same distance from the root (Yule, BD, coalescent). */
    ultrametric: boolean;
    /** Tip times pinned to specified values (subsumes ultrametric when
     *  all tips share a time; generalises to serial sampling).  Used
     *  by FBD and tip-dated coalescent analyses. */
    tipDated: boolean;
    /** Total branch length conserved across moves (PG/PGA work on this
     *  manifold; used by certain SBC test setups). */
    fixedTotalBranchLength: boolean;
    /** Tree TOPOLOGY held fixed — no move may change the branch set (MixDom v1;
     *  any fixed-topology consumer).  A move/operator whose {@link EffectClass}
     *  includes `'topology'` does not preserve this. */
    fixedTopology: boolean;
    /** Branch lengths are DERIVED (Mode-2 time-tree: `B = clockRate·duration`),
     *  not free state — so a move that writes `tree.branchLengths` directly
     *  (`EffectClass` `'branchLength'`) corrupts/ is overridden.  Mode-2 sets
     *  this; the Mode-2-native time/rate moves preserve it (they write the
     *  node-time / clock-rate slots, not branch lengths). */
    derivedBranchLengths: boolean;
}

/**
 * What History/state component a move or operator MUTATES — the cross-cutting
 * "effect class" axis (`doc/plans/compatibility-by-default.md`).  Declaring this
 * is what lets the composition guards (Mode-2 / fixed-topology / multi-family)
 * include a move AUTOMATICALLY, instead of each guard hand-listing move names
 * (which silently go stale).  A move may have several effects (e.g. a
 * realign-prune-graft is `['topology','alignment']`).
 *
 * - `topology`     — changes the tree branch set (NNI / SPR / slides / tkfdpTopology).
 * - `branchLength` — writes branch lengths directly (treeScale / branchSlide / sliceBranch).
 * - `alignment`    — resamples the alignment (alignSubtree / alignBranch / alignNode).
 * - `param`        — resamples model parameters (GTR, indel rates, Γ, +I, …).
 * - `ordering`     — resamples an indel-ordering / within-gap auxiliary (ψ).
 * - `partition`    — resamples a column/site partition (TKF-DP, CAT).
 *
 * The closed set lives as runtime data in {@link EFFECT_CLASSES}; the type is
 * DERIVED from that tuple (one source of truth — the tuple and the union can
 * never drift), and the `mode2-move-guards` completeness test asserts closure.
 */
export const EFFECT_CLASSES = ['topology', 'branchLength', 'alignment', 'param', 'ordering', 'partition'] as const;

export type EffectClass = typeof EFFECT_CLASSES[number];

/** A move's contract: which constraints it preserves. */
export interface MoveConstraints {
    /** Constraint flags this move guarantees to keep true if they were
     *  true before the move.  A move is admissible iff every constraint
     *  the current state requires is in `preserves`. */
    preserves: (keyof TreeConstraints)[];
}

// ============================================================================
// State
// ============================================================================

/**
 * One element of the chain's additional state.  The `kind` tag
 * identifies the serialization codec in {@link SLOT_CODECS}; the
 * runtime type of `value` is narrowed by `kind`.
 */
export interface StateSlot {
    kind: string;
    value: unknown;
}

/**
 * Whole-chain state.  Owned by the runner; passed to all pure
 * functions.  Round-trips losslessly via the codec registry.
 *
 * `extra` is a `Map` (not an object) so iteration order is insertion
 * order — useful for deterministic serialization.
 */
export interface ChainState {
    history: History;
    extra: Map<string, StateSlot>;
}

/**
 * Build an empty extra-state map.  Convenience for the no-term case. */
export function emptyExtraState(): Map<string, StateSlot> {
    return new Map();
}

/**
 * Wrap a `History` as a `ChainState` with no extra state.  Useful at
 * the boundary with code that pre-dates the term architecture. */
export function chainStateFromHistory(history: History): ChainState {
    return { history, extra: emptyExtraState() };
}

/**
 * F2.8 hierarchical linkage (`\secref{linkage}`): a COLLECTION of histories
 * fitted jointly under one model, with parameters split into a shared `global`
 * block and per-family `local` blocks (the linkage specification).
 *
 * - `families[f]` is the ordinary single-family `ChainState` (its `extra` holds
 *   that family's `'perFamily'`-scoped slots — tree branch lengths, alignment
 *   ordering, per-locus rates, …).
 * - `globalExtra` holds the `'global'`-scoped slots, shared by every family and
 *   read by every per-family target (one copy, so a shared prior is counted
 *   once — cf. `\eqref{linkage-target}`).
 *
 * A single-family run (`families.length === 1`, empty `globalExtra`) is just the
 * ordinary `ChainState` path: `mergedExtra(globalExtra, families[0].extra)`
 * returns `families[0].extra` unchanged (see below), so behaviour is identical
 * to today. */
export interface CollectionState {
    families: ChainState[];
    globalExtra: Map<string, StateSlot>;
}

/**
 * The extra map a per-family target sees: the family's own slots overlaid on the
 * shared global slots.  A well-formed linkage spec assigns each slot to exactly
 * one scope (global XOR per-family), so the two key sets are disjoint; a
 * collision is a configuration error and throws (loud, per the runner's
 * error-handling convention).
 *
 * **Fast path / N=1 bit-identicality:** when there are no global slots this
 * returns the family extra *by reference*, exactly the map the single-`History`
 * runner already passes around — so a 1-family collection is byte-for-byte the
 * present behaviour.  Extra maps are read-only on the eval path (mutations flow
 * through `proposedExtra`), so the aliasing is safe. */
export function mergedExtra(
    globalExtra: Map<string, StateSlot>,
    familyExtra: Map<string, StateSlot>,
): Map<string, StateSlot> {
    if (globalExtra.size === 0) return familyExtra;
    const merged = new Map(globalExtra);
    for (const [k, v] of familyExtra) {
        if (merged.has(k)) {
            throw new Error(
                `mergedExtra: slot '${k}' is declared in BOTH globalExtra and a family extra; ` +
                `a linkage spec must assign each slot to exactly one scope (global XOR per-family).`,
            );
        }
        merged.set(k, v);
    }
    return merged;
}

// ============================================================================
// Codec registry for state slots
// ============================================================================

export interface StateSlotCodec {
    serialize(value: unknown): unknown;
    deserialize(serialized: unknown): unknown;
}

const SLOT_CODECS = new Map<string, StateSlotCodec>();

/** Register a codec for a slot `kind` tag.  Throws if `kind` is
 *  already registered (to surface accidental collisions). */
export function registerSlotCodec(kind: string, codec: StateSlotCodec): void {
    if (SLOT_CODECS.has(kind)) {
        throw new Error(`StateSlot codec for kind '${kind}' is already registered`);
    }
    SLOT_CODECS.set(kind, codec);
}

export function getSlotCodec(kind: string): StateSlotCodec {
    const codec = SLOT_CODECS.get(kind);
    if (!codec) throw new Error(`unknown StateSlot kind: '${kind}'`);
    return codec;
}

/** Built-in codec for `Real[]` slot kind. */
registerSlotCodec('RealArray', {
    serialize: (v) => v as Real[],
    deserialize: (s) => (s as number[]).slice(),
});

/** Built-in codec for `Integer[]` slot kind. */
registerSlotCodec('IntegerArray', {
    serialize: (v) => v as Integer[],
    deserialize: (s) => (s as number[]).slice(),
});

/** F5.5 framework extension D — built-in codec for `Map<string,
 *  string>` slot kind.  Used by F2.5b's `'column.partition'`
 *  slot (coord-hash → cluster_id) and reusable for any future plugin
 *  whose state is a string-keyed string map (per-branch annotations,
 *  per-MSA-column gene assignments under F2.6 partitioned models).
 *  Serialised as a JSON-safe object; deserialised back to a fresh
 *  Map so callers can mutate without aliasing the snapshot. */
registerSlotCodec('StringMap', {
    serialize: (v) => {
        const m = v as Map<string, string>;
        const out: Record<string, string> = {};
        // CANONICAL sorted key order (ledger reproducibility): build the object in sorted-key order so
        // the serialized JSON is a pure function of content, not Map insertion order (non-numeric string
        // keys otherwise emit in insertion order ⇒ build-history-dependent block-hash bytes).
        for (const k of [...m.keys()].sort()) out[k] = m.get(k)!;
        return out;
    },
    deserialize: (s) => {
        const obj = s as Record<string, string>;
        const m = new Map<string, string>();
        for (const k of Object.keys(obj)) m.set(k, obj[k]);
        return m;
    },
});

/** F3.2 prerequisite — built-in codec for `Map<string, Real>` slot
 *  kind.  Used by the canonical `'tree.branchLengths'` slot
 *  (BranchKey → branch length); reusable for any plugin whose state
 *  is a string-keyed real-valued map (per-branch annotations,
 *  per-branch clock rates under F3.4, per-partition substitution-rate
 *  multipliers under F2.6).  Serialised as a JSON-safe object;
 *  deserialised back to a fresh Map so callers can mutate without
 *  aliasing the snapshot.  Real values round-trip as f64 via
 *  JSON.stringify / JSON.parse with no precision loss for any
 *  finite normal-range double. */
registerSlotCodec('RealMap', {
    serialize: (v) => {
        const m = v as Map<string, Real>;
        const out: Record<string, Real> = {};
        // CANONICAL sorted key order (ledger reproducibility): see the StringMap codec above.  (For the
        // usual numeric BranchKey keys V8 already forces ascending-numeric JSON emission, so this is a
        // no-op there; it makes any non-numeric-keyed RealMap slot canonical too.)
        for (const k of [...m.keys()].sort()) out[k] = m.get(k)!;
        return out;
    },
    deserialize: (s) => {
        const obj = s as Record<string, Real>;
        const m = new Map<string, Real>();
        for (const k of Object.keys(obj)) m.set(k, obj[k]);
        return m;
    },
});

/** Serialize a whole `ChainState.extra` map to a JSON-safe object. */
export function serializeExtra(extra: Map<string, StateSlot>): Record<string, { kind: string; value: unknown }> {
    const out: Record<string, { kind: string; value: unknown }> = {};
    // CANONICAL sorted slot-name order (ledger reproducibility): the serialized snapshot/checkpoint
    // JSON — and any block content-address / digest over it — must be a pure function of CONTENT, not
    // of slot INSERTION order (build-history-dependent).  Two nodes serializing the same state would
    // otherwise emit byte-different (hence hash-different) checkpoints.  (This also makes the intermediate
    // `persisted` Map order in the snapshot builder irrelevant.)
    for (const slotName of [...extra.keys()].sort()) {
        const slot = extra.get(slotName)!;
        out[slotName] = { kind: slot.kind, value: getSlotCodec(slot.kind).serialize(slot.value) };
    }
    return out;
}

/** Deserialize an extra-state map from its JSON-safe form. */
export function deserializeExtra(snap: Record<string, { kind: string; value: unknown }>): Map<string, StateSlot> {
    const m = new Map<string, StateSlot>();
    for (const slotName of Object.keys(snap)) {
        const { kind, value } = snap[slotName];
        m.set(slotName, { kind, value: getSlotCodec(kind).deserialize(value) });
    }
    return m;
}

// ============================================================================
// Operators
// ============================================================================

/**
 * A move on `ChainState`.  Pure: state in → proposed state +
 * log Hastings ratio.  The returned `proposed` is a fresh object
 * (shallow-clones `extra`); structural sharing on `history` is fine
 * when the move doesn't touch it.
 *
 * `logHR` is the proposal-density ratio (+ Jacobian if applicable),
 * NOT including the target log-ratio — the runner adds the target
 * ratio at the accept step.
 */
export interface Operator {
    name: string;
    constraints: MoveConstraints;
    /** What History/state this operator MUTATES (`doc/plans/compatibility-by-default.md`).
     *  Declaring it lets the composition guards (Mode-2 / fixed-topology /
     *  multi-family) include this operator automatically.  Optional for now (a
     *  param/ordering/partition operator that omits it is treated as touching no
     *  tree structure); a future runner-startup check will require it for any
     *  operator that could collide with an active mode.  Most term operators are
     *  `['param']`, `['ordering']`, or `['partition']` — none of which conflict
     *  with Mode-2 or fixed-topology. */
    effectClass?: EffectClass[];
    /** Proposal weight in the runner's move-selection pool (default 1).
     *  Aggregated with the built-in `moveWeights` totals so a user can,
     *  e.g., put a Dirichlet-on-Q operator at weight 0.5 against the
     *  built-in alignment + topology moves' totals. */
    weight?: Real;
    /** F5.5 framework extension E (Gibbs operator variant): when set
     *  to `'gibbs'`, the runner accepts the operator's proposal
     *  deterministically (no M-H test).  The operator's `propose`
     *  method must return a draw from the exact conditional posterior
     *  given the rest of the state; the `logHR` field of the return
     *  is IGNORED.  Per-move counters surface this as the synthetic
     *  move-type `'termGibbs'` (lumped) plus per-op breakdown in
     *  {@link MCMCResult.termOpAcceptanceCounts}.  When omitted (or
     *  `'mh'`), the operator follows the standard M-H accept path. */
    kind?: 'mh' | 'gibbs';
    /** Propose a move.  `params` (F2.5b DP-7) carries the chain's live
     *  {@link import('./tkf').TKF92Params} — including its tempering axes
     *  (`temperatureSub` / `temperatureCoup`) — so a tempering-aware operator
     *  (the cap-2 TKF-DP reassign Gibbs sweep, `\secref{tkfdp-tempering}`) can
     *  exponent its conditional by the rung temperature.  The runner passes its
     *  per-iteration `iterParams`; OPTIONAL so existing operators that ignore it
     *  keep their two-argument signature (and a direct caller may omit it ⇒ the
     *  operator treats every tempering axis as 1, the untempered cold-chain form). */
    propose(state: ChainState, rng: RandomNumberGenerator, params?: import('./tkf').TKF92Params): {
        proposed: ChainState;
        logHR: Real;
    };

    /** F5.5 framework extension F (operator adaptation hook): optional
     *  per-operator step-size adaptation, typically driven by observed
     *  acceptance rate against a target (0.234 for vector RW per
     *  Atchadé-Roberts-Rosenthal, 0.44 for 1D, 0.5 for Gibbs).
     *  Operators with this method mutate their internal state (slide
     *  scale, Dirichlet concentration, etc.) when called.  The runner
     *  calls `adapt` every {@link ADAPT_INTERVAL_ITERS} iterations
     *  during the burn-in phase (`isBurnIn === true`); after burn-in,
     *  adaptation stops to preserve detailed balance.  Operators
     *  without this method skip adaptation, matching today's
     *  fixed-step-size behaviour. */
    adapt?(args: OperatorAdaptArgs): void;
}

/**
 * F2.8 collection-level operator (`doc/plans/compatibility-by-default.md` §3f;
 * `doc/archive/proposals/linkage-multifamily-latex-amendment.md`).  Unlike an
 * {@link Operator} — which sees ONE `ChainState` — a `CollectionOperator`
 * resamples a SHARED (`'global'`-scoped) parameter by pooling a data-informed
 * step ACROSS ALL families: its proposal may sum sufficient statistics over the
 * whole collection (the `~/tkf-dp` pooled-corpus regime, and the scalable mover
 * for shared GTR / indel / dynfield / MixDom params, which have only Gibbs/
 * data-informed moves, not single-`ChainState` MH slides).
 *
 * It returns a PROPOSAL (+ its proposal-Hastings ratio); the multi-family runner
 * accepts it through the DB-validated `globalMetropolisStep` (the `Σ_f` M-H test
 * with the shared prior counted once), so DB-correctness is inherited from that
 * kernel regardless of how approximate the pooled proposal is.  An exact pooled
 * conjugate draw is the always-accept limit (an independence sampler from the
 * pooled conditional, `logHR = log q(cur|prop)/q(prop|cur)`).
 *
 * Advertised additively via {@link LogTargetTerm.collectionOperators} so existing
 * terms and the single-`History` runner are unaffected. */
export interface CollectionOperator {
    name: string;
    /** What it mutates — a shared global parameter ⇒ typically `['param']`. */
    effectClass?: EffectClass[];
    /** Selection weight in the global sweep (default 1). */
    weight?: Real;
    /** Propose a new GLOBAL state by pooling across ALL families.  `families`
     *  are read-only (history + the family's MERGED extra = global ⊎ local);
     *  `globalExtra` is the current shared state.  Returns the proposed global
     *  state and `logHR = log q(cur|prop)/q(prop|cur)` (+ any Jacobian).  Return
     *  `null` to decline (auto-reject). */
    proposeCollection(
        families: { history: History; extra: Map<string, StateSlot> }[],
        globalExtra: Map<string, StateSlot>,
        rng: ForkedRng,
        params?: import('./tkf').TKF92Params,
    ): { proposed: Map<string, StateSlot>; logHR: Real } | null
        | Promise<{ proposed: Map<string, StateSlot>; logHR: Real } | null>;
}

/** F5.5 extension F argument bundle for {@link Operator.adapt}.
 *  `acceptanceRate` is over the iters since the last `adapt` call
 *  (NOT cumulative since chain start), so the operator sees the
 *  rate of its own recent regime. */
export interface OperatorAdaptArgs {
    /** Observed acceptance rate since the previous `adapt` call.
     *  `NaN` if no proposals were made (rare; the runner skips the
     *  call in that case). */
    acceptanceRate: Real;
    /** Iteration count when `adapt` was invoked. */
    iter: Integer;
    /** Whether the chain is still in its burn-in phase.  When `false`,
     *  the runner stops calling `adapt` regardless of cadence — this
     *  is the last invocation (or absent if no further adaptation
     *  occurred). */
    isBurnIn: boolean;
}

// ============================================================================
// LogTargetTerm: composable contributions to the chain's log target
// ============================================================================

/**
 * A model term: stateless definition of an additive contribution
 * to the log target.  Reads only what `stateSchema` declares plus
 * `state.history`.
 *
 * A term that doesn't introduce sampled state has empty `stateSchema`,
 * empty `operators`, and an empty `sampleInitial` map; its `logProb`
 * reads only `state.history`.  An example is
 * {@link exponentialBranchLengthPrior}: the rate is a hyperparameter
 * baked into the closure, not sampled.
 *
 * A term with sampled state (skyline coalescent, relaxed clock, ...)
 * declares its slot schema, returns initial values from `sampleInitial`,
 * and provides operators that propose moves on those slots.
 */
/** F5.5 framework extension B (decomposed logProb): a per-axis
 *  decomposition of a term's log-density contribution.  Axis names
 *  should match the keys of {@link TKF92Params.temperatures} (`'sub'`,
 *  `'indel'`, plugin-defined axes like `'coup'`).  When applied by a
 *  per-axis-tempering runner path, contribution `Σ_axis (1 / T_axis) ×
 *  decomposed[axis]`.  Unrecognised axis names use temperature 1.
 *
 *  See {@link LogTargetTerm.logProbDecomposed} — the optional method
 *  that exposes the breakdown.  Terms without the method contribute as
 *  a single scalar at the `'default'` axis (which usually means
 *  untempered, since `'default'` is not a built-in tempering axis). */
export type LogProbDecomposition = Map<string, Real>;

/** F5.5 framework extension C (likelihood-factor override registry):
 *  signature of a likelihood-factor override.  Receives the chain's
 *  current `History`, the resolved `TKF92Params` (after slot reads),
 *  and the `ChainState.extra` map so the override can read the
 *  registering term's own slots.  Must return the UNTEMPERED log-likelihood
 *  contribution for the named factor; `makeTKFLogLikelihood` applies the
 *  appropriate per-axis temperature exponent on the outside.  Async so
 *  WASM/WGSL dispatchers can be invoked.
 *
 *  ⚠ Tempering is applied RESULT-LEVEL (`× 1/T` on the returned scalar) — i.e.
 *  the power posterior `factor^{1/T}`.  For the `'indel-pairhmm'` factor this
 *  DIFFERS from the base TKF92 path, which tempers the pair-HMM per transition;
 *  the two agree at T=1 and differ only on hot replica rungs.  This is
 *  intentional and documented (see `ts/mcmc.ts` indel-override branch + CLAUDE.md
 *  "Conventions"); the result-level form is the MC³-swap-consistent one. */
export type LikelihoodFactorOverride = (
    history: History,
    params: unknown,
    extra: Map<string, StateSlot>,
) => Promise<Real>;

/**
 * F5.5 Extension I (`\secref{pluggableattach}`): context for an attachment-candidate FILTER
 * — a per-candidate feasibility predicate the regraft kernel (`reattachMTM`) applies
 * IDENTICALLY to the forward and reverse candidate sets, so the support restriction is
 * detailed-balance-preserving (the support-restriction lemma).  The monophyly constraint's
 * seam: drop any regraft edge that would break a required clade.
 */
export interface AttachFilterCtx {
    /** The CONTRACTED tree (pruned subtree + attachment node removed). */
    contracted: Tree;
    /** The tree root — the DATED root in Mode 2 (the kernel supplies the correct one). */
    root: Node;
    /** The pruned subtree root (tested as a single grafted super-leaf). */
    x: Node;
    /** The leaves of the pruned subtree. */
    xLeaves: Set<Node>;
    /** The candidate attachment edge of `contracted`. */
    edge: { parent: Node; child: Node };
    /** The current history (name→node resolution; leaf ids are stable across the move). */
    history: History;
}

/**
 * F5.5 Extension I (`\secref{pluggableattach}`): context for an attachment-candidate
 * SCORER — a per-candidate *additive residual* `f_θ` the likelihood-weighted regraft
 * kernel adds to that candidate's selection logit.  Mirrors {@link AttachFilterCtx}
 * (same prune geometry) but is READ IDENTICALLY by the forward AND reverse candidate
 * enumeration inside `scoreAll`, so any deterministic residual leaves detailed balance
 * intact (the "arbitrary weights affect mixing, not correctness" firewall — the residual
 * enters the Hastings ratio's forward and reverse normalisers symmetrically).
 *
 * The residual is INERT under the default `attach:'uniform'` policy (uniform's ratio is
 * unconditionally 0); it only rides in the `'likelihood'` policy, on top of the bali-phy
 * `β·logSub` base score.  A neural-proposal residual (the `f_θ` of the NN-MCMC plan) is a
 * consumer of this seam: `candidateScorer(ctx) = f_θ(features(ctx))`.
 *
 * CORRECTNESS OBLIGATION: `candidateScorer` must be a deterministic function of the
 * CANONICAL history — invariant under child-order permutation and leaf relabelling — so
 * the forward `q(c|H)` and the reverse `q(c'|H')` featurise the corresponding candidate
 * identically.  A non-canonical scorer silently breaks the MH ratio (the featurizer
 * invariance test is the sole correctness gate; flux DB is blind to selection-weight bugs).
 */
export interface AttachScorerCtx {
    /** The CONTRACTED tree (pruned subtree + attachment node removed) = T′. */
    contracted: Tree;
    /** The tree root (the DATED root in Mode 2; the kernel supplies the correct one). */
    root: Node;
    /** The internal node the subtree is pruned from (`j` in the kernel). */
    j: Node;
    /** The pruned subtree root (grafted as a single super-leaf). */
    x: Node;
    /** The candidate attachment edge of `contracted`, oriented so `l` is the near,
     *  `j`-reachable endpoint and `n` the far one. */
    edge: { l: Node; n: Node };
    /** The β-LESS carried-homology substitution score `s(l,n)` of this candidate (the
     *  same quantity the likelihood policy multiplies by β).  `-Infinity` when the
     *  candidate is unscorable.  Supplied so a residual can condition on the base score
     *  without recomputing it. */
    sSubst: Real;
    /** The base history the candidate is scored against (the pre-move `H` on the forward
     *  side, the proposed `H'` on the reverse side). */
    history: History;
}

export interface LogTargetTerm {
    /** Stable identifier; used in logs, trace columns, error messages. */
    name: string;

    /** Slots this term reads or writes.  Empty if the term only reads
     *  `state.history`.
     *
     *  `scope` (F2.8 hierarchical linkage, `\secref{linkage}`): in a
     *  multi-family collection a `'global'` slot lives once in the shared
     *  `globalExtra` and is read by every family's per-family target; a
     *  `'perFamily'` slot lives in each family's own extra.  **Default
     *  (`undefined`) is treated as `'perFamily'`**, so single-family runs and
     *  every existing term are unaffected (a plugin must opt *in* to `'global'`
     *  to be pooled across families).  Ignored entirely outside a multi-family
     *  run (the ordinary single-`History` runner has one flat extra). */
    stateSchema: { slotName: string; kind: string; scope?: 'global' | 'perFamily' }[];

    /** Pure: ChainState → log density.  Must be deterministic.
     *  Returns the term's TOTAL contribution; when {@link
     *  logProbDecomposed} is also implemented, this must equal the
     *  sum of `logProbDecomposed(state).values()`. */
    logProb(state: ChainState): Real;

    /** F5.5 framework extension B (decomposed logProb): optional
     *  per-axis breakdown of this term's log-density contribution,
     *  for runners that apply separable tempering.  When present, must
     *  satisfy `sum(logProbDecomposed(state).values()) === logProb(state)`
     *  (to floating-point accuracy) — the two methods are alternate
     *  views of the same value.  Terms without separable tempering
     *  omit this method and the runner treats their contribution as a
     *  single scalar contribution at no tempering. */
    logProbDecomposed?(state: ChainState): LogProbDecomposition;

    /** F5.5 framework extension I (pluggable attachment-candidate policy,
     *  `\secref{pluggableattach}`): a term may shape the regraft kernel's candidate set.
     *
     *  - `candidateFilter`: a per-candidate feasibility predicate the kernel applies
     *    IDENTICALLY to the forward and reverse sets, so detailed balance is preserved by
     *    the support-restriction lemma (the monophyly constraint's seam).
     *  - `candidateScorer`: a per-candidate *additive residual* `f_θ` added to that
     *    candidate's likelihood-weighted selection logit — the neural-proposal residual of
     *    the NN-MCMC plan.  Added IDENTICALLY inside the single `scoreAll` enumeration used
     *    for the forward `sample` AND the reverse `logHRContribution`, so any deterministic
     *    residual affects mixing, not correctness (the "arbitrary weights" firewall).  It is
     *    INERT under the default `attach:'uniform'` policy (uniform's Hastings ratio is 0);
     *    it rides only in the `'likelihood'` policy, on top of the `β·logSub` base score.
     *    Its correctness rests on being a deterministic function of the CANONICAL history
     *    (invariant under child-order permutation + leaf relabel — see {@link AttachScorerCtx}).
     *
     *  Absent on every term ⇒ the regraft moves are bit-identical. */
    attachmentPolicy?: {
        candidateFilter?: (ctx: AttachFilterCtx) => boolean;
        candidateScorer?: (ctx: AttachScorerCtx) => Real;
    };

    /** Operators on this term's slots, or joint with `history`.  Empty
     *  when the term has no sampled state. */
    operators: Operator[];

    /** F2.8 collection-level operators (`{@link CollectionOperator}`): pooled,
     *  data-informed moves on this term's SHARED (`'global'`-scoped) slots that
     *  resample across ALL families at once.  Used only by the multi-family
     *  runner's global sweep; ignored by the single-`History` runner.  Optional —
     *  omit for terms without cross-family pooled moves (everything today). */
    collectionOperators?: CollectionOperator[];

    /** F2.8 Seam-1 override-sharing (`ts/multifamily-override-sharing.ts`): for a
     *  factor-OVERRIDE plugin whose single term mixes GLOBAL parameter slots with a
     *  PER-FAMILY latent slot (ψ ordering / column partition), this returns the part
     *  of `logProb` that is the LATENT (per-family) prior — i.e. the prior over the
     *  latent slot(s), which may also read a per-family parameter slot but MUST NOT
     *  read any slot that will be shared GLOBALLY (else the once-counted global prior
     *  would be wrong).  The override-sharing splitter then sets the GLOBAL term's
     *  prior to `logProb − multiFamilyLatentLogProb` (the parameter prior, counted
     *  once) and the PER-FAMILY term's prior to `multiFamilyLatentLogProb` (counted
     *  per family).  Using the term's OWN density code keeps the split exact (no
     *  re-implementation drift).  Absent ⇒ the splitter treats the latent prior as 0
     *  (correct when the latent variable is auxiliary with no own prior density — e.g.
     *  MixDom's ψ, whose target weight is carried entirely by the data likelihood).
     *  Ignored outside a multi-family override-sharing split. */
    multiFamilyLatentLogProb?(state: ChainState): Real;

    /** Constraints this term requires the tree state to maintain. */
    requiredConstraints: Partial<TreeConstraints>;

    /** F3 (\secref{calibration}): set `true` when this term is a rate–time
     *  calibration source for a Mode-2 (time-tree) chain — i.e. it pins the
     *  rate or the time scale that sequence likelihood alone leaves
     *  unidentified.  The three term-borne sources of the calibration mandate
     *  are a node-age (MRCA) prior, a prior on the overall clock rate, and an
     *  informative tree prior whose parameters fix the height scale (the
     *  constant-size coalescent qualifies; tip dates are the fourth source and
     *  are data, not a term).  The start-of-run validator
     *  {@link import('./tree-state').validateCalibrationMandate} rejects a
     *  Mode-2 chain carrying none of the four.  Omitted / `false` ⇒ the term
     *  does not calibrate (e.g. a plain substitution-parameter prior). */
    providesTimeCalibration?: boolean;

    /** F3.6: this term OWNS the tree prior (e.g. a coalescent / Yule / birth-death / FBD / MASCO
     *  structured-coalescent genealogy prior).  At most one term per chain may own it
     *  ({@link validateTreePriorOwnership}, called from `buildTargetConfig`), so a MASCO term and a
     *  plain coalescent (or two coalescents) cannot silently double-count the genealogy prior.  The
     *  tree prior is an ADDITIVE `logProb` term (summed by `sumTermLogProbs`), NOT a
     *  likelihood-factor override — the factor registry is consumed only by the likelihood path, so
     *  a `'tree-prior'` factor there would be silently dead. */
    ownsTreePrior?: boolean;

    /** Optional: the per-branch clock-rate marginal hyperparameters (log-mean,
     *  log-sd) this term defines, exposed so a builtin Mode-2 move that DRAWS
     *  created-branch rates from the clock marginal (the time-valid subtree-slide
     *  MTM, \secref{timevalidspr}) can read them at dispatch.  Set by
     *  {@link import('./timetree/clocks').uclnClockTerm}; the runner picks the
     *  (single) term that declares it.  A move's Hastings ratio that only needs
     *  the prior DENSITY does not use this — it goes through `logProb` — so most
     *  terms leave it undefined. */
    clockHyper?: { logMean: Real; logSd: Real };

    /** Draw initial values for this term's own slots from the prior.
     *  Called once per SBC replicate.  Returns a map keyed by slot
     *  name, with values matching the declared `stateSchema` kinds. */
    sampleInitial(rng: RandomNumberGenerator, partial: ChainState): Map<string, StateSlot>;

    /** Optional: contribute components of the initial `History`.  For
     *  terms that own pieces of the History (currently only branch
     *  lengths — future: tip dates, node times in time-tree mode).
     *
     *  Called by SBC truth-draws after `sampleInitial`.  Multiple terms
     *  may contribute; the runner composes them in `terms[]` order. */
    sampleHistoryComponents?(
        rng: RandomNumberGenerator,
        tree: Tree,
        extraSoFar: Map<string, StateSlot>,
    ): { branchLength?: BranchLengthMap };

    /** Optional forward-compat hook (roadmap F5.5 "pure functions on
     *  first-class state"): when a core topology/branch-structure move
     *  (PruneGraft, PruneGraftAlign, NodeSlide, …) proposes a new
     *  `History`, a state-expanding term may need to patch its own slots —
     *  e.g. a relaxed clock sampling a fresh rate at a reattachment point.
     *  Returns the patch to merge into `extra` and the log-Hastings
     *  contribution to fold into the move's `logHR` before M-H acceptance.
     *
     *  Hastings accounting (nail down + test at F3.4): `logHR` must account
     *  for the reverse move's proposal density of any auxiliary state the
     *  forward move DESTROYS (branches removed), not only the forward
     *  density of auxiliary state it CREATES (branches added) — the
     *  standard rjMCMC dimension-matching.  The hook consumes `rng`, so the
     *  runner must call it in a fixed (registration) order for RNG-replay
     *  determinism.  Constraint-gating is automatic: a term is only loaded
     *  when its `requiredConstraints` hold, so the hook never fires in a
     *  mode where it doesn't apply.
     *
     *  Wired at the runner level in
     *  {@link import('./mcmc-runner').reattachMTM} (all reattachment moves —
     *  PG/PGA/slide/NNI/NNIA — route through it), which calls
     *  {@link applyHistoryProposedHooks} on the selected candidate, folds the
     *  summed `logHR` into the move's M-H accept ratio, AND merges the `extraPatch`
     *  into the accepted `proposedExtra` (adopted into `currentExtra` on accept, then
     *  snapshotted — #181).  **Stage-2 is LIVE for K=1 reattachment moves** (an
     *  earlier "Stage-1 discards extraPatch" note here was obsolete).  The remaining
     *  un-validated combinations — multi-try (K>1)+hook and dated/Mode-2+hook — THROW
     *  if a term defines the hook; validate them with the first consumer (F3.4
     *  relaxed clock / TKF-DP).  The rjMCMC dimension-matching `logHR` (above) is the
     *  TERM's responsibility; the runner only folds it. */
    onHistoryProposed?(
        oldState: ChainState,
        proposedHistory: History,
        rng: RandomNumberGenerator,
        /** A REPAIR-vs-RELABEL presence gate (`\secref{tkfdp-column-changing}`, born-only repair).
         *  Born-only recovers the columns the move created/destroyed by diffing the old/new
         *  histories (over the lossless `columnCoordsKey`), so the node CONTENTS are no longer
         *  used; only presence matters.  Present (non-empty) ⇒ the TKF-DP repair runs (re-draw the
         *  CREATED columns' coevolution keys, persisting keys carried over).  Absent/empty ⇒ a
         *  key-preserving relabel only (the S-1 pinned realign and reattachMTM relabel path).
         *  (Historically this was the realigned NODE set for the region-based repair, which re-seated
         *  every in-region column; the born-only amendment re-draws only what actually changed.) */
        realignedRegion?: Set<Node>,
        /** The live (per-rung) model params, carrying the chain's tempering axes
         *  (`T_sub`/`T_coup`).  The TKF-DP column-changing repair tempers its
         *  coupling-excess correction by `1/T_coup` so a HOT replica rung's accept
         *  matches that rung's tempered target (DP-7 Amendment 3, `\secref{tkfdp-tempering}`);
         *  it is also where the annealed repair (DP-6b) reads its ladder foot
         *  `β=1/T_coup`.  Absent ⇒ `T=1` (cold), bit-identical to the pre-tempering form. */
        params?: import('./tkf').TKF92Params,
    ): { extraPatch: Map<string, StateSlot>; logHR: Real };

    /** F2.5b DP-6 column-changing realign (`\secref{tkfdp-column-changing}`).  The
     *  factor-override keys this term owns that an alignment/topology move must STRIP
     *  while it realigns, so the realign is scored DECOUPLED (ordinary singleton
     *  Felsenstein) and never touches a coupled — possibly transiently orphaned —
     *  partition, which {@link import('./cluster/cluster-likelihood').clusterFactorDecomposition}
     *  would throw on.  The term's {@link onHistoryProposed} (its column-changing
     *  repair) then re-adds the coupling on the VALID pre/post partitions plus the
     *  repair Hastings term.  When any loaded term sets this, the runner switches the
     *  AlignSubtree-family accept to: strip these factors from the realign's target,
     *  fire `onHistoryProposed`, and take the prior delta on the PATCHED extra (so the
     *  CRP partition prior cancels the repair proposal, eq tkfdp-column-changing-accept).
     *  Absent on every term ⇒ the align moves are unchanged (bit-identical). */
    realignDecoupledFactors?: string[];

    /** F2.5b "real S-1" pinned-pair realign (Extension H, `\secref{tkfdp-column-changing}`
     *  "Pinned-pair realign").  Opt-in: when a term sets this, a single-branch alignment move
     *  (`alignBranch`) over the realigned region 𝒲 asks the term for the local-envelope
     *  proposers that confine the realign to a PARTITION-PRESERVING span — the interior is all
     *  singletons, bounded by two coupled MATCH columns (present at both branch endpoints).
     *  Returns the {@link AlignSubtree} env-proposer pair (the forward `proposeEnvCoords` that
     *  yields the pinned anchor columns of whatever MSA it is handed, + its reverse-density
     *  companion `logEnvCoordsProposalProb`), bound to the current partition; or `null` if the
     *  region has no realignable span — in which case the move is a NO-OP for this term (it MUST
     *  NOT fall back to a full-envelope realign, which would move a coupled column and change the
     *  partition).  Consumes `rng` (the uniform span draw), so the runner calls it in fixed
     *  registration order and AT MOST ONE term may define it (RNG-replay determinism).  A term
     *  that sets this MUST also set {@link realignDecoupledFactors} (the realign is scored
     *  decoupled; `onHistoryProposed` re-seats — for S-1 a key-preserving relabel, logHR 0).
     *  Because forward & reverse evaluate the SAME uniform `−log(nSpans)` density and the
     *  partition (hence the coupled-match set and `nSpans`) is invariant under the move, the
     *  env-proposal Hastings term that {@link AlignSubtree} folds cancels EXACTLY.  Absent on
     *  every term ⇒ the align moves are unchanged (bit-identical). */
    proposeRealignAnchors?(
        state: ChainState,
        realignedRegion: Set<Node>,
        rng: RandomNumberGenerator,
    ): {
        proposeEnvCoords: (rng: RandomNumberGenerator, msa: MSA, nodeset: Set<Node>) => EnvelopeCoordinates;
        logEnvCoordsProposalProb: (msa: MSA, nodeset: Set<Node>, envCoords: EnvelopeCoordinates) => Real;
        /** F2.5b: re-key the cap-2 partition onto the PROPOSED (post-realign) history's columns,
         *  carrying the pinned pair across a LENGTH-CHANGING realign (alignNode / alignSubtree)
         *  whose Δlength shifts the right pin's seqpos-hash (a single-branch alignBranch never
         *  changes a node length ⇒ identity).  `acceptAlignProposal` applies this state-slot patch
         *  OVER the column-preserving repair, so the accepted partition stays valid (the naive
         *  re-hash `reassignBookkeeping` would drop the pairing).  Absent ⇒ no override. */
        relabelPartition?: (proposedHistory: History) => Map<string, StateSlot>;
    } | null;

    /** F5.5 framework extension G (topology-validity hook): optional
     *  predicate the term uses to reject proposed histories before
     *  they reach the per-iter target evaluation.  Returns `true` (or
     *  `{ ok: true }`) when the proposed history is acceptable under
     *  the term's structural constraints; `false` (or `{ ok: false,
     *  reason }`) when the history violates them.  Used by F3.3
     *  calibration nodes, F3.5 tip-dating, and user-defined monophyly
     *  / clade constraints to short-circuit constraint-violating
     *  proposals without paying the cost of evaluating an
     *  `−∞`-valued `logProb`.
     *
     *  The runner calls this on every proposed history; if any term
     *  reports invalid, the move auto-rejects with `accepted = false`
     *  and the chain holds at its previous state.  Performance: this
     *  runs after the move's existing accept logic (so the saved cost
     *  is the LL/prior delta computation that would have followed an
     *  unconditional accept); a future optimisation can move the
     *  check earlier inside each `try*` move kernel. */
    isValidHistory?(history: History): boolean | { ok: boolean; reason?: string };

    /** F5.5 framework extension C (likelihood-factor override registry):
     *  per-factor overrides this term registers to replace pieces of the
     *  data-likelihood computation in `makeTKFLogLikelihood`.  Factor
     *  names are framework-defined; current registry:
     *  - `'substitution-felsenstein'` — replaces the per-column
     *    Felsenstein sum.  Override signature:
     *    `(history, params, extra) => Promise<Real>` returning the
     *    SUBSTITUTION-side log-likelihood factor (untempered;
     *    {@link makeTKFLogLikelihood} applies `1 / T_sub` outside).
     *  - `'indel-pairhmm'` — replaces the indel-side pair-HMM sum.
     *    Reserved for future use.
     *
     *  At most one term may register an override per factor; the chain-
     *  start validator {@link validateLikelihoodOverrideOwnership}
     *  throws on multi-term ownership.  Terms without any overrides
     *  omit this field; the default `makeTKFLogLikelihood` pathway is
     *  unchanged. */
    likelihoodFactorOverrides?: Map<string, LikelihoodFactorOverride>;

    /** F5.5: per-operator move-weight overrides this term requests — a map from
     *  another move/operator's NAME to the selection weight it should run at,
     *  applied when the kernel assembles the move pool.  Lets a target-likelihood
     *  plugin retune the kernel mix for the model it installs: e.g. MixFrag
     *  (`ts/substmodels/mixfrag.ts`) sets the indel fragment-extension move
     *  (`indelRSlide`) to 0, because the scalar `r` is inert once the fragtype
     *  mixture replaces it.  The override WINS over the operator's own `weight`
     *  (the runner logs each application); a non-existent operator name is a
     *  harmless no-op.  At most one term may override a given operator name
     *  ({@link validateMoveWeightOverrideOwnership}). */
    moveWeightOverrides?: Map<string, Real>;

    // F5.5 Phase 3a was originally a `paramsOverlay?(state, baseParams) →
    // TKF92Params` method on this interface; it was refactored OUT in favour
    // of the model-specific slot registry in `ts/tkf.ts: TKF92_SLOT_SPECS`
    // and the reader `tkf92ParamsFromState`.  Terms that own sampled
    // parameters now just declare canonical slot names in their
    // `stateSchema`; the data-likelihood factory reads those slots directly.
    // The change eliminates the order-dependent last-writer-wins semantics
    // of paramsOverlay and the object-identity short-circuit contract —
    // see `validateCanonicalSlotOwnership` below for the chain-start check.
}

// ============================================================================
// Composition helpers
// ============================================================================

/** Sum `term.logProb(state)` over a list of terms — untempered
 *  scalar contributions.  This is the default backward-compatible
 *  path.  Per-axis-tempering callers should use
 *  {@link sumTermLogProbsTempered}. */
export function sumTermLogProbs(terms: LogTargetTerm[], state: ChainState): Real {
    let s = 0;
    for (const term of terms) {
        s += term.logProb(state);
        if (!Number.isFinite(s)) return s;
    }
    return s;
}

/** F5.5 extension B: sum `term.logProb(state)` across a list of terms,
 *  applying per-axis tempering via `tempLookup` for terms that
 *  implement {@link LogTargetTerm.logProbDecomposed}.  Terms without
 *  the decomposed method contribute their scalar `logProb` at unit
 *  tempering (default-axis temperature, which is `tempLookup('default')`
 *  — typically `1`).  Use this when the caller wants the prior to
 *  participate in the separable-tempering framework.  (F2.5b's `T_coup`
 *  axis uses this seam generically; post-Amendment-3 the
 *  `columnCRPCap2Prior` term is itself untempered — its decomposition
 *  sits entirely on `'default'` — but the seam stays general for any
 *  future tempered-prior term.) */
export function sumTermLogProbsTempered(
    terms: LogTargetTerm[],
    state: ChainState,
    tempLookup: (axisName: string) => Real,
): Real {
    let s = 0;
    for (const term of terms) {
        if (term.logProbDecomposed) {
            // CANONICAL axis order (ledger reproducibility): sum the per-axis tempered contributions in a
            // content-derived (alphabetical) axis order, not the decomposition Map's insertion order.
            // (Vacuous today — the sole decomposed term sits entirely on the 'default' axis — but this keeps
            // the separable-tempering seam reproducible for any future multi-axis tempered prior.)
            for (const [axis, val] of [...term.logProbDecomposed(state)].sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))) {
                s += val / tempLookup(axis);
            }
        } else {
            s += term.logProb(state) / tempLookup('default');
        }
        if (!Number.isFinite(s)) return s;
    }
    return s;
}

/** Compute logProb-delta between two states across all terms.  Avoids
 *  evaluating each term twice from scratch when the caller has both
 *  values; this is just a convenience for the runner's accept step. */
export function termLogProbDelta(
    terms: LogTargetTerm[],
    oldState: ChainState,
    newState: ChainState,
): Real {
    if (terms.length === 0) return 0;
    return sumTermLogProbs(terms, newState) - sumTermLogProbs(terms, oldState);
}

/**
 * Injection point for {@link LogTargetTerm.onHistoryProposed} (roadmap F5.5).
 * When a core structural move proposes a new `History`, walk the terms,
 * apply each one's `onHistoryProposed` patch to the extra-state, and sum the
 * log-Hastings contributions the move must fold into its `logHR`.
 *
 * Returns the (possibly new) `extra` map and the summed `logHR`.  Copy-on-
 * first-write: `oldState.extra` is never mutated, and when no term patches
 * anything the SAME map reference is returned (no allocation).
 *
 * Called from {@link import('./mcmc-runner').reattachMTM} on the selected
 * candidate (all reattachment moves route through it) after the structural
 * kernel returns a proposed history.  Walk order = `terms[]` registration order, so the `rng` draws
 * are deterministic for RNG-replay.
 *
 * STAGE-1 LIMITATION: the runner currently discards the returned `extra` map.
 * Any term that owns sampled extra-state alongside hooks (e.g. relaxed clock —
 * roadmap F3.4) is not yet correctly supported; Stage 2 will add runner-side
 * `extra` tracking + checkpoint/resume.  Until then the seam is a no-op for
 * every existing term (all of which leave `onHistoryProposed` undefined):
 * `logHR = 0`, `extra` unchanged.
 */
/** F5.5 Phase 3a (registry version) — chain-start validation that no two
 *  registered terms claim ownership of the same canonical parameter slot,
 *  and that each canonical-slot `stateSchema` declaration agrees with the
 *  registry's expected `kind`.  Catches the order-dependence footgun that
 *  the deleted `paramsOverlay` had no way to detect.
 *
 *  `registry` is model-specific: pass `TKF92_SLOT_SPECS` from `ts/tkf.ts`
 *  when running a TKF92 chain.  Future models bring their own registries.
 *  Private slots (declared on a `stateSchema` but absent from `registry`)
 *  are ignored — they're the term's private state and don't conflict.
 *
 *  Throws an `Error` on violation; returns void otherwise. */
export function validateCanonicalSlotOwnership(
    terms: LogTargetTerm[],
    registry: Record<string, { kind: string; doc: string }>,
): void {
    const producers = new Map<string, string[]>(); // canonical slot → list of term names
    const kindMismatches: { term: string; slot: string; declaredKind: string; canonicalKind: string }[] = [];
    for (const term of terms) {
        for (const entry of term.stateSchema) {
            const canonical = registry[entry.slotName];
            if (canonical === undefined) continue; // private slot, ignore
            if (!producers.has(entry.slotName)) producers.set(entry.slotName, []);
            producers.get(entry.slotName)!.push(term.name);
            if (entry.kind !== canonical.kind) {
                kindMismatches.push({
                    term: term.name, slot: entry.slotName,
                    declaredKind: entry.kind, canonicalKind: canonical.kind,
                });
            }
        }
    }
    const errs: string[] = [];
    for (const m of kindMismatches) {
        errs.push(
            `Term '${m.term}' declares canonical slot '${m.slot}' with kind '${m.declaredKind}', ` +
            `but the registry says kind '${m.canonicalKind}'.`,
        );
    }
    for (const [slot, owners] of producers) {
        if (owners.length > 1) {
            errs.push(
                `Canonical slot '${slot}' is claimed by multiple terms (${owners.join(', ')}) — ` +
                `at most one term may own any given canonical slot.  Reconcile the term registrations.`,
            );
        }
    }
    if (errs.length > 0) {
        throw new Error(`validateCanonicalSlotOwnership failed:\n  - ${errs.join('\n  - ')}`);
    }
}

/** F5.5 framework extension C: enforce single-ownership of likelihood-
 *  factor overrides at chain start.  At most one term may register an
 *  override per factor name; throws if two terms claim the same
 *  factor.  Call from {@link makeTKFLogLikelihood} (or its wrapper)
 *  before installing the override registry on the closure.
 *
 *  When `recognizedFactors` is supplied, a registered factor name NOT in it is
 *  rejected too (fail-loud): an override the likelihood never consumes is silently
 *  dead — the plugin author thinks it's active but it does nothing.  Pass the set
 *  the model actually consumes (for TKF92 that's {@link KNOWN_LIKELIHOOD_FACTORS}
 *  from `ts/mcmc.ts`).  Omit it to skip the recognised-name check (back-compat).
 *  (This is the "tighten the whitelist when the consumer is added" the earlier
 *  doc-comment anticipated — the consumers now exist.) */
export function validateLikelihoodOverrideOwnership(
    terms: LogTargetTerm[],
    recognizedFactors?: ReadonlySet<string>,
): void {
    const producers = new Map<string, string[]>();
    for (const term of terms) {
        if (!isFactorOverriding(term)) continue;
        for (const factorName of term.likelihoodFactorOverrides.keys()) {
            if (!producers.has(factorName)) producers.set(factorName, []);
            producers.get(factorName)!.push(term.name);
        }
    }
    const errs: string[] = [];
    if (recognizedFactors !== undefined) {
        for (const [factor, owners] of producers) {
            if (!recognizedFactors.has(factor)) {
                errs.push(
                    `Likelihood factor '${factor}' (registered by ${owners.join(', ')}) is not consumed by the ` +
                    `likelihood — the override would be silently dead.  Recognised factors: ` +
                    `${[...recognizedFactors].join(', ')}.  (A new factor needs a consumer in makeTargetLogLikelihood.)`,
                );
            }
        }
    }
    for (const [factor, owners] of producers) {
        if (owners.length > 1) {
            errs.push(
                `Likelihood factor '${factor}' has overrides registered by multiple terms (${owners.join(', ')}) — ` +
                `at most one override per factor.  Reconcile the term registrations.`,
            );
        }
    }
    if (errs.length > 0) {
        throw new Error(`validateLikelihoodOverrideOwnership failed:\n  - ${errs.join('\n  - ')}`);
    }
}

/** F3.6: enforce single ownership of the tree (genealogy) prior — at most one term may set
 *  {@link LogTargetTerm.ownsTreePrior}.  Prevents a MASCO structured-coalescent term and a plain
 *  coalescent (or any two genealogy priors) both contributing to `sumTermLogProbs`, which would
 *  silently double-count the tree prior.  Called from `buildTargetConfig`. */
export function validateTreePriorOwnership(terms: LogTargetTerm[]): void {
    const owners = terms.filter((t) => t.ownsTreePrior === true).map((t) => t.name);
    if (owners.length > 1) {
        throw new Error(
            `validateTreePriorOwnership failed: multiple terms own the tree prior (${owners.join(', ')}) — ` +
            `at most one term may supply the prior over trees and branch lengths -- either ONE genealogy \n            prior (coalescent / Yule / birth-death / FBD / MASCO / ...), or the iid-exponential \n            branch-length prior (--bl-prior-rate), never both.  In a dated (Mode 2) run branch lengths \n            are DERIVED from node times x clock rates, so --bl-prior-rate would double-count them.`,
        );
    }
}

/** F5.5 framework extension G: aggregate validity check across terms.
 *  Returns `null` when all terms accept the proposed history; returns
 *  `{ termName, reason? }` for the first rejecting term when any term
 *  rejects.  Terms without {@link LogTargetTerm.isValidHistory}
 *  contribute no check (the default valid-everywhere behaviour). */
export function checkAllTermsValidHistory(
    terms: LogTargetTerm[],
    history: History,
): { termName: string; reason?: string } | null {
    for (const term of terms) {
        if (!term.isValidHistory) continue;
        const res = term.isValidHistory(history);
        if (res === true) continue;
        if (res === false) return { termName: term.name };
        if (!res.ok) return { termName: term.name, reason: res.reason };
    }
    return null;
}

/** F5.5 framework extension C: read-only registry of likelihood-factor
 *  overrides registered across a set of terms.  Returns a plain Map
 *  factor-name → override function, or null when no overrides are
 *  registered (so consumers can fast-path the default no-override
 *  case without a Map lookup).  Caller MUST have already run
 *  {@link validateLikelihoodOverrideOwnership} to ensure single
 *  ownership. */
export function collectLikelihoodFactorOverrides(
    terms: LogTargetTerm[],
): Map<string, LikelihoodFactorOverride> | null {
    const registry = new Map<string, LikelihoodFactorOverride>();
    for (const term of terms) {
        if (!isFactorOverriding(term)) continue;
        for (const [factorName, fn] of term.likelihoodFactorOverrides) {
            registry.set(factorName, fn);
        }
    }
    return registry.size === 0 ? null : registry;
}

/** F5.5: assert at most one term overrides a given operator's move weight. */
export function validateMoveWeightOverrideOwnership(terms: LogTargetTerm[]): void {
    const producers = new Map<string, string[]>();
    for (const term of terms) {
        if (!isMoveWeighting(term)) continue;
        for (const opName of term.moveWeightOverrides.keys()) {
            if (!producers.has(opName)) producers.set(opName, []);
            producers.get(opName)!.push(term.name);
        }
    }
    const errs: string[] = [];
    for (const [opName, owners] of producers) {
        if (owners.length > 1) {
            errs.push(`move-weight override for operator '${opName}' requested by multiple terms (${owners.join(', ')})`);
        }
    }
    if (errs.length > 0) {
        throw new Error(`validateMoveWeightOverrideOwnership failed:\n  - ${errs.join('\n  - ')}`);
    }
}

/** F5.5: collect per-operator move-weight overrides (operator-name → weight) across
 *  terms; null when none are registered.  Caller MUST have run
 *  {@link validateMoveWeightOverrideOwnership} first. */
export function collectMoveWeightOverrides(terms: LogTargetTerm[]): Map<string, Real> | null {
    const out = new Map<string, Real>();
    for (const term of terms) {
        if (!isMoveWeighting(term)) continue;
        for (const [opName, w] of term.moveWeightOverrides) out.set(opName, w);
    }
    return out.size === 0 ? null : out;
}

/** Options for {@link factorOverrideTerm}. */
export interface FactorOverrideTermOpts {
    name: string;
    /** Factor-name → override fn (e.g. `'indel-pairhmm'` or
     *  `'substitution-felsenstein'` → the override). */
    overrides: Map<string, LikelihoodFactorOverride>;
    /** Optional per-operator move-weight overrides (e.g. MixFrag's `indelRSlide→0`). */
    moveWeightOverrides?: Map<string, Real>;
}

/**
 * The blessed way to install a target-likelihood **factor** with NO own sampled
 * state — a pure-scoring `LogTargetTerm` carrying only `likelihoodFactorOverrides`
 * (+ optional `moveWeightOverrides`).  This is the canonical "own-factor" plugin
 * shape (MixFrag v1, a fixed-param C-mixture, …); a target that ALSO samples its
 * own parameters declares `stateSchema`/`operators` directly instead.
 *
 * It replaces the hand-rolled `{ name, stateSchema: [], operators: [],
 * requiredConstraints: {}, logProb: () => 0, sampleInitial: () => new Map(),
 * likelihoodFactorOverrides }` boilerplate.  (The older {@link
 * import('./mcmc').PluggableFinalTarget} surface is a higher-level convenience
 * that *compiles to* a term with factor overrides via `finalTargetToFactorOverrides`;
 * prefer this term path unless you need its `columnLogProb`+`perColumnCacheable`
 * column-loop helper.)
 */
export function factorOverrideTerm(opts: FactorOverrideTermOpts): LogTargetTerm {
    const term: LogTargetTerm = {
        name: opts.name,
        stateSchema: [],
        operators: [],
        requiredConstraints: {},
        logProb: () => 0,
        sampleInitial: () => new Map<string, StateSlot>(),
        likelihoodFactorOverrides: opts.overrides,
    };
    if (opts.moveWeightOverrides) term.moveWeightOverrides = opts.moveWeightOverrides;
    return term;
}

// ============================================================================
// R3 — capability facets (doc/archive/extension-surface-tidy.md).
//
// `LogTargetTerm` is a small required CORE (`name`, `logProb`, `sampleInitial`,
// `stateSchema`, `operators`, `requiredConstraints`) plus several OPTIONAL
// capabilities.  A plugin author implements only the facets it needs; these
// named views + type-guards let callers narrow by capability instead of probing
// optional fields, and give the plugin-author guide a structure.  ADDITIVE: every
// field still lives on `LogTargetTerm`; the facets are typed lenses, not a
// structural change, and the guards match the prior `if (!term.X)` semantics
// (presence-based) exactly.
// ============================================================================

/** A term that overrides a data-likelihood factor (the "own-factor" plugin shape
 *  — MixFrag, and the planned C-mixture / TKF-DP samplers).  Build the
 *  no-own-state case with {@link factorOverrideTerm}. */
export interface FactorOverridingTerm { likelihoodFactorOverrides: Map<string, LikelihoodFactorOverride>; }
/** A term that retunes another move's selection weight (e.g. MixFrag → `indelRSlide=0`). */
export interface MoveWeightingTerm { moveWeightOverrides: Map<string, Real>; }
/** A term offering a per-axis breakdown of its log-density for separable tempering. */
export interface DecomposableTerm { logProbDecomposed(state: ChainState): LogProbDecomposition; }

/** True when `t` owns sampled state (non-empty `stateSchema`/`operators`). */
export function isStateful(t: LogTargetTerm): boolean {
    return t.stateSchema.length > 0 || t.operators.length > 0;
}
/** Narrow to a {@link FactorOverridingTerm}. */
export function isFactorOverriding(t: LogTargetTerm): t is LogTargetTerm & FactorOverridingTerm {
    return t.likelihoodFactorOverrides !== undefined;
}
/** Narrow to a {@link MoveWeightingTerm}. */
export function isMoveWeighting(t: LogTargetTerm): t is LogTargetTerm & MoveWeightingTerm {
    return t.moveWeightOverrides !== undefined;
}
/** Narrow to a {@link DecomposableTerm}. */
export function isDecomposable(t: LogTargetTerm): t is LogTargetTerm & DecomposableTerm {
    return typeof t.logProbDecomposed === 'function';
}
/** True when `t` hooks history-changing moves (the surface R7/TKF-DP lean on). */
export function isHistoryHooking(t: LogTargetTerm): boolean {
    return t.onHistoryProposed !== undefined || t.isValidHistory !== undefined || t.sampleHistoryComponents !== undefined;
}
/** True when `t` is a rate–time calibration source (F3 Mode-2). */
export function isCalibrating(t: LogTargetTerm): boolean {
    return t.providesTimeCalibration === true || t.clockHyper !== undefined;
}

export function applyHistoryProposedHooks(
    terms: LogTargetTerm[],
    oldState: ChainState,
    proposedHistory: History,
    rng: RandomNumberGenerator,
    realignedRegion?: Set<Node>,
    /** Live per-rung params (tempering axes) forwarded to each term's hook (DP-7/DP-6b). */
    params?: import('./tkf').TKF92Params,
): { extra: Map<string, StateSlot>; logHR: Real } {
    let extra = oldState.extra;
    let copied = false;
    let logHR = 0;
    for (const term of terms) {
        if (!term.onHistoryProposed) continue;
        const { extraPatch, logHR: dHR } = term.onHistoryProposed(oldState, proposedHistory, rng, realignedRegion, params);
        logHR += dHR;
        if (extraPatch.size > 0) {
            if (!copied) { extra = new Map(extra); copied = true; }
            for (const [slotName, slot] of extraPatch) extra.set(slotName, slot);
        }
    }
    return { extra, logHR };
}

// NOTE (S2.2, 2026-07-09): `checkMoveCompatibility` was removed here.  It was the sole reader of
// `term.requiredConstraints` for a decision, but had ZERO callers, no production term ever populated
// `requiredConstraints` non-empty (so its active-constraint set was always empty ⇒ a no-op), and its
// documented footgun (a param/ordering/partition op with empty `preserves` trivially preserves every
// tree constraint it doesn't touch, so a naive wiring spuriously throws) meant it could not be wired
// as-written.  Its mode / fixed-topology axis is now fully covered by `validateTermOpModeCompatibility`
// (effectClass-based, wired at runner startup).  The types it used — `MoveConstraints` /
// `TreeConstraints` / `requiredConstraints` — remain in active use (Operator.constraints,
// validateTermOpModeCompatibility, the LogTargetTerm interface) and are retained.

/**
 * Compatibility check (`doc/plans/compatibility-by-default.md`): reject a
 * scheduled TERM operator whose declared {@link EffectClass} is incompatible with
 * the active tree mode / fixed-topology, at chain start (fail-loud, not silent).
 *
 * This closes the term-operator blind spot behind the bugs this session: the
 * built-in moves are guarded by the canonical effect-class sets, but a term
 * operator (a plugin's, or the future neural proposal kernel) could change
 * topology / branch lengths and silently corrupt a Mode-2 chain.  An operator
 * that declares `effectClass` is now auto-gated here, BY CONSTRUCTION.
 *
 * Semantics (an op is checked only if it DECLARES `effectClass` — undeclared ⇒
 * assumed non-structural, the safe default for the existing param/ordering/
 * partition operators, which is why wiring this is a no-op for them):
 *  - fixed-topology mode forbids an op that changes `topology` unless it declares
 *    it preserves `fixedTopology`;
 *  - Mode-2 (derived branch lengths) forbids an op that changes `topology` or
 *    `branchLength` unless it declares it preserves `derivedBranchLengths` (the
 *    Mode-2-NATIVE movers — time/rate slides — write node-times/clock-rates and
 *    re-derive lengths, so they declare that preserve and pass). */
export function validateTermOpModeCompatibility(
    active: { mode2: boolean; fixedTopology: boolean },
    termOperators: { name: string; effectClass?: EffectClass[]; constraints: MoveConstraints }[],
): void {
    const violations: string[] = [];
    for (const op of termOperators) {
        const eff = op.effectClass;
        if (!eff || eff.length === 0) continue; // undeclared ⇒ assumed non-structural
        const preserves = new Set<keyof TreeConstraints>(op.constraints?.preserves ?? []);
        if (active.fixedTopology && eff.includes('topology') && !preserves.has('fixedTopology')) {
            violations.push(`operator '${op.name}' changes topology (effectClass) but fixed-topology is active`);
        }
        if (active.mode2 && eff.includes('topology') && !preserves.has('derivedBranchLengths')) {
            violations.push(`operator '${op.name}' changes topology but does not preserve the Mode-2 time-tree state (declare constraints.preserves: ['derivedBranchLengths'] if it re-keys node-times/clock-rates)`);
        }
        if (active.mode2 && eff.includes('branchLength') && !preserves.has('derivedBranchLengths')) {
            violations.push(`operator '${op.name}' writes branch lengths directly, but Mode-2 derives them from node ages × clock rates`);
        }
    }
    if (violations.length > 0) {
        throw new Error(
            `Term-operator mode-compatibility check failed:\n  - ${violations.join('\n  - ')}\n` +
            `Declare effectClass (+ for a Mode-2-native mover, constraints.preserves) accordingly, ` +
            `or disable these operators in this mode.`,
        );
    }
}

// ============================================================================
// Concrete priors
// ============================================================================

/**
 * iid Exp(rate) prior on each branch length, independent across branches.
 *
 * Per branch ℓ_b, the log density contribution is
 *     log p(ℓ_b) = log rate - rate · ℓ_b      (for ℓ_b > 0)
 *
 * Equivalent (conditional on a fixed topology) to:
 *   - A pure-birth (Yule) prior with birth rate `rate` on every branch.
 *   - A birth-death prior with death rate 0 and birth rate `rate`.
 *
 * Carries no sampled state; the rate is a hyperparameter baked into
 * the returned term.  `sampleHistoryComponents` populates the
 * `History.branchLength` map by drawing one Exp(rate) sample per
 * branch in the tree.
 *
 * Used initially for Tier 1.6 SBC: combined with all 5 moves (incl.
 * TS+BS), the chain's stationary marginal on branch lengths is
 * proportional to likelihood × Exp(rate), against which the simulator-
 * drawn truth has uniform rank.
 */
export function exponentialBranchLengthPrior(rate: Real): LogTargetTerm {
    if (!(rate > 0) || !Number.isFinite(rate)) {
        throw new Error(`exponentialBranchLengthPrior: rate must be positive finite, got ${rate}`);
    }
    const logRate = Util.log(rate);
    return {
        name: 'exponentialBranchLengthPrior',
        stateSchema: [],
        requiredConstraints: {},
        // ⛔ This term SUPPLIES the prior over branch lengths (`\secref{treeprior}`), so it is a
        // tree-prior owner and `validateTreePriorOwnership` must refuse it alongside a genealogy
        // prior.  In Mode 2 branch lengths are DERIVED (`B = rho * dur`), so an iid Exp prior on
        // them triple-counts against the tree prior on durations and the clock prior on rates --
        // MEASURED: `--time-tree --bl-prior-rate 10` ran on BOTH tiers, exit 0, no warning.
        // The spec already says the Mode-2 tree prior applies "instead" (`main.tex:4679`); nothing
        // enforced it because this term never declared ownership.
        ownsTreePrior: true,
        logProb: (state: ChainState): Real => {
            let s = 0;
            // Sum in CANONICAL sorted-BranchKey order (packed BranchKey is a number; ascending sort is
            // min-major/max-minor), NOT the branchLength Map's build-history-dependent insertion order.
            // A content-determined order makes the sum resume-stable AND bit-identical to the Rust engine's
            // `log_bl_prior` — the same non-canonical-order fix applied to computeLogIndel (a840f559).
            const keys = [...state.history.branchLength.keys()].sort((a, b) => a - b);
            for (const bk of keys) {
                const ell = state.history.branchLength.get(bk)!;
                if (!(ell > 0) || !Number.isFinite(ell)) return -Infinity;
                s += logRate - rate * ell;
            }
            return s;
        },
        operators: [],
        sampleInitial: (_rng, _partial) => new Map(),
        sampleHistoryComponents: (rng, tree, _extra) => {
            const branchLength: BranchLengthMap = new Map();
            // CANONICAL ascending-BranchKey order (ledger reproducibility): each branch consumes one
            // rng draw, so a build-history-dependent tree-Set order would assign DIFFERENT sampled
            // lengths from the same MT stream (resume-unsafe / non-reproducible initial state).  The
            // term's `logProb` sibling already sorts; this was the missed match.
            for (const bk of [...tree].sort((a, b) => a - b)) {
                let u = rng();
                while (u <= 0) u = rng();
                branchLength.set(bk as BranchKey, -Util.log(u) / rate);
            }
            return { branchLength };
        },
    };
}
