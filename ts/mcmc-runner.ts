/**
 * Async MCMC runner — Phase 4 stage 3 + 5a.
 *
 * `runMCMC` awaits the WGSL-aware async kernels (AlignSubtree,
 * PruneGraftAlign) so GPU dispatches can land between iterations.
 *
 * Node-selection for PG/PGA mirrors `tryPruneGraftMove` in
 * `mcmc-runner.ts` line-by-line (LaTeX `\prunegraftalign` /
 * `\prunegraft`).  AS selection mirrors `tryAlignSubtree`.
 *
 * Differs from `runMCMC` in scope:
 *   - No tree-scale / branch-slide / NNI moves (parity stages 5b, 5c).
 *   - No prior terms (5d), snapshot/resume (5e), length caps (5f),
 *     full MCMCTrace (5g), per-iter callbacks (5h), envelope-coords
 *     (5i), or replica-exchange (5j).
 *
 * Use this when you want GPU-accelerated MCMC and don't need
 * runMCMC's full feature set.  Full parity is task #145.
 */
import {
    History, isValidHistory, EnvelopeCoordinates, BuildMSA,
    DeleteBranch, MergeBranches, SplitBranch, AddBranch,
} from './history';
import { GetPair, MSAColumn } from './msa';
import { PairwiseAlignmentMap } from './pairalign';
import { GetTreeNodes, canonicalRoot, Node, parseBranch, makeBranchKey, BranchKey, Tree, degree, Parent, Children, Descendants } from './tree';
import { bumpPerf } from './perf-counters';
import { sliceSample, sliceSampleMulti, SliceSheet } from './slice';
import { ComposeSmideStatePaths } from './smide';
import { MSA } from './msa';
import { TKF92Params, TKF92_SLOT_SPECS, tkf92ParamsFromState, getTempAxis } from './tkf';
import { branchLengthsStateSlot, validateTreeStateMode, validateCalibrationMandate, deriveBranchLengths,
    nodeTimesFromState, clockRatesFromState, rootFromState, nodeTimesStateSlot, clockRatesStateSlot } from './tree-state';
import { coreMoveRegistry, type MoveExecContext } from './moves/core-moves';
import { moveRegistry } from './moves/move-registry';
import { moveClassOf, type MoveClass } from './moves/move-descriptor';
import { timeValidEdges, TimeValidEdge } from './timetree/topology';
import { lognormalLogDensity } from './timetree/clocks';
import { windowedStructureESS, robinsonFouldsDistance, traceStopESS } from './diagnostics';

// TOPOLOGY_MOVES (topology-changing move types, for RF-jump attribution) is
// DERIVED from the canonical effect-class sets (MODE1_TOPOLOGY_MOVES ∪
// MODE2_NATIVE_TOPOLOGY_MOVES) defined below — so a new topology move is
// attributed automatically.  (The old hand-maintained literal here had silently
// gone stale: it omitted tkfdpTopology.)

/**
 * F3.2 Stage C helper: take a (possibly undefined) proposedExtra from a
 * topology move and ensure it carries the new branch-length slot.  Used by
 * the topology dispatchers (tryAlignSubtree, tryAlignBranch, tryAlignNode,
 * tryPruneGraftMove) to migrate from "operator mutates h_prime.branchLength;
 * runner mirrors after accept" to "operator writes new branch lengths via
 * proposedExtra".  The base map is the chain's currentExtra; the patch
 * starts as a copy of base or (if a hook already produced a patch) the
 * hook's output.  Returns a fresh map either way so callers can mutate
 * without aliasing.
 */
function withBranchLengthSlot(
    hookExtra: Map<string, StateSlot>,
    currentExtra: Map<string, StateSlot>,
    h_prime: History,
): Map<string, StateSlot> {
    const out = hookExtra === currentExtra ? new Map(currentExtra) : new Map(hookExtra);
    out.set('tree.branchLengths', branchLengthsStateSlot(h_prime.branchLength));
    return out;
}

/**
 * F3.2 Stage D — attachment-point proposal for SPR-class topology moves.
 *
 * Decoupled from the graft-position sampling and the kernel call.  Picks
 * (j, x, i, k, l, n, targetBranch) topologically; in Mode 1 (today's
 * default), every choice is uniform over its candidate set and the
 * proposal density is therefore state-independent.  Mode 2 (time-tree;
 * future Phase 2 of F3.2) will need to consult node times to filter
 * eligible target branches — at which point this function gains a
 * `currentExtra` parameter and a non-trivial logQ return.
 *
 * Steps mirror the per-LaTeX-§3.10.5 enumeration:
 *   1. Pick j uniformly from internal nodes of degree ≥ 3.
 *   2. Pick x uniformly from j's neighbours.
 *   3. Pick targetBranch uniformly from candidates — branches NOT
 *      incident to j, AND on j's non-x side of the tree, AND (when
 *      nniOnly) adjacent to one of j's non-x neighbours.
 *   4. Identify i geometrically — the j-neighbour whose subtree (with
 *      (j, nb) edge removed) contains targetBranch.
 *   5. k = the third j-neighbour.
 *   6. l, n = endpoints of targetBranch, with l on j's side.
 *
 * Returns null when any selection step's candidate set is empty (e.g.
 * tree has no degree-≥3 internal nodes, j has fewer than 3 neighbours,
 * etc.).  The caller treats null as a "skipped iteration" rejection
 * with `accepted: false`.
 */
export interface AttachmentPoint {
    j: Node;
    x: Node;
    i: Node;
    k: Node;
    l: Node;
    n: Node;
    targetBranch: BranchKey;
}

/** The invariant part of an attachment `(i,j,k,l,n,x)` — the structural inputs a
 *  `reattachMTM` regraft is a function of, EXCLUDING any sampled midpoint/guide/rng.
 *  {@link AttachmentPoint} is assignable to it (it just carries `targetBranch` too). */
export type InvariantAttachment = { i: Node; j: Node; k: Node; l: Node; n: Node; x: Node };

/**
 * F2.10 Part 1 — cross-topology-persistent pendant matches (\secref{minimalrealignenvelope}).
 *
 * A PURE function of the INVARIANT attachment `(i,j,k,l,n,x)` and the current
 * `history` (never of a sampled guide/rng): the subset of matches on the pendant
 * branch `j↔x` whose homology survives the topology change UNCHANGED.
 *
 * The move relocates `x` from hanging off `j` (between `i,k`) to hanging off `m=j`
 * grafted at the midpoint of `(l,n)`.  In the non-realigning regraft (\prunegraft /
 * {@link pruneGraftForward}, and the carried construction {@link buildCarriedHPrime})
 * `x`'s matches CARRY THROUGH the NEAR endpoint `e` of `(l,n)` — the endpoint reached
 * first walking out from `x` (via {@link nearFarEndpoints}; in an oriented attachment
 * `e === l`).  So a match `(p_j,p_x)` on `j↔x` is *cross-topology-persistent* iff `x`'s
 * residue `p_x` is ALSO aligned (co-columnar in the MSA) to a residue of `e`: then the
 * carry places `p_x` in the same MSA column with the same homology partners, whether
 * `x` is read at `j` or at `m` (which duplicates `e`).  If `p_x` is NOT co-columnar with
 * `e`, carrying it would change its homology, so the match is treated as NON-persistent
 * (CONSERVATIVE: when in doubt, do not certify persistence — a mis-certification could
 * wrongly downgrade a realign that genuinely moves `x`).
 *
 * Part 2 (`MinimalRealignEnvelope`) reuses exactly this set as the pin set; Part 1 only
 * uses {@link allMatchesPersistent} to decide the DB-safe PGA→PG / NNIA→NNI downgrade.
 *
 * @returns the persistent pendant matches as `[p_j, p_x]` position pairs (a subset of
 *          `GetPair(msa, j, x)`, in ascending `p_j` order).
 */
export function crossTopologyPersistentMatches(
    history: History,
    att: InvariantAttachment,
): [number, number][] {
    return pendantPersistence(history, att).persistent;
}

/**
 * F2.10 Part 1 — is the realign UNNECESSARY?  True iff EVERY match on the pendant
 * branch `j↔x` is cross-topology-persistent ({@link crossTopologyPersistentMatches}),
 * i.e. `x`'s homology is topology-invariant under this attachment, so the non-realigning
 * \prunegraft / NNI reproduces the same MSA and a PGA/NNIA realign at the same
 * attachment does no new work.  Vacuously true for an empty pendant (no `j↔x` match to
 * disturb).  DB-safe to act on: PG/NNI are already DB-validated, so a downgrade adds no
 * new acceptance math — an over-eager predicate is at worst a mixing regression, never a
 * correctness bug (see {@link ReattachOpts.realignOnlyWhenNecessary}).
 */
export function allMatchesPersistent(
    history: History,
    att: InvariantAttachment,
): boolean {
    const { persistent, aJxSize } = pendantPersistence(history, att);
    return persistent.length === aJxSize;
}

/** Shared core of {@link crossTopologyPersistentMatches} / {@link allMatchesPersistent}
 *  (one `BuildMSA`).  See `crossTopologyPersistentMatches` for the persistence rule. */
function pendantPersistence(
    history: History,
    att: InvariantAttachment,
): { persistent: [number, number][]; aJxSize: number } {
    const { j, x, l, n } = att;
    // NEAR endpoint e of the target edge (l,n): the endpoint x's matches carry through
    // in buildCarriedHPrime.  In an oriented attachment l IS the near endpoint, but
    // resolve via nearFarEndpoints so the predicate matches the carry reference exactly
    // regardless of l/n labelling.
    const e = nearFarEndpoints(history.tree, x, l, n)[0];
    const msa = BuildMSA(history);
    const a_jx = GetPair(msa, j, x);   // pendant matches (old topology): pairs [p_j, p_x]
    const a_ex = GetPair(msa, e, x);   // x's homology to the near endpoint (the carry): [p_e, p_x]
    // The set of x-residues co-columnar with e (i.e. matched through the carry).
    const xMatchedToE = new Set<number>();
    for (const [, px] of a_ex.getPairs()) xMatchedToE.add(px);
    const persistent: [number, number][] = [];
    for (const [pj, px] of a_jx.getPairs()) {
        if (xMatchedToE.has(px)) persistent.push([pj, px]);
    }
    return { persistent, aJxSize: a_jx.size() };
}

/**
 * F2.10 Part 2 (\secref{minimalrealignenvelope}): the minimal-realign PIN SET as INVARIANT
 * anchor COLUMNS (not fixed DP cells).  Each returned column is a `j↔x` match column of
 * `BuildMSA(history)` that the topology move neither creates nor destroys, chosen so it
 * RE-RESOLVES to a valid `(m,x)` pin cell in BOTH the forward frame (`h_m`) and the reverse
 * frame (`history_0`) through {@link MakePairGuide}'s relay proxy — this per-frame
 * re-resolution (NOT a numerically-fixed cell) is the load-bearing detailed-balance symmetry.
 *
 * ⛔⛔ SUPERSEDED — BOTH THIS PREDICATE AND THE RATIONALE BELOW ARE WRONG.  Retained UNCHANGED as a
 * deliberate tier divergence (fixed in Rust, not here; see doc/plans/rust-endgame.md).  Read
 * `\secref{minimalrealignenvelope}` + `\algoref{pincolumns}` in doc/tex/main.tex, which are canonical.
 * Two independent errors:
 *   1. The premise that one pin set can serve BOTH directions is FALSE.  The realign re-samples
 *      `a_mx`, so H' can carry a match H does not; that column is pinnable in reverse and absent
 *      forward.  Each direction must compute its own pin set from its own state.  Every sentence
 *      below about resolving "IDENTICALLY forward and reverse" / "never pinned in only one
 *      direction" is an instance of that premise.
 *   2. The relay conjunct takes the NEAR endpoint.  A pin is guaranteed to survive the split only
 *      if the column is ungapped at the FAR endpoint: match-connectivity then puts the whole path
 *      (hence BOTH endpoints of the split edge) in the column, and sigma-invariance forces the
 *      midpoint.  The near endpoint supplies one endpoint and establishes neither property.
 * ⇒ the correct predicate is `{x, FarEndpoint(x, l, n)}`; `{i,j,k,e,x}` is simultaneously too
 *   strong (both of i,k) and too weak (near instead of far).  ✔ MEASURED on BB12029: this
 *   predicate pins 406 of ~500 columns, freezing ~80% of the alignment.
 *
 * A column qualifies iff it contains, in addition to the implicit `{j, x}` (it is a `j↔x`
 * match):
 *   - the FORWARD carry endpoint `e = nearFarEndpoints(H, x, l, n)[0]` (= relayFwd): x's
 *     residue is co-columnar with `e`, so the match is cross-topology-persistent
 *     ({@link crossTopologyPersistentMatches}) AND the forward MakePairGuide can resolve the
 *     m-cell via `AlignedPos(BuildMSA(h_m), e, m, col.get(e))`; AND
 *   - BOTH source-side nodes `i` and `k`: the reverse relay `relayRev =
 *     nearFarEndpoints(H', x, i, k)[0]` (computed on `h'` inside `pruneGraftAlignForward`) is
 *     one of `{i,k}`, so requiring both present guarantees the reverse MakePairGuide can
 *     resolve `AlignedPos(BuildMSA(history_0), relayRev, m, col.get(relayRev))` for EITHER
 *     choice — making the per-frame resolution succeed IDENTICALLY forward and reverse.
 *
 * Requiring all of `{i, j, k, e, x}` is CONSERVATIVE: a column missing any of them is demoted
 * to the free band (never pinned in only one direction — the ~30× `local-envelope-alignsubtree-
 * db-broken` footgun).  Dropping pins is always DB-safe (fewer/no pins ⇒ a wider, still-correct
 * envelope); asymmetric pinning is not — hence the both-frames-resolvable filter.
 *
 * @returns the MSA-level minimal envelope (`EnvelopeCoordinates`), or `null` when no column
 *          qualifies (⇒ `pruneGraftAlignForward` runs with the unpinned envelope, bit-identical).
 */
export function crossTopologyPersistentPinColumns(
    history: History,
    x: Node,
    tgtA: Node,
    tgtB: Node,
    flankErodeN = 0,
): EnvelopeCoordinates {
    // ★ The pin set is STATE-DEPENDENT: it is a function of the history the direction being scored
    //   proposes FROM, and of THAT direction's target edge — not of the invariant attachment.  Hence
    //   `(history, x, tgtA, tgtB)` rather than an `InvariantAttachment`: the forward passes
    //   `(H, x, l, n)` and the reverse `(H', x, i, k)`.  Mirrors Rust
    //   `cross_topology_persistent_pin_columns` (engine/topology/regraft.rs).
    const far = nearFarEndpoints(history.tree, x, tgtA, tgtB)[1];   // the FAR endpoint of the target edge
    const msa = BuildMSA(history);
    // A column is PINNABLE iff it is ungapped in BOTH `x` and the target edge's FAR endpoint.  Match
    // connectivity then puts the whole path — hence BOTH endpoints of the split edge — in the column,
    // and sigma-invariance forces the midpoint.  `nonPin[p]` marks the DISTURBED columns.
    const nonPin = new Array<boolean>(msa.length);
    let pinnableCount = 0;
    for (let p = 0; p < msa.length; p++) {
        const col = msa[p];
        const pinnable = col.has(x) && col.has(far);
        nonPin[p] = !pinnable;
        if (pinnable) pinnableCount++;
    }
    if (pinnableCount === 0) return null;

    // FLANK EROSION (N>0): a discriminating pin — release a pinnable column if a NON-persistent column
    // lies within ±N columns of it (equivalently: keep it only if it is the interior of a run of ≥2N+1
    // consecutive pinnable columns).  The acceptance loss from minimal envelopes comes from pinning at the
    // disturbed-region BOUNDARY (where the realign wants to slide the transition); eroding run-edges frees
    // exactly those while keeping the free deep-interior pins.  Alignment EDGES are not non-persistent, so
    // they never trigger erosion (runs at the sequence ends stay pinned).  N=0 ⇒ no erosion ⇒ byte-identical.
    // DB is inherited: the eroded set is still a deterministic per-frame function of the invariant
    // attachment, so the reverse density (built from h') uses h''s eroded envelope automatically — the same
    // per-frame threading the un-eroded pin already relies on.  (Ian, 2026-07-15.)
    const pins: MSAColumn[] = [];
    for (let p = 0; p < msa.length; p++) {
        if (nonPin[p]) continue;                                  // not pinnable
        let nearDisturbed = false;
        if (flankErodeN > 0) {
            const lo = Math.max(0, p - flankErodeN), hi = Math.min(msa.length - 1, p + flankErodeN);
            for (let q = lo; q <= hi; q++) if (nonPin[q]) { nearDisturbed = true; break; }
        }
        if (!nearDisturbed) pins.push(msa[p]);
    }
    if (pins.length === 0) return null;                           // fully eroded ⇒ fall back to full realign
    // Ascending x-position: strictly increasing in both coords by construction (j↔x matches are
    // monotone).  `minimalRealignBand` re-validates strict monotonicity and demotes any violator.
    pins.sort((a, b) => (a.get(x)! - b.get(x)!));
    return { kind: 'minimal-pins', pins };
}

/** A candidate target branch for an attachment at `(j, x)`, with its `i/k/l/n`
 *  orientation (the `j`-half of an {@link AttachmentPoint}).  `dist` is the graph
 *  distance (edge count) from `j` to the near, `j`-reachable endpoint `l` — used
 *  by the distance-weighted proposal; uniform ignores it. */
export interface OrientedCandidate {
    targetBranch: BranchKey;
    i: Node;
    k: Node;
    l: Node;
    n: Node;
}

/** Trajectory-logging sink (EvolBrew 0D neural-proposal groundwork).  When present
 *  on a `sample` call, the likelihood-weighted proposal FILLS it from the SAME
 *  candidate array + logits it already computes (NO extra rng draw — the chosen index
 *  is the one the single `pickProportionalLog` draw returned, so resume bit-replay is
 *  untouched).  Absent (every existing dispatch) ⇒ no fill, zero cost.  The uniform /
 *  distance / nn policies never fill it (they have no per-candidate logits worth logging).
 *  Consumed by {@link ReattachTrace}. */
export interface AttachmentSelectionSink {
    /** The forward candidate array, in enumeration order. */
    cands: OrientedCandidate[];
    /** Per-candidate selection logit `β·s + Σ f_θ` (index-aligned with `cands`). */
    logWs: Real[];
    /** The index of the sampled candidate in `cands` (the `pickProportionalLog` result). */
    chosenIdx: number;
}

/** The per-proposal trajectory record surfaced (only under `logTrajectory`) on
 *  {@link MoveOutcome.reattachTrace}, and read by the trajectory logger's widened
 *  `onProposal` callback.  Carries the FORWARD attachment selection: the candidate
 *  set + logits + chosen index, enough to re-derive `selectionLogQ` offline and
 *  reconstruct the `∇log π_θ` inputs for the neural proposal's reward join.  Only the
 *  likelihood-weighted policy populates it (uniform/distance/nn leave it undefined). */
export interface ReattachTrace {
    /** The internal node pruned from (`j`). */
    j: Node;
    /** The pruned subtree root (`x`). */
    x: Node;
    /** Forward candidate branches, in enumeration order. */
    candBranches: BranchKey[];
    /** Per-candidate forward selection logit (index-aligned with `candBranches`). */
    logWs: Real[];
    /** Index (into `candBranches`) of the candidate that was selected. */
    chosenIdx: number;
}

/** `j`'s neighbours in `tree`, in tree-iteration order (the order `x` is drawn
 *  from, so it must be stable for resume bit-replay). */
export function neighboursOf(j: Node, tree: Tree): Node[] {
    const neighbours: Node[] = [];
    for (const bk of tree) {
        const [u, v] = parseBranch(bk);
        if (u === j) neighbours.push(v);
        else if (v === j) neighbours.push(u);
    }
    return neighbours;
}

/**
 * Enumerate (and orient) every candidate target branch for an attachment at
 * internal node `j` with pruned-neighbour `x`: branches on `j`'s non-`x` side,
 * not incident to `j` (and, for `nniOnly`, adjacent to a non-`x` neighbour of
 * `j`).  Each is oriented (`i`/`k`/`l`/`n`) via {@link orientGibbsTarget}.
 *
 * Shared by `proposeAttachmentPoint` (uniform pick over the returned list) and
 * the distance-weighted proposal + its normalizer, so the candidate set never
 * drifts between the forward sampler and the reverse density.  The returned
 * order matches the `for (const bk of tree)` iteration, so a uniform pick by
 * index is bit-identical to the previous inline construction (pinned by
 * `attachment-proposal-bit-identical.test.ts`).
 */
export function enumerateAttachmentCandidates(
    tree: Tree, j: Node, x: Node, neighbours: Node[], nniOnly: boolean,
): OrientedCandidate[] {
    // The node-first NNI restriction (nniOnly) was removed in the Stage 3 reattach
    // rewire — it was the asymmetric selection (per-(j,x) count varied with
    // neighbour degrees).  NNI/NNIA now use nnAttachmentProposal (symmetric uniform
    // over the 2(n-3) interchanges).  Guard so the buggy path can't be revived.
    if (nniOnly) {
        throw new Error(
            'enumerateAttachmentCandidates: node-first NNI (nniOnly) was removed in the ' +
            'Stage 3 reattach rewire; NNI/NNIA use nnAttachmentProposal (symmetric).',
        );
    }
    const reachableFromJSansX = reachableFromExcludingEdge(tree, j, makeBranchKey(j, x));
    const out: OrientedCandidate[] = [];
    // Iterate the tree in CANONICAL (sorted-BranchKey) order, NOT Set-insertion order.
    // The candidate list is rng-indexed downstream (`candidates[floor(rng·len)]`), so its
    // order must be a pure function of the tree's CONTENT — otherwise the same RNG draw
    // selects a different branch after a checkpoint/resume round trip (which rebuilds the
    // Set in a different insertion order) or any other content-preserving reconstruction,
    // breaking bit-identical continuation.  BranchKey is a packed integer ⇒ numeric sort
    // is a total content order.  (2026-07-14 — the reattachMtm/batchReattach resume bug.)
    const orderedBranches = Array.from(tree).sort((a, b) => a - b);
    for (const bk of orderedBranches) {
        const [u, v] = parseBranch(bk);
        if (u === j || v === j) continue;
        if (!reachableFromJSansX.has(u) || !reachableFromJSansX.has(v)) continue;
        const o = orientGibbsTarget(tree, j, x, neighbours, bk);
        if (o === null) continue;  // unreachable for a valid non-x-side candidate
        out.push({ targetBranch: bk, i: o.i, k: o.k, l: o.l, n: o.n });
    }
    return out;
}

export function proposeAttachmentPoint(
    rng: RandomNumberGenerator,
    history: History,
    nniOnly: boolean,
): AttachmentPoint | null {
    const nodes = GetTreeNodes(history.tree);

    // Step 1: pick j uniformly from internal nodes (degree ≥ 3).  CANONICAL (sorted-node)
    // order — the pick is rng-indexed, so the candidate list must be a pure function of the
    // tree's CONTENT, not of Set/Map iteration (insertion) order; else a checkpoint/resume
    // reconstruction of the same tree (different insertion order) selects a different j and
    // breaks bit-identical continuation (2026-07-14).  Node is an integer ⇒ numeric sort.
    const internalNodes: Node[] = [];
    for (const n of nodes) {
        if (degree(n, history.tree) >= 3) internalNodes.push(n);
    }
    internalNodes.sort((a, b) => a - b);
    if (internalNodes.length < 1) return null;
    const j = internalNodes[Math.floor(rng() * internalNodes.length)];

    // j's neighbours — likewise canonical (sorted) before the rng-indexed x pick.
    const neighbours = neighboursOf(j, history.tree).sort((a, b) => a - b);
    if (neighbours.length < 3) return null;

    // Step 2: pick x uniformly from j's three neighbours.
    const x = neighbours[Math.floor(rng() * neighbours.length)];

    // Steps 3–6: enumerate + orient candidate target branches, then pick one
    // uniformly.  (Orientation is now done up-front for the whole candidate set
    // instead of only the picked branch; the pick consumes the identical rng
    // draw, so the result is unchanged.)
    const candidates = enumerateAttachmentCandidates(history.tree, j, x, neighbours, nniOnly);
    if (candidates.length === 0) return null;
    const chosen = candidates[Math.floor(rng() * candidates.length)];

    return { j, x, i: chosen.i, k: chosen.k, l: chosen.l, n: chosen.n, targetBranch: chosen.targetBranch };
}

/**
 * A pluggable attachment-point proposal for the prune-graft family.  Factored out
 * of `tryPruneGraftMove` (\secref{slidenode}) so PruneGraft / PruneGraftAlign / NNI /
 * NNIAlign (uniform attachment) and the SlideNode family (distance-weighted
 * attachment) share ONE prune/graft/align path and differ only in the attachment
 * proposal — a clean seam for trying further attachment densities.
 */
export interface AttachmentProposal {
    /** Sample an attachment `(j,x,i,k,l,n,targetBranch)` from `history`; `nniOnly`
     *  restricts the target set to the NNI special case.  `sink` (0D trajectory
     *  logging): when supplied, the likelihood-weighted policy fills it in-place from
     *  the candidate array + logits it ALREADY computes (no extra rng draw); other
     *  policies ignore it.  Omitted ⇒ no fill (bit-identical). */
    sample(rng: ForkedRng, history: History, nniOnly: boolean, sink?: AttachmentSelectionSink):
        (AttachmentPoint | null) | Promise<AttachmentPoint | null>;
    /** The attachment-selection Hastings contribution
     *  `log q(reverse | h') − log q(forward | h)` for the move that grafted
     *  `attachment` (drawn from `history`) to produce `h_prime`.  Symmetric
     *  proposals (uniform) return 0.  May be async (a likelihood-weighted policy
     *  scores candidates with the likelihood); the reattachMTM caller `await`s it,
     *  which is a no-op for the sync policies (bit-identical). */
    logHRContribution(history: History, h_prime: History, attachment: AttachmentPoint, nniOnly: boolean): Real | Promise<Real>;
}

/**
 * Uniform over (internal node `j`, neighbour `x`, candidate target branch) — i.e.
 * today's `proposeAttachmentPoint`.  The reduced-tree candidate count is fixed by
 * tree size (and asserted symmetric for NNI, LaTeX §3.10.5), so the attachment
 * Hastings contribution is exactly 0: PG/PGA/NNI/NNIAlign keep their current
 * behaviour bit-for-bit (pinned by `attachment-proposal-bit-identical.test.ts`).
 * A future audit could verify the NNI count symmetry numerically; that is a
 * separate concern from this factoring, which preserves current behaviour.
 */
export const uniformAttachmentProposal: AttachmentProposal = {
    sample: (rng, history, nniOnly) => proposeAttachmentPoint(rng, history, nniOnly),
    logHRContribution: () => 0,
};

/**
 * Enumerate the nearest-neighbour interchanges of `tree` as prune-graft
 * attachment points (\secref{attachpolicy}).  Each NNI is a SINGLE prune-and-graft
 * of one subtree onto a neighbour branch across an internal edge (the spec's "SPR
 * with i=l") — one subtree relocates; the apparent "aunt-swap" is the net
 * repartition of the four subtrees around the edge, not a second move.  There are
 * exactly two per internal edge → 2(n-3) for a binary tree, a count invariant
 * under NNI, which is what makes the uniform selection symmetric (ratio 1).
 *
 * "Root-first/aunt-swap" (pick a uniform root, swap a uniform non-root node with
 * its aunt) generates this same set; we enumerate it directly so the selection is
 * manifestly uniform over distinct moves with no auxiliary root to manage.
 *
 * For each internal edge (a,b) [both endpoints degree ≥ 3]: prune a's first non-b
 * neighbour `x` and graft onto each of b's two non-a branches (b,n).  The two
 * grafts give the two distinct interchanges of that edge (pruning a's other
 * neighbour yields the same pair), so each NNI appears exactly once.
 */
export function enumerateNNIMoves(tree: Tree): AttachmentPoint[] {
    const out: AttachmentPoint[] = [];
    // CANONICAL (sorted) iteration throughout — the enumerated list is rng-indexed by the NNI
    // policy, and the pruned-subtree pick `x` is `find(z !== b)` over the neighbour list, so
    // BOTH the output order AND the internal neighbour scans must be a pure function of tree
    // CONTENT, not Set/Map insertion order.  Otherwise a checkpoint/resume reconstruction of the
    // same tree (rebuilt in a different insertion order) enumerates the interchanges in a
    // different order (and even picks a different canonical `x`), selecting a different NNI and
    // breaking bit-identical continuation (2026-07-14 resume bug).
    const orderedBranches = Array.from(tree).sort((p, q) => p - q);
    for (const bk of orderedBranches) {
        const [a, b] = parseBranch(bk);
        if (degree(a, tree) < 3 || degree(b, tree) < 3) continue;   // internal edge only
        const aNbrs = neighboursOf(a, tree).sort((p, q) => p - q);
        const x = aNbrs.find(z => z !== b);                          // canonical pruned subtree (smallest ≠ b)
        if (x === undefined) continue;
        for (const ntar of neighboursOf(b, tree).sort((p, q) => p - q)) {
            if (ntar === a) continue;                                // b's non-a neighbours
            const targetBranch = makeBranchKey(b, ntar);
            const o = orientGibbsTarget(tree, a, x, aNbrs, targetBranch);
            if (o === null) continue;
            out.push({ j: a, x, i: o.i, k: o.k, l: o.l, n: o.n, targetBranch });
        }
    }
    return out;
}

/**
 * Symmetric nearest-neighbour-interchange attachment policy — NNI / NNIA
 * (\secref{attachpolicy}).  Draws uniformly over the 2(n-3) interchanges
 * ({@link enumerateNNIMoves}).  Because an interchange leaves the interchange count
 * invariant, the forward and reverse selections are equiprobable, so the
 * attachment-selection Hastings contribution is 0 — asserted defensively, since
 * the per-state flux DB test is blind to a selection-weight bug (memory
 * `flux-db-blind-to-selection-potential`), so the symmetry must hold by
 * construction.  Replaces the old node-first NNI selection, whose per-(j,x) count
 * (deg i-1)+(deg k-1) varied with the neighbour degrees and was NOT symmetric.
 */
export const nnAttachmentProposal: AttachmentProposal = {
    sample: (rng, history, _nniOnly) => {
        const moves = enumerateNNIMoves(history.tree);
        if (moves.length === 0) return null;
        return moves[Math.floor(rng() * moves.length)];
    },
    logHRContribution: (history, h_prime) => {
        const fwd = enumerateNNIMoves(history.tree).length;
        const rev = enumerateNNIMoves(h_prime.tree).length;
        if (fwd !== rev) {
            throw new Error(
                `nnAttachmentProposal: NNI move-set size not invariant (${fwd} fwd vs ` +
                `${rev} rev) — the ratio-1 symmetry assumption is violated (non-binary ` +
                `topology?).`,
            );
        }
        return 0;
    },
};

/** The arbitrary-but-deterministic Mode-1 root: the max node id (matches
 *  `diagnostics.historySplits`).  Used only to populate the scorer context's `root`
 *  field; leaf classification is degree-based elsewhere, so this choice is cosmetic. */
function rootOfHistory(h: History): Node {
    let r = -Infinity;
    for (const v of GetTreeNodes(h.tree)) if (v > r) r = v;
    return r;
}

/** Graph distance (edge count) from `source` to every node, by BFS over `tree`.
 *  Exported so the neural-proposal featurizer (`ts/nn-features.ts`) can reuse the
 *  identical canonical graph-distance the reach-d attachment policy uses. */
export function bfsNodeDepths(tree: Tree, source: Node): Map<Node, number> {
    const depth = new Map<Node, number>([[source, 0]]);
    const queue: Node[] = [source];
    let head = 0;
    while (head < queue.length) {
        const u = queue[head++];
        const du = depth.get(u)!;
        for (const bk of tree) {
            const [a, b] = parseBranch(bk);
            const v = a === u ? b : (b === u ? a : null);
            if (v !== null && !depth.has(v)) {
                depth.set(v, du + 1);
                queue.push(v);
            }
        }
    }
    return depth;
}

/** Tunables for the distance-weighted attachment proposal (\secref{slidenode}).
 *  The pruned subtree `x` is re-grafted onto a target branch `e` of the reduced
 *  tree `T'` with probability ∝ `decay^(d-1)` for `d = dist(j, e) ≤ reach`, else
 *  0, where `d` is the graph distance from the sliding node `j` to `e`'s near
 *  endpoint.  `reach=∞, decay=1` reproduces the uniform proposal (every term in
 *  the reverse density cancels). */
export interface DistanceWeightConfig {
    /** Maximum graph distance of an eligible target branch.  `d=1` ≈ NNI-local
     *  (only the branches incident to `j`'s non-`x` neighbours); `d=∞` is the
     *  whole reduced tree. */
    reach: number;
    /** Geometric decay per extra edge of distance.  `decay=1` ⇒ uniform within
     *  reach; `decay<1` concentrates proposals near the current position. */
    decay: number;
}

/**
 * A {@link AttachmentProposal} that concentrates re-graft targets near the
 * sliding node — the SlideNode family's proposal (\secref{slidenode}).  It is
 * `\prunegraft`/`\prunegraftalign`'s attachment seam with a non-uniform target
 * density, so SlideNode / SlideNodeAlign are literally those moves under this
 * proposal (no duplicated prune/graft/align machinery).
 *
 * Reverse density (the term `\prunegraft`/`\prunegraftalign` omit because the
 * uniform proposal is symmetric).  Let `q(b) = w(b)/Z` with `w(b) = decay^(d-1)`
 * over candidates `b`.  The forward draw moves `x` from its source edge `e_h`
 * (`(i,k)` merged) to `e_{h'} = (l,n)`; the reverse moves it back.  The two
 * chosen-target weights are EQUAL — graph distance is symmetric, and
 * `dist_h(j, l) = dist_{h'}(m, i)` (the slid node `m` reuses `j`'s index) — and
 * the uniform node/neighbour factors cancel (SPR preserves the internal-node
 * count; `j` and `m` are both degree-3).  So the whole contribution collapses to
 * the normalizer ratio:
 *
 *     log q(reverse | h') − log q(forward | h) = log Z_fwd − log Z_rev,
 *
 * with `Z_fwd` summed around `(j, x)` in `h` and `Z_rev` around `(m=j, x)` in
 * `h'`.  These differ (the distance profile from `e_h` differs from that from
 * `e_{h'}`), so the term is genuinely non-zero — it is exactly the correction
 * that keeps the non-symmetric proposal detailed-balanced.
 */
export function distanceWeightedAttachmentProposal(
    cfg: DistanceWeightConfig,
): AttachmentProposal {
    const weight = (dist: number): number =>
        (dist >= 1 && dist <= cfg.reach) ? Util.pow(cfg.decay, dist - 1) : 0;

    /** Σ over candidate target branches of `weight(dist(node, near endpoint))` —
     *  the proposal normalizer around `(node, x)` in `tree`. */
    const normalizer = (
        tree: Tree, node: Node, x: Node, neighbours: Node[], nniOnly: boolean,
    ): Real => {
        const cands = enumerateAttachmentCandidates(tree, node, x, neighbours, nniOnly);
        const depths = bfsNodeDepths(tree, node);
        let Z = 0;
        for (const c of cands) Z += weight(depths.get(c.l)!);
        return Z;
    };

    return {
        sample(rng, history, nniOnly) {
            // j, x picked uniformly (identical to the uniform proposal — same two
            // rng draws), then the target ∝ distance weight (third draw).  CANONICAL
            // (sorted) node/neighbour order — a pure function of tree CONTENT, not Set/Map
            // insertion order, so a checkpoint/resume reconstruction selects the same j,x
            // (2026-07-14 resume bug).
            const internalNodes: Node[] = [];
            for (const n of GetTreeNodes(history.tree)) {
                if (degree(n, history.tree) >= 3) internalNodes.push(n);
            }
            internalNodes.sort((p, q) => p - q);
            if (internalNodes.length < 1) return null;
            const j = internalNodes[Math.floor(rng() * internalNodes.length)];
            const neighbours = neighboursOf(j, history.tree).sort((p, q) => p - q);
            if (neighbours.length < 3) return null;
            const x = neighbours[Math.floor(rng() * neighbours.length)];

            const cands = enumerateAttachmentCandidates(history.tree, j, x, neighbours, nniOnly);
            if (cands.length === 0) return null;
            const depths = bfsNodeDepths(history.tree, j);
            const weights = cands.map(c => weight(depths.get(c.l)!));
            const Z = weights.reduce((a, b) => a + b, 0);
            if (!(Z > 0)) return null;  // no candidate within reach

            // Cumulative ∝-weight pick; the loop never stops on a zero-weight
            // candidate (those are skipped) and always lands on a positive one.
            let u = rng() * Z;
            let idx = 0;
            while (idx < weights.length - 1 && u >= weights[idx]) {
                u -= weights[idx];
                idx++;
            }
            const chosen = cands[idx];
            return {
                j, x, i: chosen.i, k: chosen.k, l: chosen.l, n: chosen.n,
                targetBranch: chosen.targetBranch,
            };
        },
        logHRContribution(history, h_prime, attachment, nniOnly) {
            const { j, x } = attachment;
            // The slid node reuses j's index, so m = j; its (m,x) edge must exist
            // in h' (self-check that the reverse pendant is where we expect).
            const m = j;
            if (!h_prime.tree.has(makeBranchKey(m, x))) {
                throw new Error(
                    `distanceWeightedAttachmentProposal: reverse pendant edge (${m},${x}) absent in h_prime`,
                );
            }
            const Z_fwd = normalizer(history.tree, j, x, neighboursOf(j, history.tree), nniOnly);
            const Z_rev = normalizer(h_prime.tree, m, x, neighboursOf(m, h_prime.tree), nniOnly);
            // log q(reverse) − log q(forward) = log Z_fwd − log Z_rev (see the
            // factory docstring; the chosen-target weights and the uniform
            // node/neighbour factors all cancel).  Z_fwd > 0 (we sampled from it);
            // Z_rev > 0 (the reverse target (i,k) sits at the same distance and so
            // carries the same positive weight).  Guard the degenerate case.
            if (!(Z_fwd > 0) || !(Z_rev > 0)) return -Infinity;
            return Util.log(Z_fwd) - Util.log(Z_rev);
        },
    };
}

/** Tagged config selecting {@link likelihoodWeightedAttachmentProposal}. */
export interface LikelihoodWeightConfig {
    kind: 'likelihood';
    /** Inverse-temperature on the carried-homology log-likelihood score.  `1` =
     *  bali-phy-like (∝ likelihood); `<1` flattens toward uniform; `>1` sharpens. */
    beta: number;
}

/**
 * A {@link AttachmentProposal} that selects the regraft target EDGE proportional
 * to the likelihood of attaching there with the CURRENT homology carried — the
 * bali-phy SPR edge-selection mechanism (\cite{Redelings2005,Redelings2007};
 * `sample-topology-SPR.cc:set_attachment_probability`, default `sum_out_A=false`:
 * `Pr[edge] = heated_likelihood()` with `preserve_homology`).  For a prune `(j,x)`,
 * each candidate target edge `(l,n)` is scored by `s(l,n) = logTarget` of the
 * carried-homology regraft — our \prunegraft forward, which does NOT realign: it
 * carries the MSA columns and resamples only the indel ATTRIBUTION — and the edge is
 * drawn `∝ exp(β·s)`.  A final realignment DP at the chosen edge is the reattachMTM
 * move itself (the w_z weight); this proposal only supplies the topology selection,
 * exactly as bali-phy scores edges then runs one constrained DP at the winner.
 *
 * The score is DETERMINISTIC per candidate (a per-candidate seeded RNG + fixed
 * midpoint-offset / inherited-pendant lengths, both `> 0` so the negative-branch
 * edge case never arises), so the selection density used at `sample` time and the
 * normalizers recomputed in `logHRContribution` agree EXACTLY — which is all
 * detailed balance requires of the score (any deterministic score gives a DB-correct
 * proposal; the choice only affects how well mass concentrates).  Unlike the distance
 * proposal the chosen-edge weights do NOT cancel, so the Hastings term is the full
 * importance-selection ratio:
 *
 *     log q(rev|H') − log q(fwd|H)
 *       = [β·s_rev(i,k) − logΣ_c exp(β·s_rev(c))]   (reverse: prune x at m=j in H')
 *       − [β·s_fwd(l,n) − logΣ_c exp(β·s_fwd(c))].  (forward: prune (j,x) in H)
 *
 * Cost: ~|candidates| (≈ 2n−6 per prune) carried-homology re-scores per direction;
 * the column memo keeps each re-score cheap (only the locally-changed columns).
 */
// ---- shared likelihood-weighted selection core (Mode-1 attachment policy AND the
//      Mode-2 dated time-valid slide reuse these) ------------------------------------
/** Deterministic per-(prune,edge) carried-homology SUBSTITUTION score β·logSub.  The
 *  fixed per-candidate RNG makes the score identical at sample time and in the Hastings
 *  recomputation (required so the selection density and its normaliser agree). */
export async function scoreCarriedEdge(
    params: TKF92Params, beta: number, base: History,
    jj: Node, xx: Node, ci: Node, cl: Node, cn: Node, targetBranch: BranchKey,
): Promise<Real> {
    const s = await scoreCarriedEdgeSub(params, base, jj, xx, ci, cl, cn, targetBranch);
    return Number.isFinite(s) ? beta * s : -Infinity;
}

/** β-LESS carried-homology substitution score `s(l,n)` — the raw `logSub` that
 *  {@link scoreCarriedEdge} multiplies by β.  Factored out so the likelihood-weighted
 *  proposal's fallback path can feed the β-LESS `sSubst` into an additive-residual
 *  scorer's context (matching the batch path's β-less `scorer.scoreEdge`), keeping the
 *  residual injection symmetric across the two `scoreAll` code paths. */
export async function scoreCarriedEdgeSub(
    params: TKF92Params, base: History,
    jj: Node, xx: Node, ci: Node, cl: Node, cn: Node, targetBranch: BranchKey,
): Promise<Real> {
    const lLn = base.branchLength.get(targetBranch);
    const lJx = base.branchLength.get(makeBranchKey(jj, xx));
    if (lLn === undefined || lJx === undefined) return -Infinity;
    // Deterministic carried-homology substitution score (no rng — the proposal must
    // not contain one): m at the geometric midpoint of (cl,cn), x's matches carried
    // through the nearer endpoint (\secref{attachpolicy}).
    const logSub = await pruneGraftCarriedLogSub(ci, jj, xx, cl, cn, base, 0.5 * lLn, lJx, params);
    return Number.isFinite(logSub) ? logSub : -Infinity;
}
/** Cumulative ∝exp(logW) pick (consumes exactly one rng draw); −1 if the total weight
 *  is non-finite (no scorable candidate). */
export function pickProportionalLog(rng: RandomNumberGenerator, logW: Real[]): number {
    const Z = logSumExp(logW);
    if (!Number.isFinite(Z)) return -1;
    const target = Util.log(rng()) + Z;
    let acc = -Infinity;
    for (let t = 0; t < logW.length; t++) { acc = logSumExp([acc, logW[t]]); if (acc >= target) return t; }
    return logW.length - 1;
}
/** log q(idx) = logW[idx] − logSumExp(logW) for a ∝exp(logW) selection. */
export function selectionLogQ(logW: Real[], idx: number): Real {
    const Z = logSumExp(logW);
    return (Number.isFinite(logW[idx]) && Number.isFinite(Z)) ? logW[idx] - Z : -Infinity;
}

export function likelihoodWeightedAttachmentProposal(
    params: TKF92Params, beta: number,
    /** Extension I (`\secref{pluggableattach}`): term-supplied additive residuals `f_θ`.
     *  Each is added to EVERY candidate's selection logit INSIDE `scoreAll`, so it enters
     *  the forward `sample` normaliser AND the reverse `logHRContribution` normaliser
     *  identically — a deterministic residual affects mixing, not correctness.  Absent /
     *  empty ⇒ `withResidual` adds 0 ⇒ the proposal is bit-identical (the residual list is
     *  collected only from terms declaring `attachmentPolicy.candidateScorer`, i.e. none in
     *  production today).  The residual rides ONLY here, on the `β·logSub` base; it is inert
     *  under the default `attach:'uniform'` policy (that policy's Hastings ratio is 0). */
    candidateScorers: ((ctx: AttachScorerCtx) => Real)[] = [],
): AttachmentProposal {
    // Deterministic per-candidate carried-homology score s(l,n) = β · logLHPrime of
    // the \prunegraft (no-realign) regraft of x onto (l,n) in `base`.
    // The bali-phy edge score (carried-homology substitution likelihood): delegated to
    // the shared `scoreCarriedEdge` so the Mode-2 dated slide reuses the identical scorer.

    /** Assemble a candidate's selection logit from its β-LESS substitution score `s`:
     *  `β·s + Σ_scorers f_θ(ctx)`.  Called IDENTICALLY on the batch and fallback code
     *  paths (landmine 1: both paths must inject the residual, with β-less `sSubst` in the
     *  ctx on both) so a non-degree-3 endpoint that flips forward onto the batch path and
     *  reverse onto the fallback cannot introduce an fwd/rev asymmetry.  Empty scorer list
     *  ⇒ returns `β·s` exactly ⇒ bit-identical. */
    const withResidual = (
        s: Real, base: History, jj: Node, xx: Node, c: OrientedCandidate,
    ): Real => {
        const bs = Number.isFinite(s) ? beta * s : -Infinity;
        if (candidateScorers.length === 0 || !Number.isFinite(bs)) return bs;
        const ctx: AttachScorerCtx = {
            contracted: base.tree, root: rootOfHistory(base), j: jj, x: xx,
            edge: { l: c.l, n: c.n }, sSubst: s, history: base,
        };
        let acc = bs;
        for (const f of candidateScorers) acc += f(ctx);
        return Number.isFinite(acc) ? acc : -Infinity;
    };

    const scoreAll = async (base: History, jj: Node, xx: Node, cands: OrientedCandidate[]): Promise<Real[]> => {
        // Optimized batch path (#127): build the carried-CLV scorer once and amortise the
        // Felsenstein DP across all candidates (up-down directional CLV over the contracted
        // tree + pre-peeled X), bit-parity with the per-edge `scoreCarriedEdge`.  Falls back
        // to the per-edge scorer if the batch build fails structurally (e.g. j not degree-3).
        //
        // O3a-perf: the fast up-down carried-CLV `scoreEdge` runs on degenerate MIXTURE hosts too.
        // The old `historyIsAttachDegenerate` exact fallback worked around the O3A bug — the +I
        // invariant class's identity-matrix diagonal was falsy-zeroed (`|| -Infinity`) in the
        // log-space `computeFelsensteinMatrix` that `scoreEdge`'s pendant leg uses, so `scoreEdge`
        // diverged from the exact `scoreCarriedEdgeSub` by several nats on a degree-2 pass-through
        // node.  With that fixed (ts/felsenstein.ts `?? -Infinity`), `scoreEdge == exact` to the
        // log-vs-prob floor (~1e-12) on degenerate hosts across every model — single-class / +Γ /
        // +I+Γ / C-mixture / codon / protein (guard-audit P3) — exactly as on non-degenerate hosts,
        // so the degenerate carve-out is no longer needed and the engine (which never had the bug)
        // stays bit-identical.  The `catch` still routes structural failures (e.g. j not degree-3)
        // to the exact fallback below.
        try {
            const scorer = makeCarriedCLVScorer(base, jj, xx, params);
            return cands.map(c => withResidual(scorer.scoreEdge(c.l, c.n), base, jj, xx, c));
        } catch { /* structural (e.g. j not degree-3) ⇒ exact fallback below */ }
        // Fallback: `scoreCarriedEdgeSub` returns the β-LESS logSub (same quantity the
        // batch path's `scorer.scoreEdge` returns), so the residual sees a β-less ctx on
        // BOTH paths and `withResidual` applies β + residual uniformly.
        return Promise.all(cands.map(async c =>
            withResidual(await scoreCarriedEdgeSub(params, base, jj, xx, c.i, c.l, c.n, c.targetBranch), base, jj, xx, c)));
    };

    return {
        async sample(rng, history, nniOnly, sink) {
            // CANONICAL (sorted) node/neighbour order — content-derived, NOT Set/Map insertion
            // order — so a checkpoint/resume reconstruction selects the same j,x (2026-07-14).
            const internalNodes: Node[] = [];
            for (const v of GetTreeNodes(history.tree)) if (degree(v, history.tree) >= 3) internalNodes.push(v);
            internalNodes.sort((p, q) => p - q);
            if (internalNodes.length < 1) return null;
            const j = internalNodes[Math.floor(rng() * internalNodes.length)];
            const neighbours = neighboursOf(j, history.tree).sort((p, q) => p - q);
            if (neighbours.length < 3) return null;
            const x = neighbours[Math.floor(rng() * neighbours.length)];
            const cands = enumerateAttachmentCandidates(history.tree, j, x, neighbours, nniOnly);
            if (cands.length === 0) return null;
            const ls = await scoreAll(history, j, x, cands);
            // ∝-weight pick (one rng draw — third after j,x, so the rng budget matches
            // the uniform/distance policies and resume bit-replay is unchanged).
            const idx = pickProportionalLog(rng, ls);
            if (idx < 0) return null;   // no scorable candidate
            // 0D trajectory logging: fill the sink from the SAME (cands, ls, idx) — no
            // extra rng draw, so the fill is bit-neutral to the chain (the draw above is
            // the only consumer).  Absent sink ⇒ skipped.
            if (sink !== undefined) { sink.cands = cands; sink.logWs = ls; sink.chosenIdx = idx; }
            const c = cands[idx];
            return { j, x, i: c.i, k: c.k, l: c.l, n: c.n, targetBranch: c.targetBranch };
        },
        async logHRContribution(history, h_prime, attachment, nniOnly) {
            const { i, j, x, k, l, n } = attachment;
            const m = j;  // the slid node reuses j's index in h'
            // forward density q(fwd) over history's candidate set around (j,x).
            const fwdCands = enumerateAttachmentCandidates(history.tree, j, x, neighboursOf(j, history.tree), nniOnly);
            const fwdLs = await scoreAll(history, j, x, fwdCands);
            const lnKey = makeBranchKey(l, n);
            const fwdIdx = fwdCands.findIndex(c => c.targetBranch === lnKey);
            if (fwdIdx < 0) throw new Error(`likelihoodWeightedAttachmentProposal: forward target ${lnKey} absent from candidate set`);
            const logQfwd = selectionLogQ(fwdLs, fwdIdx);
            // reverse density q(rev) over h_prime's candidate set around (m,x); the
            // reverse target returning to `history` is the merged (i,k) edge.
            const revCands = enumerateAttachmentCandidates(h_prime.tree, m, x, neighboursOf(m, h_prime.tree), nniOnly);
            const revLs = await scoreAll(h_prime, m, x, revCands);
            const ikKey = makeBranchKey(i, k);
            const revIdx = revCands.findIndex(c => c.targetBranch === ikKey);
            if (revIdx < 0) throw new Error(`likelihoodWeightedAttachmentProposal: reverse target ${ikKey} absent from h_prime candidate set`);
            const logQrev = selectionLogQ(revLs, revIdx);
            if (!Number.isFinite(logQfwd) || !Number.isFinite(logQrev)) return -Infinity;
            return logQrev - logQfwd;
        },
    };
}
import { Real, Integer, RandomNumberGenerator, logSumExp, Util } from './mathutil';
import {
    AlignSubtree,
    PruneGraftAlign,
    pruneGraftAlignForward,
    pruneGraftForward,
    pruneGraftDeferredForward,
    sampleDeferredWinnerPendant,
    pruneGraftCarriedLogSub,
    PruneGraft,
    nearFarEndpoints,
    SampleSubtree,
    SamplePaths,
    logSplitAndAlignProb,
    makeTKFLogLikelihood,
    makeTKFLogLikelihoodComponents,
    computeLogIndel,
    TreeScaling,
    BranchSliding,
    makeTargetLogLikelihood,
    finalTargetToFactorOverrides,
    KNOWN_LIKELIHOOD_FACTORS,
} from './mcmc';
import type { AlignSubtreeBreakdown, PGAForwardBreakdown, TargetConfig, PluggableFinalTarget } from './mcmc';
import { makePeeledLogSub } from './felsenstein';
import { makeCarriedCLVScorer, type CarriedCLVScorer } from './carried-clv';
import { deferredReattachWeightFromSplit, batchedDeferredWeights, BatchForwardImpl, contentKeyedEdgePeel, type ContentKeyedEdgePeel, contentKeyedWholeTreePeel, type ContentKeyedWholeTreePeel } from './reattach-marginal';
import { gpuBatchDeferredForward } from './webgpu/dispatchers/batched-deferred-forward';
import {
    LogTargetTerm, ChainState, StateSlot, Operator,
    chainStateFromHistory, sumTermLogProbs, sumTermLogProbsTempered, applyHistoryProposedHooks,
    emptyExtraState, serializeExtra, deserializeExtra,
    validateCanonicalSlotOwnership, checkAllTermsValidHistory,
    collectLikelihoodFactorOverrides, validateLikelihoodOverrideOwnership, validateTreePriorOwnership,
    collectMoveWeightOverrides, validateMoveWeightOverrideOwnership,
    validateTermOpModeCompatibility, AttachFilterCtx, AttachScorerCtx,
} from './priors';
import { NoTracebackPathError } from './smide';
import { getForwardMemoryBudget, setForwardMemoryBudget } from './wasm/smide-wasm';
import { GpuPolicy, getGpuPolicyRaw, setGpuPolicy } from './gpu-policy';
import { resetTierUsage, getTierUsage, TierUsage } from './tier-usage';
import { withCallCount, forkRng, ForkedRng, checkpointMTRNG, mtStateToHex, mtStateFromHex, type CheckpointableRNG, type MTState } from './rng';
import { historyToCigarTree, cigarTreeToHistory } from './cigartree';
import { Alphabet } from './sequence';
// Type-only import — erased at compile time, so this runner carries NO static
// dependency on `fs` (checkpoint-store.ts is the `fs`-touching Node adapter).
// The concrete `fsCheckpointStore` is obtained via a guarded lazy `require`
// (see `fsCheckpointStoreLazy` below), keeping the module importable from a
// browser / Web-Worker bundle.
import type { CheckpointStore } from './checkpoint-store-memory';

/**
 * Node-only default checkpoint store, obtained via a guarded lazy `require`
 * (the same pattern as `ts/wasm/wasm-loader.ts`).  This runner never statically
 * imports `fs` or `ts/checkpoint-store.ts`, so its import closure stays free of
 * node builtins.  Reached only on Node, and only when a caller configured a
 * `snapshotPath` without supplying an explicit `checkpointStore`.
 */
function fsCheckpointStoreLazy(path: string): CheckpointStore {
    // eslint-disable-next-line @typescript-eslint/no-var-requires, @typescript-eslint/no-require-imports
    const { fsCheckpointStore } = require('./checkpoint-store') as typeof import('./checkpoint-store');
    return fsCheckpointStore(path);
}

/**
 * Self-contained snapshot of an MCMC chain at a single iteration.  Sufficient
 * to deterministically resume the chain via `resumeMCMC`.  Persisted as JSON;
 * the History is cigartree-encoded (node ids preserved for bit-exact resume).
 */
export interface MCMCSnapshot {
    /** Iteration index of the last completed loop iteration (resume picks up at
     *  `iter + 1`; for the on-error case this is the in-flight iteration). */
    iter: number;
    /** Full History as a cigartree-JSON object. */
    history: Record<string, unknown>;
    /** Cached log-target at `history`, to avoid recomputation on resume. */
    currentLogLikelihood: number;
    rngSeed: number;
    /** Number of `rng()` calls made up to (and including) `iter`. */
    rngCallCount: number;
    acceptanceCounts: Record<string, { accepted: number; proposed: number }>;
    errorCounts: Record<string, number>;
    burnInRecords: number;
    alphabet: Alphabet;
    /** True if captured because the iteration loop threw. */
    failedIter?: boolean;
    errorMessage?: string;
    errorStack?: string;
    timestampMs: number;
    /** F5.5 Stage 2 — serialized `ChainState.extra`.  Omitted (legacy
     *  shape) when no term has populated extra-state.  Round-trips via
     *  `serializeExtra` / `deserializeExtra` (slot-codec registry in
     *  `ts/priors.ts`). */
    extra?: Record<string, { kind: string; value: unknown }>;
    /** F4.6 — the EXACT MT19937 stream position at the snapshot (`mtStateToHex`),
     *  the bit-exact resume anchor (`resumeRngState`).  When present it takes
     *  precedence over the `rngSeed` + `rngCallCount` replay on resume; both agree,
     *  but the exact state avoids re-drawing `rngCallCount` values.  Omitted on the
     *  legacy replay-only path. */
    rngState?: string;
    /** F4.6 — per-move adaptation state at the snapshot (`serializeState` per op,
     *  keyed `${termName}.${op.name}`), fed back as `resumeMoveState` so any
     *  adapting move (step sizes, cursors, running stats) continues bit-for-bit
     *  across a resume.  Empty `{}` when no move adapts. */
    moveState?: Record<string, unknown>;
    /** F4.6 — an opaque run-identity fingerprint (the model+data+run options hash).
     *  `--resume` refuses a checkpoint whose stamp differs from the current run.
     *  Omitted when the run set no `MCMCConfig.manifestHash`. */
    manifestHash?: string;
    /** F4.6 — the run's total `numIterations` at snapshot time (informational;
     *  the CLI reports remaining iterations on resume). */
    numIterations?: number;
    /** F4.6 (#39) — the run's configured burn-in (`MCMCConfig.burnIn`, an ITERATION count) at
     *  snapshot time.  Burn-in is judged on the ABSOLUTE iteration index (`iter < burnIn`), so a
     *  resumed chain discards exactly the burn-in iterations still remaining (none once
     *  `iter ≥ burnIn`) — one seamless run.  Recorded so a host can refuse a resume under a
     *  different burn-in; absent on legacy snapshots (⇒ the resuming run's own burn-in). */
    burnIn?: number;
    /** F4.6 (#39) — the run's thinning stride at snapshot time (informational / consistency). */
    thinning?: number;
    /** F4.6 (#39) — the per-adaptive-op acceptance window accumulated since the last
     *  burn-in `adapt` call (keyed `${termName}.${op.name}`).  Restored via
     *  `MCMCConfig.resumeAdaptWindow` so a checkpoint taken MID-window (e.g. part-way through
     *  burn-in) feeds the next `adapt` the same rate an uninterrupted run would.  Omitted when
     *  no op adapts; absent on legacy snapshots (⇒ an empty window, the old behaviour). */
    adaptWindow?: Record<string, { accepted: number; proposed: number }>;
    /** F4.6 (#39) — HOST-owned per-thinned-record payloads (the runner never writes this).
     *  The CLI stamps its scalar trace rows (and, under `--auto-burn-in --samples`, the
     *  sample Stockholm records) here via a wrapping checkpoint store, so a `--resume`
     *  can rebuild the WHOLE combined trace (and recompute the auto-burn-in cut over it). */
    traceRecords?: CheckpointTraceRecord[];
    /** F4.6 (#39) — the ITERATION ORDER of the history's Map/Set fields at snapshot time
     *  ({@link historyKeyOrderOf}).  The cigartree round-trip rebuilds the same CONTENT in a
     *  different insertion order, and float sums over those containers (the likelihood, tree
     *  length) then differ in the last ulp from an uninterrupted run's; restoring the order
     *  ({@link applyHistoryKeyOrder}) makes the resumed chain float-identical.  Absent on legacy
     *  snapshots (⇒ the cigartree order, the old behaviour). */
    historyKeyOrder?: Record<string, Array<number | string>>;
}

/** The {@link History} Map/Set fields whose iteration order {@link historyKeyOrderOf} records. */
const HISTORY_ORDERED_FIELDS = ['pairwise', 'tree', 'branchLength', 'nodeName', 'seqs', 'seqLen'] as const;

/** F4.6 (#39) — record the iteration order of a history's Map/Set fields (keys only; JSON-safe). */
export function historyKeyOrderOf(h: History): Record<string, Array<number | string>> {
    const out: Record<string, Array<number | string>> = {};
    for (const f of HISTORY_ORDERED_FIELDS) {
        const c = (h as unknown as Record<string, unknown>)[f];
        if (c instanceof Map || c instanceof PairwiseAlignmentMap) out[f] = Array.from(c.keys()) as Array<number | string>;
        else if (c instanceof Set) out[f] = Array.from(c) as Array<number | string>;
    }
    return out;
}

/** F4.6 (#39) — rebuild a history's Map/Set fields in a recorded iteration order (content is
 *  unchanged: keys present in the order come first, in that order, then any others as found). */
export function applyHistoryKeyOrder(h: History, order: Record<string, Array<number | string>> | undefined): History {
    if (order === undefined) return h;
    const out = { ...h } as unknown as Record<string, unknown>;
    for (const f of HISTORY_ORDERED_FIELDS) {
        const keys = order[f];
        const c = out[f];
        if (keys === undefined) continue;
        if (c instanceof Map) {
            const m = new Map();
            for (const k of keys) if (c.has(k)) m.set(k, c.get(k));
            for (const [k, v] of c) if (!m.has(k)) m.set(k, v);
            out[f] = m;
        } else if (c instanceof PairwiseAlignmentMap) {
            // Stored canonically (lo < hi), so re-setting (lo, hi) keeps each value untransposed.
            const m = new PairwiseAlignmentMap();
            const byKey = new Map(c.entries());
            const put = (k: BranchKey) => { const [lo, hi] = parseBranch(k); m.set(lo, hi, byKey.get(k)!); };
            for (const k of keys) if (byKey.has(k as BranchKey)) put(k as BranchKey);
            for (const k of byKey.keys()) if (!m.has(...parseBranch(k))) put(k);
            out[f] = m;
        } else if (c instanceof Set) {
            const s = new Set();
            for (const k of keys) if (c.has(k)) s.add(k);
            for (const k of c) s.add(k);
            out[f] = s;
        }
    }
    return out as unknown as History;
}

/** F4.6 (#39) — one host-written thinned-sample record persisted in an {@link MCMCSnapshot}.
 *  `iter` is the 1-based iteration number the trace file prints (`loop iter + 1`). */
export interface CheckpointTraceRecord {
    iter: number;
    logL: number;
    /** `[tree_height, total_tree_length, alignment_length]` when a trace file was requested. */
    stats?: [number, number, number];
    /** The sample's Stockholm record (only under `--auto-burn-in --samples`). */
    sto?: string;
}

export type MoveType =
    | 'alignSubtree'
    | 'alignBranch'
    | 'alignNode'
    | 'alignBranchFull'
    | 'alignNodeFull'
    | 'pruneGraftAlign'
    | 'pruneGraft'
    | 'nniAlign'
    | 'nni'
    | 'treeScale'
    | 'branchSlide'
    | 'sliceBranch'
    | 'slideNode'
    | 'slideNodeAlign'
    | 'reattachMtm'
    /** BMTR (\secref{batchreattach}) — batched product-space multiple-try reattachment:
     *  the whole (target branch, split, pendant) product space of one prune as ONE MTM
     *  trial set ({@link batchReattachMTM}).  Mode-1 topology move (disabled in Mode-2). */
    | 'batchReattach'
    | 'timeValidSlideMtm'
    | 'timeValidSlide'
    /** DP-6 (#230) — TKF-DP topology co-sampling: symmetric NNI + decoupled realign through the
     *  born-only column-changing repair ({@link tryTkfdpTopology}).  TKF-DP-gated. */
    | 'tkfdpTopology'
    /** F5.5 Stage 2B — a term-provided Operator picked from `term.operators[]`.
     *  Per-operator detail is recorded in `MCMCResult.termOpAcceptanceCounts`
     *  (keyed by `${termName}.${opName}`); this lumped tag is what wall-clock
     *  + `perIterMoveType` use. */
    | 'termOperator';

/** #71 — one diminishing-adaptation step for the auto-adjusting move-mix
 *  weights.  Given the windowed ESJD (Σ of squared jumps in log-target) and
 *  proposal counts for each active built-in move, nudge each move's weight by
 *  `(meanESJD_m / mean-of-means)^gain`, clamped per step to `[clampLo, clampHi]`,
 *  then apply an ergodicity floor (`floorFrac` of the equal share) and
 *  renormalise so the active set sums back to `activeTotal`.  Moves not proposed
 *  this window keep their weight (no information); a dead window (zero total
 *  ESJD, e.g. all-rejected) is a no-op.  Mutates `cur` in place.
 *
 *  Validity (Roberts & Rosenthal 2007): the caller supplies a `gain` that decays
 *  with the adaptation count, so the per-step perturbation → 0 (diminishing
 *  adaptation) while the update is bounded and continuous in the chain history —
 *  hence the adapted chain stays ergodic with the correct stationary law without
 *  any freeze.  The floor keeps every active move's selection probability
 *  bounded below (containment), and the constant `activeTotal` keeps the
 *  built-in/term-operator balance fixed.
 *
 *  @returns true iff at least one weight was changed (the step actually adapted).
 */
/** #71-mixed: combine per-move ALIGNMENT-ESJD (the windowed log-target jump², the
 *  alignment-dominated signal the base adapter uses) and TOPOLOGY-ESJD (windowed
 *  RF jump²) into one per-move utility that pushes whichever quantity is LAGGING —
 *  so topology movers (low log-target ESJD, but the only thing that samples trees)
 *  are no longer starved.
 *
 *  Per move, `u_m = aˆ_m / alignESS + tˆ_m / topoESS`, where `aˆ_m`/`tˆ_m` are the
 *  move's SHARE of the run's CUMULATIVE total alignment / topology jumping (each
 *  normalised to its own total, so the differing units — log-target jump² vs
 *  RF² — cancel), and the `1/ESS` factor is the BOTTLENECK weight measured over a
 *  RECENT window.  This separation is deliberate: WHICH moves are productive is a
 *  slow, stable quantity (cumulative shares — and a topology mover's RF² is so
 *  sparse, ~0-or-1 accept per window, that a per-window share collapses it to the
 *  floor on every quiet window), while HOW MUCH each group is lagging is a fast,
 *  responsive quantity (windowed ESS).  The `1/ESS` factor is the BOTTLENECK
 *  weight: the group currently mixing slowest (lowest effective sample size) gets
 *  the larger multiplier, so effort flows to the bottleneck even when its per-move
 *  jumps are unproductive (rare topology accepts).  Share-only (`alignESS =
 *  topoESS = 1`) would be dominated by the single highest-ESJD alignment move; the
 *  `1/ESS` tilt is what lets a slow-but-important topology mover out-score it.
 *
 *  FROZEN-robust both ways: a frozen quantity has total jumping ≈ 0 (shares → 0)
 *  AND — pass `topoESS = +Infinity` for a single-topology window — a `1/∞ = 0`
 *  multiplier, so no weight is wasted where nothing moves (a strong-mode topology
 *  OR an ungapped alignment), with no special case.  Returned as a synthetic
 *  `esjd_m = u_m · prop_m` so the existing {@link reweightMovesByESJD} (which
 *  divides by `prop`) reconstructs `mean_m = u_m` — reusing its validated
 *  diminishing-adaptation step verbatim. */
export function mixedAdaptScores(
    active: MoveType[],
    alignEsjd: Map<MoveType, number>,
    topoEsjd: Map<MoveType, number>,
    prop: Map<MoveType, number>,
    alignESS = 1,
    topoESS = 1,
): Map<MoveType, number> {
    let sumA = 0, sumT = 0;
    for (const m of active) { sumA += alignEsjd.get(m) ?? 0; sumT += topoEsjd.get(m) ?? 0; }
    const invA = 1 / Math.max(alignESS, 1), invT = 1 / Math.max(topoESS, 1);
    const out = new Map<MoveType, number>();
    for (const m of active) {
        const aShare = sumA > 0 ? (alignEsjd.get(m) ?? 0) / sumA : 0;
        const tShare = sumT > 0 ? (topoEsjd.get(m) ?? 0) / sumT : 0;
        out.set(m, (aShare * invA + tShare * invT) * (prop.get(m) ?? 0));  // ÷prop in reweight ⇒ mean = u_m
    }
    return out;
}

export function reweightMovesByESJD(
    active: MoveType[],
    cur: Map<MoveType, number>,
    esjd: Map<MoveType, number>,
    prop: Map<MoveType, number>,
    activeTotal: number,
    gain: number,
    floorFrac = 0.1,
    clampLo = 0.7,
    clampHi = 1.4,
): boolean {
    if (active.length === 0 || !(activeTotal > 0)) return false;
    let totalEsjd = 0;
    for (const m of active) totalEsjd += esjd.get(m) ?? 0;
    if (!(totalEsjd > 0)) return false;
    // Mean ESJD per active move that was actually proposed this window.
    const means = new Map<MoveType, number>();
    let meanSum = 0, meanCount = 0;
    for (const m of active) {
        const p = prop.get(m) ?? 0;
        if (p > 0) {
            const mean = (esjd.get(m) ?? 0) / p;
            means.set(m, mean);
            meanSum += mean; meanCount++;
        }
    }
    const meanOfMeans = meanCount > 0 ? meanSum / meanCount : 0;
    if (!(meanOfMeans > 0)) return false;
    for (const m of active) {
        const mean = means.get(m);
        if (mean === undefined) continue;           // not proposed → keep weight
        const ratio = mean / meanOfMeans;           // >1 ⇒ out-jumps average ⇒ grow
        let factor = Util.exp(gain * Util.log(Math.max(ratio, 1e-12)));
        factor = Math.min(clampHi, Math.max(clampLo, factor));
        cur.set(m, (cur.get(m) ?? 0) * factor);
    }
    // Apply the ergodicity floor in a way that SURVIVES renormalisation: reserve
    // `nActive · floor` mass for the floors up front, then distribute the
    // remaining `activeTotal · (1−floorFrac)` proportionally to the factor-
    // adjusted weights.  (Flooring then rescaling to the total would let the
    // rescale push a just-floored weight back below the floor — the bug a naive
    // max(floor, w)·scale ordering hides.)  Guarantees w_m ≥ floor AND
    // Σ w_m = activeTotal exactly for any floorFrac ∈ [0,1).
    const floor = floorFrac * activeTotal / active.length;
    const reserve = activeTotal - active.length * floor;   // = activeTotal·(1−floorFrac) ≥ 0
    let adjSum = 0; for (const m of active) adjSum += cur.get(m)!;
    for (const m of active) {
        const share = adjSum > 0 ? cur.get(m)! / adjSum : 1 / active.length;
        cur.set(m, floor + reserve * share);
    }
    return true;
}

/** Snapshot of in-progress mixing state, handed to `MCMCConfig.onDiagnostic`
 *  on the ESS-check cadence (hands-free mode). */
export interface MCMCDiagnosticSnapshot {
    /** Iterations elapsed. */
    iter: Integer;
    /** Recorded (thinned, post-fixed-burn-in) samples so far. */
    samples: Integer;
    /** Samples remaining after the live auto-burn-in cut. */
    postBurnIn: Integer;
    /** Live auto-burn-in cut (records discarded as not-yet-stationary). */
    burnIn: Integer;
    /** Lugsail ESS of the post-burn-in log-likelihood trace. */
    essLL: number;
    /** Alignment-trace ESS of the post-burn-in sampled histories (NaN if not
     *  computed — only evaluated when `essMetric === 'alignment'` or onDiagnostic). */
    essAlignment: number;
    /** Topology-trace (RF-distance) ESS of the post-burn-in sampled histories
     *  (NaN if not computed — only when `essMetric === 'topology'` or onDiagnostic). */
    essTopology: number;
    /** Which ESS the `targetESS` stop is tracking this run. */
    essMetric: 'logL' | 'alignment' | 'topology' | 'mixed';
    /** Vats-Knudson R-hat of the post-burn-in log-likelihood trace. */
    rHatLL: number;
}

export interface MCMCConfig {
    /** RNG seed. */
    seed: number;
    /** Number of MCMC iterations. */
    numIterations: Integer;
    /** Fixed-topology mode (e.g. MixDom v1): the tree branch set must not change.
     *  Builtin topology moves are disabled by the caller (CLI); this flag lets the
     *  chain-start term-op compatibility gate (`validateTermOpModeCompatibility`)
     *  also reject a TERM operator that declares a `'topology'` effectClass —
     *  closing the term-op blind spot for the fixed-topology axis (symmetric to
     *  Mode-2).  Default (undefined) ⇒ false ⇒ no extra restriction. */
    fixedTopology?: boolean;
    /** Per-move-type proposal weights.  AS / PGA / PG / NNIAlign /
     *  NNI / TS / BS all implemented. */
    moveWeights: {
        alignSubtree: number;
        /** Single-branch alignment Gibbs resample (Holmes-Bruno 2001): pick a
         *  uniform random branch and resample its pairwise alignment via the
         *  AlignSubtree kernel.  Unlike `alignSubtree` (random SampleSubtree,
         *  which discards single-branch neighbourhoods via a leaves>=2 guard),
         *  this ALWAYS fires the single-branch move.  Default 0. */
        alignBranch?: number;
        /** Three-branch around-a-node alignment resample (Redelings-Suchard /
         *  BAli-Phy sample_node): pick a uniform random degree-3 internal node
         *  and jointly resample its three incident pairwise alignments via the
         *  AlignSubtree kernel.  Default 0. */
        alignNode?: number;
        /** Like `alignBranch` but ALWAYS uses the full (unbanded) envelope,
         *  regardless of the config's `bandWidth`.  The single-branch move is
         *  Gibbs, so at full envelope it accepts ~100% (vs banded, where the
         *  band breaks reversibility and costs acceptance) and resamples the
         *  WHOLE alignment, not just a ±band excursion — perfect mixing per
         *  move at O(L^2) cost.  Default 0. */
        alignBranchFull?: number;
        /** Like `alignNode` but ALWAYS full (unbanded) envelope.  Default 0. */
        alignNodeFull?: number;
        pruneGraftAlign: number;
        pruneGraft: number;
        /** NNI with realignment — PGA restricted to i=l.  Default 0. */
        nniAlign?: number;
        /** NNI without realignment — PG restricted to i=l.  Default 0. */
        nni?: number;
        /** DP-6 (#230) TKF-DP topology co-sampling — symmetric NNI + decoupled realign through the
         *  born-only column-changing repair ({@link tryTkfdpTopology}).  Requires a repair term
         *  (`--sample-tkfdp`); off (0) by default. */
        tkfdpTopology?: number;
        /** Tree-scaling.  Default 0. */
        treeScale?: number;
        /** Branch-sliding.  Default 0. */
        branchSlide?: number;
        /** SliceBranch (\secref{slicesample}) — Gibbs slice-sample one branch
         *  length in log-space.  Default 0. */
        sliceBranch?: number;
        /** SlideNode (\secref{slidenode}) — PruneGraft under a distance-weighted
         *  attachment proposal (local, fixed-MSA, single MH).  Default 0. */
        slideNode?: number;
        /** SlideNodeAlign — PruneGraftAlign under the distance-weighted proposal
         *  (local realign, single MH).  Default 0. */
        slideNodeAlign?: number;
        /** reattachMtm (\secref{spraPendantMTM}, #103) — single-target SPRA that
         *  RESAMPLES the pendant length ℓ_mx via a K-try LLW MTM over (offset,
         *  pendant) pairs (vs the baseline's inherited ℓ_jx).  The diagnostic lever
         *  for the topology freeze on divergent protein.  Default 0. */
        reattachMtm?: number;
        /** batchReattach (BMTR, \secref{batchreattach}) — batched product-space
         *  multiple-try reattachment: draw/enumerate N reattachment configurations
         *  spanning the whole candidate-branch set of one prune, evaluate all N
         *  realign-marginal weights, select ∝ W, accept min(1, ΣW/ΣW̃).  The
         *  generalisation of reattachMtm along the branch axis.  Mode-1 topology move
         *  (disabled in Mode-2 v1).  Default 0.  Tunables: `bmtrCandidates` (N),
         *  `bmtrExternal` (g), `bmtrRealign`, `bmtrReach`, `bmtrBeta`. */
        batchReattach?: number;
        /** timeValidSlideMtm (\secref{timevalidspr}, #111) — the Mode-2 time-valid
         *  subtree-slide, MULTIPLE-TRY: gibbsSPR-in-Mode-2 over the time-valid
         *  attachment edges, exploiting the relaxed-clock reattachment freedom (free
         *  merged edge + split + age) by selecting (age, rates) ∝ realign-marginal
         *  weight.  Requires Mode 2 + a `uclnClockTerm` in `priorTerms` (the
         *  created-rate marginal).  Default 0. */
        timeValidSlideMtm?: number;
        /** timeValidSlide (\secref{timevalidspr}) — the SINGLE-TRY Mode-2 time-valid
         *  subtree-slide: ONE realignment DP at one drawn time-valid edge, single-MH
         *  accept (the bali-phy-shaped move; ~1–2 DPs/move vs the MTM's ~2|B_valid|).
         *  Pairs with the cheap time/rate slice moves that optimise lengths given the
         *  alignment.  Requires Mode 2 + a `uclnClockTerm`.  Default 0. */
        timeValidSlide?: number;
    };
    /** Class×move product-weight model (`doc/archive/proposals/sampler-intent-redesign.md` §2):
     *  the per-move EFFECTIVE selection weight is `w_i = C_{class(i)} · m_i`, where `m_i` is the
     *  {@link moveWeights} entry (the within-class mix) and `C_class` is the class's SHARE OF EFFORT
     *  set here — the user's cross-class lever ('alignment' / 'topology' / 'branchLength' / 'param' / …,
     *  the {@link MoveClass}/`EffectClass` taxonomy; a move's class is `moveRegistry[name].class`, its
     *  primary effect).  A class absent from this map (or the whole field omitted) ⇒ `C_class = 1`, so
     *  the default `w_i = 1 · m_i = m_i` EXACTLY (bit-identical to a chain that never set it).  When
     *  `adaptMoveWeights` is on, adaptation retunes the `m_i` and renormalises them WITHIN each class, so
     *  it can never disturb the `C_class` balance the user set here. */
    classWeights?: Partial<Record<MoveClass, number>>;
    /** SlideNode-family tunables (\secref{slidenode}).  `slideReach` is the
     *  graph-distance cap of the local attachment set; `slideDecay` the geometric
     *  weight per extra edge (1 = uniform within reach) for the single-MH
     *  variants; `sliceWidth`/`sliceSteps` are the slice hyperparameters for
     *  SliceBranch. */
    slideReach?: number;
    slideDecay?: number;
    sliceWidth?: number;
    sliceSteps?: number;
    /** reattachMtm (\secref{prunegraftalign}) tunables: `pendantTries` is K, the number of
     *  (offset, pendant) MTM trials; `pendantSigma` is the log-space step of the logNormal
     *  MULTIPLIER pendant proposal `ℓ_mx = ℓ_jx·exp(σ·N(0,1))` (see {@link PendantPolicy}).  σ is
     *  DATA-INDEPENDENT and the proposal is DB-correct per direction, so — unlike the old
     *  `pendantRate` run constant derived from the initial branch lengths — it does NOT drift on a
     *  checkpoint/resume.  Default {@link DEFAULT_PENDANT_SIGMA}. */
    pendantTries?: number;
    pendantSigma?: number;
    /** reattachMtm realign toggle: `true` (default) ⇒ \pgamtm (realigning, w_z weight);
     *  `false` ⇒ \pgmtm (non-realigning, carries the alignment through). */
    reattachRealign?: boolean;
    /** reattachMtm attachment-selection policy.  `'uniform'` (default) draws the
     *  target edge uniformly; `'likelihood'` draws it ∝ exp(β · carried-homology
     *  log-likelihood) — the bali-phy edge-selection mechanism
     *  ({@link likelihoodWeightedAttachmentProposal}).  `reattachAttachBeta`
     *  (default 1, = bali-phy-like) is the inverse-temperature. */
    reattachAttach?: 'uniform' | 'likelihood';
    reattachAttachBeta?: number;
    /** F2.10 Part 1 (\secref{minimalrealignenvelope}): when true, a realigning
     *  single-target Mode-1 reattachment (PGA / NNIA) downgrades to its non-realigning
     *  sibling (PG / NNI) whenever the sampled attachment's pendant homology is fully
     *  cross-topology-persistent — i.e. carrying the alignment through reproduces the
     *  same MSA, so a realign at that attachment does no new work.  DB-SAFE: PG/NNI are
     *  already DB-validated; the downgrade adds no new acceptance math, only skips a
     *  no-op realign.  DEFAULT-ON (2026-07-10): the CLI resolves `undefined` to ON at the
     *  {@link moveDescriptors} boundary; pass `false` (CLI `--no-realign-only-when-necessary`)
     *  to restore the old always-realign behaviour.  ({@link ReattachOpts.realignOnlyWhenNecessary}.) */
    realignOnlyWhenNecessary?: boolean;
    /** F2.10 Part 2 (\secref{minimalrealignenvelope}): when true, the single-target Mode-1
     *  PGA/NNIA realign uses the MINIMAL realign envelope (pin the cross-topology-persistent
     *  matches, re-sample only the disturbed span).  DB-critical, flux-DB-gated.  DEFAULT-ON
     *  (2026-07-10): resolved from `undefined` to ON at the {@link moveDescriptors} boundary;
     *  pass `false` (CLI `--no-minimal-realign-envelope`) to restore the whole-pendant realign.
     *  ({@link ReattachOpts.minimalRealignEnvelope}.) */
    minimalRealignEnvelope?: boolean;
    /** Discriminating-pin erosion depth N for the minimal envelope ({@link ReattachOpts.minimalEnvFlankErode}).
     *  Default 0 (un-eroded). */
    minimalEnvFlankErode?: number;
    /** BMTR (\secref{batchreattach}) tunables.  `bmtrCandidates` is N, the trial-set
     *  size (N ≥ |candidate branches| ⇒ EXHAUSTIVE — every branch tried once, g inert;
     *  N < |cands| ⇒ SUBSAMPLED ∝ g).  `bmtrExternal` is the external proposal g
     *  (`'carried'` = exp(β·s_sub), the default; `'uniform'` = g≡1).  `bmtrRealign`
     *  toggles \pgamtm (realign, default true) vs \pgmtm.  `bmtrReach` is the optional
     *  reach-d restriction of the candidate set (default ∞).  `bmtrBeta` is β for the
     *  carried surrogate (default 0.1, the validated sweet spot). */
    bmtrCandidates?: number;
    bmtrExternal?: 'carried' | 'uniform';
    bmtrRealign?: boolean;
    /** M3b (\secref{deferredpendant}): defer the pendant — score candidates by the pendant MARGINAL
     *  (getLogForward, batched in ONE dispatch) and sample the pendant for the winner only.  Requires
     *  `bmtrRealign`.  Off ⇒ the per-candidate sampled-pendant weight. */
    bmtrDeferPendant?: boolean;
    bmtrReach?: number;
    bmtrBeta?: number;
    /** EvolBrew 0D (neural-proposal groundwork): when true, reattach moves capture
     *  their forward attachment-selection trajectory (candidates + logits + chosen
     *  index) into {@link MoveOutcome.reattachTrace}, surfaced via `onProposal` for the
     *  trajectory logger.  Only the likelihood-weighted policy populates it; the sink is
     *  filled from already-computed logits (no extra rng).  Default (undefined/false) ⇒
     *  no trace, bit-identical.  (The CLI wires this from `--nn-log-trajectories`.) */
    logTrajectory?: boolean;
    /** #71 — auto-adjusting kernel (move-mix) weights.  When true, the
     *  built-in move weights are periodically re-tuned toward the moves
     *  that produce the largest expected squared jump in log-target
     *  (ESJD), via diminishing adaptation (Roberts & Rosenthal 2007): the
     *  per-step gain decays as `gain0/(1+0.1·k)` so the total perturbation
     *  is finite and the chain stays ergodic without a freeze.  Only moves
     *  that START with positive weight are adapted (a disabled move stays
     *  disabled), an ergodicity floor keeps every active move ≥10% of its
     *  equal share, and the active-builtin weight total (hence the overall
     *  proposal scale relative to any term-operators) is held constant.
     *  Default false ⇒ bit-identical to legacy chains.  The final weights
     *  are returned in `MCMCResult.finalMoveWeights`. */
    adaptMoveWeights?: boolean;
    /** #71-mixed — what `adaptMoveWeights` optimises.  `'esjd'` (default, legacy)
     *  re-weights toward the largest squared jump in LOG-TARGET, which is
     *  alignment-dominated and starves the topology movers.  `'mixed'` re-weights
     *  toward a SHARE-balanced combination of alignment-ESJD (log-target jump²) and
     *  topology-ESJD (RF jump²), giving each quantity equal say — the right
     *  objective when sampling TREES matters, and robust to either being frozen
     *  (a frozen quantity contributes 0, so weight isn't wasted where nothing
     *  moves).  See {@link mixedAdaptScores}. */
    moveWeightAdaptObjective?: 'esjd' | 'mixed';
    /** #71 — iterations between move-weight re-tunings.  Default 200. */
    moveWeightAdaptInterval?: Integer;
    /** #71 — initial diminishing-adaptation gain `gain0` for move-weight
     *  re-tuning (the exponent on each move's relative ESJD before a per-
     *  step ±clamp).  Default 0.4. */
    moveWeightAdaptGain?: Real;
    /** #71 — seed for the move-weight adaptation counter (the `k` in the
     *  decaying gain `gain0/(1+0.1·k)`).  Default 0.  Used to carry the
     *  diminishing-adaptation schedule across a sequence of short runs that
     *  together form one logical chain — e.g. replica exchange's per-swap
     *  blocks (`replica-mcmc.ts`), where each block adapts once and passes
     *  `moveWeightAdaptCount0 = result.moveWeightAdaptCount` to the next so
     *  the gain keeps decaying instead of resetting every block. */
    moveWeightAdaptCount0?: Integer;
    /** Subtree-expansion probability for AlignSubtree's SampleSubtree. */
    subtreeExpansionProb: number;
    /** Band width for envelope (Infinity = full). */
    bandWidth: Integer;
    /** Log-scale bound for TreeScaling (A in LaTeX).  Default 0.5. */
    logScaleBound?: number;
    /** TKF92 model parameters. */
    params: TKF92Params;
    /** Optional list of prior terms (LogTargetTerms).  Their summed
     *  log-prob is added to the M-H acceptance ratio as
     *  `priorLogProb(proposed) - priorLogProb(current)`. */
    priorTerms?: LogTargetTerm[];
    /** #145B Stage 4: a pluggable FINAL-TARGET likelihood.  The chain PROPOSES
     *  under base TKF92 but ACCEPTS under this target (every move's H-R carries
     *  the target-over-base correction).  Wired by converting it to a synthetic
     *  prior term carrying the F5.5 likelihood-factor overrides, so it flows
     *  through the same plumbing as `priorTerms`.  Single-chain only —
     *  `runReplicaMCMC` throws if an override is active (its swap criterion is
     *  base-TKF only). */
    finalTarget?: PluggableFinalTarget;
    /** Roadmap F4.4 — stepping-stone β-power, applied as the **substitution** temperature.
     *
     *  The chain targets `π_β ∝ p_sub(D|θ)^β · p_indel · p(θ)` — β scales the SUBSTITUTION
     *  likelihood ONLY, and does so for EVERY move:
     *
     *      logTarget_β(h) = β·logSub(h) + logIndel(h) + logTrait(h) + Σ_t term[t].logProb(state)
     *
     *  ⛔⛔ IT IS NOT A MULTIPLIER ON THE TOTAL LIKELIHOOD, and the difference is not cosmetic.
     *  Until 2026-12-16 it was exactly that, applied at the single `evalLL` site — which tempered
     *  the INDEL model (the design says tempering is substitution-only) and reached only
     *  `treeScale` / `branchSlide` / the term-op arm, because every alignment and topology kernel
     *  builds its own target from `iterParams`.  A rung at β<1 therefore mixed kernels reversible
     *  w.r.t. DIFFERENT laws and had no single stationary distribution.
     *
     *  ⇒ β is now injected ONCE, as `temperatureSub = 1/β` on the chain's base params, so the
     *  EXISTING per-component axis (`ts/mcmc.ts` `invT_sub · logSub`) carries it.  Both properties
     *  then hold by construction rather than by discipline: substitution-only, and universal.
     *  This is the same mechanism `runReplicaMCMC` already drives per rung.
     *
     *  `β = 1` (default) is the untempered posterior and is BYTE-IDENTICAL to leaving this unset
     *  (`T_sub = 1` takes the identity fast path; no multiply is performed).
     *
     *  `β = 0` is the INDEL PRIOR `p_indel · p(θ)` — not the bare prior.  That is deliberate and
     *  load-bearing: `p_indel` is a normalised generative law, so `∫ p_indel·p(θ) = 1` and the
     *  stepping-stone identity `∏ r_k = p(D)` survives.  It is also a far better reference than
     *  the retired β=0, which dropped the indel model too and left alignments random-walking
     *  under no model at all.
     *
     *  ⚠ `logLikelihoods` / `logLikelihoodThinned` record `β·logSub + logIndel + logTrait`, so
     *  they CANNOT be divided by β to recover a component.  A consumer that wants `logSub` — the
     *  statistic the stepping-stone estimator needs — must evaluate
     *  `makeTKFLogLikelihoodComponents(params)(h).logSub`, which forces all temperature axes to 1.
     *  `runSteppingStone` does exactly that, for every rung, by one route.
     *
     *  Setting this AND an explicit `temperatureSub`/`temperatureIndel` is rejected: β now writes
     *  that axis, so the two would silently compose. */
    betaPower?: Real;
    /** Hard cap on internal sequence lengths, expressed as a multiplier of
     *  max-leaf-length.  Default 2.  Mathematically this IS a prior: it places
     *  zero probability mass on histories with `max_internal L > ratio ·
     *  max_leaf L` and renormalises everything else.  Operationally enforced
     *  as a post-acceptance reversion; the simulator must respect the same
     *  cap for the chain target and the truth distribution to coincide.  Any
     *  accepted proposal violating this cap is silently reverted and counted
     *  in `result.lengthCapRejections`. */
    maxInternalSeqLenRatio?: number;
    /** Hard absolute cap on every node's sequence length (applies to
     *  leaves too — useful for paranoid safety nets).  Default Infinity.
     *  Same prior-style semantics as `maxInternalSeqLenRatio`. */
    maxSeqLength?: number;
    /** Hard cap on every individual branch length.  Same prior-style semantics
     *  as `maxInternalSeqLenRatio`: places zero mass on histories with any
     *  branch length > this value; operationally enforced as a post-
     *  acceptance reversion.  Default Infinity (no cap, uniform improper
     *  on positive reals — which lets TreeScaling drift the chain into
     *  numerically pathological branch-length regimes at high T_sub, where
     *  triad-HMM transition matrices underflow and the proposal-density
     *  arithmetic degenerates).  The simulator must respect the same cap
     *  for the chain target and the truth distribution to coincide. */
    maxBranchLength?: number;
    /** Cooperative-cancellation predicate, checked once per iteration.  When it returns true the chain
     *  breaks and `runMCMC` RETURNS NORMALLY (partial result, `stoppedReason: 'cancelled'`) — so a Web
     *  Worker's Stop can halt yet still hand back the retained trace.  Undefined ⇒ no-op (node-identical). */
    shouldStop?: () => boolean;
    /** Cooperative scheduler yield, awaited once per iteration (right before the {@link shouldStop} check).
     *  A Web Worker sets this to a macrotask yield (e.g. a MessageChannel round-trip) so a Stop message
     *  posted from the main thread is actually DELIVERED to the worker mid-run: an all-microtask async loop
     *  (every move `await`s only WASM / resolved Promises) never drains the task queue, so WITHOUT this hook
     *  `shouldStop` keeps reading a stale flag until the whole epoch finishes.  The hook may throttle
     *  internally (yield to the event loop only every K calls); it consumes no RNG and mutates no chain
     *  state, so it is DB-neutral.  Undefined ⇒ never awaited ⇒ node byte-identical (zero overhead). */
    cooperativeYield?: () => Promise<void> | void;
    /** #174: cap the SMIDE Forward working memory (envelope-cell count).  Finite
     *  ⇒ the alignment-proposal kernels sample/score via O(SMIDE·min(Lx,Ly))
     *  linear-space strips instead of the full Lx·Ly matrix (same proposal
     *  distribution, ~2× compute, far less memory).  Default Infinity preserves
     *  the WGSL>WASM>TS full-matrix path. */
    forwardMemoryBudget?: number;
    /** Program-wide GPU policy for this run (`'neither' | 'felsenstein' | 'both'`
     *  — see `ts/gpu-policy.ts`).  `'neither'` = all CPU; `'felsenstein'` =
     *  Felsenstein + triad-gap on GPU, Forward on CPU; `'both'` = + Forward (still
     *  length-thresholded).  Use `'felsenstein'`/`'neither'` for many-chains-in-
     *  parallel workloads (SBC swarms): the GPU can't be shared across the swarm,
     *  so CPU parallelism wins for the Forward.  Run-scoped: restored in a
     *  `finally`.  When omitted, the ambient policy is left unchanged. */
    gpuPolicy?: GpuPolicy;
    /** Optional envelope-coordinates proposer for AlignSubtree (#154).
     *  When set, `logEnvCoordsProposalProb` MUST also be set. */
    proposeEnvCoords?: (rng: RandomNumberGenerator, msa: MSA, nodeset: Set<Node>) => EnvelopeCoordinates;
    /** Companion to `proposeEnvCoords`: log proposal density. */
    logEnvCoordsProposalProb?: (msa: MSA, nodeset: Set<Node>, envCoords: EnvelopeCoordinates) => Real;
    /** Alphabet used for cigartree-encoded snapshots.  Required when
     *  `snapshotPath` or `errorSnapshotPath` is set. */
    alphabet?: Alphabet;
    /** Periodic snapshot (#150).  When set, writes a full chain-state
     *  JSON to `snapshotPath` every `snapshotInterval` iterations. */
    snapshotPath?: string;
    snapshotInterval?: number;
    /** F4.6 — an opaque run-identity fingerprint stamped into every periodic snapshot
     *  (`MCMCSnapshot.manifestHash`).  On `--resume`, the CLI compares the checkpoint's
     *  stamp against the current run's and refuses a mismatched manifest.  The kernel only
     *  echoes it into the snapshot; the CLI computes it (a hash over the model+data+run
     *  options).  Undefined ⇒ no stamp (legacy snapshots + the ledger epoch path). */
    manifestHash?: string;
    /** Pluggable checkpoint sink (web-readiness §2-D/§3).  When supplied, the
     *  periodic + error snapshots go through this store instead of the `fs`
     *  default — the seam that lets the runner checkpoint in a browser / Web
     *  Worker (inject `memoryCheckpointStore()` or a custom store).  When
     *  ABSENT and a `snapshotPath` is set, the runner falls back to the Node
     *  `fsCheckpointStore(snapshotPath)` (byte-identical to the pre-refactor
     *  `fs` write/read).  See `ts/checkpoint-store.ts`. */
    checkpointStore?: CheckpointStore;
    /** On-error snapshot.  When set, the runner catches any exception
     *  in the iteration loop, writes the snapshot of the last completed
     *  iter to this path with `failedIter: true`, and rethrows. */
    errorSnapshotPath?: string;
    /** Iteration index to start from on resume.  Defaults to 0 (fresh
     *  start).  Not normally set by callers — populated by
     *  `resumeMCMC`. */
    resumeIter?: Integer;
    /** RNG call count to advance past on resume.  Defaults to 0. */
    resumeRngCallCount?: Integer;
    /** Exact MT19937 state to resume the RNG from (the ledger's bit-exact "run N more"
     *  path — the previous epoch's `seedOut`).  When set it takes PRECEDENCE over
     *  `resumeRngCallCount`: the RNG is restored to this exact stream position rather than
     *  fast-forwarded by a draw count.  Undefined ⇒ the legacy seed / callCount path
     *  (bit-identical to before).  See `ts/ledger/epoch.ts`. */
    resumeRngState?: MTState;
    /** Per-move adaptation state to restore on resume — the kernel-side analogue of `resumeExtra` (which
     *  restores the target-side `extra`).  A `Record<opKey, blob>` keyed by `${termName}.${op.name}`, where
     *  each blob is that operator's own `serializeState()` value (step sizes, round-robin cursors, running
     *  sufficient stats).  Without it, a resumed chain rebuilds every move at its DEFAULT adaptation, which is
     *  non-bit-identical for any chain that adapted; with it, adaptation continues bit-for-bit.  Undefined ⇒
     *  default adaptation (bit-identical to before the ledger wired this).  See `ts/ledger/epoch.ts`. */
    resumeMoveState?: Record<string, unknown>;
    /** F4.6 (#39) — the adaptive-op acceptance windows (`MCMCSnapshot.adaptWindow`) to restore on
     *  resume, keyed `${termName}.${op.name}`.  Undefined ⇒ empty windows (bit-identical to before). */
    resumeAdaptWindow?: Record<string, { accepted: number; proposed: number }>;
    /** F4.6 (#39) — the checkpoint's cached log-target (`MCMCSnapshot.currentLogLikelihood`), adopted
     *  on resume in place of the fresh evaluation when the two agree to rounding.  Undefined ⇒ the
     *  fresh evaluation (bit-identical to before). */
    resumeLogLikelihood?: Real;
    /** F5.5 Stage 2 — `ChainState.extra` to restore on resume.  When set,
     *  skips the initial `term.sampleInitial` walk and adopts this map
     *  verbatim.  Populated by `resumeMCMC` from the snapshot.  Not
     *  intended for external callers. */
    resumeExtra?: Map<string, StateSlot>;
    /** Sample every `thinning` iterations into `result.sampledHistories`
     *  (and the per-thinned-record arrays `logLikelihoodThinned`,
     *  `logPriorThinned`).  Default 1 (no thinning). */
    thinning?: Integer;
    /** Number of initial iterations to discard from the thinned trace.
     *  Acceptance counts are still tallied across the full chain.
     *  Default 0. */
    burnIn?: Integer;
    /** When true, records `result.perIterMoveType` and
     *  `result.perIterAccepted`.  Default false (saves memory on long
     *  chains). */
    recordPerIter?: boolean;
    /** When true, records each accepted/rejected proposal's resulting
     *  History into `result.sampledHistories` at thinning intervals.
     *  Default true. */
    recordSampledHistories?: boolean;
    /** When true, records each thinned post-burn-in sample's `ChainState.extra`
     *  (the sampled term / owned-state slots) into `result.sampledExtras`, PARALLEL to
     *  `result.sampledHistories`.  Off by default ⇒ `sampledExtras` stays undefined and the
     *  result path is byte-identical (pure additive storage — DB-neutral).  The stored value is
     *  the live `currentExtra` REFERENCE: term operators return fresh Maps + slot objects on each
     *  accepted move (they never mutate a slot's `.value` in place), so successive snapshots do
     *  NOT alias.  Consumed post-run by the trace-averaged OutputType→renderer plumbing
     *  (`ts/output-renderers.ts` / `ts/plugin-reports.ts`) to render per-site / per-node /
     *  trajectory reports from the whole trace rather than the final state. */
    recordSampledExtras?: boolean;
    /** Progress callback, called every `progressInterval` iterations. */
    progressInterval?: Integer;
    onProgress?: (iter: Integer, accepted: number, total: number) => void;
    /** Per-iteration callback called AFTER accept/reject decision.
     *  Receives the current history (= accepted h_prime, or unchanged
     *  if rejected), iter index, move type, and the accept flag. */
    onSample?: (h: History, iter: Integer, moveType: MoveType, accepted: boolean) => void;
    /** Per-iteration callback called AFTER accept/reject, like {@link onSample}
     *  but also passing the current `ChainState.extra` (the accepted-or-held
     *  extra-state map).  The only way to observe sampled extra-state — Mode-2
     *  node times / clock rates, sampled substitution parameters, etc. — from a
     *  running chain; existing chains that don't set it pay nothing. */
    onSampleState?: (h: History, extra: Map<string, StateSlot>, iter: Integer, moveType: MoveType, accepted: boolean) => void;
    /** Called once per RECORDED thinned sample (every `thinning` iterations,
     *  after `burnIn`), with the current history, its log-likelihood and
     *  log-prior, and the 0-based iteration index.  This is the live hook a
     *  CLI/harness uses to stream a trace to disk incrementally (the result
     *  arrays are otherwise only available once `runMCMC` returns).  Unset ⇒
     *  no cost. */
    onThinnedSample?: (h: History, logLikelihood: Real, logPrior: Real, iter: Integer, extra: Map<string, StateSlot>) => void;
    /** Per-iteration callback called AFTER each proposal is drawn,
     *  before any post-kernel bookkeeping.  Receives the pre-move
     *  history, the proposed history, and the move outcome. */
    onProposal?: (
        h_pre: History, h_proposed: History | undefined,
        iter: Integer, moveType: MoveType, accepted: boolean,
        breakdown?: unknown, rngCallCountBefore?: number,
        /** The move's full M-H log-acceptance ratio for THIS iteration (1:1 per
         *  proposal).  `undefined` when the kernel structurally rejected before
         *  computing one (no valid proposal).  Prefer this over indexing
         *  `result.logHRs`, which is COMPACTED (pushed only when defined) and so
         *  misaligns by iteration. */
        logHR?: number,
        /** EvolBrew 0D: the reattach move's forward attachment-selection trajectory
         *  (candidates + logits + chosen index), when captured under `config.logTrajectory`.
         *  `undefined` for non-reattach moves, for the uniform/distance/nn/dated policies,
         *  and whenever the flag is off (the common case) — so widening this callback is
         *  bit-neutral for every existing consumer. */
        reattachTrace?: ReattachTrace,
    ) => void;
    /** Per-iteration callback called BEFORE the move kernel runs (sync-API
     *  parity).  Receives the iter index, the chosen move type, and the current
     *  history.  May throw to abort the chain (the error-snapshot path). */
    onIterStart?: (iter: Integer, moveType: MoveType, current: History) => void;
    /** Hands-free mode: ESS-targeted auto-stop.  When set, the runner computes
     *  a live auto-burn-in cut + lugsail ESS on the recorded log-likelihood
     *  trace every `essCheckIntervalSamples` samples and breaks the chain once
     *  ESS(logL) ≥ `targetESS`.  `numIterations` / a caller-supplied `shouldStop`
     *  (e.g. a boundary wall-clock cap) remain upper bounds (budget caps).  Unset ⇒
     *  no ESS stopping (back-compatible). */
    targetESS?: number;
    /** Cadence (in recorded samples) of the ESS check + `onDiagnostic` callback.
     *  Default 50. */
    essCheckIntervalSamples?: Integer;
    /** Minimum recorded samples before the first ESS check fires.  Default 50. */
    essMinSamples?: Integer;
    /** Which trace the `targetESS` stop tracks: `'logL'` (lugsail ESS of the
     *  log-likelihood) or `'alignment'` (alignment-trace ESS of the sampled
     *  histories).  For MSA-consensus work `'alignment'` is the right signal —
     *  logL ESS can decouple from alignment mixing in both directions (a fast-
     *  logL/slow-alignment model stops too early; an identical-sequence delta
     *  posterior never equilibrates logL and never stops).  `'topology'` tracks
     *  the RF-distance trace ESS of the sampled trees — the right signal when the
     *  goal is sampling TREES (e.g. a tree-averaged consensus alignment), since
     *  alignment ESS saturates long before topology does.  Default `'logL'`
     *  (back-compatible); the CLI defaults `--auto` to `'alignment'`.
     *  `'mixed'` = min(alignment, topology) ESS over the quantities that actually
     *  varied — robust to EITHER being frozen (strong-mode topology OR ungapped
     *  alignment), so it doesn't hang on a degenerate quantity (see mixedTraceESS).
     *  `'alignment'`/`'topology'`/`'mixed'` require `recordSampledHistories` (the
     *  default).  On a topology-frozen family `'topology'` never satisfies its
     *  target (the frozen ESS is an artifact), so the run stops on iters/wall. */
    essMetric?: 'logL' | 'alignment' | 'topology' | 'mixed';
    /** Hands-free live-diagnostics callback, fired on the ESS-check cadence with
     *  a snapshot of the in-progress mixing state (for periodic printing). */
    onDiagnostic?: (snap: MCMCDiagnosticSnapshot) => void;
    /** Reference history for Robinson-Foulds / alignment-distance diagnostics.
     *  When set, `trace.treeDistance` / `trace.alignmentDistance` are filled at
     *  thinning intervals (cheap; both skipped entirely when unset). */
    referenceHistory?: History;
    /** Accepted for sync-API compatibility; the async runner always propagates
     *  move-kernel exceptions (strict), so this is a no-op. */
    strictMoves?: boolean;
    /** Inverse of `recordSampledHistories` (sync-API name).  True ⇒ do not store
     *  sampled histories. */
    skipSampledHistoriesStorage?: boolean;
}

/** Per-move-type per-iter wall-clock summary (sync-API parity). */
export interface MoveWallStats {
    sumMs: number;
    sumMsSq: number;
    count: number;
}

/**
 * Per-move observability (the BAli-Phy-bar instrumentation).  Combined with the
 * per-move acceptance counts and {@link MoveWallStats} this gives, for every move
 * type: how often it fires, how often it accepts, how much wall it costs, how far
 * it moves the chain in log-target (ESJD), and — for topology moves — how much
 * topology it actually changes (Robinson-Foulds).  The derived headline is
 * `sumRfJump / totalWall` = topology-change-per-second, the per-move mixing
 * efficiency we benchmark against BAli-Phy.
 */
export interface MoveObsStats {
    /** Σ (Δlog-target)² over all PROPOSALS (rejected → contributes 0; a true
     *  expected-squared-jump numerator).  Model-free "how much it moves the chain". */
    sumEsjd: number;
    /** Σ Robinson-Foulds distance between pre- and post-move trees, over ACCEPTED
     *  topology moves only (0 for non-topology moves and rejects). */
    sumRfJump: number;
    /** Number of accepts that actually changed the topology (RF > 0). */
    topoChanges: number;
}

/** Named move-weight map (sync-API parity); same shape as MCMCConfig.moveWeights. */
export type MCMCMoveWeights = MCMCConfig['moveWeights'];

/** Canonical classification of builtin moves by what History state they mutate.
 *  Single source of truth for the compatibility guards in the CLI (Mode-2
 *  time-tree, MixDom fixed-topology, etc.); adding a new builtin move that
 *  re-topologizes or rewrites branch lengths means adding it HERE, so every
 *  guard picks it up automatically (the previous hand-maintained per-guard lists
 *  silently missed `tkfdpTopology`).
 *
 *  - {@link MODE1_TOPOLOGY_MOVES}: Mode-1 moves that change the tree TOPOLOGY
 *    (the branch SET). They re-topologize without re-keying the Mode-2
 *    `tree.clockRates`/`tree.nodeTimes` slots, so a Mode-2 chain MUST disable
 *    them (it has the time-valid slides instead); MixDom v1 (fixed-topology) must
 *    also disable them.
 *  - {@link MODE1_BRANCH_LENGTH_MOVES}: Mode-1 moves that write `tree.branchLengths`
 *    directly. In Mode-2 the branch lengths are DERIVED from node ages × clock
 *    rates (`branchLengthsFromState`), so these are at best silently ignored and
 *    at worst create an invalid both-modes extra (`validateTreeStateMode`); a
 *    Mode-2 chain MUST disable them (the time/rate-axis term moves replace them).
 *    MixDom keeps them (they change lengths, not the branch set).
 *  - {@link MODE2_NATIVE_TOPOLOGY_MOVES}: the Mode-2-native time-valid topology
 *    moves. A Mode-2 chain KEEPS these; a fixed-topology consumer (MixDom)
 *    disables them along with the Mode-1 topology moves. */
export const MODE1_TOPOLOGY_MOVES = [
    'pruneGraftAlign', 'pruneGraft', 'nniAlign', 'nni',
    'slideNode', 'slideNodeAlign', 'reattachMtm', 'batchReattach', 'tkfdpTopology',
] as const satisfies readonly (keyof MCMCMoveWeights)[];

export const MODE1_BRANCH_LENGTH_MOVES = [
    'treeScale', 'branchSlide', 'sliceBranch',
] as const satisfies readonly (keyof MCMCMoveWeights)[];

export const MODE2_NATIVE_TOPOLOGY_MOVES = [
    'timeValidSlide', 'timeValidSlideMtm',
] as const satisfies readonly (keyof MCMCMoveWeights)[];

/** Every topology-changing builtin move type (Mode-1 + Mode-2-native), for
 *  RF-jump attribution.  Derived from the canonical sets so it can never go stale
 *  as new topology moves are added (pinned by the mode2-move-guards test). */
export const TOPOLOGY_MOVES: ReadonlySet<string> = new Set<string>([
    ...MODE1_TOPOLOGY_MOVES, ...MODE2_NATIVE_TOPOLOGY_MOVES,
]);

/** Alignment-resampling builtin moves: they keep the tree topology AND branch
 *  lengths fixed, so they are Mode-2-safe and fixed-topology-safe. */
export const ALIGNMENT_MOVES = [
    'alignSubtree', 'alignBranch', 'alignNode', 'alignBranchFull', 'alignNodeFull',
] as const satisfies readonly (keyof MCMCMoveWeights)[];

/** The canonical set of builtin moves a FIXED-ALIGNMENT plugin (TKF-DP / dynfield /
 *  CAT / codon-site-ω / RASER-per-site / branch-site-ω) must zero: everything that
 *  changes the alignment columns OR the topology, DERIVED from the effect-class sets
 *  so a newly-added align/topology move is caught automatically.  `sliceBranch` is the
 *  ONE bespoke exception (it's a branch-length move, but its peeled-likelihood fast-path
 *  bypasses the `'substitution-felsenstein'` override these plugins install, so it would
 *  mis-score).  Single source of truth for the six copy-pasted CLI disable-lists in
 *  `run-analysis.ts` (pinned by the `mode2-move-guards` completeness test). */
export const FIXED_ALIGNMENT_DISABLED_MOVES = [
    ...ALIGNMENT_MOVES, ...MODE1_TOPOLOGY_MOVES, ...MODE2_NATIVE_TOPOLOGY_MOVES, 'sliceBranch',
] as const satisfies readonly (keyof MCMCMoveWeights)[];

/** The canonical set a FIXED-TOPOLOGY (but alignment-free) plugin (branch-ω) must zero:
 *  every topology-changing builtin move (Mode-1 + Mode-2-native), DERIVED from the
 *  effect-class sets.  Alignment + branch-length moves are FINE (the foreground clade is
 *  branch-keyed, not column-keyed).  Single source of truth for the branch-ω disable-list. */
export const FIXED_TOPOLOGY_DISABLED_MOVES = [
    ...MODE1_TOPOLOGY_MOVES, ...MODE2_NATIVE_TOPOLOGY_MOVES,
] as const satisfies readonly (keyof MCMCMoveWeights)[];

/** The topology moves that ALSO re-align (they resample the pruned subtree's
 *  pairwise alignments as part of the regraft), so they assume the indel model is
 *  live and are incompatible with a fixed-alignment / indel-off run.  The
 *  NON-realigning topology moves (`pruneGraft` carried-homology SPR, `nni`,
 *  `slideNode`, `timeValidSlide`) are NOT here — a fixed-alignment BEAST-style run
 *  keeps them for tree search.  (`tkfdpTopology` is realigning via the born-only
 *  column repair.) */
export const REALIGNING_TOPOLOGY_MOVES = [
    'pruneGraftAlign', 'nniAlign', 'slideNodeAlign', 'reattachMtm', 'batchReattach',
    'tkfdpTopology', 'timeValidSlideMtm',
] as const satisfies readonly (keyof MCMCMoveWeights)[];

/** F1.7 Electric Monk (the "take-the-alignment-on-faith" fixed-alignment profile,
 *  formerly "BEAST fast mode"): the moves a fixed-alignment + indel-off run must zero.
 *  Everything that RE-ALIGNS (the {@link ALIGNMENT_MOVES} + the realigning
 *  topology moves) plus `sliceBranch` (its peeled-likelihood fast-path bypasses
 *  factor semantics — inherited caveat from the fixed-alignment plugins).  UNLIKE
 *  {@link FIXED_ALIGNMENT_DISABLED_MOVES}, this KEEPS the non-realigning topology
 *  moves (`pruneGraft`/`nni`/`slideNode`/`timeValidSlide`) — a BEAST-style run
 *  searches topology — and the branch-length scaling moves (`treeScale`/`branchSlide`).
 *  Derived from the effect-class sets so a newly-added realigning move is caught
 *  automatically (pinned by the `mode2-move-guards` completeness test).  This is the
 *  canonical set the `electric-monk` `PluginDescriptor.disablesMoves` must equal
 *  (pinned by the `electric-monk-plugin` membership test). */
export const ELECTRIC_MONK_DISABLED_MOVES = [
    ...ALIGNMENT_MOVES, ...REALIGNING_TOPOLOGY_MOVES, 'sliceBranch',
] as const satisfies readonly (keyof MCMCMoveWeights)[];

/** Every builtin move type the runner dispatches (order is the runner's display
 *  order).  The classification sets above plus {@link ALIGNMENT_MOVES} and the
 *  generic `'termOperator'` slot must cover all of these — enforced by the
 *  `mode2-move-guards` completeness test, so a newly-added builtin move cannot be
 *  silently missed by the Mode-2 / fixed-topology guards (as `tkfdpTopology` was). */
export const BUILTIN_MOVE_TYPES = ['alignSubtree', 'alignBranch', 'alignNode', 'alignBranchFull', 'alignNodeFull',
    'pruneGraftAlign', 'pruneGraft',
    'nniAlign', 'nni', 'tkfdpTopology', 'treeScale', 'branchSlide',
    'sliceBranch', 'slideNode', 'slideNodeAlign',
    'reattachMtm', 'batchReattach', 'timeValidSlideMtm', 'timeValidSlide', 'termOperator'] as const;

/** Sync-API-compatible trace view of a run.  A superset projection of the flat
 *  MCMCResult arrays so existing `result.trace.*` consumers keep working. */
export interface MCMCTrace {
    logLikelihood: Real[];
    acceptanceRates: Map<string, { accepted: number; proposed: number }>;
    errorCounts: Map<string, number>;
    wallClockByMoveType: Map<string, MoveWallStats>;
    sampledHistories: History[];
    treeDistance: number[];
    alignmentDistance: number[];
    totalSeqLength: number[];
    maxSeqLength: number[];
    wallClockMs: number[];
    perIterMoveType?: MoveType[];
    perIterAccepted?: boolean[];
    burnInRecords: Integer;
    lengthCapRejections: Integer;
}

export interface MCMCResult {
    /** Final history at the end of the chain. */
    finalHistory: History;
    /** #160: final chain `extra` (sampled term/owned-state slots) at the end of
     *  the chain — for replica per-rung continuity (resume the next block from it)
     *  and to score the swap criterion against the rung's actual sampled state. */
    finalExtra: Map<string, StateSlot>;
    /** The exact MT19937 RNG state after the final iteration — the ledger epoch's `seedOut`.
     *  Feed it back as the next epoch's {@link MCMCConfig.resumeRngState} to continue the chain
     *  bit-for-bit ("run N more").  Captured via the checkpointable RNG's `saveState()`. */
    finalRngState: MTState;
    /** Per-move adaptation state after the final iteration — the kernel-side "seedOut".  Feed back as the next
     *  epoch's {@link MCMCConfig.resumeMoveState} to continue adaptation bit-for-bit.  `Record<opKey, blob>`,
     *  keyed `${termName}.${op.name}`; empty when no move exposes `serializeState`. */
    finalMoveState: Record<string, unknown>;
    /** The ACTUAL number of iterations run (≤ `numIterations`; fewer on a wall-clock / shouldStop / targetESS
     *  early stop).  The ledger epoch runner uses this to detect a partial epoch (a chunk that stopped before
     *  the N-boundary is resumable but not postable). */
    iterations: number;
    /** Per-move-type acceptance counts. */
    acceptanceCounts: {
        alignSubtree: { accepted: number; proposed: number };
        alignBranch: { accepted: number; proposed: number };
        alignNode: { accepted: number; proposed: number };
        alignBranchFull: { accepted: number; proposed: number };
        alignNodeFull: { accepted: number; proposed: number };
        pruneGraftAlign: { accepted: number; proposed: number };
        pruneGraft: { accepted: number; proposed: number };
        nniAlign: { accepted: number; proposed: number };
        /** F5.5 Stage 2B — lumped count across all term-provided operators.
         *  Per-operator breakdown is in `termOpAcceptanceCounts`. */
        termOperator: { accepted: number; proposed: number };
        nni: { accepted: number; proposed: number };
        treeScale: { accepted: number; proposed: number };
        branchSlide: { accepted: number; proposed: number };
        sliceBranch: { accepted: number; proposed: number };
        slideNode: { accepted: number; proposed: number };
        slideNodeAlign: { accepted: number; proposed: number };
        reattachMtm: { accepted: number; proposed: number };
        batchReattach: { accepted: number; proposed: number };
        timeValidSlideMtm: { accepted: number; proposed: number };
        timeValidSlide: { accepted: number; proposed: number };
        tkfdpTopology: { accepted: number; proposed: number };    };
    /** F5.5 Stage 2B — per-term-operator acceptance counts, keyed by
     *  `${termName}.${opName}` (the operator's stable identifier).  Empty
     *  when no term provides operators.  Use alongside `acceptanceCounts.termOperator`
     *  (the lumped total) to spot a single stuck operator in a multi-op term. */
    termOpAcceptanceCounts: Map<string, { accepted: number; proposed: number }>;
    /** Per-move observability (ESJD + topology RF-jump); see {@link MoveObsStats}.
     *  Populated by single-chain `runMCMC`; omitted by aggregate constructors. */
    moveObs?: Map<string, MoveObsStats>;
    /** Per-iteration log Hastings ratios (for trace plots). */
    logHRs: Real[];
    /** Per-iteration log likelihoods (for trace plots). */
    logLikelihoods: Real[];
    /** Per-iteration log priors (sum over `priorTerms`).  Empty when
     *  no `priorTerms` configured. */
    logPriors: Real[];
    /** Histories sampled at thinning intervals (after burn-in). */
    sampledHistories: History[];
    /** The `ChainState.extra` at each thinned post-burn-in record, PARALLEL to
     *  `sampledHistories` — populated only when `MCMCConfig.recordSampledExtras` is set (else
     *  undefined ⇒ byte-identical result path).  The trace-averaged OutputType→renderer plumbing
     *  reads it to render per-site / per-node / trajectory reports from the whole trace. */
    sampledExtras?: Map<string, StateSlot>[];
    /** Log-likelihood at each thinned, post-burn-in record (parallel
     *  to `sampledHistories`). */
    logLikelihoodThinned: Real[];
    /** Log-prior at each thinned, post-burn-in record. */
    logPriorThinned: Real[];
    /** Number of thinned records that were discarded as burn-in. */
    burnInRecords: Integer;
    /** Per-iteration move type that was attempted.  Length = numIterations.
     *  Populated only when `recordPerIter: true`. */
    perIterMoveType?: MoveType[];
    /** Per-iteration accept/reject flag, parallel to perIterMoveType. */
    perIterAccepted?: boolean[];
    /** Number of otherwise-accepted moves reverted by the length cap. */
    lengthCapRejections: Integer;
    /** Why the chain stopped: ran out of `numIterations`, was told to stop by the
     *  caller-supplied `config.shouldStop` predicate (`'cancelled'` — this is also how a
     *  boundary wall-clock cap surfaces, since the kernel owns no clock; see
     *  `ts/run-controls.ts`), or (hands-free) reached `targetESS`. */
    stoppedReason: 'iterations' | 'targetESS' | 'asdsf' | 'cancelled';
    /** Which compute tier (gpu/wasm/ts) each DP engine actually used during
     *  this run — behaviour-neutral observability (ts/tier-usage.ts). Counts are
     *  per-call dispatches: forward ≈ #alignment-DP builds, felsenstein ≈
     *  #likelihood evals.  Exact for one chain per process (the campaign layout). */
    tierUsage?: TierUsage;
    /** #71 — final adapted move-mix weights, keyed by built-in `MoveType`
     *  (only the moves that started with positive weight, i.e. the adapted
     *  set).  Present iff `config.adaptMoveWeights` was true; absent
     *  otherwise so legacy result shapes are unchanged. */
    finalMoveWeights?: Map<MoveType, number>;
    /** #71 — number of move-weight re-tunings that actually fired this run
     *  (a dead, all-rejected window does not count).  Present iff
     *  `config.adaptMoveWeights` was true.  Feed back as the next run's
     *  `moveWeightAdaptCount0` to continue the diminishing-adaptation
     *  schedule across blocks (see `replica-mcmc.ts`). */
    moveWeightAdaptCount?: Integer;
    /** Sync-API-compatible trace view (a superset projection of the flat arrays
     *  above).  `treeDistance`/`alignmentDistance` are populated only when
     *  `config.referenceHistory` is set; otherwise empty. */
    trace: MCMCTrace;
}

/** Reachable nodes from `start` in `tree`, NOT using edges that pass through
 *  `excludedEdge`.  Mirrors the helper in mcmc-runner.ts. */
function reachableFromExcludingEdge(
    tree: Tree, start: Node, excludedEdge: BranchKey,
): Set<Node> {
    const visited = new Set<Node>([start]);
    const queue: Node[] = [start];
    while (queue.length > 0) {
        const u = queue.shift()!;
        for (const bk of tree) {
            if (bk === excludedEdge) continue;
            const [a, b] = parseBranch(bk);
            const v = a === u ? b : (b === u ? a : null);
            if (v !== null && !visited.has(v)) {
                visited.add(v);
                queue.push(v);
            }
        }
    }
    return visited;
}

export type MoveOutcome = {
    h_prime: History;
    accepted: boolean;
    proposed?: History;
    logHR?: Real;
    /** AlignSubtree-family moves only: the rich HR-component breakdown the
     *  diagnostic harnesses (`_rng_replay`, `_alignnodes_context_replay`,
     *  `_stat_kernel_q_density*`) consume via `onProposal`. */
    breakdown?: AlignSubtreeBreakdown;
    /** F5.5 Stage 2: patched `ChainState.extra` to adopt on accept.  Only
     *  populated by topology-changing moves (PG/PGA/NNI/NNIA) when a
     *  registered term's `onHistoryProposed` hook returned a patch.  The
     *  runner assigns this to `currentExtra` if and only if `accepted=true`. */
    proposedExtra?: Map<string, StateSlot>;
    /** EvolBrew 0D (neural-proposal groundwork): the forward attachment-selection
     *  trajectory (candidates + logits + chosen index) of a reattach move.  Populated
     *  ONLY when `ReattachOpts.logTrajectory` is set AND the likelihood-weighted policy
     *  ran (uniform/distance/nn/dated leave it undefined).  Surfaced through the widened
     *  `onProposal` callback; the trajectory logger writes it to JSONL.  Absent ⇒ zero
     *  cost, bit-identical. */
    reattachTrace?: ReattachTrace;
};

/**
 * A pure move PROPOSAL — the spec-faithful compositional form (`main.tex`: every move algorithm
 * `\Return`s a history + Hastings ratio `h`, and "the MCMC kernel" does the single acceptance).  A move
 * computes its proposed history + full log-Hastings ratio and DRAWS its accept randomness
 * `acceptDraw = log(u)` (at the SAME RNG-stream position the old in-move accept used), but does NOT
 * decide acceptance — {@link kernelAccept} makes the one decision, composing any additional Hastings
 * factor (e.g. the move-type selection ratio `log p(m|x') − log p(m|x)`).  A structural / zero-density
 * reject leaves `acceptDraw` undefined (no RNG drawn) ⇒ `kernelAccept` rejects without consuming RNG.
 */
export type MoveProposal = {
    proposed: History;
    /** `log(u)`, `u~Uniform(0,1)` — the move's accept draw, taken at the SAME stream position as the old
     *  in-move accept.  `undefined` ⇒ a structural reject that never drew ⇒ {@link kernelAccept} rejects. */
    acceptDraw?: Real;
    /** The full log-Hastings/acceptance ratio the move computed (proposal ratio + target ratio).  Omitted
     *  on a structural reject (`acceptDraw` undefined) — preserving the old `outcome.logHR === undefined`
     *  so the runner does not push it to `logHRs`. */
    logHR?: Real;
    /** `'gibbs'` ⇒ deterministic accept (a state-dependent selection ratio, if any, still Metropolises it). */
    kind?: 'mh' | 'gibbs';
    proposedExtra?: Map<string, StateSlot>;
    /** TS/BS: the recomputed `{LL, prior}` to adopt on accept (spares the runner a re-eval). */
    newLL?: Real;
    newPrior?: Real;
    breakdown?: AlignSubtreeBreakdown;
    reattachTrace?: ReattachTrace;
};

/**
 * THE single kernel accept step: decide a {@link MoveProposal} and build the {@link MoveOutcome},
 * composing an optional extra log-Hastings factor `extraLogHR` (the axis-A move-type selection ratio
 * `log p(m|x') − log p(m|x)`; default 0 ⇒ bit-identical to the move's own former internal accept).
 * PURE — draws no RNG (the proposal already drew `acceptDraw`), so composition is deterministic and the
 * `extraLogHR=0` path reproduces the old decision exactly (`acceptDraw < logHR`).
 */
export function kernelAccept(p: MoveProposal, current: History, extraLogHR = 0): MoveOutcome {
    if (p.kind === 'gibbs') {
        // A deterministic-accept Gibbs draw (exact conditional, ratio 1).  With `extraLogHR=0` (M-A0(b0)
        // + every non-policy run) accept unconditionally — no accept RNG, bit-identical.  A state-dependent
        // selection ratio (`extraLogHR≠0`) would Metropolise it; that path is owned by the move-type hook
        // (M-A0(b)), which supplies its own draw — kernelAccept never draws RNG itself.
        if (extraLogHR !== 0) throw new Error('kernelAccept: a state-dependent selection ratio on a Gibbs move must be Metropolised by the caller (M-A0(b)), not composed here.');
        return { h_prime: p.proposed, accepted: true, proposed: p.proposed, logHR: p.logHR ?? 0,
                 proposedExtra: p.proposedExtra, breakdown: p.breakdown, reattachTrace: p.reattachTrace };
    }
    if (p.acceptDraw === undefined) {
        return { h_prime: current, accepted: false, proposed: p.proposed, logHR: p.logHR,
                 breakdown: p.breakdown, reattachTrace: p.reattachTrace };
    }
    const logA = p.logHR! + extraLogHR;
    const accepted = p.acceptDraw < logA;
    if (accepted) {
        return { h_prime: p.proposed, accepted: true, proposed: p.proposed, logHR: logA,
                 proposedExtra: p.proposedExtra, breakdown: p.breakdown, reattachTrace: p.reattachTrace };
    }
    return { h_prime: current, accepted: false, proposed: p.proposed, logHR: logA,
             breakdown: p.breakdown, reattachTrace: p.reattachTrace };
}

/** #145B: build the per-chain {@link TargetConfig} from the prior terms' F5.5
 *  likelihood-factor overrides.  Returns `undefined` when no term registers an
 *  override (the common case) ⇒ callers get the bit-identical base-TKF92 target. */
function targetConfigFromTerms(terms: LogTargetTerm[]): TargetConfig | undefined {
    const fo = collectLikelihoodFactorOverrides(terms);
    // F1.7 Electric Monk: the fixed-alignment/indel-off profile registers an `indel-pairhmm`
    // override returning 0 (`electricMonkIndelTarget`), so it flows through here like any other
    // factor override — no bespoke `indelOff` config field is needed.
    if (!fo) return undefined;
    return { factorOverrides: fo };
}

/** #157: bind the live chain `extra` into a {@link TargetConfig} so the factor
 *  overrides can read a target's owned slots when scoring a history.  Returns
 *  `undefined` unchanged (no override ⇒ nothing to feed); otherwise a shallow
 *  copy with `boundExtra` set.  The runner calls this per evaluation with the
 *  extra matching the history being scored (current vs proposed). */
export function bindExtra(
    cfg: TargetConfig | undefined,
    extra: Map<string, StateSlot>,
): TargetConfig | undefined {
    return cfg === undefined ? undefined : { ...cfg, boundExtra: extra };
}

/** #145B Stage 4 / #157: wrap a {@link PluggableFinalTarget} as a synthetic prior
 *  term that carries its F5.5 likelihood-factor overrides AND any owned state +
 *  operators + prior the target declares (#157).  Prepending it to the chain's
 *  terms lets the entire Stage-2 terms-based plumbing realise the pluggable
 *  target — initialise its slots, sum its prior, dispatch its operators — with no
 *  further threading; the live `extra` reaches the override via `bindExtra`. */
function finalTargetTerm(ft: PluggableFinalTarget): LogTargetTerm {
    return {
        name: `finalTarget:${ft.name}`,
        stateSchema: ft.stateSchema ?? [],
        operators: ft.operators ?? [],
        requiredConstraints: ft.requiredConstraints ?? {},
        logProb: ft.logProb ?? (() => 0),
        sampleInitial: ft.sampleInitial ?? (() => new Map<string, StateSlot>()),
        likelihoodFactorOverrides: finalTargetToFactorOverrides(ft),
    };
}

/** #145B/#147: assemble a chain's effective term list + {@link TargetConfig}
 *  from its prior terms and an optional {@link PluggableFinalTarget}.  The
 *  SINGLE source of truth shared by the single-chain runner (which needs both
 *  the `terms` — for state plumbing — and the `targetConfig`) and the
 *  replica-MC³ swap criterion (which needs only the `targetConfig`, so its
 *  untempered components are evaluated against the SAME distribution the rungs
 *  sample).  Validates single-owner-per-likelihood-factor.  `targetConfig` is
 *  `undefined` when nothing registers an override ⇒ base TKF92, bit-identical. */
export function buildTargetConfig(
    priorTerms: LogTargetTerm[] | undefined,
    finalTarget: PluggableFinalTarget | undefined,
): { terms: LogTargetTerm[]; targetConfig: TargetConfig | undefined } {
    const terms = finalTarget !== undefined
        ? [...(priorTerms ?? []), finalTargetTerm(finalTarget)]
        : (priorTerms ?? []);
    validateLikelihoodOverrideOwnership(terms, KNOWN_LIKELIHOOD_FACTORS);
    validateTreePriorOwnership(terms);   // F3.6: ≤1 genealogy prior (coalescent / Yule / BD / FBD / MASCO).
    return { terms, targetConfig: targetConfigFromTerms(terms) };
}

/** DP-6 column-changing repair context for the AlignSubtree-family accept
 *  (`\secref{tkfdp-column-changing}`).  Present only for a chain whose loaded terms
 *  declare {@link LogTargetTerm.realignDecoupledFactors} (TKF-DP). */
export interface RepairAccept {
    terms: LogTargetTerm[];
    sumPrior: (state: ChainState) => Real;
}

/** F2.5b "real S-1": the {@link AlignSubtree} env-proposer pair a term's
 *  {@link LogTargetTerm.proposeRealignAnchors} returns to confine `alignBranch` to a pinned
 *  (partition-PRESERVING) span.  Its PRESENCE on a move marks the realign as pinned, which
 *  (a) confines the kernel to the span and (b) switches the column-changing repair from the
 *  born-only re-draw (which would re-seat columns the length-changing realign created) to a
 *  key-preserving RELABEL (`logHR 0`, partition invariant) — by passing `realignedRegion =
 *  undefined` to {@link acceptAlignProposal}. */
type RealignEnvProposers = {
    proposeEnvCoords: (rng: RandomNumberGenerator, msa: MSA, nodeset: Set<Node>) => EnvelopeCoordinates;
    logEnvCoordsProposalProb: (msa: MSA, nodeset: Set<Node>, envCoords: EnvelopeCoordinates) => Real;
    /** F2.5b: re-key the cap-2 partition onto the accepted (post-realign) history, carrying the
     *  pinned pair across a length-changing realign (see `LogTargetTerm.proposeRealignAnchors`). */
    relabelPartition?: (proposedHistory: History) => Map<string, StateSlot>;
};

/** Shared M-H accept for an AlignSubtree-family proposal.  Without `repair` it is the
 *  plain `logHR + priorDelta(currentExtra)` accept — BIT-IDENTICAL to the pre-DP-6 path
 *  (no hook fired ⇒ no extra rng draw, `currentExtra` unchanged).  With `repair`
 *  (a TKF-DP chain) it fires `onHistoryProposed` — the column-changing repair, which
 *  re-seats the changed columns' couplings and returns
 *  `correction + (P_CRP(C)−P_CRP(C'))` — takes the prior delta on the PATCHED extra
 *  (so the patched CRP prior `P_CRP(C')−P_CRP(C)` cancels the repair proposal ratio),
 *  and carries the repaired partition in `proposedExtra`.  The realign that produced
 *  `logHR` MUST have been scored DECOUPLED (cluster overrides stripped); the net is
 *  then eq tkfdp-column-changing-accept = `Q_align + ΔL_TKF92 + ℓ(H',C') − ℓ(H,C)`. */
/** Build the align-family {@link MoveProposal} (the AS/PGA/PG/NNI shared accept, in pure proposal form):
 *  fire the DP-6 repair hook (unconditional — part of the proposal), fold the prior delta + hook H-R into
 *  `logHR`, and DRAW the accept randomness `acceptDraw` (the last RNG draw, unchanged position).  The
 *  decision is deferred to {@link kernelAccept}. */
function buildAlignProposal(
    rng: RandomNumberGenerator,
    history: History, proposed: History, logHR: Real, breakdown: AlignSubtreeBreakdown | undefined,
    priorLogProb: (h: History) => Real, currentExtra: Map<string, StateSlot>,
    repair: RepairAccept | undefined,
    /** DP-6 born-only repair-vs-relabel presence gate.  Forwarded to `onHistoryProposed`;
     *  present (non-empty) ⇒ the born-only repair runs (re-draw the CREATED columns' keys,
     *  recovered by diffing the histories — the node contents are unused); absent ⇒ relabel only. */
    realignedRegion?: Set<Node>,
    /** F2.5b pinned realign: re-key the cap-2 partition onto the accepted history by the realign's
     *  per-node Δlength (carries the pin across a length-changing realign).  When present its patch
     *  OVERRIDES the column-preserving repair's partition slot (the naive re-hash would drop the
     *  pin); `logHR` is unaffected (the relabel is `0`).  Cannot fire alongside a re-seat region. */
    pinnedRelabel?: (proposedHistory: History) => Map<string, StateSlot>,
    /** DP-6/DP-7: the live per-rung params (tempering axes), forwarded to the repair
     *  hook so its coupling-excess correction is tempered by `1/T_coup` on hot rungs. */
    params?: TKF92Params,
): MoveProposal {
    let patchedExtra = currentExtra, hookLogHR = 0;
    if (repair) {
        const hook = applyHistoryProposedHooks(repair.terms, { history, extra: currentExtra }, proposed, rng, realignedRegion, params);
        patchedExtra = hook.extra; hookLogHR = hook.logHR;
        if (pinnedRelabel) {
            patchedExtra = new Map(patchedExtra);
            for (const [k, v] of pinnedRelabel(proposed)) patchedExtra.set(k, v);
        }
    }
    const priorDelta = repair
        ? repair.sumPrior({ history: proposed, extra: patchedExtra }) - repair.sumPrior({ history, extra: currentExtra })
        : priorLogProb(proposed) - priorLogProb(history);
    const logAccept = logHR + priorDelta + hookLogHR;
    return { proposed, acceptDraw: Util.log(rng()), logHR: logAccept, breakdown,
             proposedExtra: withBranchLengthSlot(patchedExtra, currentExtra, proposed) };
}

/** Thin backward-compatible wrapper: build the align proposal and decide it at the kernel (no extra
 *  Hastings factor).  Bit-identical to the former in-function accept.  Direct callers (the standalone
 *  move fns + tests) keep this {@link MoveOutcome} entry point; the runner uses {@link buildAlignProposal}
 *  + {@link kernelAccept} so it can compose the move-type selection ratio. */
function acceptAlignProposal(
    rng: RandomNumberGenerator,
    history: History, proposed: History, logHR: Real, breakdown: AlignSubtreeBreakdown | undefined,
    priorLogProb: (h: History) => Real, currentExtra: Map<string, StateSlot>,
    repair: RepairAccept | undefined,
    realignedRegion?: Set<Node>,
    pinnedRelabel?: (proposedHistory: History) => Map<string, StateSlot>,
    params?: TKF92Params,
): MoveOutcome {
    return kernelAccept(
        buildAlignProposal(rng, history, proposed, logHR, breakdown, priorLogProb, currentExtra,
            repair, realignedRegion, pinnedRelabel, params),
        history,
    );
}

/** DP-6 decoupled realign: strip a set of factor-override keys from a target config so
 *  the realign is scored without the term's coupling factor.  Returns the config
 *  unchanged when there is nothing to strip (so non-TKF-DP chains are untouched). */
export function stripFactorOverrides(config: TargetConfig | undefined, keys: Set<string>): TargetConfig | undefined {
    if (!config || keys.size === 0) return config;
    const overrides = config.finalTarget ? finalTargetToFactorOverrides(config.finalTarget) : config.factorOverrides;
    if (!overrides) return config;
    const stripped = new Map(overrides);
    let changed = false;
    for (const k of keys) if (stripped.delete(k)) changed = true;
    if (!changed) return config;
    return { ...config, finalTarget: undefined, factorOverrides: stripped };
}

/** Async parallel of `tryAlignSubtree` (mcmc-runner.ts:547). */
export async function tryAlignSubtreeProposal(
    rng: ForkedRng,
    history: History,
    params: TKF92Params,
    expansionProb: number,
    bandWidth: Integer,
    priorLogProb: (h: History) => Real,
    proposeEnvCoords?: MCMCConfig['proposeEnvCoords'],
    logEnvCoordsProposalProb?: MCMCConfig['logEnvCoordsProposalProb'],
    /** F3.2 Stage C: when provided, accepted moves return a `proposedExtra`
     *  carrying the new `'tree.branchLengths'` slot.  Topology-only moves
     *  like AS don't change branch lengths, but the slot is written
     *  unconditionally for consistency with PG/PGA/TS/BS which DO change them. */
    currentExtra: Map<string, StateSlot> = emptyExtraState(),
    /** #76 — propagate the length cap into the kernel (early over-length reject). */
    maxProposalSeqLen: number = Infinity,
    /** #145B: per-chain target config (absent ⇒ base TKF92). */
    targetConfig?: TargetConfig,
    /** DP-6 column-changing repair (absent ⇒ no repair, bit-identical pre-DP-6). */
    repair?: RepairAccept,
): Promise<MoveProposal> {
    const [subtree, rootNode, leaves] = SampleSubtree(rng, history.tree, expansionProb);
    if (leaves.length < 2) return { proposed: history, acceptDraw: undefined };

    const filteredLeaves = leaves.filter(l => l !== rootNode);
    if (filteredLeaves.length < 2) return { proposed: history, acceptDraw: undefined };

    const nodes = new Set(GetTreeNodes(subtree));
    nodes.add(rootNode);

    let proposed: History, logHR: Real, breakdown: AlignSubtreeBreakdown;
    try {
        [proposed, logHR, breakdown] = await AlignSubtree(
            rng, nodes, rootNode, filteredLeaves, history, bandWidth, params,
            proposeEnvCoords, logEnvCoordsProposalProb, maxProposalSeqLen, targetConfig,
        );
    } catch (e) {
        if (e instanceof NoTracebackPathError) {
            return { proposed: history, acceptDraw: undefined, logHR: -Infinity };
        }
        throw e;
    }
    if (!isValidHistory(proposed)) {
        const reasons: string[] = [];
        isValidHistory(proposed, { logger: m => reasons.push(m) });
        throw new Error(`AlignSubtree returned an invalid history (kernel bug). Reasons: [${reasons.join('; ')}]`);
    }
    if (Number.isNaN(logHR)) {
        throw new Error(`AlignSubtree returned NaN logHR (kernel bug).`);
    }
    // AS reports the full M-H ratio (already includes the likelihood ratio); the
    // shared accept adds the prior delta and (under a DP-6 repair term) fires the
    // column-changing repair on the patched extra.  `nodes` is the realigned region 𝒲.
    return buildAlignProposal(rng, history, proposed, logHR, breakdown, priorLogProb, currentExtra, repair, nodes, undefined, params);
}

/** Backward-compat {@link MoveOutcome} wrapper for {@link tryAlignSubtreeProposal} (test/direct callers). */
export async function tryAlignSubtree(
    rng: ForkedRng, history: History, params: TKF92Params, expansionProb: number, bandWidth: Integer,
    priorLogProb: (h: History) => Real, proposeEnvCoords?: MCMCConfig['proposeEnvCoords'],
    logEnvCoordsProposalProb?: MCMCConfig['logEnvCoordsProposalProb'],
    currentExtra: Map<string, StateSlot> = emptyExtraState(), maxProposalSeqLen: number = Infinity,
    targetConfig?: TargetConfig, repair?: RepairAccept,
): Promise<MoveOutcome> {
    return kernelAccept(await tryAlignSubtreeProposal(rng, history, params, expansionProb, bandWidth,
        priorLogProb, proposeEnvCoords, logEnvCoordsProposalProb, currentExtra, maxProposalSeqLen, targetConfig, repair), history);
}

/**
 * DP-6 TKF-DP topology co-sampling (#230, `doc/archive/dp6-topology-cosampling.md`) — the THIRD leg:
 * sample the TREE jointly with alignment + coevolution partition under detailed balance.
 *
 * A SYMMETRIC nearest-neighbour interchange (uniform over the invariant `2(n-3)` set,
 * {@link nnAttachmentProposal}, selection ratio 1) + a realign, routed through the VALIDATED
 * born-only column-changing repair ({@link acceptAlignProposal} + `repair`).  Built deliberately
 * NOT on the MTM engine (which folds the prior into its `w_z` weights — incompatible with the
 * decoupled-score-then-repair contract; that is why `reattachMTM` throws for a repair term).
 * Instead it reuses the validated standalone {@link PruneGraftAlign} for the NNI's prune-graft +
 * realign + the cross-topology reverse alignment density.  Decoupled scoring is automatic: PGA
 * scores against `params`, whose base substitution factor (`Σ ColumnLogProb`) IS the cluster's
 * singleton Felsenstein `fSub` (root-invariant post-A1), i.e. the decoupled `ℓ_sing`; the repair
 * then re-adds the coupling-excess and cancels the CRP prior via the patched-extra `priorDelta`.
 *
 * The composite M-H ratio handed to the accept is
 *   `logHR = logHR_PGA + [log ℓ_ln − log(ℓ_ij + ℓ_jk)]`
 * — PGA's `ΔlogL_decoupled + Q_align(A|A')/Q_align(A'|A)` plus the prune-graft branch-length
 * Jacobian for the uniform split (`ℓ_lm = u·ℓ_ln`) / merge (`ℓ_ij+ℓ_jk → ℓ_ik`), exactly as the
 * standalone-PGA detailed-balance test (`_stat_db_prunegraftalign`).  The NNI selection ratio is
 * 0 (symmetric).  `realignedRegion` = ALL nodes: a non-empty PRESENCE gate so the born-only repair
 * runs — its node contents are unused (the diff recovers the created/destroyed columns from the
 * histories).  Without a `repair` term this degenerates to a plain symmetric NNIAlign (the move is
 * TKF-DP-gated in the dispatch, so that path is only hit by a misconfiguration).
 */
export async function tryTkfdpTopologyProposal(
    rng: ForkedRng,
    history: History,
    params: TKF92Params,
    bandWidth: Integer,
    priorLogProb: (h: History) => Real,
    currentExtra: Map<string, StateSlot>,
    maxProposalSeqLen: number,
    repair: RepairAccept | undefined,
): Promise<MoveProposal> {
    const att = await nnAttachmentProposal.sample(rng, history, true);
    if (att === null) return { proposed: history, acceptDraw: undefined };
    const { i, j, x, k, l, n } = att;
    const l_ln = history.branchLength.get(makeBranchKey(l, n))!;
    const l_jx = history.branchLength.get(makeBranchKey(j, x))!;
    const l_ij = history.branchLength.get(makeBranchKey(i, j))!;
    const l_jk = history.branchLength.get(makeBranchKey(j, k))!;
    const l_lm = rng() * l_ln;                 // uniform split offset on the target branch
    const l_mx = l_jx;                          // inherited pendant
    const logLengthCorrection = Util.log(l_ln) - Util.log(l_ij + l_jk);

    let proposed: History, pgaLogHR: Real;
    try {
        [proposed, pgaLogHR] = await PruneGraftAlign(
            rng, i, j, x, l, n, history, l_lm, l_mx, bandWidth, params, maxProposalSeqLen,
        );
    } catch (e) {
        if (e instanceof NoTracebackPathError) return { proposed: history, acceptDraw: undefined, logHR: -Infinity };
        throw e;
    }
    if (!isValidHistory(proposed)) return { proposed: history, acceptDraw: undefined, logHR: -Infinity };
    if (Number.isNaN(pgaLogHR)) throw new Error('tryTkfdpTopology: PruneGraftAlign returned NaN logHR (kernel bug).');
    if (!Number.isFinite(pgaLogHR)) return { proposed: history, acceptDraw: undefined, logHR: -Infinity };

    // Region = ALL nodes: the born-only repair's presence gate (contents unused; it diffs H vs H').
    const region = new Set<Node>(GetTreeNodes(proposed.tree));
    return buildAlignProposal(
        rng, history, proposed, pgaLogHR + logLengthCorrection, undefined,
        priorLogProb, currentExtra, repair, region, undefined, params,
    );
}

/** Backward-compat {@link MoveOutcome} wrapper for {@link tryTkfdpTopologyProposal} (test/direct callers). */
export async function tryTkfdpTopology(
    rng: ForkedRng, history: History, params: TKF92Params, bandWidth: Integer,
    priorLogProb: (h: History) => Real, currentExtra: Map<string, StateSlot>,
    maxProposalSeqLen: number, repair: RepairAccept | undefined,
): Promise<MoveOutcome> {
    return kernelAccept(await tryTkfdpTopologyProposal(rng, history, params, bandWidth, priorLogProb,
        currentExtra, maxProposalSeqLen, repair), history);
}

/** Shared accept step for a CHOSEN AlignSubtree neighbourhood: run the
 *  AlignSubtree kernel on (nodes, rootNode, orderedLeaves) and apply the
 *  M-H accept.  Used by the single-branch (Holmes-Bruno) and 3-branch
 *  around-a-node (Redelings-Suchard) flavours.  The kernel's H-R already
 *  includes the target ratio; the neighbourhood-SELECTION probability cancels
 *  because AlignSubtree leaves the topology unchanged (same symmetry argument
 *  as NNI/PG), so every flavour shares this identical accept. */
async function proposeAlignSubtree(
    rng: ForkedRng,
    nodes: Set<Node>,
    rootNode: Node,
    orderedLeaves: Node[],
    history: History,
    params: TKF92Params,
    bandWidth: Integer,
    priorLogProb: (h: History) => Real,
    /** F3.2 Stage C — see tryAlignSubtree. */
    currentExtra: Map<string, StateSlot> = emptyExtraState(),
    /** #76 — propagate the length cap into the kernel (early over-length reject). */
    maxProposalSeqLen: number = Infinity,
    /** #145B: per-chain target config (absent ⇒ base TKF92). */
    targetConfig?: TargetConfig,
    /** DP-6 column-changing repair (absent ⇒ no repair, bit-identical pre-DP-6). */
    repair?: RepairAccept,
    /** F2.5b S-1 pinned realign: when present, confine the realign to the term's pinned span
     *  AND relabel (not re-seat) the partition.  Absent ⇒ full-region realign (bit-identical). */
    envProposers?: RealignEnvProposers,
): Promise<MoveProposal> {
    let proposed: History, logHR: Real, breakdown: AlignSubtreeBreakdown;
    try {
        [proposed, logHR, breakdown] = await AlignSubtree(
            rng, nodes, rootNode, orderedLeaves, history, bandWidth, params,
            envProposers?.proposeEnvCoords, envProposers?.logEnvCoordsProposalProb, maxProposalSeqLen, targetConfig,
        );
    } catch (e) {
        if (e instanceof NoTracebackPathError) {
            return { proposed: history, acceptDraw: undefined, logHR: -Infinity };
        }
        throw e;
    }
    if (!isValidHistory(proposed)) {
        const reasons: string[] = [];
        isValidHistory(proposed, { logger: m => reasons.push(m) });
        throw new Error(`AlignSubtree returned an invalid history (kernel bug). Reasons: [${reasons.join('; ')}]`);
    }
    if (Number.isNaN(logHR)) {
        throw new Error(`AlignSubtree returned NaN logHR (kernel bug).`);
    }
    // Pinned S-1 proposals with zero reverse-envelope support are already certain
    // rejections. Their midpoint can extend outside the pinned span, where the
    // span-only partition relabel is undefined. Do not score that unreachable
    // state. Keep the usual final accept draw (the pinned relabel draws no RNG),
    // and leave every finite-support proposal on the existing path.
    if (envProposers?.relabelPartition && logHR === -Infinity) {
        return { proposed: history, acceptDraw: Util.log(rng()), logHR, breakdown };
    }
    // `nodes` is non-empty for any realign — forward it as the born-only repair's PRESENCE gate so
    // the TKF-DP repair runs (re-draw the CREATED columns' keys, recovered by diffing the histories;
    // `\secref{tkfdp-column-changing}`).  S-1 EXCEPTION: a PINNED realign (`envProposers` present)
    // preserved the partition, so the repair must RELABEL — pass `undefined` so `repairBookkeeping`
    // does the key-preserving relabel (logHR 0) instead of a born-only re-draw that would re-seat a
    // length-changing realign's shifted columns.
    return buildAlignProposal(rng, history, proposed, logHR, breakdown, priorLogProb, currentExtra, repair, envProposers ? undefined : nodes, envProposers?.relabelPartition, params);
}

/** Single-branch alignment Gibbs resample (Holmes-Bruno 2001).  Picks a
 *  uniform random branch (u,v) and resamples its pairwise alignment via the
 *  AlignSubtree kernel (profile-vs-profile Forward).  No SampleSubtree — this
 *  ALWAYS fires the single-branch neighbourhood, which the random-subtree path
 *  (`tryAlignSubtree`) discards via its `leaves >= 2` guard. */
export async function tryAlignBranchProposal(
    rng: ForkedRng,
    history: History,
    params: TKF92Params,
    bandWidth: Integer,
    priorLogProb: (h: History) => Real,
    currentExtra: Map<string, StateSlot> = emptyExtraState(),
    maxProposalSeqLen: number = Infinity,
    /** #145B: per-chain target config (absent ⇒ base TKF92). */
    targetConfig?: TargetConfig,
    /** DP-6 column-changing repair (absent ⇒ no repair, bit-identical pre-DP-6). */
    repair?: RepairAccept,
    /** F2.5b "real S-1": the term that pins the realign envelope (its
     *  {@link LogTargetTerm.proposeRealignAnchors}).  When present, the realign is confined to a
     *  PARTITION-PRESERVING span on the chosen branch; if that branch has no span, the move is a
     *  NO-OP (it must NOT realign full-envelope).  Absent ⇒ ordinary full-branch Holmes-Bruno. */
    anchorTerm?: LogTargetTerm,
): Promise<MoveProposal> {
    // CANONICAL (sorted-BranchKey) order — the branch is rng-selected, so the list must be a
    // pure function of tree CONTENT, not Set insertion order (2026-07-14 resume bug).
    const branches = Array.from(history.tree).sort((p, q) => p - q);
    if (branches.length === 0) return { proposed: history, acceptDraw: undefined };
    const [u, v] = parseBranch(branches[Math.floor(rng() * branches.length)]);
    const region = new Set<Node>([u, v]);
    let envProposers: RealignEnvProposers | undefined;
    if (anchorTerm?.proposeRealignAnchors) {
        // Draw the pinned span (one rng draw) BEFORE the realign.  null ⇒ this branch has no
        // realignable span ⇒ no-op (a full-envelope realign here would move a coupled column).
        const ep = anchorTerm.proposeRealignAnchors({ history, extra: currentExtra }, region, rng);
        if (!ep) return { proposed: history, acceptDraw: undefined };
        envProposers = ep;
    }
    return proposeAlignSubtree(
        rng, region, u, [v], history, params, bandWidth, priorLogProb, currentExtra, maxProposalSeqLen, targetConfig, repair, envProposers,
    );
}

/** Backward-compat {@link MoveOutcome} wrapper for {@link tryAlignBranchProposal} (test/direct callers). */
export async function tryAlignBranch(
    rng: ForkedRng, history: History, params: TKF92Params, bandWidth: Integer,
    priorLogProb: (h: History) => Real, currentExtra: Map<string, StateSlot> = emptyExtraState(),
    maxProposalSeqLen: number = Infinity, targetConfig?: TargetConfig, repair?: RepairAccept, anchorTerm?: LogTargetTerm,
): Promise<MoveOutcome> {
    return kernelAccept(await tryAlignBranchProposal(rng, history, params, bandWidth, priorLogProb,
        currentExtra, maxProposalSeqLen, targetConfig, repair, anchorTerm), history);
}

/** Three-branch around-a-node alignment resample (Redelings-Suchard /
 *  BAli-Phy `sample_node`).  Picks a uniform random degree-3 internal node m
 *  and jointly resamples the three pairwise alignments incident to m via the
 *  AlignSubtree kernel (m's residues marginalised through the Felsenstein
 *  profiles).  No SampleSubtree — this ALWAYS fires the 3-branch star. */
export async function tryAlignNodeProposal(
    rng: ForkedRng,
    history: History,
    params: TKF92Params,
    bandWidth: Integer,
    priorLogProb: (h: History) => Real,
    currentExtra: Map<string, StateSlot> = emptyExtraState(),
    maxProposalSeqLen: number = Infinity,
    /** #145B: per-chain target config (absent ⇒ base TKF92). */
    targetConfig?: TargetConfig,
    /** DP-6 column-changing repair (absent ⇒ no repair, bit-identical pre-DP-6). */
    repair?: RepairAccept,
    /** F2.5b pinned realign: the term that pins the realign envelope (its
     *  {@link LogTargetTerm.proposeRealignAnchors}).  When present, the 3-star realign is
     *  confined to a PARTITION-PRESERVING span (the {m,a,b,c} region must have a coupled
     *  match-pin pair); if not, the move is a NO-OP.  Absent ⇒ ordinary full 3-star. */
    anchorTerm?: LogTargetTerm,
): Promise<MoveProposal> {
    // CANONICAL (sorted-node) order: `m` is rng-selected and the neighbour triple {a,b,c}
    // drives the 3-star realign, so both lists must be a pure function of the tree's CONTENT,
    // not of Set/Map iteration (insertion) order — otherwise a checkpoint/resume reconstruction
    // of the same tree (rebuilt in a different insertion order) selects a different node / orders
    // the 3-star differently and breaks bit-identical continuation (2026-07-14).
    const internal: Node[] = [];
    for (const n of GetTreeNodes(history.tree)) {
        if (degree(n, history.tree) === 3) internal.push(n);
    }
    internal.sort((p, q) => p - q);
    if (internal.length === 0) return { proposed: history, acceptDraw: undefined };
    const m = internal[Math.floor(rng() * internal.length)];
    const nb: Node[] = [];
    for (const bk of history.tree) {
        const [a, b] = parseBranch(bk);
        if (a === m) nb.push(b); else if (b === m) nb.push(a);
    }
    if (nb.length !== 3) return { proposed: history, acceptDraw: undefined };
    nb.sort((p, q) => p - q);
    const [a, b, c] = nb;
    const region = new Set([m, a, b, c]);
    let envProposers: RealignEnvProposers | undefined;
    if (anchorTerm?.proposeRealignAnchors) {
        // Draw the pinned span over the WHOLE 3-star region (a pin is a coupled column present
        // at all of m,a,b,c).  null ⇒ no realignable span here ⇒ no-op (a full-envelope realign
        // would move a coupled column).
        const ep = anchorTerm.proposeRealignAnchors({ history, extra: currentExtra }, region, rng);
        if (!ep) return { proposed: history, acceptDraw: undefined };
        envProposers = ep;
    }
    return proposeAlignSubtree(
        rng, region, a, [b, c], history, params, bandWidth, priorLogProb, currentExtra, maxProposalSeqLen, targetConfig, repair, envProposers,
    );
}

/** Backward-compat {@link MoveOutcome} wrapper for {@link tryAlignNodeProposal} (test/direct callers). */
export async function tryAlignNode(
    rng: ForkedRng, history: History, params: TKF92Params, bandWidth: Integer,
    priorLogProb: (h: History) => Real, currentExtra: Map<string, StateSlot> = emptyExtraState(),
    maxProposalSeqLen: number = Infinity, targetConfig?: TargetConfig, repair?: RepairAccept, anchorTerm?: LogTargetTerm,
): Promise<MoveOutcome> {
    return kernelAccept(await tryAlignNodeProposal(rng, history, params, bandWidth, priorLogProb,
        currentExtra, maxProposalSeqLen, targetConfig, repair, anchorTerm), history);
}

// `tryPruneGraftMove` and `slideNodeMove` were deleted in the reattach rewire:
// EVERY Mode-1 reattachment move now routes through `reattachMTM` (Stage 2:
// pruneGraft/pruneGraftAlign/slideNode/slideNodeAlign; Stage 3: nni/nniAlign via
// the symmetric `nn` attach policy) — see the dispatch arms in `runMCMC`.  The
// attachment policies survive as reattachMTM inputs: `uniformAttachmentProposal`
// (PG/PGA), `distanceWeightedAttachmentProposal` (slide), `nnAttachmentProposal`
// (NNI).  The old node-first NNI selection (via `nniOnly`) is gone — it was the
// asymmetric one; `enumerateAttachmentCandidates` now throws if asked for it.

/** Standard normal via Box–Muller (consumes two rng draws). */
function standardNormal(rng: RandomNumberGenerator): Real {
    let u = rng(); while (u <= 0) u = rng();
    return Math.sqrt(-2 * Util.log(u)) * Util.cos(2 * Math.PI * rng());
}


// ── Time-valid slide, REATTACHMENT-PARAMETER multiple-try (\secref{timevalidreattach}) ──
//
// The single-try slide and the edge-MTM draw the reattachment age+rates blindly
// from the prior → the #103 length bottleneck.  This move samples the alignment
// a_mx ONCE (one Forward at an auxiliary driver θ_I) and multiple-tries the
// reattachment PARAMETERS θ=(t_m, ρ_mn, ρ_mx) conditional on a_mx (re-score, NO DP
// per candidate), selecting θ_J ∝ W.  Acceptance (\eqref{eq:timevalidreattachacc},
// DB-derived + INDEPENDENTLY verified — doc/archive/proposals/timevalid-length-resample.md):
//     A = min(1, ΣW_F/ΣW_R · Q_R/Q_F · |B_valid|/|B_valid'|).
// Inherit ρ_ik:=ρ_ij AND ρ_lm:=ρ_ln (both directions): this is what makes the
// reverse reach the start exactly (the discarded ρ_jk,ρ_jx,ρ_ln are recreated by
// the involution ρ_jk↔ρ_mn, ρ_jx↔ρ_mx + the inherited carries).  Four DB guards
// (the independent verifier's FLAG 1–4): (1) W = full-target re-score with a_mx
// FIXED, Q_F OUTSIDE ΣW (else the alignment is double-counted); (2) full envelope
// so Q_R>0; (3) reverse-reachability ((i,k)∈B_valid(τ''), window>0, else reject);
// (4) the two inherits.  K=1 collapses to the single-try slide.  (Per-candidate
// re-score is the full Felsenstein for now; the exact O(M·|A|²) factorisation — root
// the profiles of the l/n/x subtrees once, combine at m — is the perf layer, bit-
// identical-gated, added next.)
// `tryTimeValidSlideReattachMTM` was DELETED in the Stage 4 reattach rewire.  It
// was the alignment-CONDITIONED reattachment-parameter MTM (sample a_mx once via
// one DP, then multiple-try θ=(t_m,ρ_mn,ρ_mx) conditional on that fixed alignment,
// peeled re-scoring to avoid K DPs).  Alignment-conditioned MTM moves DON'T MIX
// (empirically), which is the whole reason this rewire consolidates everything
// onto the alignment-MARGINAL `reattachMTM` (its w_z weight integrates the
// alignment out).  The peeled-likelihood scorers it relied on
// (`makePeeledLogSub`/`makePeeledLogIndel`) were deleted with it.  Mode-2 topology
// is served by the realigning time-valid slide (dated `reattachMTM`).

/**
 * `\slicebranch` (\secref{slicesample}): univariate slice sampling of one
 * branch length (Gibbs; accepts with probability one).  Runs `sliceSample` on
 * `t = log ℓ_b` for a chosen branch `b`, with the Jacobian-folded full
 * conditional `g̃(t) = log π(H | ℓ_b = e^t) + t` evaluated per slice step from
 * the untempered `logIndel + logSub` plus the prior.  Because only ℓ_b varies,
 * the substitution side is PEELED to `b` (`makePeeledLogSub`): the two endpoint
 * Felsenstein profiles are precomputed once and each evaluation re-scores only
 * `b`'s columns (`O(cols·A²)` vs a full `O(M·N·A²)` pruning), bit-identical to
 * the full re-score (~1e-13).  The indel side is the exact `computeLogIndel`
 * (the per-branch gap saving is negligible against the substitution cost).
 *
 * Returns a Gibbs `MoveOutcome` (`accepted: true`, `logHR: 0`); the runner
 * adopts the new length via `proposedExtra`'s canonical branch-length slot.
 * `branch` defaults to a uniform random branch; the tests pin a specific one.
 */
export function sliceBranchMoveProposal(
    rng: RandomNumberGenerator,
    history: History,
    params: TKF92Params,
    priorLogProb: (h: History) => Real,
    w: number = 1,
    m: number = 10,
    currentExtra: Map<string, StateSlot> = emptyExtraState(),
    branch?: BranchKey,
): MoveProposal {
    // CANONICAL (sorted-BranchKey) order for the rng-selected branch — content-derived, not
    // Set insertion order, so checkpoint/resume selects the same branch (2026-07-14).
    const branches = Array.from(history.tree).sort((p, q) => p - q);
    if (branches.length === 0) return { proposed: history, acceptDraw: undefined };
    const bk = branch ?? branches[Math.floor(rng() * branches.length)];
    const ell0 = history.branchLength.get(bk);
    if (ell0 === undefined || !(ell0 > 0)) return { proposed: history, acceptDraw: undefined };

    const withEll = (ell: number): History => {
        const newBL = new Map(history.branchLength);
        newBL.set(bk, ell);
        return { ...history, branchLength: newBL };
    };
    // Peel the substitution likelihood to b = (bu,bv): `makeTKFLogLikelihoodComponents`
    // roots every column at `GetTreeNodes(tree)[last]` and re-prunes the whole tree
    // per length; since only ℓ_b varies, precompute the two endpoint profiles once
    // (`makePeeledLogSub`) and re-score only b's columns per length, bit-identical to
    // the full re-score (~1e-13).  Indel stays the exact untempered `computeLogIndel`.
    const untempered: TKF92Params = { ...params, temperature: 1, temperatureSub: 1, temperatureIndel: 1 };
    const rootNode = canonicalRoot(history.tree);   // stable content-determined root (resume-safe)
    const [bu, bv] = parseBranch(bk);
    const peel = makePeeledLogSub(history, params.sub, bu, bv, rootNode);
    // g̃(t) = logL(H | ℓ_b = eᵗ) + log prior + t, with the +t Jacobian for the
    // log-length coordinate.  Non-positive / non-finite lengths score −∞.
    const gtilde = (t: number): number => {
        const ell = Util.exp(t);
        if (!(ell > 0) || !Number.isFinite(ell)) return -Infinity;
        const hT = withEll(ell);
        const score = peel.evaluate(ell) + computeLogIndel(hT, untempered) + priorLogProb(hT) + t;
        return Number.isFinite(score) ? score : -Infinity;
    };

    const tNew = sliceSample({ logDensity: gtilde }, Util.log(ell0), w, m, rng);
    const ellNew = Util.exp(tNew);
    const h_prime = withEll(ellNew);
    return {
        proposed: h_prime, kind: 'gibbs', logHR: 0,
        proposedExtra: withBranchLengthSlot(currentExtra, currentExtra, h_prime),
    };
}

/** Backward-compat {@link MoveOutcome} wrapper for {@link sliceBranchMoveProposal} (Gibbs; test/direct callers). */
export function sliceBranchMove(
    rng: RandomNumberGenerator, history: History, params: TKF92Params, priorLogProb: (h: History) => Real,
    w: number = 1, m: number = 10, currentExtra: Map<string, StateSlot> = emptyExtraState(), branch?: BranchKey,
): MoveOutcome {
    return kernelAccept(sliceBranchMoveProposal(rng, history, params, priorLogProb, w, m, currentExtra, branch), history);
}

/** Orient a target branch for a `pruneGraftAlignForward` call, mirroring
 *  `proposeAttachmentPoint`: `i` = the non-x neighbour of `j` whose subtree
 *  (with the `(j,nb)` edge cut) contains a target endpoint, `k` = the other
 *  non-x neighbour, `l` = the target endpoint reachable from `j`.  Returns null
 *  for a branch that cannot be oriented (should not happen for a non-x-side,
 *  non-j-incident branch). */
export function orientGibbsTarget(
    tree: Tree, j: Node, x: Node, neighbours: Node[], targetBranch: BranchKey,
): { i: Node; k: Node; l: Node; n: Node } | null {
    const [tA, tB] = parseBranch(targetBranch);
    let i: Node | null = null;
    for (const nb of neighbours) {
        if (nb === x) continue;
        const reach = reachableFromExcludingEdge(tree, nb, makeBranchKey(j, nb));
        if (reach.has(tA) || reach.has(tB)) { i = nb; break; }
    }
    if (i === null) return null;
    const k = neighbours.find(nb => nb !== i && nb !== x);
    if (k === undefined) return null;
    const reachFromJ = reachableFromExcludingEdge(tree, j, targetBranch);
    if (reachFromJ.has(tA)) return { i, k, l: tA, n: tB };
    if (reachFromJ.has(tB)) return { i, k, l: tB, n: tA };
    return null;
}


/** LogNormal-MULTIPLIER pendant proposal `q` for {@link reattachMTM} (\spraPendantMTM).
 *  The resampled pendant is the CURRENT pendant length scaled by a logNormal multiplier
 *  `ℓ' = ℓ · exp(σ·N(0,1))` — a STATE-DEPENDENT (scale-tracking) proposal.  This REPLACES the
 *  old fixed-rate `Exp(rate)` draw whose `rate` had to be a run constant (`1/mean-branch-length`)
 *  to stay symmetric; that run constant was derived from the INITIAL history and so DRIFTED on a
 *  checkpoint/resume (the resumed "initial" history is the evolved checkpoint) — breaking
 *  bit-identical continuation (2026-07-14).  The multiplier fixes BOTH concerns at once:
 *   - Resume-stable: the scale is the CURRENT pendant (restored exactly on resume) and σ is a
 *     data-INDEPENDENT constant, so NO run constant depends on the initial state — nothing to
 *     persist, and a fresh vs resumed run is bit-identical.
 *   - DB-correct per direction: the reverse move (at H′) scales the pendant present THERE, and
 *     the reattachMTM home/reverse weight evaluates the density with THAT source
 *     (`logNormalMultiplierLogDensity(ℓ_jx, ℓ_mx, σ)`), NOT the forward source.  The multiplier's
 *     inversion symmetry (`log(1/m) = −log m` ⇒ the squared-log term is identical both ways)
 *     leaves exactly the `−log ℓ` Jacobian as the net direction-dependent Hastings term. */
export function logNormalMultiplierSample(rng: RandomNumberGenerator, source: number, sigma: number): number {
    // Util.exp/Util.log (NOT raw Math.*): the pendant length feeds the chain's accept ratio, so it
    // is on the bit-exact determinism seam (cross-platform / WASM parity) — detmath-seam-guard.
    return source * Util.exp(sigma * standardNormal(rng));
}
/** `log q(target | source)` for the logNormal multiplier `target = source·exp(σ·N(0,1))` —
 *  i.e. `log(target) ∼ N(log source, σ)`, so the density in target-space carries the `−log target`
 *  Jacobian.  Returns `−∞` on a non-positive length (out of support). */
export function logNormalMultiplierLogDensity(target: number, source: number, sigma: number): number {
    if (!(target > 0) || !(source > 0)) return -Infinity;
    const z = (Util.log(target) - Util.log(source)) / sigma;
    return -Util.log(target) - Util.log(sigma) - 0.5 * Util.log(2 * Math.PI) - 0.5 * z * z;
}

/** Default log-space step σ for the {@link reattachMTM} logNormal-multiplier pendant proposal —
 *  DATA-INDEPENDENT (the proposal scale comes from the current pendant it multiplies).  σ=1 spans
 *  ≈e^±1 = 0.37–2.7× at 1σ.  Tunable via `--pendant-sigma` (mixing only; never affects the target). */
export const DEFAULT_PENDANT_SIGMA = 1.0;

/** Pendant-length policy for {@link reattachMTM}: inherit ℓ_jx (q degenerate, no Hastings term)
 *  or resample ℓ_mx as a logNormal MULTIPLIER of the current pendant (`ℓ_mx = ℓ_jx·exp(σ·N(0,1))`;
 *  see {@link logNormalMultiplierSample}).  `sigma` is the log-space step (data-independent). */
export type PendantPolicy = 'inherited' | { sigma: number };

/** Options for {@link reattachMTM} — the unified reattachment move
 *  (\secref{prunegraftalign}: \pgmtm/\pgamtm). */
export interface ReattachOpts {
    realign: boolean;              // true ⇒ \pgamtm (w_z weight); false ⇒ \pgmtm
    /** F2.10 Part 1 (\secref{minimalrealignenvelope}): when true AND `realign` is true,
     *  the single-target Mode-1 reattachment DOWNGRADES to the non-realigning \prunegraft
     *  (PGA→PG / NNIA→NNI) whenever the sampled attachment's pendant homology is fully
     *  cross-topology-persistent ({@link allMatchesPersistent}) — i.e. the realign would
     *  do no new work.  DB-safe: PG/NNI are already DB-validated, so the downgraded move
     *  adds no new acceptance math; the only effect is a (rare, conservative) skip of a
     *  no-op realign.  Ignored in the batched (BMTR) and dated single-target paths.
     *  Default (unset) = OFF, keeping the existing chains byte-identical. */
    realignOnlyWhenNecessary?: boolean;
    /** F2.10 Part 2 (\secref{minimalrealignenvelope}): when true AND `realign` is true, the
     *  single-target Mode-1 PGA/NNIA realign uses the MINIMAL realign envelope — it pins the
     *  cross-topology-persistent matches (via {@link crossTopologyPersistentPinColumns},
     *  re-resolved per frame) and only re-samples the disturbed span between pins, instead of
     *  realigning the whole pendant.  DB-critical: the pin set is a pure function of the
     *  invariant attachment and is threaded IDENTICALLY into the forward and reverse density.
     *  Ignored in the batched (BMTR) / dated / deferred-pendant paths (v1 scope).  Default
     *  (unset) = OFF ⇒ `envcoords=null` ⇒ BIT-IDENTICAL to today. */
    minimalRealignEnvelope?: boolean;
    /** DISCRIMINATING-PIN erosion depth (N).  With `minimalRealignEnvelope`, erode a pinnable column if a
     *  non-persistent column lies within ±N of it — frees the disturbed-region boundary (where the realign
     *  contends) while keeping the deep-interior pins.  A dial from minimal-env (N=0, un-eroded ⇒ bit-identical)
     *  to full-env (N large ⇒ nothing survives).  DB inherited (deterministic per-frame ⇒ reverse env from h').
     *  Default 0. */
    minimalEnvFlankErode?: number;
    K: number;                     // length-tuple tries on the one target branch
    pendant: PendantPolicy;
    /** Attachment policy (\secref{attachpolicy}):
     *  - `'uniform'`: symmetric uniform pick over the reduced-tree candidate
     *    branches (no Hastings term — matches the validated PG/PGA base);
     *  - `'nn'`: symmetric nearest-neighbour interchange (NNI/NNIA) — uniform over
     *    the 2(n-3) interchanges ({@link nnAttachmentProposal}), ratio 1.  Enabled
     *    by Mode-1 degree-2 suppression; replaces the old node-first NNI selection;
     *  - {@link DistanceWeightConfig}: distance-weighted reach-d slide, with the
     *    exact `log Z_fwd − log Z_rev` normalizer ratio
     *    ({@link distanceWeightedAttachmentProposal}). */
    attach: 'uniform' | 'nn' | DistanceWeightConfig | LikelihoodWeightConfig;
    /** Mode-2 dated coordinate (\secref{timingwrapper}): derive lengths from node
     *  times × clock rates (scheme iii), Mode-2 prior via `terms`, `|B_valid|` attach
     *  count.  `reach`=∞ ⇒ single-try slide; finite ⇒ reach-d.  Reads times/rates/root
     *  from `currentExtra`; ignores `attach`. */
    dated?: { ucln: { logMean: Real; logSd: Real }; reach: number;
              /** When set, select the time-valid target edge ∝ exp(beta·carried-homology
               *  logSub) instead of uniformly — the Mode-2 likelihood-guided slide.  The
               *  selection-Hastings then uses the importance ratio over the time-valid sets,
               *  which reduces to the uniform |fwdSet|/|revSet| count ratio at beta→0. */
              attachLikelihood?: { beta: number } };
    /** EvolBrew 0D: when set, capture the FORWARD attachment-selection trajectory
     *  (candidates + logits + chosen index) into {@link MoveOutcome.reattachTrace} for
     *  the neural-proposal trajectory logger.  Only the likelihood-weighted (Mode-1)
     *  policy populates it — via a SINK filled from the already-computed logits, no extra
     *  rng.  Unset (every existing dispatch) ⇒ no sink, no trace, bit-identical. */
    logTrajectory?: boolean;
    /** BMTR (\secref{batchreattach}): when set, run the BATCHED product-space mode — the
     *  whole candidate-branch set of ONE prune is the multiple-try trial set (instead of the
     *  single-target `K` length-tries on one `attach`-chosen branch).  `N` ≥ |candidates| ⇒
     *  EXHAUSTIVE (every branch once, the external `g` inert); `N` < |candidates| ⇒ SUBSAMPLED
     *  (draw `N` ∝ `g`, the normaliser ratio folded into `logQ`).  `external` is the branch
     *  surrogate (`'carried'` = exp(β·s_sub) via the carried-CLV scorer, default; `'uniform'`);
     *  `reach` restricts the candidate set by graph distance (symmetric ⇒ DB-preserving).
     *  Composes with `dated` (the batched time-valid slide).  When set, `attach`/`K` are
     *  ignored (the batched trial set replaces the single-branch selection).  See the
     *  batched-mode block in {@link reattachMTM} and the {@link batchReattachMTM} alias. */
    batch?: { N: number; external: 'carried' | 'uniform'; beta?: number; reach?: number;
              /** M3b deferred-pendant (\secref{deferredpendant}): score each candidate by the pendant
               *  MARGINAL `deferredWeight` (getLogForward-based) instead of the sampled-pendant
               *  `logLHPrime − logProbAlignFwd`, and use the winner's already-sampled pendant (the exact
               *  AlignNodes conditional).  The Rao-Blackwellisation of the pendant within reattachMTM's
               *  involution — DB-identical to plain BMTR for single-state-path pendants, and the exact
               *  target marginal otherwise.  Requires `realign:true`. */
              deferPendant?: boolean;
              /** M3b Phase B: the batched pendant-Forward impl for `deferPendant` (score N candidates'
               *  marginals in ONE dispatch).  Omitted ⇒ the TS-loop reference (bit-identical). */
              deferBatchImpl?: BatchForwardImpl };
}

/** `reattachMTM` — the unified single-target × K-try reattachment MTM
 *  (\secref{prunegraftalign}).  `realign=true` is \pgamtm scored by the
 *  augmented-target **w_z** weight (DB-validated, `_stat_db_pga_mtm_wz`):
 *    log W      = (logLHPrime − logProbAlignFwd) + prior(H')
 *               + destLiftSum + log ℓ_ln − logProbMidFwd − log q(ℓ_mx)
 *    log W_home = (logLHistory − logProbAlignRev) + prior(H)
 *               + srcLiftSum + log ℓ_ik − logProbMidRev − log q(ℓ_jx)
 *  i.e. the single-target Liu–Liang–Wong pendant-resample MTM structure with the (★)
 *  weight (logLHPrime − p₂ − h₁) replaced by the w_z augmented-target form (the pendant
 *  marginalised via the keystone, the destination path-lifts carried as target
 *  factors).  `q` degenerate ⇒ inherited pendant ⇒ the q terms drop.
 *
 *  The attachment-selection Hastings term `log q(reverse) − log q(forward)` is
 *  supplied by `opts.attach` (\secref{attachpolicy}) and ADDED to the MTM accept:
 *  `'uniform'` → 0 (symmetric); reach-d → exact `log Z_fwd − log Z_rev`
 *  ({@link distanceWeightedAttachmentProposal}).  The `(j,x)` prune is symmetric (j and
 *  the slid node m=j are both degree-3), and the offset/length correction rides in the
 *  w_z weight via `log ℓ_ln`/`log ℓ_ik`, so the attachment term is the complete extra
 *  factor.  (NNI attachment is deferred to the degree-2 suppression refactor —
 *  `doc/proposals/mode1-degree2-suppression.md` — where it is symmetric by construction.) */
export async function reattachMTMProposal(
    rng: ForkedRng,
    history: History,
    params: TKF92Params,
    bandWidth: Integer,
    priorLogProb: (h: History) => Real,
    maxProposalSeqLen: number,
    opts: ReattachOpts,
    /** Stage 2: the chain's current `ChainState.extra`.  Used ONLY as the base
     *  map for the accepted `proposedExtra` so non-branch-length slots (F5.5
     *  sampled params: `indel.multiplier`, `gtr.*`, `rates.*`) survive a
     *  topology accept — the runner REPLACES `currentExtra` wholesale on accept,
     *  so an empty base would silently wipe sampled params.  Default empty keeps
     *  the direct DB-test callers bit-identical (those carry no extra slots).
     *  (Correction of an obsolete note: reattachMTM DOES invoke `onHistoryProposed`
     *  for K=1 — it folds the hook's `logHR` into the accept ratio and merges its
     *  extra-patch into the accepted `proposedExtra`; see the `terms` param below
     *  and the hook block at the accept test.  Mode-2 disables Mode-1 PG/PGA via
     *  `runMCMC` guards.) */
    currentExtra: Map<string, StateSlot> = emptyExtraState(),
    /** F5.5 `onHistoryProposed` terms.  The hook fires once on the SELECTED
     *  candidate (conditional on the proposed topology) and its `logHR` folds
     *  into the accept ratio, with its extra-patch applied on accept — exactly
     *  as `tryPruneGraftMove` does, so the rerouted PG/PGA keep firing it.
     *  No-op (zero rng) when no term defines the hook → bit-identical. */
    terms: LogTargetTerm[] = [],
): Promise<MoveProposal> {
    // Structural / zero-density reject in pure-proposal form: no accept draw taken ⇒ `kernelAccept`
    // rejects without consuming RNG, and `logHR` stays undefined (so the runner does not push it).
    const rejectP = (proposed?: History): MoveProposal => ({ proposed: proposed ?? history, acceptDraw: undefined });
    const K = Math.max(1, Math.floor(opts.K));
    const pend = opts.pendant;
    // K=1 + hook ≡ the old single-try PGA+hook (DB-validated by inheritance,
    // Gate 1).  Multiple-try (K>1) + hook composes an auxiliary draw with the MTM
    // length-selection — plausibly DB-OK but UNVALIDATED and unused in production
    // (no production term defines the hook); fail loudly rather than guess.
    const hasHook = terms.some(t => t.onHistoryProposed);
    if (!opts.batch && hasHook && K > 1) {
        throw new Error(
            `reattachMTM: onHistoryProposed hook + K=${K}>1 (multiple-try) is not ` +
            `DB-validated.  Use K=1 (the rerouted PG/PGA/slide moves), route the term ` +
            `through a dated/Mode-2 move, or DB-validate the MTM+hook composition first.`,
        );
    }
    // The logNormal-multiplier pendant proposal: draw ℓ_mx = source·exp(σ·N) scaling the CURRENT
    // pendant `source`, and its `log q(target | source)` density (the reverse home weight uses
    // `source = ℓ_mx`, the pendant present at H′ — DB-correct per direction; see PendantPolicy).
    const pendSigma = pend === 'inherited' ? NaN : pend.sigma;
    const drawMx = (source: number): number => pend === 'inherited' ? source : logNormalMultiplierSample(rng, source, pendSigma);
    const logQ = (target: number, source: number): number => pend === 'inherited' ? 0 : logNormalMultiplierLogDensity(target, source, pendSigma);

    // Resolve the attachment policy (\secref{attachpolicy}).  `uniform` is symmetric
    // (no Hastings term); reach-d supplies the exact `log Z_fwd − log Z_rev` via
    // `logHRContribution` below.  (NNI is deferred to the degree-2 suppression
    // refactor, where it becomes the plain symmetric edge-first move.)
    const nniOnly = false;
    // F5.5 Extension I (\secref{pluggableattach}): term-supplied regraft candidate FILTERS
    // (predicate) + additive SCORERS (residual f_θ).  Both collected from the terms exactly
    // like the filters; empty on every production term ⇒ bit-identical.
    const candidateFilters: ((ctx: AttachFilterCtx) => boolean)[] =
        (terms ?? []).flatMap(t => t.attachmentPolicy?.candidateFilter ? [t.attachmentPolicy.candidateFilter] : []);
    const candidateScorers: ((ctx: AttachScorerCtx) => Real)[] =
        (terms ?? []).flatMap(t => t.attachmentPolicy?.candidateScorer ? [t.attachmentPolicy.candidateScorer] : []);

    const attachmentProposal: AttachmentProposal =
        opts.attach === 'uniform' ? uniformAttachmentProposal
        : opts.attach === 'nn' ? nnAttachmentProposal
        : (opts.attach as LikelihoodWeightConfig).kind === 'likelihood'
            ? likelihoodWeightedAttachmentProposal(params, (opts.attach as LikelihoodWeightConfig).beta, candidateScorers)
        : distanceWeightedAttachmentProposal(opts.attach as DistanceWeightConfig);

    // Mode-2 (dated) likelihood-guided edge score `β·s + Σ f_θ`, mirroring the Mode-1
    // `withResidual`: the additive residual is injected IDENTICALLY on the dated forward
    // (fwdSet scoring) AND reverse (revSet scoring) enumeration, so it enters the
    // importance-selection ratio's forward and reverse normalisers symmetrically.  Empty
    // scorer list ⇒ returns exactly `scoreCarriedEdge` (β·s) ⇒ bit-identical.  `sSubst`
    // in the ctx is β-LESS (matches the Mode-1 ctx), from `scoreCarriedEdgeSub`.
    const scoreDatedEdge = async (
        base: History, beta: number, jj: Node, xx: Node, ci: Node, cl: Node, cn: Node, targetBranch: BranchKey,
    ): Promise<Real> => {
        const s = await scoreCarriedEdgeSub(params, base, jj, xx, ci, cl, cn, targetBranch);
        const bs = Number.isFinite(s) ? beta * s : -Infinity;
        if (candidateScorers.length === 0 || !Number.isFinite(bs)) return bs;
        const ctx: AttachScorerCtx = {
            contracted: base.tree, root: rootOfHistory(base), j: jj, x: xx,
            edge: { l: cl, n: cn }, sSubst: s, history: base,
        };
        let acc = bs;
        for (const f of candidateScorers) acc += f(ctx);
        return Number.isFinite(acc) ? acc : -Infinity;
    };

    // Select (i,j,x,k,l,n) + the forward target.  Mode-1: the attachment policy.
    // Mode-2 (dated): prune an internal non-root degree-3 node and pick ONE time-valid
    // target edge (single-target, exclude-self), mirroring `tryTimeValidSlideMove`.
    let i: Node, j: Node, x: Node, k: Node, l: Node, n: Node;
    let datedCtx: {
        nodeTimes: Map<Node, Real>; clockRates: Map<BranchKey, Real>; root: Node;
        M: Real; S: Real; fwdSet: TimeValidEdge[];
        // Mode-2 likelihood-guided selection state (undefined ⇒ uniform count-ratio path).
        likBeta?: number; fwdScores?: Real[]; fwdChosenIdx?: number;
        // Extension I: pruned-subtree leaves for the reverse candidate filter (null ⇒ no filter).
        xLeaves?: Set<Node> | null;
    } | null = null;
    let att: AttachmentPoint | null = null;   // Mode-1 attachment point (null for dated)
    let selectionSink: AttachmentSelectionSink | undefined;  // 0D trajectory sink (logTrajectory only)
    // BMTR batched-mode state (\secref{batchreattach}); null in the single-target mode.  The
    // batched selection fixes ONLY the prune (j,x) [+ i,k,datedCtx for dated]; the candidate
    // branch SET is enumerated in the batched block below (i,k,l,n vary per candidate in
    // Mode-1, so they stay at the −1 placeholders here).
    let batchDatedState: { nodeTimes: Map<Node, Real>; clockRates: Map<BranchKey, Real>; root: Node; tX: Real } | null = null;
    if (opts.batch) {
        if (opts.dated) {
            const nodeTimes = nodeTimesFromState(currentExtra);
            const clockRates = clockRatesFromState(currentExtra);
            const root = rootFromState(currentExtra);
            if (nodeTimes === undefined || clockRates === undefined || root === undefined) {
                throw new Error('reattachMTM batched dated: requires Mode 2 (tree.nodeTimes/clockRates/root).');
            }
            // CANONICAL (sorted) node/child order — content-derived, not Set/Map insertion
            // order — so checkpoint/resume selects the same j,x (2026-07-14 resume bug).
            const internal: Node[] = [];
            for (const v of GetTreeNodes(history.tree)) if (v !== root && degree(v, history.tree) >= 3) internal.push(v);
            internal.sort((p, q) => p - q);
            if (internal.length === 0) return rejectP();
            j = internal[Math.floor(rng() * internal.length)];
            const iParent = Parent(j, history.tree, root);
            if (iParent === null) return rejectP();
            i = iParent;
            const kids = Children(j, history.tree, root).sort((p, q) => p - q);
            if (kids.length !== 2) return rejectP();
            x = kids[Math.floor(rng() * 2)];
            k = kids[0] === x ? kids[1] : kids[0];
            l = -1; n = -1;
            batchDatedState = { nodeTimes, clockRates, root, tX: nodeTimes.get(x)! };
            datedCtx = { nodeTimes, clockRates, root, M: opts.dated.ucln.logMean, S: opts.dated.ucln.logSd, fwdSet: [] };
        } else {
            // CANONICAL (sorted) order — content-derived, not Set/Map insertion order (2026-07-14).
            const internalNodes: Node[] = [];
            for (const v of GetTreeNodes(history.tree)) if (degree(v, history.tree) >= 3) internalNodes.push(v);
            internalNodes.sort((p, q) => p - q);
            if (internalNodes.length < 1) return rejectP();
            j = internalNodes[Math.floor(rng() * internalNodes.length)];
            const neighbours = neighboursOf(j, history.tree).sort((p, q) => p - q);
            if (neighbours.length < 3) return rejectP();
            x = neighbours[Math.floor(rng() * neighbours.length)];
            i = -1; k = -1; l = -1; n = -1;
        }
    } else if (opts.dated) {
        const nodeTimes = nodeTimesFromState(currentExtra);
        const clockRates = clockRatesFromState(currentExtra);
        const root = rootFromState(currentExtra);
        if (nodeTimes === undefined || clockRates === undefined || root === undefined) {
            throw new Error('reattachMTM dated: requires Mode 2 (tree.nodeTimes/clockRates/root).');
        }
        if (hasHook) throw new Error('reattachMTM dated + onHistoryProposed hook is not DB-validated.');
        // CANONICAL (sorted) node/child order — content-derived, not Set/Map insertion order (2026-07-14).
        const internal: Node[] = [];
        for (const v of GetTreeNodes(history.tree)) if (v !== root && degree(v, history.tree) >= 3) internal.push(v);
        internal.sort((p, q) => p - q);
        if (internal.length === 0) return rejectP();
        j = internal[Math.floor(rng() * internal.length)];
        const iParent = Parent(j, history.tree, root);
        if (iParent === null) return rejectP();
        i = iParent;
        const kids = Children(j, history.tree, root).sort((p, q) => p - q);
        if (kids.length !== 2) return rejectP();
        x = kids[Math.floor(rng() * 2)];
        k = kids[0] === x ? kids[1] : kids[0];
        const tX = nodeTimes.get(x)!;
        const ikKey = makeBranchKey(i, k);
        const Tprime = MergeBranches(i, j, k, DeleteBranch(j, x, history)[0])[0];
        const reach = opts.dated.reach;
        const depthsF = Number.isFinite(reach) ? bfsNodeDepths(history.tree, j) : null;
        const nearDepth = (e: TimeValidEdge, d: Map<Node, number>): number =>
            Math.min(d.get(e.parent) ?? Infinity, d.get(e.child) ?? Infinity);
        // Extension I: pruned-subtree leaves (x's side when (j,x) is cut), for the candidate
        // filter; null when no term supplies one (⇒ the filter conjunct is skipped).
        const xLeaves: Set<Node> | null = candidateFilters.length === 0 ? null : (() => {
            const s = new Set<Node>();
            for (const d of Descendants(x, history.tree, j)) if (degree(d, history.tree) === 1) s.add(d);
            return s;
        })();
        const graftOK = (contracted: Tree, e: TimeValidEdge): boolean =>
            xLeaves === null || candidateFilters.every(f => f({
                contracted, root, x, xLeaves, edge: { parent: e.parent, child: e.child }, history,
            }));
        const fwdSet = timeValidEdges(Tprime.tree, nodeTimes, root, tX)
            .filter(e => e.edge !== ikKey && (depthsF === null || nearDepth(e, depthsF) <= reach)
                && graftOK(Tprime.tree, e));
        if (fwdSet.length === 0) return rejectP();
        // Target-edge selection: uniform (one rng draw) OR ∝ exp(beta·carried logSub)
        // over the time-valid set (also one rng draw, via pickProportionalLog) — same
        // rng budget, so resume bit-replay is unchanged.
        const likBeta = opts.dated.attachLikelihood?.beta;
        let eSel: TimeValidEdge; let fwdScores: Real[] | undefined; let fwdChosenIdx: number | undefined;
        if (likBeta !== undefined) {
            fwdScores = await Promise.all(fwdSet.map(e => scoreDatedEdge(history, likBeta, j, x, i, e.parent, e.child, e.edge)));
            fwdChosenIdx = pickProportionalLog(rng, fwdScores);
            if (fwdChosenIdx < 0) return rejectP();  // no scorable edge
            eSel = fwdSet[fwdChosenIdx];
        } else {
            eSel = fwdSet[Math.floor(rng() * fwdSet.length)];
        }
        l = eSel.parent; n = eSel.child;
        datedCtx = { nodeTimes, clockRates, root, M: opts.dated.ucln.logMean, S: opts.dated.ucln.logSd, fwdSet, likBeta, fwdScores, fwdChosenIdx, xLeaves };
    } else {
        // 0D trajectory sink: allocated ONLY under logTrajectory (else undefined ⇒ the
        // proposal skips the fill, bit-identical).  Filled in-place from the proposal's
        // already-computed logits (no extra rng).
        selectionSink = opts.logTrajectory
            ? { cands: [], logWs: [], chosenIdx: -1 } : undefined;
        att = await attachmentProposal.sample(rng, history, nniOnly, selectionSink);
        if (att === null) return rejectP();
        ({ i, j, x, k, l, n } = att);
        // F2.10 Part 1 (\secref{minimalrealignenvelope}): DB-safe realign downgrade.  If
        // this is a realigning single-target Mode-1 move (PGA/NNIA) AND the sampled
        // attachment's pendant homology is fully cross-topology-persistent, the realign
        // does no new work — carry the alignment through instead (\prunegraft: PGA→PG /
        // NNIA→NNI).  PG/NNI are already DB-validated, so this adds no new acceptance
        // math (it just chooses the non-realigning forward below).  Rebind `opts` to a
        // local copy with `realign:false` so the `forward` closure + weight algebra pick
        // the PG path; every other field is preserved.  Batched/dated paths never reach
        // here.  `att` is the invariant `{i,j,k,l,n,x}` — the predicate is a pure function
        // of it, not of any sampled midpoint/guide (the direction-symmetry requirement).
        if (opts.realignOnlyWhenNecessary && opts.realign && allMatchesPersistent(history, att)) {
            opts = { ...opts, realign: false };
        }
    }

    // Per-candidate forward dispatched on realign: \pgamtm realigns
    // (pruneGraftAlignForward, w_z marginal); \pgmtm carries the alignment through
    // (pruneGraftForward, plain target).  `mode2` carries the dated derived (m,n)/(i,k)
    // lengths; undefined ⇒ engine Mode-1 split/sum (the undated path, unchanged).
    // #145B: this move's target config, derived from its own `terms` param (the
    // reattachMTM dispatch already threads `terms`, so no dispatch-site edits).
    // #157: bind `currentExtra` so a target owning extra state reads its slots;
    // the reattach move never changes owned plugin state, so the same binding is
    // correct for every candidate/reverse history it scores.
    const reattachTargetConfig = bindExtra(targetConfigFromTerms(terms), currentExtra);
    // M3b deferred-pendant (\secref{deferredpendant}): score by the pendant MARGINAL — the SCORING
    // forward samples only the midpoint (no per-candidate pendant traceback / logLHPrime), and the
    // winner's real pendant is drawn after selection.  Requires the realigning (w_z) path; batched only.
    const deferPendant = opts.batch?.deferPendant ?? false;
    if (deferPendant && !opts.realign) throw new Error('reattachMTM: batch.deferPendant requires realign:true.');
    // Batched pendant-Forward impl for the deferred move.  undefined ⇒ the TS-loop reference (BIT-identical
    // to the per-candidate path; the current default).  A GPU/WASM `BatchForwardImpl` (gpuBatchDeferredForward)
    // wires here for the parallel dispatch (statistical f32 parity; task #20).
    const deferBatchImpl: BatchForwardImpl | undefined = opts.batch?.deferBatchImpl;
    // F2.10 Part 2 (\secref{minimalrealignenvelope}): the minimal-realign pin-set BUILDER,
    // active ONLY on the single-target Mode-1 realign path (v1 scope: not batched/dated/
    // deferred).  `crossTopologyPersistentPinColumns` is a pure fn of (base history, invariant
    // attachment) — the forward closure passes it into every `pruneGraftAlignForward` call, so
    // the FORWARD move (base=history, att) and the reverse-home weight (base=h', reverse att)
    // each build their OWN direction-symmetric env.  undefined ⇒ envcoords=null ⇒ bit-identical.
    // `minimalEnvFlankErode` (N, default 0) is the DISCRIMINATING-PIN knob: erode a pinnable column if a
    // non-persistent column is within ±N (frees the disturbed-region boundary, keeps deep-interior pins).
    // N=0 ⇒ no erosion ⇒ the un-eroded pin (bit-identical).  DB inherits via the per-frame reverse env.
    const flankErodeN = opts.minimalEnvFlankErode ?? 0;
    const buildMinimalEnv: ((h: History, px: Node, pa: Node, pb: Node) => EnvelopeCoordinates) | undefined =
        (opts.minimalRealignEnvelope && opts.realign && !opts.batch && !opts.dated && !deferPendant)
            ? (h, px, pa, pb) => crossTopologyPersistentPinColumns(h, px, pa, pb, flankErodeN)
            : undefined;
    // Perf: the base likelihood `logTarget(h)` is INDEPENDENT of a candidate's length tuple, so it
    // is the SAME for every length-try on a given base (`history` for the forward stratum, `hPrime`
    // for the reverse).  Memoise it by base-history identity and feed it to pruneGraftAlignForward as
    // `precomputedLogLHistory`, replacing a redundant full-tree re-evaluation per candidate.
    // BIT-IDENTICAL: `logTarget` consumes NO rng and this is the SAME value pruneGraftAlignForward
    // would compute (same params/config/history) — it only skips the recompute.  (The batched path
    // shares this `forward`, so it benefits too; the non-realign / deferred-pendant paths are
    // untouched — they pass no precomputed value.)
    const baseTargetLL = makeTargetLogLikelihood(params, reattachTargetConfig);
    const baseLLMemo = new Map<History, Promise<Real>>();
    const memoBaseLL = (h: History): Promise<Real> => {
        let p = baseLLMemo.get(h);
        if (p === undefined) { p = baseTargetLL(h); baseLLMemo.set(h, p); }
        return p;
    };
    // BMTR single-target amortized peel (the FAST-peel wiring).  m's per-candidate PSWM re-peel is
    // amortized into ONE content-keyed peel per (base-history, edge) that every length-try on that
    // edge reuses.  Gated to the single-target realign Mode-1 non-batched non-dated non-deferred
    // non-minimal-env path, AND above the measured crossover K* = ⌈2b/(b−2)⌉ (b = #branches): below
    // it the up-front peels cost more than they save (the amortization has too few applies).  Off ⇒
    // `peelsFor` returns undefined ⇒ `forward` passes no `peels` ⇒ BIT-IDENTICAL re-peel.
    const kStar = (b: number): number => (b > 4 ? Math.ceil((2 * b) / (b - 2)) : Number.POSITIVE_INFINITY);
    // The peeled / up-down `logLHPrime` fast-paths (usePeel/usePeelBatch/useFastLogSub) are the
    // incremental-CLV substitution optimisation for the reattach weight + the realign-PROPOSAL emission.
    // A +I/+Γ RATE MIXTURE is folded into `params.sub` as a BLOCKY (multi-component) matrix by
    // `tkf92ParamsFromState` (NOT a `factorOverride`), so a correct fast path must peel the C·A AUGMENTED
    // alphabet block-by-block.  The FORWARD proposal edge-peel does: `contentKeyedEdgePeel` threads
    // `blockSize` and `midpointColumnPSWMForSplitFromPeel` uses `logExpMatrixBlocks` + block-confined
    // `pullUpScaledVec`; the engine's ported block-diagonal twin is probe-validated bit-identical (~1e-15)
    // to the exact mixture profile `logHistoryRootPSWM` INCL. the invariant class (INC-O2 forward-peel C·A,
    // `midpoint_edge_peel_matches_root_pswm_under_mixture`).  So `usePeel` (the single-target FORWARD peel)
    // is NO LONGER gated single-class.  `useFastLogSub` (the WEIGHT, :3224) was un-gated on mixtures earlier
    // (O3a-perf Part 2).  `usePeelBatch` (the BMTR whole-tree peel) STAYS single-class pending its increment.
    const usePeel = opts.realign && !opts.batch && !opts.dated && !deferPendant && buildMinimalEnv === undefined
        && K >= kStar(history.tree.size);
    // BMTR batched amortization (\secref{batchreattach}): the N candidates sit on N DIFFERENT edges of
    // the SAME contracted tree, so ONE whole-tree inside+outside sweep (contentKeyedWholeTreePeel)
    // carries every candidate's fwd edge PLUS the shared reverse (i,k) edge — vs the single-target
    // path's per-edge peel.  Gated to the realign, undated, non-deferred batch path above the crossover
    // K*(b) (b = #branches; N=opts.batch.N).  `forEdge(l,n)` is a bit-parity drop-in for the
    // per-edge contentKeyedEdgePeel (reattach-wholetree-peel.test.ts), so the downstream (this same
    // `peels` seam) is UNCHANGED.  Off / small tree ⇒ undefined ⇒ re-peel ⇒ BIT-IDENTICAL.
    // INC-O2 forward-peel C·A (Inc B): the BMTR whole-tree forEdge peel is block-general (threads blockSize),
    // and the engine's whole-tree branch is its block-diagonal C·A twin, so `usePeelBatch` is NO LONGER
    // gated single-class (pairs the engine's `moves.rs` BMTR `use_edge_peel` relax).  Both usePeel and
    // usePeelBatch now handle mixtures ⇒ the former `subIsSingleClass` gate is gone.
    const usePeelBatch = !!opts.batch && opts.realign && !opts.dated && !deferPendant
        && (opts.batch.N ?? 1) >= kStar(history.tree.size);
    // Memo of the two edge peels per base-history object identity.  The forward stratum uses
    // base=history; the reverse trials use base=hPrime — 2 distinct bases per move ⇒ 2 memo entries
    // ⇒ ~4 peels/move, each amortized over ~K applies.  Any throw (e.g. an absent edge on a
    // degenerate frame) ⇒ cache `null` ⇒ fall back to the re-peel (never crash).
    const peelMemo = new Map<History, { fwdPeel: ContentKeyedEdgePeel; revPeel: ContentKeyedEdgePeel } | null>();
    // Whole-tree peel memo (BMTR): the contracted tree's ONE sweep, reused across all candidates of a
    // base-history.  Cached `null` on any degenerate frame ⇒ per-candidate re-peel fallback.
    const wholePeelMemo = new Map<History, ContentKeyedWholeTreePeel | null>();
    const wholePeelFor = (h: History, ii: Node): ContentKeyedWholeTreePeel | null => {
        if (wholePeelMemo.has(h)) return wholePeelMemo.get(h) ?? null;
        let built: ContentKeyedWholeTreePeel | null = null;
        try {
            const kk = Children(j, h.tree, ii).find(c => c !== x);
            if (kk === undefined) throw new Error('wholePeelFor: sibling k not found');
            const history_ik = MergeBranches(ii, j, kk, DeleteBranch(j, x, h)[0])[0];   // SAME contracted tree ∀ candidates
            built = contentKeyedWholeTreePeel(history_ik, params.sub);
        } catch {
            built = null;
        }
        wholePeelMemo.set(h, built);
        return built;
    };
    const peelsFor = (h: History, ii: Node, ll: Node, nn: Node):
            { fwdPeel: ContentKeyedEdgePeel; revPeel: ContentKeyedEdgePeel } | undefined => {
        if (usePeelBatch) {
            // Batched: forEdge off the shared whole-tree peel (target (l,n) + home re-split (i,k)).
            const whole = wholePeelFor(h, ii);
            if (whole === null) return undefined;
            try {
                const kk = Children(j, h.tree, ii).find(c => c !== x);
                if (kk === undefined) return undefined;
                return { fwdPeel: whole.forEdge(ll, nn), revPeel: whole.forEdge(ii, kk) };
            } catch {
                return undefined;   // an absent edge on this frame ⇒ re-peel fallback
            }
        }
        if (!usePeel) return undefined;
        if (peelMemo.has(h)) return peelMemo.get(h) ?? undefined;
        let built: { fwdPeel: ContentKeyedEdgePeel; revPeel: ContentKeyedEdgePeel } | null = null;
        try {
            const kk = Children(j, h.tree, ii).find(c => c !== x);
            if (kk === undefined) throw new Error('peelsFor: sibling k not found');
            const history_ik = MergeBranches(ii, j, kk, DeleteBranch(j, x, h)[0])[0];
            const fwdPeel = contentKeyedEdgePeel(history_ik, ll, nn, params.sub);   // FORWARD target edge (l,n)
            const revPeel = contentKeyedEdgePeel(history_ik, ii, kk, params.sub);   // REVERSE re-split edge (i,k)
            built = { fwdPeel, revPeel };
        } catch {
            built = null;   // fall back to the re-peel for this base
        }
        peelMemo.set(h, built);
        return built ?? undefined;
    };
    // Phase 1 (doc/proposals/incremental-subst-clv.md): the up-down-accelerated substitution `logSub(h_prime)` for the
    // reattach WEIGHT `logLHPrime`, replacing the per-candidate full-tree Felsenstein re-peel.  Gated to
    // the PLAIN-Q, UNTEMPERED, no-factor-override, Mode-1 realign path — where `logTarget = computeLogIndel
    // + computeLogSub`, so `computeLogIndel(h') + scoreExternalHPrime(h')` is bit-parity (~1e-12) with the
    // full peel (pinned by `pga-fast-logsub-parity.test.ts`).  Off ⇒ `substLogSubFastFor` returns undefined
    // ⇒ full `logTarget` ⇒ BIT-IDENTICAL.  A `null` scorer (degenerate frame) ⇒ full peel fallback.
    // Gated to where the up-down scorer PAYS — the same crossover as the peel (K or N ≥ kStar(b), with
    // kStar=∞ for b≤4): small trees / few tries use the full peel (setup unamortized), so tiny goldens
    // stay BIT-IDENTICAL; only enough-candidate moves take the fast path.
    const enoughTriesFast = opts.batch ? (opts.batch.N ?? 1) >= kStar(history.tree.size) : K >= kStar(history.tree.size);
    // O3a-perf Part 2: the WEIGHT carried-CLV shortcut runs on a MIXTURE too (NOT gated on subIsSingleClass,
    // unlike the FORWARD edge peel `usePeel`/`usePeelBatch` above).  `makeCarriedCLVScorer` is mixture-aware
    // (the +Γ/+I block-diagonal pendant/half + block-broadcast leaf — the same scorer used for the D3 attach
    // SELECTION on mixtures), and post-O3A-||-fix `scoreExternalHPrime == the full logTarget re-peel` to the
    // log-vs-prob floor (3.55e-15) on +I/+Γ/+I+Γ degenerate hosts — pinned by the "O3a-perf Part 2" mixture
    // gate in `pga-fast-logsub-parity.test.ts` (usePeel 0.00e+0, useFastLogSub 3.55e-15 vs full).  Still OFF
    // under any factor override (GY94/MixFrag/Electric-Monk/trait — a BLOCKY `params.sub` from a +Γ/+I
    // *mixture* is NOT a factor override, so it stays ON) or tempering, matching the engine.
    const useFastLogSub = opts.realign && !deferPendant && !opts.dated && enoughTriesFast
        && !reattachTargetConfig?.finalTarget
        && (reattachTargetConfig?.factorOverrides?.size ?? 0) === 0
        && (params.temperature ?? 1) === 1 && (params.temperatureSub ?? 1) === 1 && (params.temperatureIndel ?? 1) === 1;
    const scorerMemo = new Map<History, CarriedCLVScorer | null>();
    const substLogSubFastFor = (h: History): ((hp: History, m: Node, ll: Node, nn: Node) => Real) | undefined => {
        if (!useFastLogSub) return undefined;
        if (!scorerMemo.has(h)) {
            let sc: CarriedCLVScorer | null = null;
            try { sc = makeCarriedCLVScorer(h, j, x, params); } catch { sc = null; }
            scorerMemo.set(h, sc);
        }
        const scorer = scorerMemo.get(h) ?? null;
        return scorer === null ? undefined : (hp, m, ll, nn) => scorer.scoreExternalHPrime(hp, m, ll, nn);
    };
    const forward = async (h: History, ii: Node, ll: Node, nn: Node, llm: Real, lmx: Real,
                     mode2?: { l_mn: Real; l_ik: Real }): Promise<PGAForwardBreakdown> => {
        if (deferPendant) return pruneGraftDeferredForward(rng, ii, j, x, ll, nn, h, llm, lmx, params, maxProposalSeqLen, mode2);
        if (!opts.realign) return pruneGraftForward(rng, ii, j, x, ll, nn, h, llm, lmx, params, maxProposalSeqLen, reattachTargetConfig);
        return pruneGraftAlignForward(rng, ii, j, x, ll, nn, h, llm, lmx, bandWidth, params, maxProposalSeqLen, mode2, reattachTargetConfig, buildMinimalEnv, await memoBaseLL(h), peelsFor(h, ii, ll, nn), substLogSubFastFor(h));
    };

    // A timing-wrapper candidate (\secref{timingwrapper}): the length tuple
    // (ℓ_lm,ℓ_mx,ℓ_mn,ℓ_ik) plus the wrapper's SCALAR proposal densities — `logQ`
    // (forward) and `logQTilde` (reverse-home), each the log of q = (proposal
    // density)/(coordinate Jacobian) for that tuple (\eqnref{pgamtmweight}).  `mode2`
    // carries the dated derived (m,n)/(i,k) lengths; omitted ⇒ engine Mode-1.
    // `extra` is the candidate's proposed `ChainState.extra` (dated: re-keyed
    // nodeTimes/clockRates), consumed by the Mode-2 prior; undefined ⇒ Mode-1.
    type Candidate = { l_lm: Real; l_mx: Real; logQ: Real; logQTilde: Real; mode2?: { l_mn: Real; l_ik: Real }; extra?: Map<string, StateSlot> };

    // \undated timing wrapper (Mode 1, \secref{timingwrapper}): offset u → ℓ_lm = u·ℓ_ln
    // (ℓ_mn = ℓ_ln − ℓ_lm via the engine, total preserved), pendant inherited/resampled,
    // merged ℓ_ik = ℓ_ij + ℓ_jk (engine sum).  Scalars fold the Jacobian:
    // q = q(ℓ_mx)/ℓ_ln (fwd), q̃ = q(ℓ_jx)/ℓ_ik (home).  No `mode2` ⇒ engine Mode-1.
    const undatedWrapper = (base: History, ii: Node, jj: Node, kk: Node, xx: Node, ll: Node, nn: Node): Candidate => {
        const lTarget = base.branchLength.get(makeBranchKey(ll, nn))!;
        const lPend = base.branchLength.get(makeBranchKey(jj, xx))!;
        const lMerge = base.branchLength.get(makeBranchKey(ii, jj))! + base.branchLength.get(makeBranchKey(jj, kk))!;
        const l_lm = rng() * lTarget;
        // Forward: scale the CURRENT pendant `lPend` by the logNormal multiplier ⇒ ℓ_mx.
        // Home/reverse density: proposing `lPend` back FROM source `l_mx` (the pendant at H′),
        // so the multiplier's `−log ℓ` Jacobian appears (DB-correct per direction).
        const l_mx = drawMx(lPend);
        return {
            l_lm, l_mx,
            logQ: logQ(l_mx, lPend) - Util.log(lTarget),
            logQTilde: logQ(lPend, l_mx) - Util.log(lMerge),
        };
    };

    // \reattachweight (\alglabel{reattachweight}): the coordinate-blind per-candidate
    // weight.  Runs the PGA(/PG) forward for the supplied tuple and returns the forward
    // weight W and the home (reverse) weight W̃ — each (target − align) + prior + lift
    // − logProbMid − [scalar logQ], the Jacobian folded into the wrapper's scalar.
    // W = T_marg · e^L / (h_mid · q), W̃ = … / q̃ (\eqnref{pgamtmweight}).
    const reattachWeight = async (
        base: History, baseExtra: Map<string, StateSlot>, ii: Node, ll: Node, nn: Node,
        cand: Candidate, priorOf: (h: History, extra?: Map<string, StateSlot>) => Real,
    ): Promise<{ logW: Real; logWHome: Real; bd: PGAForwardBreakdown | null }> => {
        let bd: PGAForwardBreakdown;
        try {
            bd = await forward(base, ii, ll, nn, cand.l_lm, cand.l_mx, cand.mode2);
        } catch (e) {
            if (e instanceof NoTracebackPathError) return { logW: -Infinity, logWHome: -Infinity, bd: null };
            throw e;
        }
        if (!bd.valid || !isValidHistory(bd.h_prime)) return { logW: -Infinity, logWHome: -Infinity, bd };
        // M3b deferred-pendant (\secref{deferredpendant}): replace the sampled-pendant target part
        // `logLHPrime − logProbAlignFwd` (a state-PATH estimate) with the pendant MARGINAL
        // `deferredWeight = log Σ_φ target` (getLogForward-based) — the exact Rao-Blackwellisation.
        // The lifts/mid/q/prior are UNCHANGED (the pendant lift L_mx was already excluded from
        // destLiftSum); the winner's pendant is bd.h_prime's already-sampled AlignNodes conditional.
        let tgtFwd: Real, tgtHome: Real;
        if (deferPendant) {
            const [hmP, hxP, lmxP] = DeleteBranch(j, x, bd.h_prime);
            tgtFwd = (await deferredReattachWeightFromSplit(hmP, hxP, j, x, lmxP, params)).deferredWeight;
            const [hmH, hxH, lmxH] = DeleteBranch(j, x, base);
            tgtHome = (await deferredReattachWeightFromSplit(hmH, hxH, j, x, lmxH, params)).deferredWeight;
        } else {
            tgtFwd = bd.logLHPrime - bd.logProbAlignFwd;
            tgtHome = bd.logLHistory - bd.logProbAlignRev;
        }
        const w = tgtFwd + priorOf(bd.h_prime, cand.extra)
            + bd.destLiftSum - bd.logProbMidFwd - cand.logQ;
        const wHome = tgtHome + priorOf(base, baseExtra)
            + bd.srcLiftSum - bd.logProbMidRev - cand.logQTilde;
        /* ⛔⛔ BUG — FIXED IN RUST, NOT HERE (2026-12-13; deliberate tier divergence, the TS is being
         * retired).  Rust: `reattach_weight` in rust/src/engine/topology/regraft.rs.
         * Spec: \secref{minimalrealignenvelope}, the MULTIPLE-TRY paragraph; \algoref{prunegraftalign}.
         *
         * `wHome` carries the REVERSE density in its DENOMINATOR (`- bd.logProbAlignRev`).  When the
         * envelope-membership guard fires — i.e. the reverse kernel CANNOT produce this state, so
         * q(H'->H) = 0 exactly — `logProbAlignRev` is -Infinity and `wHome` is `+Infinity`: an
         * infinitely favourable home trial, which must make the reference sum infinite and the move
         * REJECT.  `Number.isFinite(wHome) ? wHome : -Infinity` records the OPPOSITE (weight ZERO);
         * logSumExp then DROPS the home stratum, the reference sum stays finite, and the move is
         * ACCEPTED against a reverse probability of zero.  A detailed-balance break, over-accepting.
         *
         * ⚠ Reachable only at K>1 (at K=1 the reference set is the home stratum alone, so either
         * spelling is non-finite and rejects) AND only when an envelope can exclude a path — i.e.
         * under the minimal realign envelope, or a finite band width.  ✔ MEASURED in Rust on BB12029
         * under --minimal-realign-envelope at the default --pendant-tries 4: 721/5148 reattachMtm
         * accepts against 31/5172 with the full envelope (23x), and the chain fell ~160 nats below a
         * high-posterior start and stayed there.
         *
         * THE FIX (Rust): map only NaN away, so +Infinity survives into the reference sum. */
        return {
            logW: Number.isFinite(w) ? w : -Infinity,
            logWHome: Number.isNaN(wHome) ? -Infinity : wHome,      // ★ +inf PRESERVED ⇒ log_zr non-finite ⇒ REJECT
            bd,
        };
    };

    // Mode-1 prior: history-only (the branch-length/tree prior); ignores `extra`.  The
    // dated path swaps in a Mode-2 prior (coalescent + clock over the candidate's
    // times/rates `extra`, via the F5.5 `terms`).
    const undatedPriorOf = (h: History): Real => priorLogProb(h);

    // \dated timing wrapper (Mode 2, scheme iii, \secref{timingwrapper}): a FACTORY
    // bound to a state's (times, rates, baseExtra) — the forward set uses H's, the
    // reverse trials use H''s.  Draw t_m∼U(window) + ρ_mn,ρ_mx∼clock prior; inherit
    // ρ_ik=ρ_ij (merge parent-side rate), ρ_lm=ρ_ln (target-edge rate); derive the four
    // lengths; scalar logQ=(ld(ρ_mn)+ld(ρ_mx))−log(window), reverse-home logQTilde over
    // the (ii,kk)-merged re-insert window; `extra` re-keys nodeTimes/clockRates.
    // Endpoints are age-ordered so it is orientation-robust (forward target from
    // timeValidEdges is parent/child; the reverse (i,k) need not be).
    const makeDatedWrapper = (times: Map<Node, Real>, rates: Map<BranchKey, Real>, baseExtra: Map<string, StateSlot>) =>
        (_base: History, ii: Node, jj: Node, kk: Node, xx: Node, ll: Node, nn: Node): Candidate => {
            const M = datedCtx!.M, S = datedCtx!.S;
            const ld = (r: number): number => lognormalLogDensity(r, M, S);
            const tX = times.get(xx)!;
            const tTopT = Math.max(times.get(ll)!, times.get(nn)!), tBotT = Math.min(times.get(ll)!, times.get(nn)!);
            const lo = Math.max(tX, tBotT);
            const window = tTopT - lo;
            const tM = lo + rng() * window;
            const rho_mn = Util.exp(M + S * standardNormal(rng));
            const rho_mx = Util.exp(M + S * standardNormal(rng));
            const rho_lm = rates.get(makeBranchKey(ll, nn))!;   // inherit target-edge rate (ρ_ln)
            const rho_ik = rates.get(makeBranchKey(ii, jj))!;   // inherit merge parent-side rate (ρ_ij)
            const tII = times.get(ii)!, tKK = times.get(kk)!;
            const l_lm = rho_lm * (tTopT - tM);
            const l_mn = rho_mn * (tM - tBotT);
            const l_mx = rho_mx * (tM - tX);
            const l_ik = rho_ik * (Math.max(tII, tKK) - Math.min(tII, tKK));
            const windowHome = Math.max(tII, tKK) - Math.max(tX, Math.min(tII, tKK));
            const rho_jk = rates.get(makeBranchKey(jj, kk))!;   // present k-side rate (reverse re-samples)
            const rho_jx = rates.get(makeBranchKey(jj, xx))!;   // present pendant rate
            const newTimes = new Map(times); newTimes.set(jj, tM);
            const newRates = new Map(rates);
            newRates.delete(makeBranchKey(ii, jj)); newRates.delete(makeBranchKey(jj, kk)); newRates.delete(makeBranchKey(ll, nn));
            newRates.set(makeBranchKey(ii, kk), rho_ik); newRates.set(makeBranchKey(ll, jj), rho_lm);
            newRates.set(makeBranchKey(jj, nn), rho_mn); newRates.set(makeBranchKey(jj, xx), rho_mx);
            const extra = new Map(baseExtra);
            extra.set('tree.nodeTimes', nodeTimesStateSlot(newTimes));
            extra.set('tree.clockRates', clockRatesStateSlot(newRates));
            return {
                l_lm, l_mx, mode2: { l_mn, l_ik },
                logQ: (ld(rho_mn) + ld(rho_mx)) - Util.log(window),
                logQTilde: (ld(rho_jk) + ld(rho_jx)) - Util.log(windowHome),
                extra,
            };
        };
    const datedPriorOf = (h: History, extra?: Map<string, StateSlot>): Real =>
        sumTermLogProbs(terms, { history: h, extra: extra ?? currentExtra });

    // ===================== BMTR batched mode (\secref{batchreattach}) =====================
    // The branch-axis generalisation: the trial set is the whole candidate-branch SET of the
    // one prune (j,x) rather than K length-tries on a single `attach`-chosen branch.  It reuses
    // the SHARED closures above (forward, undatedWrapper/makeDatedWrapper, reattachWeight,
    // undated/datedPriorOf) VERBATIM — this block is the entire difference between the single-
    // target engine and BMTR.  EXHAUSTIVE (N≥|C|, g inert) or SUBSAMPLED (N<|C|, ∝g, the
    // Z_g(H')/Z_g(H) normaliser folded into logQ).  Both modes (undated + dated).
    if (opts.batch) {
        const batch = opts.batch;
        const N = Math.max(1, Math.floor(batch.N));
        const beta = batch.beta ?? 0.1;
        const reach = batch.reach ?? Infinity;
        const dated = opts.dated;
        const reject = rejectP;
        if (terms.some(t => t.realignDecoupledFactors && t.realignDecoupledFactors.length > 0)) {
            throw new Error('reattachMTM batched: a column-changing repair term (realignDecoupledFactors) is not ' +
                'DB-validated — zero the reattachment moves under --sample-tkfdp (DP-6b).');
        }
        if (dated && !opts.realign) throw new Error('reattachMTM batched dated requires realign:true.');

        type Cand = OrientedCandidate;
        const enumerateUndated = (base: History): Cand[] => {
            const nbrs = neighboursOf(j, base.tree);
            const all = enumerateAttachmentCandidates(base.tree, j, x, nbrs, false);
            if (!Number.isFinite(reach)) return all;
            const depths = bfsNodeDepths(base.tree, j);
            return all.filter(c => (depths.get(c.l) ?? Infinity) <= reach);
        };
        const enumerateDated = (contracted: Tree, times: Map<Node, Real>, root: Node, tX: Real, pi: Node, sk: Node, excl: BranchKey, depthBase: History): Cand[] => {
            const depths = Number.isFinite(reach) ? bfsNodeDepths(depthBase.tree, j) : null;
            const nearDepth = (e: TimeValidEdge): number => Math.min(depths!.get(e.parent) ?? Infinity, depths!.get(e.child) ?? Infinity);
            return timeValidEdges(contracted, times, root, tX)
                .filter(e => e.edge !== excl && (depths === null || nearDepth(e) <= reach))
                .map(e => ({ targetBranch: e.edge, i: pi, k: sk, l: e.parent, n: e.child }));
        };
        // External surrogate g (β·s_sub + Σ f_θ); mirrors the likelihood policy's scoreAll
        // VERBATIM so the N=1 reduction to the single-target likelihood policy is exact.
        const withResidual = (s: Real, base: History, c: Cand): Real => {
            const bs = Number.isFinite(s) ? beta * s : -Infinity;
            if (candidateScorers.length === 0 || !Number.isFinite(bs)) return bs;
            const ctx: AttachScorerCtx = { contracted: base.tree, root: rootOfHistory(base), j, x, edge: { l: c.l, n: c.n }, sSubst: s, history: base };
            let acc = bs;
            for (const f of candidateScorers) acc += f(ctx);
            return Number.isFinite(acc) ? acc : -Infinity;
        };
        // O3a-perf (same as the single-target `scoreAll`): the fast carried-CLV up-down peel runs on
        // degenerate MIXTURE hosts too, now that the O3A `||` falsy-zero is fixed (`scoreEdge == exact`
        // to the log-vs-prob floor on degenerate hosts across every model — guard-audit P3 — and the
        // engine never had the bug, so it stays bit-identical).  Dated still uses the exact per-edge
        // score (the dated carried scorer is a separate path); `catch` routes structural failures to
        // the exact fallback below.
        const scoreG = async (base: History, cands: Cand[]): Promise<Real[]> => {
            if (batch.external === 'uniform') return cands.map(() => 0);
            if (dated) return Promise.all(cands.map(async c => withResidual(await scoreCarriedEdgeSub(params, base, j, x, c.i, c.l, c.n, c.targetBranch), base, c)));
            try {
                const scorer = makeCarriedCLVScorer(base, j, x, params);
                return cands.map(c => withResidual(scorer.scoreEdge(c.l, c.n), base, c));
            } catch { /* structural ⇒ exact fallback below */ }
            return Promise.all(cands.map(async c => withResidual(await scoreCarriedEdgeSub(params, base, j, x, c.i, c.l, c.n, c.targetBranch), base, c)));
        };
        const bWrapper = dated ? makeDatedWrapper(batchDatedState!.nodeTimes, batchDatedState!.clockRates, currentExtra) : undatedWrapper;
        const bPriorOf = dated ? datedPriorOf : undatedPriorOf;

        // Forward candidate set.
        let fwdCands: Cand[];
        if (dated) {
            const { nodeTimes, root, tX } = batchDatedState!;
            const Tprime = MergeBranches(i, j, k, DeleteBranch(j, x, history)[0])[0];
            fwdCands = enumerateDated(Tprime.tree, nodeTimes, root, tX, i, k, makeBranchKey(i, k), history);
        } else {
            fwdCands = enumerateUndated(history);
        }
        if (fwdCands.length === 0) return reject();
        const gFwd = await scoreG(history, fwdCands);
        const logZgFwd = logSumExp(gFwd);
        const exhaustive = N >= fwdCands.length;
        if (hasHook && (exhaustive || N > 1)) {
            throw new Error(`reattachMTM batched: onHistoryProposed hook + multiple-try (N=${N}, exhaustive=${exhaustive}) is not DB-validated.`);
        }

        let trialIdx: number[];
        if (exhaustive) trialIdx = fwdCands.map((_c, idx) => idx);
        else { trialIdx = []; for (let t = 0; t < N; t++) { const bi = pickProportionalLog(rng, gFwd); if (bi < 0) return reject(); trialIdx.push(bi); } }

        const fwd: { logW: Real; logWHome: Real; bd: PGAForwardBreakdown | null; bi: number; extra?: Map<string, StateSlot> }[] = [];
        if (deferPendant) {
            // Phase B (\secref{deferredpendant}, batched): run all N midpoint-only forwards, then score
            // their pendant MARGINALS in ONE batched dispatch (shared descendant), and assemble the
            // weights with reattachWeight's EXACT formula.  Bit-identical to the per-candidate deferPendant
            // path (batchedDeferredWeights == N single calls) — validated by deferred-reattach-batched.
            const rows: { cand: Candidate; bi: number; gFold: Real; bd: PGAForwardBreakdown | null }[] = [];
            for (const bi of trialIdx) {
                const c = fwdCands[bi];
                const cand = bWrapper(history, c.i, j, c.k, x, c.l, c.n);
                const gFold = exhaustive ? 0 : (gFwd[bi] - logZgFwd);
                let bd: PGAForwardBreakdown | null = null;
                try { bd = await forward(history, c.i, c.l, c.n, cand.l_lm, cand.l_mx, cand.mode2); }
                catch (e) { if (!(e instanceof NoTracebackPathError)) throw e; }
                rows.push({ cand, bi, gFold, bd });
            }
            const [homeHm, hx, homeLmx] = DeleteBranch(j, x, history);   // shared home split + pruned subtree
            const homeDw = (await batchedDeferredWeights([{ h_m: homeHm, l_mx: homeLmx }], hx, j, x, params, deferBatchImpl))[0].deferredWeight;
            const validIdx = rows.map((r, idx) => (r.bd && r.bd.valid && isValidHistory(r.bd.h_prime)) ? idx : -1).filter(idx => idx >= 0);
            const splits = validIdx.map(idx => ({ h_m: DeleteBranch(j, x, rows[idx].bd!.h_prime)[0], l_mx: rows[idx].cand.l_mx }));
            const tgts = await batchedDeferredWeights(splits, hx, j, x, params, deferBatchImpl);
            const tgtByRow = new Map<number, Real>(); validIdx.forEach((idx, kk) => tgtByRow.set(idx, tgts[kk].deferredWeight));
            for (let idx = 0; idx < rows.length; idx++) {
                const { cand, bi, gFold, bd } = rows[idx];
                if (!tgtByRow.has(idx)) { fwd.push({ logW: -Infinity, logWHome: -Infinity, bd, bi, extra: cand.extra }); continue; }
                const w = tgtByRow.get(idx)! + bPriorOf(bd!.h_prime, cand.extra) + bd!.destLiftSum - bd!.logProbMidFwd - cand.logQ;
                const wHome = homeDw + bPriorOf(history, currentExtra) + bd!.srcLiftSum - bd!.logProbMidRev - cand.logQTilde;
                // ⛔⛔ BUG — FIXED IN RUST, NOT HERE.  SECOND instance of the `logWHome` sign
                // inversion documented at the `reattachWeight` return above (this is the BMTR
                // deferred-pendant path).  `+Infinity` (a zero reverse density ⇒ q(H'->H) = 0 ⇒ the
                // move must reject) is recorded as weight ZERO and dropped from the reference sum.
                fwd.push({ logW: (Number.isFinite(w) ? w : -Infinity) - gFold, logWHome: Number.isNaN(wHome) ? -Infinity : wHome, bd, bi, extra: cand.extra });
            }
        } else for (const bi of trialIdx) {
            const c = fwdCands[bi];
            const cand = bWrapper(history, c.i, j, c.k, x, c.l, c.n);
            const res = await reattachWeight(history, currentExtra, c.i, c.l, c.n, cand, bPriorOf);
            const gFold = exhaustive ? 0 : (gFwd[bi] - logZgFwd);
            fwd.push({ logW: res.logW - gFold, logWHome: res.logWHome, bd: res.bd, bi, extra: cand.extra });
        }
        const logWs = fwd.map(f => f.logW);
        const logZF = logSumExp(logWs);
        if (!Number.isFinite(logZF)) return reject();

        const targetSel = Util.log(rng()) + logZF;
        let accS = -Infinity, starIdx = -1;
        for (let t = 0; t < fwd.length; t++) { accS = logSumExp([accS, logWs[t]]); if (accS >= targetSel) { starIdx = t; break; } }
        if (starIdx < 0) starIdx = fwd.length - 1;
        const star = fwd[starIdx];
        if (star.bd === null || !star.bd.valid) return reject();
        const sc = fwdCands[star.bi];
        // M3b (\secref{deferredpendant}): the deferred SCORING forward left a placeholder pendant on
        // the winner; draw its REAL pendant against its OWN sampled midpoint (the exact-conditional RB
        // Gibbs step — outside the MTM acceptance, which used the pendant-marginal weight).
        let hPrime = star.bd.h_prime;
        if (deferPendant) hPrime = await sampleDeferredWinnerPendant(rng, j, x, sc.l, sc.n, history, hPrime, bandWidth, params);
        if (!isValidHistory(hPrime)) return reject();
        const ikKey = makeBranchKey(sc.i, sc.k);

        let revCands: Cand[];
        let revWrapper: (base: History, ii: Node, jj: Node, kk: Node, xx: Node, ll: Node, nn: Node) => Candidate;
        let revBaseExtra: Map<string, StateSlot>;
        if (dated) {
            const newTimes = nodeTimesFromState(star.extra!)!;
            const newRates = clockRatesFromState(star.extra!)!;
            const { root, tX } = batchDatedState!;
            const iRev = Parent(j, hPrime.tree, root);
            if (iRev === null) return reject(hPrime);
            const kidsR = Children(j, hPrime.tree, root);
            if (kidsR.length !== 2) return reject(hPrime);
            const kRev = kidsR[0] === x ? kidsR[1] : kidsR[0];
            const Tdprime = MergeBranches(sc.l, j, sc.n, DeleteBranch(j, x, hPrime)[0])[0];
            revCands = enumerateDated(Tdprime.tree, newTimes, root, tX, iRev, kRev, makeBranchKey(sc.l, sc.n), hPrime);
            revWrapper = makeDatedWrapper(newTimes, newRates, star.extra!);
            revBaseExtra = star.extra!;
        } else {
            revCands = enumerateUndated(hPrime);
            revWrapper = undatedWrapper;
            revBaseExtra = currentExtra;
        }
        const homeIdx = revCands.findIndex(c => c.targetBranch === ikKey);
        if (homeIdx < 0) return reject(hPrime);
        const gRev = await scoreG(hPrime, revCands);
        const logZgRev = logSumExp(gRev);
        const homeGFold = exhaustive ? 0 : (gRev[homeIdx] - logZgRev);
        const refWs: Real[] = [star.logWHome - homeGFold];
        if (exhaustive) {
            for (let ci = 0; ci < revCands.length; ci++) {
                if (ci === homeIdx) continue;
                const c = revCands[ci];
                const candR = revWrapper(hPrime, c.i, j, c.k, x, c.l, c.n);
                refWs.push((await reattachWeight(hPrime, revBaseExtra, c.i, c.l, c.n, candR, bPriorOf)).logW);
            }
        } else {
            for (let t = 0; t < N - 1; t++) {
                const bi = pickProportionalLog(rng, gRev);
                if (bi < 0) { refWs.push(-Infinity); continue; }
                const c = revCands[bi];
                const candR = revWrapper(hPrime, c.i, j, c.k, x, c.l, c.n);
                const resR = await reattachWeight(hPrime, revBaseExtra, c.i, c.l, c.n, candR, bPriorOf);
                refWs.push(resR.logW - (gRev[bi] - logZgRev));
            }
        }
        const logZR = logSumExp(refWs);
        if (!Number.isFinite(logZR)) return reject(hPrime);
        const hook = applyHistoryProposedHooks(terms, { history, extra: currentExtra }, hPrime, rng);
        const logA = logZF - logZR + hook.logHR;
        if (Number.isNaN(logA)) throw new Error('reattachMTM batched produced NaN acceptance ratio.');
        const reattachTrace: ReattachTrace | undefined =
            (opts.logTrajectory && batch.external === 'carried')
                ? { j, x, candBranches: fwdCands.map(c => c.targetBranch), logWs: gFwd, chosenIdx: star.bi }
                : undefined;
        return { proposed: hPrime, acceptDraw: Util.log(rng()), logHR: logA,
            proposedExtra: dated ? star.extra! : withBranchLengthSlot(hook.extra, currentExtra, hPrime), reattachTrace };
    }
    // =================== end BMTR batched mode ===================

    const wrapper = opts.dated
        ? makeDatedWrapper(datedCtx!.nodeTimes, datedCtx!.clockRates, currentExtra)
        : undatedWrapper;
    const priorOf = opts.dated ? datedPriorOf : undatedPriorOf;

    // Forward: K trials grafting x onto (l,n), via the mode's timing wrapper.
    const fwd: { logW: Real; logWHome: Real; bd: PGAForwardBreakdown | null; extra?: Map<string, StateSlot> }[] = [];
    for (let t = 0; t < K; t++) {
        const cand = wrapper(history, i, j, k, x, l, n);
        const res = await reattachWeight(history, currentExtra, i, l, n, cand, priorOf);
        fwd.push({ ...res, extra: cand.extra });
    }
    const logWs = fwd.map(f => f.logW);
    const logZF = logSumExp(logWs);
    if (!Number.isFinite(logZF)) return rejectP();

    // Select k* ∝ W.
    const targetSel = Util.log(rng()) + logZF;
    let acc = -Infinity, starIdx = -1;
    for (let t = 0; t < fwd.length; t++) {
        acc = logSumExp([acc, logWs[t]]);
        if (acc >= targetSel) { starIdx = t; break; }
    }
    if (starIdx < 0) starIdx = fwd.length - 1;
    const star = fwd[starIdx];
    if (star.bd === null || !star.bd.valid) return rejectP();
    const hPrime = star.bd.h_prime;
    if (!isValidHistory(hPrime)) return rejectP();

    // Reference set at H': home stratum (present H via the selected candidate's
    // reverse weight W̃) + (K−1) fresh reverse trials grafting x onto (i,k).
    const refWs: Real[] = [star.logWHome];

    const ikKey = makeBranchKey(i, k);
    const l_ik = hPrime.branchLength.get(ikKey);
    if (l_ik === undefined) throw new Error(`reattachMTM: merged branch ${ikKey} absent in H'.`);
    const neighboursR: Node[] = [];
    for (const bk of hPrime.tree) {
        const [a, b] = parseBranch(bk);
        if (a === j) neighboursR.push(b); else if (b === j) neighboursR.push(a);
    }
    const orientedR = orientGibbsTarget(hPrime.tree, j, x, neighboursR, ikKey);
    if (orientedR === null) throw new Error(`reattachMTM: cannot orient reverse target ${ikKey} at H'.`);

    // Reverse-target set + attachment-selection Hastings (no rng → may precede the loop).
    // Mode-1: the attachment policy (`log q(rev)−log q(fwd)`; 0 for uniform, count/Z for
    // nn/reach-d).  Mode-2 (dated): the reverse-contracted tree's time-valid edges
    // (exclude-self), the `|fwdSet|/|revSet|` count ratio, and the dated reverse wrapper
    // bound to H''s times/rates; require (i,k) ∈ revSet (else the reverse can't reach H).
    let logAttach: Real;
    let reverseWrapper: (b: History, ii: Node, jj: Node, kk: Node, xx: Node, ll: Node, nn: Node) => Candidate;
    if (opts.dated) {
        const newTimes = nodeTimesFromState(star.extra!)!;
        const newRates = clockRatesFromState(star.extra!)!;
        const lnKey = makeBranchKey(l, n);
        const tX = datedCtx!.nodeTimes.get(x)!;
        const Tdprime = MergeBranches(l, j, n, DeleteBranch(j, x, hPrime)[0])[0];
        const reach = opts.dated.reach;
        const depthsR = Number.isFinite(reach) ? bfsNodeDepths(hPrime.tree, j) : null;
        const nearDepthR = (e: TimeValidEdge, d: Map<Node, number>): number =>
            Math.min(d.get(e.parent) ?? Infinity, d.get(e.child) ?? Infinity);
        // Extension I: the SAME candidate filter, applied to the reverse contracted tree with
        // the SAME pruned leaves (x's subtree is unchanged by the forward graft) ⇒ symmetric
        // support restriction (DB-preserving).  hPrime carries the same name→node map.
        const xLeavesR = datedCtx!.xLeaves ?? null;
        const graftOKrev = (e: TimeValidEdge): boolean =>
            xLeavesR === null || candidateFilters.every(f => f({
                contracted: Tdprime.tree, root: datedCtx!.root, x, xLeaves: xLeavesR,
                edge: { parent: e.parent, child: e.child }, history: hPrime,
            }));
        const revSet = timeValidEdges(Tdprime.tree, newTimes, datedCtx!.root, tX)
            .filter(e => e.edge !== lnKey && (depthsR === null || nearDepthR(e, depthsR) <= reach)
                && graftOKrev(e));
        if (!revSet.some(e => e.edge === ikKey)) return rejectP(hPrime);
        reverseWrapper = makeDatedWrapper(newTimes, newRates, star.extra!);
        if (datedCtx!.likBeta !== undefined && datedCtx!.fwdScores !== undefined) {
            // Likelihood-guided: importance-selection ratio over the time-valid sets,
            // log q(rev) − log q(fwd).  Reverse-prune x at m=j in H' onto each revSet edge,
            // scored with the SAME carried-homology scorer; the reverse target is (i,k).
            const revScores = await Promise.all(revSet.map(e => scoreDatedEdge(hPrime, datedCtx!.likBeta!, j, x, orientedR.i, e.parent, e.child, e.edge)));
            const ikRevIdx = revSet.findIndex(e => e.edge === ikKey);
            logAttach = selectionLogQ(revScores, ikRevIdx) - selectionLogQ(datedCtx!.fwdScores!, datedCtx!.fwdChosenIdx!);
        } else {
            logAttach = Util.log(datedCtx!.fwdSet.length) - Util.log(revSet.length);
        }
    } else {
        reverseWrapper = undatedWrapper;
        logAttach = await attachmentProposal.logHRContribution(history, hPrime, att!, nniOnly);
    }
    for (let t = 0; t < K - 1; t++) {
        const candR = reverseWrapper(hPrime, orientedR.i, j, orientedR.k, x, orientedR.l, orientedR.n);
        refWs.push((await reattachWeight(hPrime, currentExtra, orientedR.i, orientedR.l, orientedR.n, candR, priorOf)).logW);
    }
    const logZR = logSumExp(refWs);
    if (!Number.isFinite(logZR)) return rejectP(hPrime);

    // DP-6 guard: a term that declares `realignDecoupledFactors` (the cap-2 TKF-DP
    // cluster prior) does its COLUMN-CHANGING repair in `onHistoryProposed`, which
    // assumes the caller scored its realign DECOUPLED and took the prior delta on the
    // patched extra — neither of which reattachMTM does (it folds the prior into its
    // MTM weights).  Under --sample-tkfdp reattachMTM is move-weight 0, so this never
    // fires in production; it catches a manual mis-wiring that un-zeroed a reattachment
    // move without DB-validating the column-changing TOPOLOGY repair (a DP-6b+ item).
    // Keyed on the term capability (NOT on a non-zero hook logHR) so ordinary
    // onHistoryProposed hooks — rjMCMC dimension matching, the constant-offset wire
    // test — are unaffected.  Placed before the hook so its repair draw never runs here.
    if (terms.some(t => t.realignDecoupledFactors && t.realignDecoupledFactors.length > 0)) {
        throw new Error(
            'reattachMTM: a column-changing repair term (realignDecoupledFactors set) is not ' +
            'DB-validated for reattachMTM — its prior path differs from the AlignSubtree accept. ' +
            'Zero the reattachment moves under --sample-tkfdp, or extend the column-changing ' +
            'move to topology (DP-6b).');
    }
    // F5.5 onHistoryProposed: fire the hook on the SELECTED candidate (no-op / zero rng
    // when no term defines it — and dated guards `hasHook`, so it is always a no-op there).
    const hook = applyHistoryProposedHooks(terms, { history, extra: currentExtra }, hPrime, rng);
    const logA = logZF - logZR + logAttach + hook.logHR;
    if (Number.isNaN(logA)) throw new Error('reattachMTM produced NaN acceptance ratio.');
    // 0D trajectory: assemble the forward selection record from the sink (only the Mode-1
    // likelihood policy filled it; undefined ⇒ trace stays undefined ⇒ zero cost).
    const reattachTrace: ReattachTrace | undefined =
        (selectionSink && selectionSink.chosenIdx >= 0)
            ? { j, x, candBranches: selectionSink.cands.map(c => c.targetBranch),
                logWs: selectionSink.logWs, chosenIdx: selectionSink.chosenIdx }
            : undefined;
    // proposedExtra: Mode-1 the branch-length slot; Mode-2 the selected candidate's
    // re-keyed nodeTimes/clockRates (lengths are derived from them downstream).
    return {
        proposed: hPrime, acceptDraw: Util.log(rng()), logHR: logA,
        proposedExtra: opts.dated ? star.extra! : withBranchLengthSlot(hook.extra, currentExtra, hPrime),
        reattachTrace,
    };
}

/** Thin backward-compatible wrapper: propose + decide at the kernel with no extra Hastings factor.
 *  Bit-identical to the former in-function accept.  Direct callers (the core-move registry's execute +
 *  tests) keep this {@link MoveOutcome} entry point; the runner uses {@link reattachMTMProposal} +
 *  {@link kernelAccept} so it can compose the move-type selection ratio. */
export async function reattachMTM(
    rng: ForkedRng, history: History, params: TKF92Params, bandWidth: Integer,
    priorLogProb: (h: History) => Real, maxProposalSeqLen: number, opts: ReattachOpts,
    currentExtra: Map<string, StateSlot> = emptyExtraState(), terms: LogTargetTerm[] = [],
): Promise<MoveOutcome> {
    return kernelAccept(
        await reattachMTMProposal(rng, history, params, bandWidth, priorLogProb, maxProposalSeqLen, opts, currentExtra, terms),
        history,
    );
}


// =====================================================================
//  Batched multiple-try reattachment (BMTR) — \secref{batchreattach}
// ---------------------------------------------------------------------
//  A GENERALISATION of reattachMTM along the BRANCH axis: the trial set is the
//  whole product space (target branch, midpoint split, pendant length) of a
//  single prune (j,x), evaluated as ONE multiple-try trial set.  reattachMTM is
//  the single-target corner (one policy-chosen branch, K length tries); BMTR
//  varies the branch and takes one coordinate draw per branch.  It REUSES
//  reattachMTM's primitives (pruneGraftAlignForward, the reattach-weight algebra,
//  the carried-CLV surrogate) — the engine itself is byte-untouched (Approach B,
//  doc/archive/batched-multitry-reattachment.md §0bis).
//
//  This TS reference is the parity oracle for the (later) WASM-f64 / WGSL-f32
//  batched backends; here every candidate's Forward is a plain per-candidate
//  pruneGraftAlignForward call in a host loop.
// =====================================================================

/** Options for {@link batchReattachMTM} (Mode 1; the dated Mode-2 branch is added
 *  in a later increment). */
export interface BmtrOpts {
    /** true ⇒ \pgamtm realign-marginal (w_z) per candidate; false ⇒ \pgmtm (carry
     *  the alignment through). */
    realign: boolean;
    /** Trial-set size.  `N ≥ |candidate branches|` ⇒ EXHAUSTIVE (every feasible
     *  branch tried once, the external proposal `g` inert); `N < |cands|` ⇒
     *  SUBSAMPLED (draw N branches i.i.d. ∝ g, the normaliser ratio enters A). */
    N: number;
    pendant: PendantPolicy;
    /** The external trial-set proposal `g` (\eqnref{batchproposalweight}):
     *  `'carried'` = exp(β·s_sub) (the carried-homology substitution surrogate, the
     *  default likelihood-weighted policy); `'uniform'` = g≡1. */
    external: 'carried' | 'uniform';
    /** Inverse temperature β on the carried-homology score for `external:'carried'`
     *  (the validated 0.1 sweet spot by default); ignored for `'uniform'`. */
    beta?: number;
    /** Reach-d restriction of the candidate set (graph distance from j to the near
     *  target endpoint ≤ reach); applied IDENTICALLY forward and reverse ⇒ symmetric
     *  ⇒ DB-preserving (the support-restriction lemma).  Default ∞ (whole tree). */
    reach?: number;
    /** 0D trajectory sink (neural-proposal training data): capture the N-candidate
     *  forward selection.  Off ⇒ undefined trace ⇒ bit-identical. */
    logTrajectory?: boolean;
    /** M3b deferred-pendant (\secref{deferredpendant}): score each candidate by the pendant
     *  MARGINAL instead of the sampled-pendant estimate (the exact Rao-Blackwellisation; the
     *  winner keeps its AlignNodes-sampled pendant).  Requires `realign:true`. */
    deferPendant?: boolean;
    /** M3b Phase B: the batched pendant-Forward impl (score the N marginals in ONE dispatch).
     *  Omitted ⇒ the TS-loop reference (bit-identical). */
    deferBatchImpl?: BatchForwardImpl;
    /** Mode-2 (dated) coordinate (\secref{timingwrapper}): the batched generalisation of
     *  the time-valid subtree-slide.  The candidate set is the time-valid target edges of
     *  the contracted tree; each candidate draws a node age t_m ∼ U(window) + created-edge
     *  rates ρ ∼ lognormal(M,σ), deriving the four branch lengths.  Reads node
     *  times/rates/root from `currentExtra`; the Mode-2 prior comes from `terms` (coalescent
     *  + clock).  `reach`=∞ ⇒ the whole time-valid set.  Requires `realign:true`. */
    dated?: { ucln: { logMean: Real; logSd: Real }; reach: number };
}

/** `batchReattachMTM` — the batched product-space MTM reattachment
 *  (\secref{batchreattach}).  The per-candidate weight is the SAME augmented-target
 *  w_z weight of \eqnref{pgamtmweight} that {@link reattachMTM} uses; the only new
 *  bookkeeping is the branch-selection density of the external proposal `g` folded
 *  into `logQ` (present only in the subsampled regime — \eqnref{batchweight}).
 *
 *  Reductions (the correctness anchors):
 *   - `N=1, external:'carried'` ⇒ reduces to `reattachMTM({K:1, attach:'likelihood'})`:
 *     the rng order is identical (pick j, pick x, ∝g branch pick, wrapper draw, forward
 *     DP, selection draw, accept draw), so the proposed history is BIT-identical; the
 *     accept `logA` is ALGEBRAICALLY identical (the `g`-fold IS the branch Hastings,
 *     distributed into the weights instead of reattachMTM's separate `logAttach`) and
 *     matches to float SUMMATION ORDER (~1e-13, not bit-exact — the same terms, a
 *     different grouping).  Pinned by `batch-reattach-reduction.test.ts`.
 *   - `external:'uniform', exhaustive` ⇒ a pure product-space MTM (no surrogate).
 *
 *  DB: Liu–Liang–Wong MTM with the trial set = product-space configurations and the
 *  \pgamtm augmented-target marginal weight (flux-DB validated at `maxDev 0.079`);
 *  the external `g` enters only through the symmetric selection normaliser
 *  Z_g(H)/Z_g(H'), so \targetdistribution is invariant for any strictly-positive `g`
 *  (the arbitrary-weights firewall, \secref{pluggableattach}). */
export async function batchReattachMTMProposal(
    rng: ForkedRng,
    history: History,
    params: TKF92Params,
    bandWidth: Integer,
    priorLogProb: (h: History) => Real,
    maxProposalSeqLen: number,
    opts: BmtrOpts,
    currentExtra: Map<string, StateSlot> = emptyExtraState(),
    terms: LogTargetTerm[] = [],
): Promise<MoveProposal> {
    // Consolidated (Approach A): BMTR is now a MODE of reattachMTM (opts.batch); this is a
    // thin compatibility delegator that maps BmtrOpts → ReattachOpts.  The single-engine
    // reattachMTM owns the whole batched product-space logic (the batched-mode block),
    // sharing the wrappers / reattach-weight / prior VERBATIM with the single-target path —
    // no duplicated orchestration.  Kept so the BMTR tests + the runner dispatch call one name.
    return reattachMTMProposal(rng, history, params, bandWidth, priorLogProb, maxProposalSeqLen, {
        realign: opts.realign, K: 1, pendant: opts.pendant, attach: 'uniform',
        dated: opts.dated ? { ucln: opts.dated.ucln, reach: opts.dated.reach } : undefined,
        logTrajectory: opts.logTrajectory,
        batch: { N: opts.N, external: opts.external, beta: opts.beta, reach: opts.reach, deferPendant: opts.deferPendant, deferBatchImpl: opts.deferBatchImpl },
    }, currentExtra, terms);
}

/** Backward-compat {@link MoveOutcome} wrapper for {@link batchReattachMTMProposal} (BMTR tests + direct callers). */
export async function batchReattachMTM(
    rng: ForkedRng, history: History, params: TKF92Params, bandWidth: Integer,
    priorLogProb: (h: History) => Real, maxProposalSeqLen: number, opts: BmtrOpts,
    currentExtra: Map<string, StateSlot> = emptyExtraState(), terms: LogTargetTerm[] = [],
): Promise<MoveOutcome> {
    return kernelAccept(await batchReattachMTMProposal(rng, history, params, bandWidth, priorLogProb,
        maxProposalSeqLen, opts, currentExtra, terms), history);
}


/** Async MCMC main loop.  Awaits the per-iteration kernel calls so
 *  WGSL dispatches can land. */
export async function runMCMC(
    initialHistory: History,
    config: MCMCConfig,
): Promise<MCMCResult> {
    const startIter = config.resumeIter ?? 0;
    const resumeRngCallCount = config.resumeRngCallCount ?? 0;
    // Checkpointable MT19937 — the exact-resumable RNG that makes the ledger's "run N more"
    // bit-exact.  Its full internal state can be snapshotted (`cp.saveState()`, exported as the
    // epoch block's `seedOut`) and restored verbatim (`checkpointMTRNG(state)`, the next epoch's
    // `seedIn`), so two epochs of N resumed through a serialized checkpoint reproduce a single 2N
    // continuous run bit-for-bit.  Precedence:
    //   1. an explicit `resumeRngState` (the exact MT stream position) wins — the ledger resume path;
    //   2. else the legacy callCount fast-forward (bit-IDENTICAL to the old `fastForwardRNG` path:
    //      same MT seed + the same number of discarded draws) — the fs-snapshot resume path;
    //   3. else a fresh seed (bit-identical to the old `seededRNG(config.seed)`).
    const cp: CheckpointableRNG = config.resumeRngState !== undefined
        ? checkpointMTRNG(config.resumeRngState)
        : (() => {
            const c = checkpointMTRNG(config.seed);
            for (let i = 0; i < resumeRngCallCount; i++) c();
            return c;
        })();
    const rng = withCallCount(cp);
    // The target likelihood is async: its Felsenstein column-sum runs on GPU
    // (f32) or CPU/WASM (f64) per the program-wide `gpuPolicy`, so the whole
    // chain scores on one tier (sampler == scorer; detailed balance preserved).
    //
    // F5.5 Phase 3a (registry version) — sampled parameters live in
    // `currentExtra` and are folded into TKF92Params by `tkf92ParamsFromState`
    // on demand (per likelihood eval, per kernel call).  No `currentParams`
    // cache, no rebuild-on-accept invariant: state-derivation is centralised
    // in `tkf92ParamsFromState`, which returns `config.params` by identity
    // (zero-cost fast path) when no canonical sampled-param slot is present.
    // F4.4 stepping-stone β-power: scale the untempered likelihood by β so
    // the chain targets π_β(θ) ∝ p(D|θ)^β · p(θ).  β=1 (or unset) is the
    // posterior — no-op.  β=0 is the prior — likelihood drops out.  Forbid
    // combining with `params.temperature*` (different sampling regime).
    const betaPower = config.betaPower ?? 1;
    if (!(betaPower >= 0 && betaPower <= 1 && Number.isFinite(betaPower))) {
        throw new Error(`runMCMC: betaPower must be in [0, 1], got ${betaPower}`);
    }
    if (betaPower !== 1) {
        const tSub = config.params.temperatureSub ?? config.params.temperature ?? 1;
        const tInd = config.params.temperatureIndel ?? config.params.temperature ?? 1;
        if (tSub !== 1 || tInd !== 1) {
            throw new Error(
                `runMCMC: betaPower=${betaPower} cannot be combined with non-trivial ` +
                `params.temperature*/temperatureSub/temperatureIndel (=${tSub}/${tInd}).  ` +
                `Use one tempering mechanism at a time — betaPower is the F4.4 linear ` +
                `β-power on the total likelihood, temperatureSub/Indel are per-component ` +
                `model tempering for replica exchange.`,
            );
        }
    }
    // ★★ β ENTERS AS THE `'sub'` TEMPERATURE AXIS, ONCE, HERE — the single place the chain's base
    //    params are established.  `T_sub = 1/β` ⇒ `invT_sub = β` ⇒ `β · logSub` inside
    //    `makeTargetLogLikelihood`, which is what every move's target is built from.  Two
    //    properties follow BY CONSTRUCTION rather than by discipline:
    //      (a) SUBSTITUTION-ONLY — `logIndel` and the trait factor are untouched;
    //      (b) UNIVERSAL — a realign or regraft kernel that builds its own target from these params
    //          gets the same β as `treeScale` does, so a rung has ONE stationary law.
    //    ⚠ β=1 leaves the object UNTOUCHED (identity), so an ordinary run is byte-identical: the
    //      `T_sub === 1` fast path in `ts/mcmc.ts` is the same branch it took before.
    //    ⚠ β=0 ⇒ T_sub=∞ ⇒ `invT_sub = 0`, and the reference distribution is the INDEL PRIOR
    //      `p_indel(alignment, lengths | tree) · p(θ)` — a NORMALISED generative law, which is what
    //      keeps the stepping-stone identity `∏ r_k = p(D)` valid.  (The old scheme's β=0 dropped
    //      the indel model too, leaving alignments to random-walk under no model at all.)
    const baseParams: TKF92Params = betaPower === 1
        ? config.params
        : { ...config.params, temperatureSub: 1 / betaPower };
    // `evalLL` re-derives the live TKF92Params from `currentExtra` on every
    // call via {@link tkf92ParamsFromState} (zero-cost fast path = object
    // identity when no canonical sampled-param slot is present).  The
    // mutable closure on `currentExtra` keeps the function-pointer type
    // unchanged at call sites — sites still pass a History; the params
    // come implicitly through the chain's extra-state.
    const evalLLCore = async (h: History): Promise<Real> => {
        const params = tkf92ParamsFromState(currentExtra, baseParams);
        // #157: bind the LIVE `currentExtra` (read fresh each call — it is updated
        // on accept, incl. just before the post-move `currentLL` refresh) so a
        // target owning extra state scores `h` against the current owned slots.
        return makeTargetLogLikelihood(params, bindExtra(targetConfig, currentExtra))(h);
    };
    // ⛔⛔ betaPower is NOT applied here any more, and that is the point.  It used to multiply the
    // TOTAL likelihood (substitution + indel + trait) at this ONE site, which had two consequences
    // the owner identified as wrong (2026-12-16): it tempered the INDEL model, and because only
    // `treeScale` / `branchSlide` / the term-op arm read `evalLL`, every alignment and topology
    // kernel built its own UNTEMPERED target from `iterParams` — so a rung at β<1 mixed kernels
    // reversible w.r.t. DIFFERENT laws and had no single stationary distribution.
    // ⇒ β is now injected as the `'sub'` TEMPERATURE axis (`T_sub = 1/β`) on the params, below.
    // That axis is applied inside `makeTargetLogLikelihood` (`ts/mcmc.ts` `invT_sub · logSub`), so
    // it is SUBSTITUTION-ONLY by construction and reaches EVERY move automatically — the same
    // mechanism `runReplicaMCMC` already uses per rung (`temperatureSub: Tsub[c]`).
    const evalLL: (h: History) => Promise<Real> = evalLLCore;
    resetTierUsage(); // run-scoped tier tally (one chain per worker process in the campaign)

    // Snapshot configuration validation.  A snapshot is written when EITHER a
    // `snapshotPath` OR an injected `checkpointStore` is configured (the store
    // is the browser/Web-Worker seam) — both need `alphabet` for the
    // cigartree-encoded snapshot.
    if ((config.snapshotPath !== undefined || config.checkpointStore !== undefined)
        && !config.alphabet) {
        throw new Error('runMCMC: alphabet required when snapshotPath / checkpointStore is set');
    }
    if (config.errorSnapshotPath !== undefined && !config.alphabet) {
        throw new Error('runMCMC: alphabet required when errorSnapshotPath is set');
    }
    const snapshotInterval = config.snapshotInterval ?? 0;

    // Prior terms.  Mirrors mcmc-runner.ts pattern: chain target is
    // `logLikelihood(h) + priorLogProb(h)`; move-accept ratios include
    // only the *prior delta* (each kernel's reported HR already covers
    // the likelihood-ratio term for AS/PGA/PG).
    // #145B Stage 4: a config.finalTarget joins the term list as a synthetic
    // override-carrier, so the rest of the chain treats it exactly like a
    // term-supplied override (single-chain path; replica wires the same
    // targetConfig into its swap criterion via the shared `buildTargetConfig`).
    // The per-chain target config is built ONCE here and threaded to every move
    // (evalLL captures it; the kernels take it via param).  No override ⇒
    // undefined ⇒ base TKF92, bit-identical.
    const { terms, targetConfig } = buildTargetConfig(config.priorTerms, config.finalTarget);
    // F5.5 Stage 2: track `extra` (term-introduced sampled state) through the
    // chain.  Initialize by walking each term's `sampleInitial` in registration
    // order so later terms can read earlier-populated slots.  No-op for terms
    // with empty `stateSchema` (the only in-tree term today,
    // exponentialBranchLengthPrior, returns an empty Map).
    let currentExtra: Map<string, StateSlot> = emptyExtraState();
    if (config.resumeExtra !== undefined) {
        // `resumeExtra` may be a FULL resume (every owned slot restored) OR a
        // PARTIAL pre-seed (e.g. Mode-2 supplies only the tree-state slots
        // tree.nodeTimes/clockRates/root).  Adopt it, then SEED any term whose
        // declared slots are not all present — so a plugin's own slots get
        // initialised even alongside a pre-seeded resumeExtra (the fix for the
        // Mode-2 × auto-seeded-plugin clash: `--time-tree --sample-mixdom` etc.
        // used to throw "slot not in extra" mid-chain because all sampleInitial
        // was skipped; doc/plans/compatibility-by-default.md matrix finding #1).
        // A FULL resume has every owned slot present ⇒ no term is re-seeded ⇒ no
        // RNG consumed ⇒ resume stays bit-identical.  Present slots are never
        // overwritten (restored/pre-seeded values win).
        currentExtra = config.resumeExtra;
        for (const term of terms) {
            const schema = term.stateSchema ?? [];
            if (schema.length === 0) continue;                                  // owns no slots
            if (schema.every((e) => currentExtra.has(e.slotName))) continue;    // all present ⇒ skip (no RNG)
            const partial: ChainState = { history: initialHistory, extra: currentExtra };
            const slots = term.sampleInitial(rng, partial);
            for (const [name, slot] of slots) if (!currentExtra.has(name)) currentExtra.set(name, slot);
        }
    } else {
        for (const term of terms) {
            const partial: ChainState = { history: initialHistory, extra: currentExtra };
            const slots = term.sampleInitial(rng, partial);
            for (const [name, slot] of slots) currentExtra.set(name, slot);
        }
    }
    // F5.5 Phase 3a (registry version) — validate at chain start that no
    // two terms claim the same canonical sampled-parameter slot and that
    // each canonical slot is declared with the registry-required kind.
    // Catches the order-dependence footgun the old `paramsOverlay` had no
    // way to detect.  Throws on violation.
    validateCanonicalSlotOwnership(terms, TKF92_SLOT_SPECS);
    // F3 (\secref{timetree}) — resolve the tree-state mode from the slots the
    // terms / resume populated, BEFORE seeding the Mode-1 branch-length slot
    // (which would otherwise collide with the Mode-2 slots).  Mode 1 (every
    // chain today) returns 'mode1' and proceeds unchanged.
    const treeMode = validateTreeStateMode(currentExtra);
    // Compat (doc/plans/compatibility-by-default.md): fail-loud at chain start if a
    // scheduled TERM operator declares an effectClass incompatible with the active
    // mode.  No-op for the existing param/ordering/partition operators (they declare
    // no structural effectClass); the gate for future topology/branch-length term
    // operators incl. the neural proposal kernel.  `config.fixedTopology` (set by
    // the CLI for MixDom) extends the same gate to reject a topology term-op under
    // a fixed-topology mode (the builtin topology moves are disabled separately by
    // the CLI; this catches the TERM-op blind spot).
    validateTermOpModeCompatibility(
        { mode2: treeMode === 'mode2', fixedTopology: config.fixedTopology ?? false },
        terms.flatMap((t) => t.operators ?? []),
    );
    if (treeMode === 'mode2') {
        // Enforce the rate–time calibration mandate (\secref{calibration}).
        validateCalibrationMandate(terms, currentExtra, initialHistory.tree);
        // Mode-2 branch lengths are DERIVED B_n = clockRate_n·(t_parent−t_n)
        // (\eqref{eq:timetreebranchlength}).  The likelihood reads
        // history.branchLength directly, so seed the working history with the
        // derived lengths; the time-tree moves (\secref{timetreemoves}) keep
        // history.branchLength in sync by re-deriving on every proposal.  No
        // tree.branchLengths slot in Mode 2 (mutually exclusive with the Mode-2
        // slots; the per-accept mirror below is gated to Mode 1).
        initialHistory = { ...initialHistory, branchLength: deriveBranchLengths(currentExtra, initialHistory.tree) };
    } else {
        // F3.2 Stage A (Mode 1) — populate the canonical `'tree.branchLengths'`
        // slot from the initial history's branch lengths.  System-owned slot;
        // not claimed by any term.  Subsequent stages migrate operators to
        // write to this slot via extraPatch; for now the slot is a passive
        // mirror refreshed after every accepted move.
        currentExtra.set('tree.branchLengths', branchLengthsStateSlot(initialHistory.branchLength));
    }

    // F2.5b DP-7 (`\secref{tkfdp-tempering}`): the prior is summed through the
    // separable-tempering helper so a term that exposes a tempered axis via
    // `logProbDecomposed` is divided by that axis's temperature.  Post-Amendment-3
    // the cap-2 TKF-DP term is UNTEMPERED — its CRP + Potts/α_z prior sits entirely
    // on the `'default'` axis (T=1) — so this is BIT-IDENTICAL to the untempered
    // `sumTermLogProbs` on EVERY chain, including a tempered TKF-DP rung; the coupling
    // tempering acts on the LIKELIHOOD side (the `'coupling-excess'` correction in
    // `makeTargetLogLikelihood`), not on the prior.  The helper stays general so a
    // future tempered-prior term would be divided by its axis temperature here.  The
    // lookup reads the chain's fixed tempering from `config.params`.
    const tempLookup = (axisName: string): Real => getTempAxis(baseParams, axisName);
    const sumPrior = (state: ChainState): Real => sumTermLogProbsTempered(terms, state, tempLookup);
    // priorLogProb reads `currentExtra` via closure — when the runner accepts
    // a topology move whose `onHistoryProposed` hook patched extra-state, the
    // assignment below propagates to subsequent prior evaluations naturally.
    const priorLogProb: (h: History) => Real = terms.length === 0
        ? () => 0
        : (h: History) => sumPrior({ history: h, extra: currentExtra });

    // F2.5b DP-6 column-changing realign: a term that declares
    // `realignDecoupledFactors` (the cap-2 TKF-DP cluster prior) makes an alignment
    // move (a) score its realign DECOUPLED — those factor overrides stripped, so the
    // kernel sees ordinary singleton Felsenstein and never touches a coupled/orphaned
    // partition — and (b) fire `onHistoryProposed` to re-seat the changed columns'
    // couplings + carry the repair Hastings term, with the prior delta taken on the
    // PATCHED extra (eq tkfdp-column-changing-accept).  Absent ⇒ both are `undefined`
    // and the align moves run exactly as before (bit-identical).
    const repairFactorKeys = new Set(terms.flatMap(t => t.realignDecoupledFactors ?? []));
    const repairAccept: RepairAccept | undefined = repairFactorKeys.size > 0 ? { terms, sumPrior } : undefined;

    // F2.5b "real S-1" pinned-pair realign (Extension H): the single term (if any) that pins the
    // `alignBranch` envelope to a partition-preserving span.  At most one — the hook consumes rng,
    // so >1 would be order-ambiguous.  Absent ⇒ alignBranch runs full-branch (bit-identical).
    const anchorTerms = terms.filter(t => t.proposeRealignAnchors);
    if (anchorTerms.length > 1) {
        throw new Error(`runMCMC: at most one term may define proposeRealignAnchors (the S-1 pinned-realign env-proposer); found ${anchorTerms.length}.`);
    }
    const anchorTerm = anchorTerms[0];

    let current = initialHistory;
    let currentLL = await evalLL(current);
    // F4.6 (#39): on resume, adopt the checkpoint's cached log-target when it agrees with the fresh
    // evaluation to rounding.  The fresh value can differ in the last ulp (the cigartree round-trip
    // rebuilds the history's Maps/Sets in a different iteration order ⇒ a different float
    // summation order), which would make the resumed trace — and any MH comparison against the
    // current state — differ from an uninterrupted run's.  A materially different value (stale /
    // mismatched checkpoint) is ignored in favour of the fresh evaluation.
    if (config.resumeLogLikelihood !== undefined && Number.isFinite(currentLL)
        && Math.abs(config.resumeLogLikelihood - currentLL) <= 1e-9 * Math.max(1, Math.abs(currentLL))) {
        currentLL = config.resumeLogLikelihood;
    }
    let currentPrior = priorLogProb(current);
    const recordPerIter = config.recordPerIter ?? false;
    const recordSampled = config.recordSampledHistories ?? !(config.skipSampledHistoriesStorage ?? false);
    const recordExtras = config.recordSampledExtras ?? false;
    const moveTypeKeys = BUILTIN_MOVE_TYPES;
    const wallByMove = new Map<string, MoveWallStats>(
        moveTypeKeys.map((k) => [k, { sumMs: 0, sumMsSq: 0, count: 0 }]),
    );
    // BAli-Phy-bar observability: ESJD + topology RF-jump per move type.
    const moveObs = new Map<string, MoveObsStats>(
        moveTypeKeys.map((k) => [k, { sumEsjd: 0, sumRfJump: 0, topoChanges: 0 }]),
    );
    const thinning = config.thinning ?? 1;
    if (thinning < 1) throw new Error(`thinning must be >= 1; got ${thinning}`);
    const burnIn = config.burnIn ?? 0;
    if (burnIn < 0) throw new Error(`burnIn must be >= 0; got ${burnIn}`);

    const result: MCMCResult = {
        finalHistory: current,
        finalExtra: currentExtra,
        finalRngState: cp.saveState(),   // placeholder; overwritten with the post-loop state below
        finalMoveState: {},              // placeholder; collected from the moves post-loop below
        iterations: 0,                   // incremented per committed iteration; the ACTUAL count run (≤ numIterations)
        acceptanceCounts: {
            alignSubtree: { accepted: 0, proposed: 0 },
            alignBranch: { accepted: 0, proposed: 0 },
            alignNode: { accepted: 0, proposed: 0 },
            alignBranchFull: { accepted: 0, proposed: 0 },
            alignNodeFull: { accepted: 0, proposed: 0 },
            pruneGraftAlign: { accepted: 0, proposed: 0 },
            pruneGraft: { accepted: 0, proposed: 0 },
            nniAlign: { accepted: 0, proposed: 0 },
            nni: { accepted: 0, proposed: 0 },
            treeScale: { accepted: 0, proposed: 0 },
            branchSlide: { accepted: 0, proposed: 0 },
            sliceBranch: { accepted: 0, proposed: 0 },
            slideNode: { accepted: 0, proposed: 0 },
            slideNodeAlign: { accepted: 0, proposed: 0 },
            reattachMtm: { accepted: 0, proposed: 0 },
            batchReattach: { accepted: 0, proposed: 0 },
            timeValidSlideMtm: { accepted: 0, proposed: 0 },
            timeValidSlide: { accepted: 0, proposed: 0 },
            tkfdpTopology: { accepted: 0, proposed: 0 },            termOperator: { accepted: 0, proposed: 0 },
        },
        termOpAcceptanceCounts: new Map(),
        moveObs,
        logHRs: [],
        logLikelihoods: [],
        logPriors: [],
        sampledHistories: [],
        sampledExtras: recordExtras ? [] : undefined,
        logLikelihoodThinned: [],
        logPriorThinned: [],
        burnInRecords: 0,
        lengthCapRejections: 0,
        stoppedReason: 'iterations',
        // Placeholder; the real projection is assembled from the flat arrays
        // just before `return result`.
        trace: {
            logLikelihood: [], acceptanceRates: new Map(), errorCounts: new Map(),
            wallClockByMoveType: new Map(), sampledHistories: [], treeDistance: [],
            alignmentDistance: [], totalSeqLength: [], maxSeqLength: [], wallClockMs: [],
            burnInRecords: 0, lengthCapRejections: 0,
        },
    };
    if (recordPerIter) {
        result.perIterMoveType = [];
        result.perIterAccepted = [];
    }

    // #71: these are `let` (not `const`) so auto-weighting can rewrite them
    // in place — `selectMove` reads them through its closure, so updating the
    // scalars retunes the proposal mix with no other change.  When
    // `adaptMoveWeights` is false they are never reassigned ⇒ bit-identical.
    // EVERY weight reads with `?? 0`: an omitted weight is a disabled move, NOT
    // an `undefined` that poisons `totalWeight` to NaN (which then routes every
    // proposal to the fallback move — a silent footgun that masqueraded as a
    // mixing failure).  alignSubtree/pruneGraftAlign/pruneGraft previously lacked
    // the guard; all are uniform now.
    // Class×move product weight (\secref sampler-intent-redesign §2): the effective per-move selection
    // weight is `w_i = C_{class(i)} · m_i`.  `m_i` is the raw `config.moveWeights` entry (the within-class
    // mix, the quantity adaptation retunes); `classWeightOf` supplies `C_class` (the user's cross-class
    // lever, defaulting to 1 for any absent class).  With the field omitted every `C_class = 1`, so
    // `w_i = 1 · m_i = m_i` bit-EXACTLY — a pure, behaviour-preserving refactor on the default path.
    const classWeights = config.classWeights ?? {};
    const classOfMove = (mt: MoveType): MoveClass | undefined => {
        const d = moveRegistry[mt];
        return d !== undefined ? moveClassOf(d) : undefined;
    };
    const classWeightOf = (mt: MoveType): number => {
        const cls = classOfMove(mt);
        return cls !== undefined ? (classWeights[cls] ?? 1) : 1;
    };
    // Raw within-class weights m_i (from config; the seed of `mwCur`, the adapted mix).
    const mAS = config.moveWeights.alignSubtree ?? 0;
    const mAB = config.moveWeights.alignBranch ?? 0;
    const mAN = config.moveWeights.alignNode ?? 0;
    const mABF = config.moveWeights.alignBranchFull ?? 0;
    const mANF = config.moveWeights.alignNodeFull ?? 0;
    const mPGA = config.moveWeights.pruneGraftAlign ?? 0;
    const mPG = config.moveWeights.pruneGraft ?? 0;
    const mNNIA = config.moveWeights.nniAlign ?? 0;
    const mNNI = config.moveWeights.nni ?? 0;
    const mTS = config.moveWeights.treeScale ?? 0;
    const mBS = config.moveWeights.branchSlide ?? 0;
    const mSB = config.moveWeights.sliceBranch ?? 0;
    const mSN = config.moveWeights.slideNode ?? 0;
    const mSNA = config.moveWeights.slideNodeAlign ?? 0;
    const mSPM = config.moveWeights.reattachMtm ?? 0;
    const mBMTR = config.moveWeights.batchReattach ?? 0;
    const mTVSM = config.moveWeights.timeValidSlideMtm ?? 0;
    const mTVS = config.moveWeights.timeValidSlide ?? 0;
    const mTkfdpTopo = config.moveWeights.tkfdpTopology ?? 0;
    // Effective weights w_i = m_i · C_class — what `selectMove` reads (rewritten in place by adaptation).
    let wAS = mAS * classWeightOf('alignSubtree');
    let wAB = mAB * classWeightOf('alignBranch');
    let wAN = mAN * classWeightOf('alignNode');
    let wABF = mABF * classWeightOf('alignBranchFull');
    let wANF = mANF * classWeightOf('alignNodeFull');
    let wPGA = mPGA * classWeightOf('pruneGraftAlign');
    let wPG = mPG * classWeightOf('pruneGraft');
    let wNNIA = mNNIA * classWeightOf('nniAlign');
    let wNNI = mNNI * classWeightOf('nni');
    let wTS = mTS * classWeightOf('treeScale');
    let wBS = mBS * classWeightOf('branchSlide');
    let wSB = mSB * classWeightOf('sliceBranch');
    let wSN = mSN * classWeightOf('slideNode');
    let wSNA = mSNA * classWeightOf('slideNodeAlign');
    let wSPM = mSPM * classWeightOf('reattachMtm');
    let wBMTR = mBMTR * classWeightOf('batchReattach');
    let wTVSM = mTVSM * classWeightOf('timeValidSlideMtm');
    let wTVS = mTVS * classWeightOf('timeValidSlide');
    let wTkfdpTopo = mTkfdpTopo * classWeightOf('tkfdpTopology');
    // SlideNode-family tunables (\secref{slidenode}).
    const slideReach = config.slideReach ?? Infinity;
    const slideDecay = config.slideDecay ?? 1;
    const sliceWidth = config.sliceWidth ?? 1;
    const sliceSteps = config.sliceSteps ?? 10;
    // reattachMtm (\secref{spraPendantMTM}) tunables.
    const pendantTries = config.pendantTries ?? 4;
    // BMTR (\secref{batchreattach}) tunables.
    const bmtrN = config.bmtrCandidates ?? 32;
    const bmtrExternal = config.bmtrExternal ?? 'carried';
    const bmtrRealign = config.bmtrRealign ?? true;
    const bmtrReach = config.bmtrReach ?? Infinity;
    const bmtrBeta = config.bmtrBeta ?? (config.reattachAttachBeta ?? 0.1);
    const bmtrDeferPendant = config.bmtrDeferPendant ?? false;
    // Attachment policy for the GLOBAL prune-regraft moves (SPRA/SPR + reattachMtm):
    // the likelihood-weighted bali-phy edge selection (\secref{attachpolicy},
    // \proposal_L) when configured, else uniform.  Loop-invariant; shared so SPRA/SPR
    // pick the SAME policy as reattachMtm rather than hardcoding uniform (the spec
    // sanctions \pgamtm/\pgmtm under \proposal_L — the policy supplies only the
    // topology selection).  NNI/NNIA (symmetric 'nn') and slideNode (distance-
    // weighted) keep their own policies and are unaffected.
    const cfgAttach: 'uniform' | LikelihoodWeightConfig =
        config.reattachAttach === 'likelihood'
            // Default β 0.1 = the documented CLI default (--reattach-attach-beta) and the sibling
            // BMTR fallback (:3837).  A direct-API caller that omits beta gets the same default the
            // CLI documents (the `?? 1` here was an API≠CLI drift — audit M2, 2026-07-13).
            ? { kind: 'likelihood', beta: config.reattachAttachBeta ?? 0.1 }
            : 'uniform';
    // logNormal-MULTIPLIER pendant proposal step σ (log-space): the resampled pendant is the
    // CURRENT pendant scaled by exp(σ·N(0,1)) (see {@link logNormalMultiplierSample}).  σ is a
    // DATA-INDEPENDENT constant — the proposal's data scale comes from the current pendant length
    // it multiplies, NOT from a rate derived from the (initial) branch lengths.  This is the fix
    // for the checkpoint/resume drift: the old `1/mean-initial-branch-length` rate was baked from
    // the initial history and differed on resume (whose "initial" history is the evolved
    // checkpoint), silently changing the proposal and breaking bit-identical continuation.  A
    // multiplier of the (restored) current pendant carries no such run constant.  Default 1.0
    // (multiplier spans ≈e^±1 = 0.37–2.7× at 1σ); tune via `--pendant-sigma` (mixing-only).
    const pendantSigma = (config.pendantSigma !== undefined && config.pendantSigma > 0)
        ? config.pendantSigma
        : DEFAULT_PENDANT_SIGMA;
    // timeValidSlideMtm (\secref{timevalidspr}, #111): the created-rate marginal
    // (UCLN hyperparameters) the move draws reattachment rates from.  Sourced from
    // the single `priorTerms` entry that declares `clockHyper` (the uclnClockTerm).
    let uclnHyper: { logMean: Real; logSd: Real } | undefined;
    for (const t of terms) if (t.clockHyper !== undefined) uclnHyper = t.clockHyper;
    if ((wTVSM > 0 || wTVS > 0) && uclnHyper === undefined) {
        throw new Error(
            'runMCMC: timeValidSlide/timeValidSlideMtm move requires a uclnClockTerm in priorTerms ' +
            '(the created-rate marginal the move draws reattachment clock rates from).',
        );
    }
    // F5.5 Stage 2B — flatten term-provided operators into the move pool.
    // Each operator (e.g. `mvSkylineNeSlide`, a Dirichlet-on-exchangeabilities
    // proposal) carries an optional `weight` field (default 1); we sum these
    // alongside the built-in move weights so the user can balance kernel-mix
    // and term-introduced moves through a single weighting scheme.
    // F5.5: a target-likelihood plugin may retune another move's weight via
    // `moveWeightOverrides` (e.g. MixFrag zeroes `indelRSlide`, the scalar-`r`
    // move it makes inert).  The override WINS over the operator's own `weight`;
    // the CLI announces it (the runner stays silent).
    const moveWeightOverrides = collectMoveWeightOverrides(terms);
    if (moveWeightOverrides) validateMoveWeightOverrideOwnership(terms);
    // Term-op class×move product: a plugin operator's effective weight is also `C_class · m`, keyed by its
    // PRIMARY declared effect (`op.effectClass?.[0]` — mostly 'param', so `classWeights.param` scales the
    // parameter/phylodynamics movers).  Term-ops are not adapted, so `C_class` is a static scale here.
    // With `classWeights` omitted every `C_class = 1` ⇒ weight unchanged ⇒ bit-identical.
    const termOpClassWeight = (op: Operator): number => {
        const cls = op.effectClass?.[0];
        return cls !== undefined ? (classWeights[cls] ?? 1) : 1;
    };
    const termOps: { termName: string; op: Operator; weight: Real }[] = [];
    for (const t of terms) {
        for (const op of t.operators) {
            const ovr = moveWeightOverrides?.get(op.name);
            const base = ovr !== undefined ? ovr : (op.weight ?? 1);
            termOps.push({ termName: t.name, op, weight: base * termOpClassWeight(op) });
        }
    }
    // Ledger resume: restore each adapting move's serialized adaptation state (step sizes, round-robin
    // cursors, running stats) — the kernel-side analogue of `resumeExtra`.  Keyed `${termName}.${op.name}`;
    // a move that omits restoreState (stateless) is skipped.  Without this, a resumed chain would rebuild
    // moves at DEFAULT adaptation and diverge from the pre-resume run.
    if (config.resumeMoveState) {
        for (const { termName, op } of termOps) {
            const saved = config.resumeMoveState[`${termName}.${op.name}`];
            const m = op as unknown as { restoreState?: (s: unknown) => void };
            if (saved !== undefined && typeof m.restoreState === 'function') m.restoreState(saved);
        }
    }
    // F5.5 extension F: per-op window for adaptive step-size driving.
    // We track `recentAccepted` / `recentProposed` since the last
    // `adapt` call so each op sees the rate of its recent regime, not
    // a stale cumulative mean.  Only allocated when at least one op
    // declares `adapt` — backward compat for the existing terms.
    const ADAPT_INTERVAL_ITERS = 100;
    const adaptiveOps = termOps.filter(({ op }) => op.adapt !== undefined);
    const adaptWindow: Map<number, { accepted: number; proposed: number }> = new Map();
    if (adaptiveOps.length > 0) {
        for (let i = 0; i < termOps.length; i++) {
            if (termOps[i].op.adapt !== undefined) {
                // F4.6 (#39): a checkpoint taken mid-window restores the partial counts.
                const saved = config.resumeAdaptWindow?.[`${termOps[i].termName}.${termOps[i].op.name}`];
                adaptWindow.set(i, saved !== undefined
                    ? { accepted: saved.accepted, proposed: saved.proposed }
                    : { accepted: 0, proposed: 0 });
            }
        }
    }
    const wTermOps = termOps.reduce((s, { weight }) => s + weight, 0);
    // #71: `let` so the periodic re-tune can keep it consistent with the
    // rewritten weight scalars (the active-builtin total is held constant, so
    // this only ever drifts by float-rounding — recomputed defensively).
    let totalWeight = wAS + wAB + wAN + wABF + wANF + wPGA + wPG + wNNIA + wNNI + wTkfdpTopo + wTS + wBS + wSB + wSN + wSNA + wSPM + wBMTR + wTVSM + wTVS + wTermOps;
    // `!(>0)` catches NaN (an explicit NaN weight) as well as ≤0, instead of the
    // old `<= 0` which let NaN through to silently break move selection.
    if (!(totalWeight > 0)) {
        throw new Error(`runMCMC: total move weight must be a positive finite number (got ${totalWeight}); at least one move weight must be > 0 and none may be NaN`);
    }
    // Default 0.1 = the documented CLI default (--scale-bound); the CLI always passes cfg.scaleBound,
    // so this fallback only bites a direct-API caller that omits it (the `?? 0.5` was an API≠CLI drift
    // — audit M2, 2026-07-13).
    const logScaleBound = config.logScaleBound ?? 0.1;

    // #71 — auto-adjusting kernel (move-mix) weights state.  `mwActive` is the
    // set of BUILT-IN moves that start with positive weight; only these are
    // adapted (term-operators and disabled moves are untouched).  Adaptation
    // retunes the WITHIN-CLASS mix `m_i` and renormalises PER CLASS (each class's
    // raw total is held fixed — see `mwClassTotals`), so — since the effective
    // weight is `C_class · m_i` and `C_class` is constant — a class's total
    // effective contribution (the user's `classWeights` balance) is never
    // disturbed by adaptation, and `totalWeight` stays fixed.  `mwCur` holds the
    // RAW `m_i` (not the effective weight); the effective scalars `w*` are
    // recomputed as `m_i · C_class` after each re-tune.  All inert unless
    // `adaptMoveWeights` is set.
    const adaptMoveWeights = config.adaptMoveWeights ?? false;
    const mwAdaptInterval = config.moveWeightAdaptInterval ?? 200;
    const mwGain0 = config.moveWeightAdaptGain ?? 0.4;
    if (mwAdaptInterval < 1) {
        throw new Error(`moveWeightAdaptInterval must be >= 1; got ${mwAdaptInterval}`);
    }
    // mwInitial holds the RAW within-class weights m_i (NOT the effective m·C).
    const mwInitial: [MoveType, number][] = [
        ['alignSubtree', mAS], ['alignBranch', mAB], ['alignNode', mAN],
        ['alignBranchFull', mABF], ['alignNodeFull', mANF],
        ['pruneGraftAlign', mPGA], ['pruneGraft', mPG],
        ['nniAlign', mNNIA], ['nni', mNNI], ['tkfdpTopology', mTkfdpTopo], ['treeScale', mTS], ['branchSlide', mBS],
        ['sliceBranch', mSB], ['slideNode', mSN], ['slideNodeAlign', mSNA],
        ['reattachMtm', mSPM], ['batchReattach', mBMTR], ['timeValidSlideMtm', mTVSM], ['timeValidSlide', mTVS],    ];
    const mwActive: MoveType[] = mwInitial.filter(([, w]) => w > 0).map(([m]) => m);
    const mwCur = new Map<MoveType, number>(mwInitial.filter(([, w]) => w > 0));
    // Per-class grouping of the active moves + each class's FIXED raw total (the
    // within-class renormalisation target).  Adaptation calls the tested
    // `reweightMovesByESJD` helper once per class with these totals, so the mix
    // shifts within a class while the class total (hence the user's cross-class
    // balance) is preserved.
    const mwByClass = new Map<MoveClass, MoveType[]>();
    const mwClassTotals = new Map<MoveClass, number>();
    for (const m of mwActive) {
        const cls = classOfMove(m) ?? 'param';   // registry-mapped primary effect
        const arr = mwByClass.get(cls); if (arr) arr.push(m); else mwByClass.set(cls, [m]);
        mwClassTotals.set(cls, (mwClassTotals.get(cls) ?? 0) + mwCur.get(m)!);
    }
    // Windowed ESJD accumulators (squared jump in log-target) + proposal counts,
    // reset every `mwAdaptInterval` iters so each re-tune sees the recent regime.
    const mwEsjd = new Map<MoveType, number>(mwActive.map((m) => [m, 0]));
    const mwProp = new Map<MoveType, number>(mwActive.map((m) => [m, 0]));
    // #71-mixed: parallel windowed accumulator of per-move topology jumps (Σ RF²),
    // so the re-tune can credit topology movers (which the alignment-dominated
    // log-target ESJD starves).  Inert (never read) unless objective === 'mixed'.
    const mwObjective = config.moveWeightAdaptObjective ?? 'esjd';
    const mwRf2 = new Map<MoveType, number>(mwActive.map((m) => [m, 0]));
    // #71-mixed: bounded ring buffer of recent chain states, used ONLY by the
    // mixed adapter to estimate the windowed alignment/topology trace-ESS that
    // sets the bottleneck group multiplier (1/ESS).  Independent of
    // `recordSampledHistories` (so the adapter works even when the caller does
    // not store the full trace) and bounded so memory is O(W), not O(iters).
    // Empty/untouched unless objective === 'mixed'.
    const MW_HIST_WINDOW = 200;
    const mwHistWindow: History[] = [];
    // Seedable so a multi-block chain (replica exchange) keeps the gain decaying
    // across blocks instead of resetting it every block (see `moveWeightAdaptCount0`).
    let mwAdaptCount = config.moveWeightAdaptCount0 ?? 0;

    // Length cap.  Mirror mcmc-runner.ts §"Hard cap on internal seq
    // lengths": ratio cap on internals (default 2× max-leaf), plus an
    // optional absolute cap on every node.
    const ratio = config.maxInternalSeqLenRatio ?? 2;
    if (ratio < 1) throw new Error(`maxInternalSeqLenRatio must be >= 1; got ${ratio}`);
    let maxLeafLen = 0;
    for (const [n, len] of initialHistory.seqLen.entries()) {
        if (degree(n, initialHistory.tree) === 1 && len > maxLeafLen) maxLeafLen = len;
    }
    const lengthCap = ratio * maxLeafLen;
    const absSeqCap = config.maxSeqLength ?? Infinity;
    // #76 — effective cap handed to the realignment kernels so they reject an
    // over-length proposal BEFORE the O(L²) DP (the post-acceptance reversion
    // below would reject it anyway; this just bounds the per-iter cost so a hot
    // tempered rung can't generate a runaway-length proposal that hangs).
    const proposalSeqCap = Math.min(lengthCap, absSeqCap);
    if (Number.isFinite(absSeqCap) && absSeqCap < 1) {
        throw new Error(`maxSeqLength must be >= 1; got ${absSeqCap}`);
    }
    const branchLengthCap = config.maxBranchLength ?? Infinity;
    if (Number.isFinite(branchLengthCap) && branchLengthCap <= 0) {
        throw new Error(`maxBranchLength must be > 0; got ${branchLengthCap}`);
    }
    const respectsLengthCap = (h: History): boolean => {
        if (Number.isFinite(absSeqCap)) {
            for (const L of h.seqLen.values()) if (L > absSeqCap) return false;
        }
        if (Number.isFinite(branchLengthCap)) {
            for (const t of h.branchLength.values()) if (t > branchLengthCap) return false;
        }
        if (!Number.isFinite(lengthCap)) return true;
        for (const [n, len] of h.seqLen.entries()) {
            if (len > lengthCap && degree(n, h.tree) !== 1) return false;
        }
        return true;
    };

    type MoveSelection =
        | { kind: 'builtin'; type: MoveType }
        | { kind: 'termOp'; index: Integer };
    function selectMove(u: number): MoveSelection {
        let acc = 0;
        acc += wAS;   if (u < acc) return { kind: 'builtin', type: 'alignSubtree' };
        acc += wAB;   if (u < acc) return { kind: 'builtin', type: 'alignBranch' };
        acc += wAN;   if (u < acc) return { kind: 'builtin', type: 'alignNode' };
        acc += wABF;  if (u < acc) return { kind: 'builtin', type: 'alignBranchFull' };
        acc += wANF;  if (u < acc) return { kind: 'builtin', type: 'alignNodeFull' };
        acc += wPGA;  if (u < acc) return { kind: 'builtin', type: 'pruneGraftAlign' };
        acc += wPG;   if (u < acc) return { kind: 'builtin', type: 'pruneGraft' };
        acc += wNNIA; if (u < acc) return { kind: 'builtin', type: 'nniAlign' };
        acc += wNNI;  if (u < acc) return { kind: 'builtin', type: 'nni' };
        acc += wTkfdpTopo; if (u < acc) return { kind: 'builtin', type: 'tkfdpTopology' };
        acc += wTS;   if (u < acc) return { kind: 'builtin', type: 'treeScale' };
        acc += wBS;   if (u < acc) return { kind: 'builtin', type: 'branchSlide' };
        acc += wSB;   if (u < acc) return { kind: 'builtin', type: 'sliceBranch' };
        acc += wSN;   if (u < acc) return { kind: 'builtin', type: 'slideNode' };
        acc += wSNA;  if (u < acc) return { kind: 'builtin', type: 'slideNodeAlign' };
        acc += wSPM;  if (u < acc) return { kind: 'builtin', type: 'reattachMtm' };
        acc += wBMTR; if (u < acc) return { kind: 'builtin', type: 'batchReattach' };
        acc += wTVSM; if (u < acc) return { kind: 'builtin', type: 'timeValidSlideMtm' };
        acc += wTVS;  if (u < acc) return { kind: 'builtin', type: 'timeValidSlide' };        // F5.5 Stage 2B — term-provided operator.  Cumulative pass through
        // termOps in declaration order; numerical rounding at the tail end
        // safely falls into the last termOp (or branchSlide if termOps is
        // empty, since wBS + wTermOps == 0 means we never reach this branch).
        for (let i = 0; i < termOps.length; i++) {
            acc += termOps[i].weight;
            if (u < acc) return { kind: 'termOp', index: i };
        }
        // Numerical fallback (rounding at the right edge of totalWeight).
        return termOps.length > 0
            ? { kind: 'termOp', index: termOps.length - 1 }
            : { kind: 'builtin', type: 'branchSlide' };
    }

    // Snapshot writer.
    const writeSnapshotAsync = (iter: Integer, failed?: boolean, error?: Error) => {
        const path = failed ? config.errorSnapshotPath! : config.snapshotPath!;
        const snapshot: MCMCSnapshot = {
            iter,
            history: historyToCigarTree(current, undefined, config.alphabet!),
            currentLogLikelihood: currentLL,
            rngSeed: config.seed,
            rngCallCount: rng.getCallCount(),
            acceptanceCounts: Object.fromEntries(
                Object.entries(result.acceptanceCounts),
            ),
            errorCounts: {},
            burnInRecords: result.burnInRecords,
            alphabet: [...config.alphabet!],
            failedIter: failed,
            errorMessage: error?.message,
            errorStack: error?.stack,
            timestampMs: Date.now(),
            // F5.5 Stage 2: persist `ChainState.extra` iff any term has
            // populated it (avoids a no-op field on every legacy snapshot).
            // F3.2 Stage A — system-managed `tree.*` slots are ephemeral
            // runtime mirrors regenerable from history.branchLength on resume;
            // exclude them from snapshot to preserve back-compat with legacy
            // snapshots (no spurious `extra` field on chains without
            // term-introduced sampled state).
            extra: (() => {
                const persisted = new Map<string, StateSlot>();
                for (const [k, v] of currentExtra) {
                    if (k.startsWith('tree.')) continue;
                    persisted.set(k, v);
                }
                return persisted.size > 0 ? serializeExtra(persisted) : undefined;
            })(),
            // F4.6 — the EXACT MT stream position + every adapting move's state, so a
            // `--resume` continuation is bit-identical even for adapting moves (the
            // `rngCallCount` replay alone does not restore move-adaptation state).  The
            // ledger epoch checkpoint captures the same trio (rngState/moveState/extra).
            rngState: mtStateToHex(cp.saveState()),
            moveState: (() => {
                const ms: Record<string, unknown> = {};
                for (const { termName, op } of termOps) {
                    const m = op as unknown as { serializeState?: () => unknown };
                    if (typeof m.serializeState === 'function') ms[`${termName}.${op.name}`] = m.serializeState();
                }
                return ms;
            })(),
            manifestHash: config.manifestHash,
            numIterations: config.numIterations,
            // F4.6 (#39): burn-in config + the mid-window adaptation counters, so a resume
            // continues burn-in (and its step-size adaptation) as one seamless run.
            burnIn,
            thinning,
            historyKeyOrder: historyKeyOrderOf(current),
            adaptWindow: adaptWindow.size > 0 ? (() => {
                const aw: Record<string, { accepted: number; proposed: number }> = {};
                for (const [i, w] of adaptWindow) {
                    aw[`${termOps[i].termName}.${termOps[i].op.name}`] = { accepted: w.accepted, proposed: w.proposed };
                }
                return aw;
            })() : undefined,
        };
        // Route through the injected store when present; otherwise fall back to
        // the Node fs store for `path` (byte-identical to the old inline write).
        const store = config.checkpointStore ?? fsCheckpointStoreLazy(path);
        store.save(snapshot);
    };

    let currentIter = startIter;
    // #174: linear-space SMIDE Forward for this run when a finite budget is set.
    const prevForwardMemoryBudget = getForwardMemoryBudget();
    setForwardMemoryBudget(config.forwardMemoryBudget ?? Infinity);
    // Program-wide GPU policy for this run (swarm workloads typically pin the
    // Forward to CPU via 'felsenstein'/'neither').  Run-scoped: restored below.
    const prevGpuPolicy = getGpuPolicyRaw();
    if (config.gpuPolicy) setGpuPolicy(config.gpuPolicy);
    try {
    for (let iter = startIter; iter < config.numIterations; iter++) {
        currentIter = iter;
        // Cooperative cancellation (e.g. a Web Worker's Stop button): halt the chain but RETURN normally so
        // the caller gets the partial result (the retained `sampledHistories` → the browser consensus decode),
        // instead of a hard worker.terminate() that discards everything. Undefined for every other caller ⇒
        // a no-op ⇒ node byte-identical.
        // The ONLY caller-driven early stop.  A boundary wall-clock cap arrives THROUGH this
        // same predicate (see `ts/run-controls.ts:wallClockShouldStop`); the kernel reads no
        // ambient time itself, so its trajectory is host- and machine-independent.
        // Cooperative yield FIRST (browser only): drain the worker's task queue so a pending Stop
        // message is delivered and the `shouldStop` check below sees it THIS iteration.  No-op on Node.
        if (config.cooperativeYield) await config.cooperativeYield();
        if (config.shouldStop?.()) {
            result.stoppedReason = 'cancelled';
            break;
        }
        result.iterations++;   // committed to running this iteration's move (past the stop check)

        const h_pre = current;
        const rngCallCountBefore = rng.getCallCount() + resumeRngCallCount;
        // Re-derive live TKF92Params from currentExtra at the top of each
        // iter (object-identity fast path when no canonical slot is set —
        // zero overhead for legacy chains).  Used by every move-kernel call
        // below; the accept block re-derives independently via evalLL when
        // the move's proposedExtra changes currentExtra.
        const iterParams = tkf92ParamsFromState(currentExtra, baseParams);
        const sel = selectMove(rng() * totalWeight);
        // For wall-clock + perIterMoveType + onProposal callbacks, lumped
        // term-ops report as `'termOperator'`; per-op detail goes into
        // `result.termOpAcceptanceCounts` keyed by `${termName}.${opName}`.
        const moveType: MoveType = sel.kind === 'builtin' ? sel.type : 'termOperator';
        if (config.onIterStart) config.onIterStart(iter, moveType, current);
        result.acceptanceCounts[moveType].proposed++;
        const _moveT0 = Date.now();
        // #71: snapshot the log-target BEFORE the move so we can score its
        // squared jump (ESJD).  Pure local read of the chain's current
        // {LL, prior} — no RNG/state touched ⇒ safe to compute unconditionally.
        const _targetBefore = currentLL + currentPrior;
        // ⛔⛔ And the two COMPONENTS, for the post-acceptance reversion rollback below.  `_targetBefore`
        //    is their SUM, which cannot restore them separately — `currentLL` and `currentPrior` are
        //    pushed to the trace independently and read independently by the next iteration's accept.
        const _llBefore = currentLL, _priorBefore = currentPrior;

        let outcome: MoveOutcome;
        try {
        if (sel.kind === 'termOp') {
            // F5.5 Stage 2B — term-provided operator dispatch.  The operator
            // returns a fresh ChainState + log-Hastings ratio.  M-H accept
            // adds the target delta:
            //    logAccept = op.logHR
            //              + (newLL - currentLL)
            //              + (newPrior - currentPrior).
            // newLL re-evaluates with newParams = assembleParams(proposed.extra)
            // — so an op that changes a paramsOverlay slot (e.g. GTR Q matrix
            // entries) sees its likelihood change correctly.
            const { termName, op } = termOps[sel.index];
            const opKey = `${termName}.${op.name}`;
            if (!result.termOpAcceptanceCounts.has(opKey)) {
                result.termOpAcceptanceCounts.set(opKey, { accepted: 0, proposed: 0 });
            }
            result.termOpAcceptanceCounts.get(opKey)!.proposed++;

            // DP-7: pass the live `iterParams` (carrying the chain's
            // `temperatureSub`/`temperatureCoup`) so a tempering-aware operator —
            // the cap-2 TKF-DP reassign Gibbs sweep — can exponent its conditional
            // by the rung's coupling temperature.  Operators that ignore the third
            // arg (every other operator) are unaffected.
            const { proposed: proposedState, logHR: opLogHR } =
                op.propose({ history: current, extra: currentExtra }, rng, iterParams);
            // Derive params from the PROPOSED extra so an op that changes
            // a canonical sampled-param slot (e.g. GTR exchangeabilities)
            // scores its proposal under the changed Q matrix.  Identity
            // fast path when nothing canonical changed.
            const newParams = tkf92ParamsFromState(proposedState.extra, baseParams);
            // #157: bind the PROPOSED extra so an owned-state operator (e.g. a
            // pluggable target's gap-mixture move) scores its proposal under the
            // changed slot value the target's override reads — the analogue, for
            // override-owned state, of deriving `newParams` from the proposed extra.
            const newTargetConfig = bindExtra(targetConfig, proposedState.extra);
            const newLogLikelihood = newParams === iterParams
                ? makeTargetLogLikelihood(iterParams, newTargetConfig)  // same factory either way; cached identity
                : makeTargetLogLikelihood(newParams, newTargetConfig);
            // β is on the params now (the `'sub'` axis), so this is the plain target — see the
            // `evalLL` note above for why the old total-likelihood multiplier is gone.
            const newLL = await newLogLikelihood(proposedState.history);
            const newPrior = sumPrior(proposedState);
            const logAccept = opLogHR + (newLL - currentLL) + (newPrior - currentPrior);
            // F5.5 framework extension E: Gibbs operators accept
            // deterministically — their `propose` returns a draw from
            // the exact conditional posterior, so `logAccept` is
            // ignored (and `opLogHR` was conventionally set to 0 or
            // ignored by the operator author).  NaN logAccept on a
            // Gibbs path is still an error (signals a bug in the
            // op's likelihood/prior contributions even though we
            // don't test acceptance).
            if (Number.isNaN(logAccept)) {
                throw new Error(`Term operator '${opKey}' produced NaN logAccept.`);
            }
            // Route the plugin-operator accept through the SAME single {@link kernelAccept} as core moves.
            // Gibbs ⇒ deterministic accept (no accept RNG, as before); MH ⇒ draw `acceptDraw` (unchanged
            // position) and defer the decision.  Bit-identical: `kernelAccept` composes `extraLogHR=0` here.
            const isGibbs = op.kind === 'gibbs';
            const proposal: MoveProposal = isGibbs
                ? { proposed: proposedState.history, kind: 'gibbs', logHR: logAccept, proposedExtra: proposedState.extra }
                : { proposed: proposedState.history, acceptDraw: Util.log(rng()), logHR: logAccept, proposedExtra: proposedState.extra };
            outcome = kernelAccept(proposal, current);
            // F5.5 extension F: per-op window bookkeeping for the adapt hook.  Only updates when this op
            // declared `adapt`.
            const windowEntry = adaptWindow.get(sel.index);
            if (windowEntry !== undefined) {
                windowEntry.proposed += 1;
                if (outcome.accepted) windowEntry.accepted += 1;
            }
            if (outcome.accepted) {
                result.termOpAcceptanceCounts.get(opKey)!.accepted++;
            }
        } else {
            // Data-driven CORE-move dispatch (\secref{...}): the ~18-branch `else if (moveType === …)`
            // chain is one {@link CoreMove} per moveType in {@link coreMoveRegistry}.  Each move's `execute`
            // returns a pure {@link MoveProposal}; the SINGLE {@link kernelAccept} below makes the one decision
            // (composing the axis-A move-type selection ratio — 0 here ⇒ bit-identical).  `treeScale`/
            // `branchSlide` recompute {LL, prior} inside execute (reading ctx.currentLL/currentPrior) and return
            // them as `newLL`/`newPrior`, adopted on accept below.  The plugin `op.propose` (termOp) path is NOT
            // a core move — it stays inline in the `if (sel.kind === 'termOp')` branch above.
            const ctx: MoveExecContext = {
                rng, current, iterParams, config, priorLogProb, currentExtra, targetConfig,
                proposalSeqCap, repairAccept, anchorTerm, cfgAttach, terms, repairFactorKeys, evalLL,
                slideReach, slideDecay, sliceWidth, sliceSteps, pendantTries, pendantSigma, uclnHyper,
                bmtrN, bmtrExternal, bmtrRealign, bmtrReach, bmtrBeta, bmtrDeferPendant, logScaleBound,
                currentLL, currentPrior,
                forkRng, bindExtra, stripFactorOverrides, branchLengthsStateSlot,
                TreeScaling, BranchSliding,
                sliceBranchMoveProposal, reattachMTMProposal, batchReattachMTMProposal,
                tryAlignSubtreeProposal, tryAlignBranchProposal, tryAlignNodeProposal, tryTkfdpTopologyProposal,
            };
            const proposal = await coreMoveRegistry[moveType as Exclude<MoveType, 'termOperator'>].execute(ctx);
            // THE single kernel accept (spec: the MCMC kernel decides; moves return Hastings ratios).  Axis-A
            // move-type selection ratio composes here as the 3rd arg (M-A0(b); 0 for now ⇒ bit-identical).
            outcome = kernelAccept(proposal, current);
            // treeScale/branchSlide: adopt the proposal's recomputed {LL, prior} on accept (they carry `newLL`/
            // `newPrior`); other moves leave them undefined ⇒ the post-dispatch refresh recomputes as before.
            if (outcome.accepted && proposal.newLL !== undefined) { currentLL = proposal.newLL; currentPrior = proposal.newPrior!; }
        }
        } catch (e) {
            // DB-safe (user-confirmed 2026-06-06): a kernel exception is a bug,
            // not a legitimate rejection — swallowing it as a rejection would
            // break detailed balance (see mcmc-runner.ts:1035).  So PROPAGATE
            // it, annotated with iter+moveType for diagnosis; the outer catch
            // writes the error snapshot, and the SBC harness isolates per
            // replicate so one bad chain doesn't kill the whole shard.
            const err = e instanceof Error ? e : new Error(String(e));
            err.message = `[runMCMC iter ${iter} move ${moveType}] ${err.message}`;
            throw err;
        }

        // No-silent-reject invariant (central backstop to the dispatch catch
        // above and the per-kernel NaN guards): a NaN logHR means some kernel
        // evaluated `Util.log(rng()) < NaN` — always false — and SILENTLY
        // rejected the move, biasing the chain.  Surface it loudly with iter+move
        // context.  (`undefined` = a legitimate structural skip / cleanly-handled
        // NoTracebackPathError reject; `-Infinity` = a genuine zero-density
        // reject — both fine and must pass.)
        if (outcome.logHR !== undefined && Number.isNaN(outcome.logHR)) {
            throw new Error(
                `[runMCMC iter ${iter} move ${moveType}] move produced NaN logHR — ` +
                `it would have silently rejected (kernel bug). No exception may silently reject a move.`,
            );
        }

        // Per-move wall-clock tally (sync-API trace parity).
        const _moveDt = Date.now() - _moveT0;
        const _ws = wallByMove.get(moveType) ?? { sumMs: 0, sumMsSq: 0, count: 0 };
        _ws.sumMs += _moveDt; _ws.sumMsSq += _moveDt * _moveDt; _ws.count += 1;
        wallByMove.set(moveType, _ws);
        bumpPerf('move:' + moveType, _moveDt);   // live per-move-type breakdown for the dashboard perf diag

        // ⛔⛔ **POST-ACCEPTANCE REVERSION — and the {LL, prior} ROLLBACK is the load-bearing half.**
        // `treeScale`/`branchSlide` ADOPT the proposal's recomputed `{newLL, newPrior}` INLINE on accept
        // (the dispatch block above).  A reversion here flips `accepted` back to false — so WITHOUT
        // restoring the pre-move cache the chain goes on scoring every LATER accept against a state it
        // DISCARDED, i.e. a wrong stationary law, at exit 0 with a plausible output file.
        // ✔ MEASURED (2026-12-07): with `--max-branch-length 0.3` the pre-fix runner reported the
        //   UNREVERTED `tree_height 2.2` together with a logL BIT-IDENTICAL to the one it reports at cap
        //   999 where the move is genuinely ACCEPTED — i.e. it had kept the discarded state's score.
        // ⚠ Both reversion paths need it, not just the cap: the `isValidHistory` hook below flips the
        //   same flag for the same reason.  They are therefore ONE rollback with two triggers, so a
        //   third post-acceptance reversion cannot reintroduce the defect by forgetting to roll back.
        // ⚠ BYTE-NEUTRAL when nothing reverts (the restore is inside the `if`), and a NO-OP for every
        //   move type except treeScale/branchSlide — all the others refresh `{LL, prior}` INSIDE the
        //   `if (outcome.accepted)` block further down, which a reversion skips, so their cache still
        //   holds the pre-move values and restoring them assigns the same bits.
        let _forcedReject: string | null = null;
        if (outcome.accepted && !respectsLengthCap(outcome.h_prime)) {
            _forcedReject = 'lengthCap';
            result.lengthCapRejections++;
        }
        // F5.5 framework extension G: post-acceptance topology-validity
        // check across all terms.  When any term declares an
        // `isValidHistory` predicate, we run it on the proposed (now
        // accepted) history; if it rejects, force-reject the move.  The
        // common case (no terms declare the hook) is a fast `null`
        // return from `checkAllTermsValidHistory`, so existing chains
        // pay nothing for the surface.  See the F5.5 extension G doc-
        // comment for the perf trade-off (cost of LL/prior delta still
        // paid; future optimisation can move the check earlier inside
        // each try* move kernel).
        if (outcome.accepted && _forcedReject === null) {
            const violation = checkAllTermsValidHistory(terms, outcome.h_prime);
            if (violation !== null) {
                _forcedReject = 'isValidHistory';
            }
        }
        if (_forcedReject !== null) {
            outcome.accepted = false;
            currentLL = _llBefore;
            currentPrior = _priorBefore;
        }

        if (outcome.logHR !== undefined) result.logHRs.push(outcome.logHR);
        if (outcome.accepted) {
            // Observability: topology displacement (RF) for accepted topology
            // moves, attributed to the move type.  Computed pre-reassignment
            // (`current` is still the old tree).  Skips when names are absent
            // (RF matches leaves by name); root choice is RF-invariant.
            if (TOPOLOGY_MOVES.has(moveType) && current.nodeName && outcome.h_prime.nodeName) {
                const r1 = canonicalRoot(current.tree);
                const r2 = canonicalRoot(outcome.h_prime.tree);
                const rf = robinsonFouldsDistance(
                    current.tree, r1, current.nodeName.nodeToName,
                    outcome.h_prime.tree, r2, outcome.h_prime.nodeName.nodeToName);
                const _mo = moveObs.get(moveType)!;
                _mo.sumRfJump += rf;
                if (rf > 0) _mo.topoChanges += 1;
                // #71-mixed: windowed per-move topology ESJD (RF jump²) for the
                // mixed adapter (reuses the RF just computed; alignment moves never
                // enter this block ⇒ contribute 0, exactly the desired attribution).
                if (adaptMoveWeights && mwObjective === 'mixed' && mwRf2.has(moveType)) {
                    mwRf2.set(moveType, mwRf2.get(moveType)! + rf * rf);
                }
            }
            current = outcome.h_prime;
            // F5.5 Stage 2: adopt the term-hook's patched extra-state, IF the
            // move returned one (only PG/PGA + term-ops do today, and only
            // when a registered term defined `onHistoryProposed` or owns
            // sampled state).  Assignment BEFORE the prior refresh below so
            // the new `currentPrior` reads the post-patch extra.  Phase 3a
            // (registry version): no `currentParams` cache to maintain —
            // tkf92ParamsFromState re-derives from `currentExtra` inside
            // evalLL + at the top of the next iter, automatically.
            if (outcome.proposedExtra !== undefined) {
                currentExtra = outcome.proposedExtra;
            }
            // F3.2 Stage A (Mode 1 only) — mirror the post-move branch lengths
            // into the canonical `'tree.branchLengths'` slot.  Operators still
            // mutate `history.branchLength` directly today; this mirror keeps
            // the slot in sync so consumers reading via the factory see the
            // same values.  In Mode 2 the branch lengths are DERIVED from the
            // node-time / clock-rate slots (which the time-tree moves patch via
            // proposedExtra), so seeding tree.branchLengths here would create a
            // Mode-1/Mode-2 slot conflict — skip it.
            if (treeMode === 'mode1') {
                currentExtra.set('tree.branchLengths', branchLengthsStateSlot(current.branchLength));
            }
            // TS/BS update {LL, prior} inline above.  AS/PGA/PG: refresh
            // both caches here.
            if (moveType !== 'treeScale' && moveType !== 'branchSlide') {
                currentLL = await evalLL(current);
                currentPrior = priorLogProb(current);
            }
            result.acceptanceCounts[moveType].accepted++;
        }
        // #71: accumulate the windowed ESJD for the chosen built-in move.  By
        // here `currentLL`/`currentPrior` reflect the post-move state for ALL
        // move types (TS/BS update inline on accept; AS/PGA/PG refresh just
        // above; every type leaves them unchanged on reject — ⚠ which was FALSE
        // for a treeScale/branchSlide move reverted by the length cap or the
        // isValidHistory hook until the rollback above was added 2026-12-07; the
        // clause is retained because the gap between what it promised and what
        // the code did is the thing worth reading).  A rejected move
        // contributes (0)² but still counts as a proposal, so the windowed mean
        // is a true expected squared jump.
        if (adaptMoveWeights && sel.kind === 'builtin' && mwCur.has(moveType)) {
            const dT = (currentLL + currentPrior) - _targetBefore;
            mwEsjd.set(moveType, mwEsjd.get(moveType)! + dT * dT);
            mwProp.set(moveType, mwProp.get(moveType)! + 1);
        }
        // Always-on observability ESJD (independent of --adapt-weights): Σ
        // (Δlog-target)² over every proposal of this move (rejects contribute 0).
        {
            const _dT = (currentLL + currentPrior) - _targetBefore;
            const _mo = moveObs.get(moveType);
            if (_mo !== undefined) _mo.sumEsjd += _dT * _dT;
        }
        result.logLikelihoods.push(currentLL);
        result.logPriors.push(currentPrior);

        // #71-mixed: feed the bottleneck-ESS ring buffer every iteration (last
        // MW_HIST_WINDOW chain states, accepted-or-not).  Using consecutive
        // states — not thinned ones — is intentional: the windowed align-vs-topo
        // ESS RATIO that sets the group multiplier is what matters, and an
        // unthinned window captures the accept-rate gap directly (a near-frozen
        // topology shows few distinct states ⇒ low ESS ⇒ more topology budget).
        if (adaptMoveWeights && mwObjective === 'mixed') {
            mwHistWindow.push(current);
            if (mwHistWindow.length > MW_HIST_WINDOW) mwHistWindow.shift();
        }

        if (recordPerIter) {
            result.perIterMoveType!.push(moveType);
            result.perIterAccepted!.push(outcome.accepted);
        }

        // Thinning + burn-in: emit a thinned record every `thinning`
        // iterations; discard the first `burnIn` thinned records.
        let essStop = false;
        if ((iter + 1) % thinning === 0) {
            if (iter < burnIn) {
                result.burnInRecords++;
            } else {
                result.logLikelihoodThinned.push(currentLL);
                result.logPriorThinned.push(currentPrior);
                if (recordSampled) result.sampledHistories.push(current);
                // Trace-averaged report plumbing: snapshot the current `extra` REFERENCE
                // (term ops return fresh Maps on accept ⇒ no aliasing) parallel to the history.
                if (recordExtras) result.sampledExtras!.push(currentExtra);
                if (config.onThinnedSample) config.onThinnedSample(current, currentLL, currentPrior, iter, currentExtra);

                // Hands-free: live auto-burn-in + ESS check on a coarse cadence
                // so the per-iter overhead is negligible.  The `targetESS` stop
                // tracks `essMetric`: logL (lugsail ESS) by default, or the
                // alignment-trace ESS of the post-burn-in histories (the right
                // signal for MSA-consensus runs — see MCMCConfig.essMetric).
                if (config.targetESS !== undefined || config.onDiagnostic) {
                    const n = result.logLikelihoodThinned.length;
                    const cadence = config.essCheckIntervalSamples ?? 50;
                    const minN = config.essMinSamples ?? 50;
                    if (n >= minN && n % cadence === 0) {
                        // Default 'alignment' = the documented CLI default (--ess-metric); the
                        // `?? 'logL'` was an API≠CLI drift (audit M2, 2026-07-13).
                        const metric = config.essMetric ?? 'alignment';
                        // Shared with the replica cold-chain stop (traceStopESS):
                        // auto-burn-in cut, lugsail logL ESS, maxLag-bounded
                        // alignment/topology trace ESS, frozen-topology guard.  The
                        // alignment ESS is also computed for the diagnostic display
                        // (alsoComputeAlignment) even when the metric tracks logL.
                        const ess = traceStopESS(
                            result.logLikelihoodThinned,
                            recordSampled ? result.sampledHistories : undefined,
                            metric,
                            { maxLag: 200, alsoComputeAlignment: !!config.onDiagnostic },
                        );
                        if (config.onDiagnostic) {
                            config.onDiagnostic({
                                iter: iter + 1, samples: n, postBurnIn: ess.postBurnIn,
                                burnIn: ess.burnIn, essLL: ess.essLL, essAlignment: ess.essAlignment,
                                essTopology: ess.essTopology, essMetric: metric, rHatLL: ess.rHatLL,
                            });
                        }
                        if (config.targetESS !== undefined && Number.isFinite(ess.essTarget)
                            && ess.essTarget >= config.targetESS) {
                            result.stoppedReason = 'targetESS';
                            essStop = true;
                        }
                    }
                }
            }
        }
        if (essStop) break;

        if (config.onProposal) {
            config.onProposal(h_pre, outcome.proposed, iter, moveType, outcome.accepted, outcome.breakdown, rngCallCountBefore, outcome.logHR, outcome.reattachTrace);
        }
        if (config.onSample) {
            config.onSample(current, iter, moveType, outcome.accepted);
        }
        if (config.onSampleState) {
            config.onSampleState(current, currentExtra, iter, moveType, outcome.accepted);
        }

        if (config.progressInterval && config.onProgress
            && (iter + 1) % config.progressInterval === 0) {
            const acc = result.acceptanceCounts;
            const totalAccepted =
                acc.alignSubtree.accepted + acc.pruneGraftAlign.accepted + acc.pruneGraft.accepted
                + acc.treeScale.accepted + acc.branchSlide.accepted;
            const totalProposed =
                acc.alignSubtree.proposed + acc.pruneGraftAlign.proposed + acc.pruneGraft.proposed
                + acc.treeScale.proposed + acc.branchSlide.proposed;
            config.onProgress(iter + 1, totalAccepted, totalProposed);
        }

        // F5.5 extension F: periodic adapt during burn-in.  Skipped
        // entirely when no op declared `adapt` (the common case for
        // today's terms).  Adaptation stops at burn-in end to preserve
        // detailed balance — the op's state is frozen for the sampling
        // phase.
        if (adaptiveOps.length > 0 && (iter + 1) % ADAPT_INTERVAL_ITERS === 0) {
            const isBurnIn = iter < burnIn;
            // Allow one post-burn-in call so the op can finalise.
            const isFirstPostBurnIn = !isBurnIn && iter < burnIn + ADAPT_INTERVAL_ITERS;
            if (isBurnIn || isFirstPostBurnIn) {
                for (let i = 0; i < termOps.length; i++) {
                    const op = termOps[i].op;
                    if (op.adapt === undefined) continue;
                    const w = adaptWindow.get(i)!;
                    if (w.proposed === 0) continue;
                    // Call as a METHOD (not via an extracted-then-called local) so a
                    // class-based operator's `adapt` keeps its `this`.  Every adaptive
                    // op stores its step size on the instance (e.g. `this.sigma`:
                    // pottsSlide, gtr/cmixture/mixfrag/indel-rates), so detaching the
                    // method drops `this` ⇒ a TypeError the first time adaptation fires
                    // — mirrors the `op.propose(...)` method call above.
                    op.adapt({
                        acceptanceRate: w.accepted / w.proposed,
                        iter: iter + 1,
                        isBurnIn,
                    });
                    w.accepted = 0;
                    w.proposed = 0;
                }
            }
        }

        // #71 — auto-adjusting kernel (move-mix) weights.  Every
        // `mwAdaptInterval` iters, nudge each active built-in move's weight
        // toward its windowed mean ESJD (squared jump in log-target) via
        // diminishing adaptation (Roberts & Rosenthal 2007).  Validity does
        // NOT require freezing: the per-step gain decays as `gain0/(1+0.1·k)`,
        // so Σ_k gain_k diverges only logarithmically while the per-step
        // perturbation → 0 (diminishing adaptation + bounded, continuous
        // update ⇒ ergodic).  An ergodicity floor keeps every active move at
        // ≥10% of its equal share, and the active-builtin total is held
        // constant so `totalWeight` (and the built-in/term-op balance) is
        // invariant.  Runs in the sampling phase too (unlike the ext-F op
        // adapt, which must freeze because those ops change the *target*-
        // neutral proposal step but are validated only under burn-in freeze).
        if (adaptMoveWeights && (iter + 1) % mwAdaptInterval === 0) {
            const gain = mwGain0 / (1 + 0.1 * mwAdaptCount);
            // #71-mixed: feed the share-combined alignment+topology utility instead
            // of the alignment-dominated log-target ESJD, so topology movers keep a
            // fair share of weight; otherwise the base ESJD signal.  The bottleneck
            // group multiplier is the windowed trace-ESS of each quantity, with the
            // frozen case (≤1 distinct value in the window — a strong-mode topology
            // OR an ungapped alignment) mapped to +Infinity ⇒ 1/ESS = 0 ⇒ that
            // group correctly gets no extra budget (don't chase an immovable mode).
            let adaptScores: Map<MoveType, number> = mwEsjd;
            if (mwObjective === 'mixed') {
                // Cheap precomputed-signature trace-ESS (identical values to
                // alignment/topologyTraceESS but O(W) MSA builds, not O(W·maxLag)
                // — the naive path cost ~8 s/call at protein scale).  Frozen
                // quantity ⇒ +Infinity ⇒ 1/ESS = 0 inside mixedAdaptScores.
                const { alignESS, topoESS } = windowedStructureESS(mwHistWindow, { maxLag: 60 });
                adaptScores = mixedAdaptScores(mwActive, mwEsjd, mwRf2, mwProp, alignESS, topoESS);
            }
            // Retarget adaptation to the WITHIN-CLASS mix: renormalise each class's
            // `m_i` back to that class's FIXED raw total (`mwClassTotals`), so the
            // user's cross-class `classWeights` balance is never disturbed.  Reuses
            // the tested `reweightMovesByESJD` verbatim, once per class — a
            // single-move class trivially renorms to its own total (unchanged).
            let changed = false;
            for (const [cls, members] of mwByClass) {
                const c = reweightMovesByESJD(members, mwCur, adaptScores, mwProp, mwClassTotals.get(cls)!, gain);
                changed = changed || c;
            }
            if (changed) {
                mwAdaptCount++;
                // Rebuild the effective closure scalars `selectMove` reads as
                // `m_i · C_class` (mwCur holds the retuned RAW m_i; inactive moves
                // keep their value via the raw fallback).
                wAS = (mwCur.get('alignSubtree') ?? mAS) * classWeightOf('alignSubtree');
                wAB = (mwCur.get('alignBranch') ?? mAB) * classWeightOf('alignBranch');
                wAN = (mwCur.get('alignNode') ?? mAN) * classWeightOf('alignNode');
                wABF = (mwCur.get('alignBranchFull') ?? mABF) * classWeightOf('alignBranchFull');
                wANF = (mwCur.get('alignNodeFull') ?? mANF) * classWeightOf('alignNodeFull');
                wPGA = (mwCur.get('pruneGraftAlign') ?? mPGA) * classWeightOf('pruneGraftAlign');
                wPG = (mwCur.get('pruneGraft') ?? mPG) * classWeightOf('pruneGraft');
                wNNIA = (mwCur.get('nniAlign') ?? mNNIA) * classWeightOf('nniAlign');
                wNNI = (mwCur.get('nni') ?? mNNI) * classWeightOf('nni');
                wTkfdpTopo = (mwCur.get('tkfdpTopology') ?? mTkfdpTopo) * classWeightOf('tkfdpTopology');
                wTS = (mwCur.get('treeScale') ?? mTS) * classWeightOf('treeScale');
                wBS = (mwCur.get('branchSlide') ?? mBS) * classWeightOf('branchSlide');
                wSB = (mwCur.get('sliceBranch') ?? mSB) * classWeightOf('sliceBranch');
                wSN = (mwCur.get('slideNode') ?? mSN) * classWeightOf('slideNode');
                wSNA = (mwCur.get('slideNodeAlign') ?? mSNA) * classWeightOf('slideNodeAlign');
                wSPM = (mwCur.get('reattachMtm') ?? mSPM) * classWeightOf('reattachMtm');
                wBMTR = (mwCur.get('batchReattach') ?? mBMTR) * classWeightOf('batchReattach');
                wTVSM = (mwCur.get('timeValidSlideMtm') ?? mTVSM) * classWeightOf('timeValidSlideMtm');
                wTVS = (mwCur.get('timeValidSlide') ?? mTVS) * classWeightOf('timeValidSlide');                totalWeight = wAS + wAB + wAN + wABF + wANF + wPGA + wPG + wNNIA + wNNI + wTkfdpTopo + wTS + wBS + wSB + wSN + wSNA + wSPM + wBMTR + wTVSM + wTVS + wTermOps;
            }
            // Reset the window every interval (even on a dead/zero window) so
            // stale counts don't leak into the next regime.  EXCEPTION: the
            // mixed objective keeps mwEsjd/mwRf2/mwProp CUMULATIVE — the per-move
            // productivity SHARE (which moves jump alignment vs topology) is a
            // slow, stable quantity, and a topology mover's RF² is so sparse
            // (~0-or-1 accept per window) that resetting collapses its share to
            // the floor on every quiet window.  Responsiveness comes from the
            // windowed bottleneck ESS instead (recomputed above each interval),
            // not from re-windowing the shares.  mwProp cancels in mixedAdaptScores
            // (score = u·prop, reweight ÷prop), so leaving it cumulative is inert.
            if (mwObjective !== 'mixed') {
                for (const m of mwActive) { mwEsjd.set(m, 0); mwProp.set(m, 0); mwRf2.set(m, 0); }
            }
        }

        // Periodic snapshot (#150).  Triggered by a `snapshotPath` OR an
        // injected `checkpointStore` (the browser/Web-Worker seam).
        if ((config.snapshotPath || config.checkpointStore) && snapshotInterval > 0
            && (iter + 1) % snapshotInterval === 0) {
            writeSnapshotAsync(iter);
        }
    }
    } catch (e) {
        if (config.errorSnapshotPath) {
            writeSnapshotAsync(currentIter, true, e as Error);
        }
        throw e;
    } finally {
        setForwardMemoryBudget(prevForwardMemoryBudget);
        if (config.gpuPolicy) setGpuPolicy(prevGpuPolicy);
    }

    // F4.6 — always write a FINAL checkpoint at the end of the run (in addition to the
    // periodic ones), so a resume continues from the exact stopping point regardless of
    // whether the last iteration landed on a `snapshotInterval` boundary (or the run
    // stopped early via `shouldStop`).  Captures the post-loop `current`/`currentExtra`/
    // RNG state — identical in shape to a periodic snapshot at `currentIter`.
    if ((config.snapshotPath || config.checkpointStore) && result.iterations > 0) {
        writeSnapshotAsync(currentIter);
    }

    result.finalHistory = current;
    result.finalExtra = currentExtra;   // #160: final sampled extra for replica continuity
    result.finalRngState = cp.saveState();   // ledger epoch seedOut (exact MT stream position)
    // Collect each adapting move's state → the epoch's kernel-side "seedOut".  Keyed `${termName}.${op.name}`;
    // stateless moves (no serializeState) contribute nothing.
    const finalMoveState: Record<string, unknown> = {};
    for (const { termName, op } of termOps) {
        const m = op as unknown as { serializeState?: () => unknown };
        if (typeof m.serializeState === 'function') finalMoveState[`${termName}.${op.name}`] = m.serializeState();
    }
    result.finalMoveState = finalMoveState;
    // Sync-API-compatible trace projection (a superset view of the flat arrays).
    const moveKeys = Object.keys(result.acceptanceCounts) as MoveType[];
    const seqLenSum = (h: History): number => { let s = 0; for (const v of h.seqLen.values()) s += v; return s; };
    const seqLenMax = (h: History): number => { let m = 0; for (const v of h.seqLen.values()) if (v > m) m = v; return m; };
    result.trace = {
        logLikelihood: result.logLikelihoodThinned,
        acceptanceRates: new Map(moveKeys.map((k) => [k, result.acceptanceCounts[k]])),
        errorCounts: new Map(moveKeys.map((k) => [k, 0])),
        wallClockByMoveType: wallByMove,
        sampledHistories: result.sampledHistories,
        // Populated from config.referenceHistory in a follow-up (the recovery /
        // tree-mixing harness currently computes these externally); cheap to add.
        treeDistance: [],
        alignmentDistance: [],
        totalSeqLength: result.sampledHistories.map(seqLenSum),
        maxSeqLength: result.sampledHistories.map(seqLenMax),
        wallClockMs: result.logLikelihoodThinned.map(() => 0),
        perIterMoveType: result.perIterMoveType,
        perIterAccepted: result.perIterAccepted,
        burnInRecords: result.burnInRecords,
        lengthCapRejections: result.lengthCapRejections,
    };
    result.tierUsage = getTierUsage();
    // #71: surface the final adapted move-mix so callers (CLI report,
    // campaign drivers) can see where the chain steered its proposal budget.
    // `moveWeightAdaptCount` lets a multi-block caller continue the gain decay.
    if (adaptMoveWeights) {
        result.finalMoveWeights = new Map(mwCur);
        result.moveWeightAdaptCount = mwAdaptCount;
    }
    return result;
}

/** Resume an MCMC chain from a snapshot written by `runMCMC`
 *  (either a periodic checkpoint or an `errorSnapshotPath` death
 *  snapshot).  Mirrors `resumeMCMC` in mcmc-runner.ts:279. */
export async function resumeMCMC(
    snapshotPath: string,
    config: MCMCConfig,
): Promise<MCMCResult> {
    // Read via the injected store when present (the `snapshotPath` arg is then a
    // label only); otherwise the Node fs store for `snapshotPath`.
    const store = config.checkpointStore ?? fsCheckpointStoreLazy(snapshotPath);
    const raw = store.load();
    if (raw === null) {
        throw new Error(`resumeMCMC: no snapshot found at ${snapshotPath}`);
    }
    let snapshot: MCMCSnapshot;
    try {
        snapshot = JSON.parse(raw);
    } catch (e) {
        throw new Error(`resumeMCMC: checkpoint at ${snapshotPath} is corrupt (invalid JSON): ${(e as Error).message}`);
    }
    if (typeof snapshot.iter !== 'number' || snapshot.history === undefined) {
        throw new Error(`resumeMCMC: checkpoint at ${snapshotPath} is not a valid MCMC snapshot (missing iter/history)`);
    }
    // F4.6 — refuse a checkpoint written for a DIFFERENT run.  Both stamps present
    // and differing ⇒ the manifest (model/data/options) changed since the checkpoint,
    // so continuing it would silently mix two runs.  Absent on either side ⇒ skip
    // (legacy snapshots + the ledger epoch path carry no stamp).
    if (config.manifestHash !== undefined && snapshot.manifestHash !== undefined
        && config.manifestHash !== snapshot.manifestHash) {
        throw new Error(
            `resumeMCMC: checkpoint at ${snapshotPath} was written for a different run ` +
            `(manifest ${snapshot.manifestHash.slice(0, 12)}… ≠ current ${config.manifestHash.slice(0, 12)}…). ` +
            `Resume with the SAME model/data/options that produced the checkpoint.`);
    }
    const alphabet = config.alphabet ?? snapshot.alphabet;
    if (!alphabet) {
        throw new Error('resumeMCMC: alphabet not provided and not present in snapshot');
    }
    const history = applyHistoryKeyOrder(
        cigarTreeToHistory(snapshot.history as Record<string, any>, alphabet), snapshot.historyKeyOrder);
    // On error snapshot, resume AT the failing iter; on periodic
    // checkpoint, resume at iter+1.
    const startIter = snapshot.failedIter ? snapshot.iter : snapshot.iter + 1;
    const resumeConfig: MCMCConfig = {
        ...config,
        seed: snapshot.rngSeed,
        resumeIter: startIter,
        // F4.6 — the EXACT MT stream position (bit-exact) when the snapshot carries it;
        // else the legacy seed + callCount replay (bit-identical, but re-draws callCount
        // values).  resumeRngState takes precedence in runMCMC.
        resumeRngState: snapshot.rngState !== undefined ? mtStateFromHex(snapshot.rngState) : undefined,
        resumeRngCallCount: snapshot.rngCallCount,
        // F4.6 — restore every adapting move's serialized state so adaptation continues
        // bit-for-bit (undefined ⇒ moves rebuild at default adaptation, the legacy path).
        resumeMoveState: snapshot.moveState,
        resumeAdaptWindow: snapshot.adaptWindow,
        resumeLogLikelihood: snapshot.currentLogLikelihood,
        // F5.5 Stage 2: restore `ChainState.extra`.  Legacy snapshots without
        // an `extra` field fall through (runMCMC will re-walk `term.sampleInitial`
        // for the active terms, matching pre-Stage-2 behaviour).
        resumeExtra: snapshot.extra !== undefined
            ? deserializeExtra(snapshot.extra)
            : undefined,
        alphabet,
    };
    return runMCMC(history, resumeConfig);
}
