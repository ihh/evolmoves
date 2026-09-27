/**
 * `withAncestralSeqs` — compose a **full-sequence (non-alignment) target** onto the F2.9
 * ancestral-residue auxiliary, so the chain samples
 *
 *     π(H, anc)  ∝  P_seq(all node seqs)  ·  P(align | seqs),
 *
 * where `P_seq` is ANY sequence-level model over the residues at every tree node (leaves
 * AND internals) — e.g. a neural seq2seq evolution model that scores sequences without
 * emitting an alignment — and `P(align | seqs)` is the TKF92 (or uniform) alignment
 * auxiliary that carries the MSA as a normalised nuisance.  This is the seam a
 * "summed-out-MSA" target plugs into: the MSA is summed OUT of `P_seq` (each per-branch
 * marginal integrates that branch's alignments), and the explicit MSA the chain still
 * samples is re-weighted to a nuisance by `P(align|seqs)` so it induces no bias.
 *
 * ## It is a direct mirror of {@link import('./indel-ordering').withIndelOrdering}
 *
 * The ancestral residues are an auxiliary exactly like the indel-ordering ψ: owned in a
 * dedicated slot (`'ancestral.sequences'`), resampled by a dedicated operator, and read
 * by an order-/sequence-sensitive likelihood override.  The construction OWNS both
 * likelihood factors (`substitution-felsenstein` + `indel-pairhmm`) — the MixDom pattern
 * — reports the whole `ℓ(H,anc)` on one and 0 on the other, declares both
 * `realignDecoupled`, and in `onHistoryProposed` reconciles the auxiliary (with its
 * rjMCMC dimension-matching density) AND re-adds the sequence-target delta as the EXCESS
 * over the base TKF92 the decoupled realign reintroduces (`ℓ̃ = ℓ − base_TKF92`).  The
 * joint steady state telescopes to `π(H,anc) ∝ exp(ℓ(H,anc))` with
 *
 *     ℓ(H, anc)  =  seqLogLik(full H)  +  logServiceA(full H)              (= log P_seq + log P(align|seqs)).
 *
 * The DB correctness of this mirror (telescoping, the identity golden, and the
 * independence-sampler DB of the resample op) was proved before implementation; see the
 * module tests.  Two facts make it work and are load-bearing:
 *
 *  - **The reconcile / resample density is the RESIDUE-MARGINAL** `log π_Fels(anc|H)`
 *    ({@link import('./ancestral').logAncestralSequencesProb}, computed as Felsenstein
 *    pinned − free so the site-class is summed).  A single-augmented-path traceback
 *    re-score would break the identity golden on mixture models.
 *  - **`resampleAncestral` is an MH (independence-sampler) op, not Gibbs** — it proposes
 *    `anc' ~ π_Fels(·|H)` and returns `logHR = logπ_Fels(anc_old|H) − logπ_Fels(anc_new|H)`;
 *    the runner adds the `ℓ` target ratio.  For a TKF92-identity `P_seq` that ratio is 0
 *    (always-accept, matching the old Gibbs op); for a genuine `P_seq` it is load-bearing.
 *
 * ## Identity golden
 *
 * With `seqLogLik = log P(seqs)_tkf92` (the TKF92 summed-out marginal — {@link
 * import('./summed-out-examples').tkf92IdentitySeqLogLik}), `ℓ = base_explicit` and
 * `ℓ̃ = log π_Fels(anc|H)`, so BOTH `onHistoryProposed.logHR` and the `resampleAncestral`
 * accept collapse to exactly 0 — the chain is, in distribution, the ordinary base-TKF92
 * chain.  That is the provable regression (machine precision, ~1e-15), not a stochastic
 * TV gate.
 *
 * Scope note: the per-branch pairwise factorization `P(seqs) = Π_branches P(x_pa,x_ch) /
 * Π_nodes P_marg^(deg−1)` — hence `P(align|seqs)` and the identity golden — is EXACT for a
 * single-class reversible substitution model (a reversible Markov random field on a tree).
 * Under a per-column-class MIXTURE (`BlockyRateMatrix`) the per-branch marginals treat each
 * branch's site-class independently, so the target is a well-defined but per-branch
 * APPROXIMATION and the TKF92 identity no longer reproduces the Felsenstein-marginal base
 * exactly.  The reconcile/resample DENSITY ({@link import('./ancestral').logAncestralSequencesProb})
 * is class-summed and remains exact for mixtures (tested by its `Σ_anc exp = 1`
 * normalization); it is only the per-branch sequence/alignment factors that are
 * single-class-exact.
 *
 * Known limitation (inherited from the reconcile hook, same as `withIndelOrdering`):
 * topology via the multiple-try (K>1) reattach workhorse is not DB-validated with
 * `realignDecoupledFactors` set — run topology through K=1 reattach / NNI / PG / PGA, or
 * (as the CLI does) disable the native topology moves.
 */
import { Real, RandomNumberGenerator } from './mathutil';
import { History } from './history';
import { Node, Tree, parseBranch, GetTreeNodes, degree } from './tree';
import { NodeSeqMap } from './sequence';
import { TKF92Params } from './tkf';
import {
  ChainState, StateSlot, Operator, LogTargetTerm, LikelihoodFactorOverride,
} from './priors';
import { makeTKFLogLikelihoodComponents } from './mcmc';
import {
  AlignmentAuxiliaryForwardCache, tkf92AlignmentAuxTotal, logUniformMatchesAuxForAlignment,
} from './alignment-auxiliary';
import { logAncestralSequencesProb } from './ancestral';
import {
  ANCESTRAL_SEQS_SLOT, ANCESTRAL_SEQS_KIND, ancestralSeqsFromExtra, canonicalRoot,
  historyWithAncestralSeqs, drawAncestralSeqs,
} from './ancestral-sampling';

/** The reference measure that re-weights the explicit MSA to a nuisance (`P(align|seqs)`).
 *  `'tkf92'` = the substitution-aware TKF92 conditional (per-branch specific-path / joint
 *  Forward); `'uniform'` = a combinatorial-null over match placements (endpoint-length
 *  only), for a `P_seq` that does not itself want the TKF92 alignment structure. */
export type AlignAuxMode = 'uniform' | 'tkf92';

/** A sequence-level log-likelihood `log P_seq(all node seqs)`: the model that REPLACES the
 *  base substitution/indel emission of every node's residues.  It receives the FULL
 *  history (leaves overlaid with the current ancestral residues — `historyWithAncestralSeqs`),
 *  so it reads `history.seqs.get(n)` at EVERY node.  It should already fold in whatever
 *  singleton-marginal ("division") normalization its model needs to be a coherent target
 *  over node sequences (see the examples). */
export type SeqLogLik = (fullHistory: History) => Real;

/** Options for {@link withAncestralSeqs}. */
export interface WithAncestralSeqsOpts {
  /** Term name (also the move-type label). */
  name: string;
  /** `log P_seq(all node seqs)` — the summed-out sequence model (see {@link SeqLogLik}). */
  seqLogLik: SeqLogLik;
  /** Reference measure for the explicit-alignment nuisance `P(align|seqs)` (default `'tkf92'`). */
  alignAux?: AlignAuxMode;
  /** Selection weight of the `resampleAncestral` operator (default 1). */
  resampleWeight?: Real;
}

/** `log P(align | seqs)` — the alignment auxiliary over the full (explicit-residue) history. */
function logServiceA(
  full: History, params: TKF92Params, mode: AlignAuxMode, cache: AlignmentAuxiliaryForwardCache,
): Real {
  if (mode === 'tkf92') return tkf92AlignmentAuxTotal(full, params, cache);
  let total = 0;
  // CANONICAL ascending-BranchKey order (ledger reproducibility): the per-branch aux sum is
  // order-dependent in f64, so iterate a content-derived order, NOT the `pairwise` Map insertion order.
  for (const branch of [...full.pairwise.keys()].sort((a, b) => a - b)) {
    const [m, n] = parseBranch(branch);
    const alignment = full.pairwise.get(m, n)!;
    total += logUniformMatchesAuxForAlignment(alignment, full.seqLen.get(m)!, full.seqLen.get(n)!);
  }
  return total;
}

/**
 * Compose the ancestral-sequence auxiliary onto a summed-out sequence target — see the
 * module doc.  `params` is the base TKF92 model that defines the ancestral draw / density
 * (`params.sub`) and the alignment auxiliary (`params`); when the runner passes live
 * per-iteration params (e.g. under substitution-parameter resampling) those take precedence.
 */
export function withAncestralSeqs(params: TKF92Params, opts: WithAncestralSeqsOpts): LogTargetTerm {
  const mode: AlignAuxMode = opts.alignAux ?? 'tkf92';
  // One Service-A Forward cache per `params.sub` identity (shared across evaluations at a
  // fixed substitution model; a param move gets a fresh cache).
  const auxCaches = new Map<RateMatrixKey, AlignmentAuxiliaryForwardCache>();
  const cacheFor = (p: TKF92Params): AlignmentAuxiliaryForwardCache => {
    const key = p.sub as unknown as RateMatrixKey;   // identity-keyed (same object ⇒ same cache)
    let c = auxCaches.get(key);
    if (c === undefined) { c = new AlignmentAuxiliaryForwardCache(p); auxCaches.set(key, c); }
    return c;
  };

  /** ℓ(H, anc) = log P_seq(full) + log P(align|seqs)(full). */
  const ell = (full: History, p: TKF92Params): Real =>
    opts.seqLogLik(full) + logServiceA(full, p, mode, cacheFor(p));

  /** Base TKF92 of the OWNED factors (both), subtracted so ℓ REPLACES (not stacks on) the
   *  decoupled base — exactly `withIndelOrdering`'s `baseOwnedLL` with both factors owned. */
  const baseTKF92 = (history: History, p: TKF92Params): Real => {
    const { logIndel, logSub } = makeTKFLogLikelihoodComponents(p)(history);
    return logIndel + logSub;
  };

  // Steady-state factor override: read anc from `extra`, score the whole ℓ on the
  // substitution factor and 0 on the indel factor (the MixDom own-both pattern).
  const seqOverride: LikelihoodFactorOverride = async (history, p, extra) => {
    const anc = ancestralSeqsFromExtra(extra);
    if (anc === undefined) {
      throw new Error(`withAncestralSeqs(${opts.name}): the '${ANCESTRAL_SEQS_SLOT}' slot is unset — the term must be loaded so sampleInitial seeds it.`);
    }
    const full = historyWithAncestralSeqs(history as History, extra);
    return ell(full, p as TKF92Params);
  };
  const overrides = new Map<string, LikelihoodFactorOverride>([
    ['substitution-felsenstein', seqOverride],
    ['indel-pairhmm', async () => 0],
  ]);

  const resampleAncestral: Operator = {
    name: 'resampleAncestral',
    kind: 'mh',
    constraints: { preserves: [] },
    effectClass: [],   // touches no tree structure (only the residue slot)
    weight: opts.resampleWeight ?? 1,
    propose(state: ChainState, rng: RandomNumberGenerator, liveParams?: TKF92Params) {
      const p = liveParams ?? params;
      const oldAnc = ancestralSeqsFromExtra(state.extra);
      if (oldAnc === undefined) return { proposed: state, logHR: 0 };
      const root = canonicalRoot(state.history.tree);
      // Reverse density of the CURRENT anc (rng-free) BEFORE the forward draw, so the
      // rng-consumption order is stable for replay.
      const logQold = logAncestralSequencesProb(state.history, oldAnc, p.sub, root);
      const newAnc = drawAncestralSeqs(state.history, p.sub, rng);   // anc' ~ π_Fels(·|H)
      const logQnew = logAncestralSequencesProb(state.history, newAnc, p.sub, root);
      const extra = new Map(state.extra);
      extra.set(ANCESTRAL_SEQS_SLOT, { kind: ANCESTRAL_SEQS_KIND, value: newAnc });
      // Independence sampler: logHR = logq(anc_old) − logq(anc_new); runner adds the ℓ ratio.
      return { proposed: { history: state.history, extra }, logHR: logQold - logQnew };
    },
  };

  return {
    name: opts.name,
    stateSchema: [{ slotName: ANCESTRAL_SEQS_SLOT, kind: ANCESTRAL_SEQS_KIND }],
    requiredConstraints: {},
    logProb: () => 0,
    sampleInitial(rng: RandomNumberGenerator, partial: ChainState): Map<string, StateSlot> {
      const m = new Map<string, StateSlot>();
      m.set(ANCESTRAL_SEQS_SLOT, { kind: ANCESTRAL_SEQS_KIND, value: drawAncestralSeqs(partial.history, params.sub, rng) });
      return m;
    },
    likelihoodFactorOverrides: overrides,
    realignDecoupledFactors: ['substitution-felsenstein', 'indel-pairhmm'],
    operators: [resampleAncestral],
    onHistoryProposed(oldState, proposedHistory, rng, _region, liveParams) {
      const p = liveParams ?? params;
      const oldAnc = ancestralSeqsFromExtra(oldState.extra);
      const oldRoot = canonicalRoot(oldState.history.tree);
      const newRoot = canonicalRoot(proposedHistory.tree);
      // ψ-side rjMCMC dimension-matching: reverse density of the dropped anc (rng-free,
      // FIRST) minus forward density of the freshly-drawn anc'.
      const logQold = oldAnc ? logAncestralSequencesProb(oldState.history, oldAnc, p.sub, oldRoot) : 0;
      const newAnc = drawAncestralSeqs(proposedHistory, p.sub, rng);
      const logQnew = logAncestralSequencesProb(proposedHistory, newAnc, p.sub, newRoot);
      const psiHR = logQold - logQnew;
      // ℓ̃ = ℓ − base_TKF92 (owned-factor base subtracted): the sequence target as an EXCESS
      // over the decoupled base, so the composed accept telescopes to π ∝ exp(ℓ).
      const losOld = oldAnc
        ? ell(historyWithAncestralSeqs(oldState.history, oldState.extra), p) - baseTKF92(oldState.history, p)
        : 0;
      const patch = new Map<string, StateSlot>([[ANCESTRAL_SEQS_SLOT, { kind: ANCESTRAL_SEQS_KIND, value: newAnc }]]);
      const proposedExtra = new Map(oldState.extra); proposedExtra.set(ANCESTRAL_SEQS_SLOT, patch.get(ANCESTRAL_SEQS_SLOT)!);
      const losNew = ell(historyWithAncestralSeqs(proposedHistory, proposedExtra), p) - baseTKF92(proposedHistory, p);
      return { extraPatch: patch, logHR: psiHR + (losNew - losOld) };
    },
  };
}

/** Opaque identity key for a substitution model (object identity ⇒ same cache). */
type RateMatrixKey = object;

/** Sum `(deg−1)·f(seq_node)` over internal (deg>1) nodes — the singleton-marginal
 *  "division" that de-over-counts each internal node in a per-branch (undirected pair)
 *  product target.  Exposed so example {@link SeqLogLik}s share one convention with the
 *  TKF92 summed-out marginal ({@link import('./mcmc').summedOutMSATarget}). */
export function nodeMarginalCorrection(tree: Tree, logMarginal: (node: Node) => Real): Real {
  let v = 0;
  for (const n of GetTreeNodes(tree)) {
    const deg = degree(n, tree);
    if (deg <= 1) continue;
    v -= (deg - 1) * logMarginal(n);
  }
  return v;
}
