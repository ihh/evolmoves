/**
 * F2.9 — the ancestral-sequence-sampling MCMC move + the dedicated
 * `'ancestral.sequences'` state slot that unlocks the `--summed-out-msa` mode.
 *
 * The EXACT ancestral-residue draw already exists ({@link sampleAncestralSequences}
 * in `ts/ancestral.ts`: Nielsen-2002 Felsenstein peeling + downward stochastic
 * traceback).  Given the CURRENT (explicit) alignment, that draw IS the exact
 * ancestral-residue Gibbs conditional: the alignment fixes the indel structure
 * (which columns each internal node is present in — hence its sequence LENGTH),
 * and only the residue IDENTITIES vary, column by column, from
 * `∝ π(s)·inside[node][s]` composed down the tree.  This module WIRES that draw as
 * a runner-driven `kind:'gibbs'` {@link Operator} on a persistent per-internal-node
 * residue slot, so the summed-out / full-sequence target can read explicit residues
 * at every node.
 *
 * Design (mirrors the indel-ordering ψ slot, `ts/indel-ordering.ts`):
 *   - the slot `'ancestral.sequences'` holds a `Map<Node, Sequence>` for the
 *     INTERNAL nodes only (leaf residues are `history.seqs`); each node's array
 *     length = its present-column count under the current alignment (`seqLen`);
 *   - `sampleInitial` seeds it with a fresh {@link sampleAncestralSequences} draw;
 *   - the `resampleAncestral` operator (kind `'gibbs'`) redraws the whole slot each
 *     time it is selected and accepts deterministically (the draw is the exact
 *     conditional, so `logHR` is irrelevant — the runner treats a `'gibbs'` op as
 *     always-accept);
 *   - `onHistoryProposed` reconciles the slot when ANOTHER move changes the
 *     alignment/tree: a FULL fresh {@link sampleAncestralSequences} draw on the
 *     PROPOSED history (the exact conditional for the new alignment — the clean,
 *     always-correct choice; no carry-over bookkeeping).  Because the residues are
 *     a Gibbs by-product the summed-out target reads, this reconcile carries no
 *     Hastings contribution: the fresh draw is exactly the conditional the accept
 *     step already integrates over (it is re-drawn again by the Gibbs op anyway),
 *     so `logHR = 0`.
 *
 * The regular alignment/topology moves are UNCHANGED: they score against the
 * Felsenstein-marginalized likelihood (the alignment-marginal that sums OUT the
 * ancestral residues), and the explicit residues ride along only for the
 * summed-out target — they are never read by an alignment move (which would
 * double-count for the TKF92 target).
 */
import { Real, RandomNumberGenerator } from './mathutil';
import { Node, Tree, GetTreeNodes, canonicalRoot } from './tree';
import { History } from './history';
import { Sequence, NodeSeqMap } from './sequence';
import { RateMatrix } from './submat';
import { TKF92Params } from './tkf';
import {
  ChainState, StateSlot, Operator, LogTargetTerm, registerSlotCodec,
} from './priors';
import { sampleAncestralSequences } from './ancestral';

/** Canonical slot name for the per-internal-node explicit ancestral residues. */
export const ANCESTRAL_SEQS_SLOT = 'ancestral.sequences';
/** Slot `kind` tag for a {@link NodeSeqMap} value (Node → residue-index array). */
export const ANCESTRAL_SEQS_KIND = 'AncestralSeqs';

/** Codec for the `'ancestral.sequences'` slot (a {@link NodeSeqMap} over INTERNAL
 *  nodes).  Serialises to a JSON-safe `{ [nodeString]: number[] }`; deserialises
 *  back to a fresh `Map` (fresh inner arrays) so callers can mutate the snapshot
 *  without aliasing. */
registerSlotCodec(ANCESTRAL_SEQS_KIND, {
  serialize: (v) => {
    const m = v as NodeSeqMap;
    const out: Record<string, number[]> = {};
    for (const [node, seq] of m) out[String(node)] = seq.slice();
    return out;
  },
  deserialize: (s) => {
    const obj = s as Record<string, number[]>;
    const m: NodeSeqMap = new Map();
    for (const ks of Object.keys(obj)) m.set(Number(ks) as Node, (obj[ks] as Sequence).slice());
    return m;
  },
});

/** Deep-copy a {@link NodeSeqMap} (fresh outer map + per-node arrays). */
export function cloneAncestralSeqs(m: NodeSeqMap): NodeSeqMap {
  const out: NodeSeqMap = new Map();
  for (const [node, seq] of m) out.set(node, seq.slice());
  return out;
}

/** Read the `'ancestral.sequences'` slot as a {@link NodeSeqMap}, or `undefined`. */
export function ancestralSeqsFromExtra(extra: Map<string, StateSlot>): NodeSeqMap | undefined {
  const slot = extra.get(ANCESTRAL_SEQS_SLOT);
  return slot === undefined ? undefined : (slot.value as NodeSeqMap);
}

// The canonical Mode-1 root (`max(node)`) is now the single definition in `./tree`
// (`canonicalRoot`); re-exported here for the historical import path.  Consolidating to
// one definition is part of closing the checkpoint-resume-safety bug class
// ([[checkpoint-resume-safety-class]]).
export { canonicalRoot };

/**
 * Build a shallow-cloned `History` whose `seqs` map = the leaf residues
 * (`history.seqs`) OVERLAID with the internal-node residues from the
 * `'ancestral.sequences'` slot.  This is the FULL-`seqs` view a sequence-level
 * target (the summed-out MSA target, and the Service-A alignment auxiliary) reads:
 * both expect `seqs.get(n)` at EVERY node.  Everything else (`tree`, `pairwise`,
 * `branchLength`, `seqLen`, …) is shared by reference — the view is read-only on
 * the scoring path.  Throws if the slot is unset (the ancestral term must be
 * loaded so `sampleInitial` seeds it before any scoring).
 */
export function historyWithAncestralSeqs(history: History, extra: Map<string, StateSlot>): History {
  const anc = ancestralSeqsFromExtra(extra);
  if (anc === undefined) {
    throw new Error(
      `historyWithAncestralSeqs: the '${ANCESTRAL_SEQS_SLOT}' slot is unset — the ancestral term ` +
      `must be loaded so sampleInitial seeds it (this view is only reachable under --summed-out-msa).`,
    );
  }
  const seqs: NodeSeqMap = new Map(history.seqs);
  for (const [node, seq] of anc) seqs.set(node, seq);
  // A tree node present in NO MSA column (seqLen 0) never appears in the ancestral
  // slot (sampleAncestralSequences only pushes a residue for columns where the node
  // is present).  Give it an explicit EMPTY sequence so every node has a `seqs`
  // entry — the summed-out per-branch Forward over an empty sequence is the
  // well-defined all-gap branch factor.  (Leaves already have their observed seqs.)
  for (const node of GetTreeNodes(history.tree)) if (!seqs.has(node)) seqs.set(node, []);
  return { ...history, seqs };
}

/** Draw the internal-node ancestral residues for a history (the exact conditional
 *  given its explicit alignment).  Uses the live `params.sub` substitution model.
 *  Returned as a {@link NodeSeqMap} over internal nodes only (leaves are observed
 *  in `history.seqs`). */
export function drawAncestralSeqs(
  history: History, sub: RateMatrix, rng: RandomNumberGenerator,
): NodeSeqMap {
  return sampleAncestralSequences(history, sub, canonicalRoot(history.tree), rng);
}

/**
 * The F2.9 ancestral-sequence term.  Owns the `'ancestral.sequences'` slot, seeds
 * it from the exact ancestral conditional, provides the `resampleAncestral` Gibbs
 * operator, and reconciles the slot on every history-changing move via a full
 * fresh draw on the proposed history.  Contributes 0 to the additive log target.
 *
 * This is the STANDALONE Gibbs term (base_TKF92 H-marginal + ancestral residues as a
 * pure by-product).  To make a summed-out sequence target actually READ the residues
 * (sampling `π(H,anc) ∝ P_seq(seqs)·P(align|seqs)`), use
 * {@link import('./ancestral-target').withAncestralSeqs} instead — it upgrades the
 * `resampleAncestral` op to MH and folds the reconcile density into alignment moves.
 *
 * `sub` is the base substitution model used to define the draw; when the runner
 * passes live per-iteration `params` to the operator / hook, `params.sub` takes
 * precedence so the draw tracks the current model (harmless under --summed-out-msa,
 * whose params are fixed).
 */
export function ancestralSequencesTerm(sub: RateMatrix, opts: { resampleWeight?: Real } = {}): LogTargetTerm {
  const resampleAncestral: Operator = {
    name: 'resampleAncestral',
    kind: 'gibbs',
    constraints: { preserves: [] },
    effectClass: [],   // touches no tree structure (only the residue slot)
    weight: opts.resampleWeight ?? 1,
    propose(state: ChainState, rng: RandomNumberGenerator, liveParams?: TKF92Params) {
      const s = (liveParams?.sub) ?? sub;
      const drawn = drawAncestralSeqs(state.history, s, rng);
      const extra = new Map(state.extra);
      extra.set(ANCESTRAL_SEQS_SLOT, { kind: ANCESTRAL_SEQS_KIND, value: drawn });
      // kind:'gibbs' ⇒ the runner accepts deterministically; logHR is ignored.
      return { proposed: { history: state.history, extra }, logHR: 0 };
    },
  };

  return {
    name: 'ancestralSequences',
    stateSchema: [{ slotName: ANCESTRAL_SEQS_SLOT, kind: ANCESTRAL_SEQS_KIND }],
    requiredConstraints: {},
    logProb: () => 0,
    sampleInitial(rng: RandomNumberGenerator, partial: ChainState): Map<string, StateSlot> {
      const m = new Map<string, StateSlot>();
      m.set(ANCESTRAL_SEQS_SLOT, { kind: ANCESTRAL_SEQS_KIND, value: drawAncestralSeqs(partial.history, sub, rng) });
      return m;
    },
    onHistoryProposed(oldState, proposedHistory, rng, _region, liveParams) {
      // FULL redraw on the PROPOSED history: the exact ancestral conditional for
      // the new alignment/tree.  A Gibbs by-product with no own prior density, so
      // the reconcile carries logHR = 0 (the fresh draw is the very conditional the
      // Gibbs op re-samples anyway; nothing to match in the M-H ratio).
      const s = (liveParams?.sub) ?? sub;
      const drawn = drawAncestralSeqs(proposedHistory, s, rng);
      const patch = new Map<string, StateSlot>([[ANCESTRAL_SEQS_SLOT, { kind: ANCESTRAL_SEQS_KIND, value: drawn }]]);
      return { extraPatch: patch, logHR: 0 };
    },
    operators: [resampleAncestral],
  };
}
