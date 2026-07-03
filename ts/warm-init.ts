/**
 * Shared heuristic-init facility — the pure, data-driven helpers that seed a run before the chain
 * starts (`doc/plans/parametric-models-alphabets-proposal-init.md`, Phase 4a).
 *
 * These functions read a warm-start {@link History} (its LEAF sequences, the observed data) and
 * derive quantities the proposal-init / warm-start layer needs:
 *
 *  - {@link observedResidueFrequencies} — the empirical per-symbol frequency vector, used both as a
 *    proposal-model stationary (nucleotide/codon π) and as the warm start for a *sampled* frequency
 *    parameter.
 *  - {@link resolveProposalQ} — pick a proposal-ready substitution model for the alphabet and bake a
 *    constant proposal rate matrix from the empirical frequencies + defaulted/overridable rate knobs.
 *
 * Pure and side-effect free: nothing here mutates the history, touches the RNG, or reads global
 * state.  The invasive CLI/runner wiring (setting `config.params.sub`, making `-m` optional) is a
 * SEPARATE, later step — this module only provides the building blocks.
 */

import { Real } from './mathutil';
import { History } from './history';
import { Alphabet, SymIndex } from './sequence';
import { degree } from './tree';
import { RateMatrix } from './submat';
import {
  ProposalModelCtx,
  alphabetKind,
  autoPickProposalModel,
  proposalModelByName,
} from './proposal-models';

/**
 * Empirical per-symbol frequency vector (length = `alphabet.length`, in alphabet-index order) from
 * the LEAF sequences of `history`.
 *
 * Leaves are the degree-1 nodes (root-independent, matching `tree.ts:Leaves()` and the
 * `isValidHistory` invariant); their sequences are the observed data, held in `history.seqs`
 * (a `NodeSeqMap` = per-node `SymIndex[]`, each `SymIndex` an alphabet index).  We iterate those
 * leaf sequences directly and tally the symbol indices.
 *
 * A Laplace `pseudocount` (default 1) is added to EVERY symbol before normalising, so no returned
 * frequency is ever zero — a zero stationary would make a downstream reversible rate matrix
 * degenerate (a never-visited state).  Set `pseudocount: 0` for the raw empirical MLE (which may
 * contain zeros).
 */
export function observedResidueFrequencies(
  history: History,
  alphabet: Alphabet,
  opts: { pseudocount?: Real } = {},
): Real[] {
  const A = alphabet.length;
  if (A === 0) throw new Error('observedResidueFrequencies: empty alphabet.');
  const pseudocount = opts.pseudocount ?? 1;
  if (!(pseudocount >= 0)) throw new Error(`observedResidueFrequencies: pseudocount must be >= 0 (got ${pseudocount}).`);

  const counts = new Array<Real>(A).fill(pseudocount);
  for (const [node, seq] of history.seqs.entries()) {
    // Only the leaves carry observed residues; ancestral (degree >= 2) sequences are latent and
    // must not bias the empirical composition.
    if (degree(node, history.tree) !== 1) continue;
    for (const sym of seq) {
      const s = sym as SymIndex;
      if (s < 0 || s >= A) {
        throw new Error(`observedResidueFrequencies: symbol index ${s} at node ${node} is outside the alphabet (size ${A}).`);
      }
      counts[s] += 1;
    }
  }

  const total = counts.reduce((acc, c) => acc + c, 0);
  if (!(total > 0)) {
    // Reachable only with pseudocount 0 AND no leaf residues at all.
    throw new Error('observedResidueFrequencies: no observed residues and no pseudocount — cannot form a frequency vector.');
  }
  return counts.map((c) => c / total);
}

/**
 * Resolve a CONSTANT proposal rate matrix for `history` over `alphabet`.
 *
 * Picks the proposal-ready model — by `opts.modelName` (via `proposalModelByName`) if given, else
 * the per-alphabet auto-pick (`autoPickProposalModel(alphabetKind(alphabet))`) — computes the
 * empirical residue frequencies, and calls the model's `buildProposalQ`.  The model's params are
 * MH-invariant (never sampled); `opts.overrides` sets the defaulted rate knobs (ti/tv κ, ω).
 *
 * Throws a clear error if no proposal-ready model matches the alphabet (or the named model does not
 * serve this alphabet kind).
 */
export function resolveProposalQ(
  history: History,
  alphabet: Alphabet,
  opts: { modelName?: string; overrides?: { kappa?: Real; omega?: Real }; pseudocount?: Real } = {},
): RateMatrix {
  const kind = alphabetKind(alphabet);
  const model = opts.modelName ? proposalModelByName(opts.modelName) : autoPickProposalModel(kind);
  if (!model) {
    if (opts.modelName) {
      throw new Error(`resolveProposalQ: no proposal-ready model named '${opts.modelName}'.`);
    }
    throw new Error(`resolveProposalQ: no proposal-ready model for alphabet kind '${kind}' (alphabet size ${alphabet.length}).`);
  }
  if (!model.kinds.includes(kind)) {
    throw new Error(`resolveProposalQ: proposal-ready model '${model.name}' serves ${JSON.stringify(model.kinds)}, not alphabet kind '${kind}'.`);
  }

  const observedFreqs = observedResidueFrequencies(history, alphabet, { pseudocount: opts.pseudocount });
  const ctx: ProposalModelCtx = { alphabet, observedFreqs, overrides: opts.overrides };
  return model.buildProposalQ(ctx);
}
