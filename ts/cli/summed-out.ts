/**
 * F2.9 `--summed-out-msa` assembly (the ancestral Gibbs move + the summed-out readout).
 *
 * ## The joint the chain samples (DB-correct, tractable)
 *
 * The chain samples the joint over `(tree, alignment, leaf residues, ANCESTRAL
 * residues)`
 *
 *   π(H, anc)  =  base_TKF92(H) · π_Fels(anc | H),
 *
 * where `base_TKF92(H)` is the ordinary Felsenstein-MARGINAL TKF92 likelihood
 * (substitution summed over ancestral residues + the base indel/gap block) and
 * `π_Fels(anc | H)` is the EXACT per-column ancestral posterior (the Felsenstein
 * peeling + downward stochastic traceback of {@link import('../ancestral').sampleAncestralSequences}).
 * Because a conditional × a marginal is always a valid joint, and because the
 * ancestral draw is EXACTLY that conditional, this is a textbook
 * Metropolis-within-Gibbs target:
 *
 *  - the ancestral `resampleAncestral` Gibbs op resamples `anc | H` from the exact
 *    conditional and always-accepts;
 *  - an alignment/topology/branch move on `H` accepts on the `base_TKF92` ratio;
 *    its `onHistoryProposed` reconcile FULL-redraws `anc' ~ π_Fels(anc' | H')` on the
 *    proposed history with `logHR = 0` (the forward `q(anc'|H') = π(anc'|H')` and the
 *    reverse `q(anc|H) = π(anc|H)` are the exact conditionals, so their ratio cancels
 *    against `π(anc'|H')/π(anc|H)` in the joint acceptance).
 *
 * The `H`-marginal the chain samples is therefore the ordinary Felsenstein-marginal
 * TKF92 posterior (`base_TKF92`) — exactly the task's "alignment moves use the
 * Felsenstein-marginalized likelihood; the ancestral residues ride along as a Gibbs
 * by-product".  No alignment move reads the explicit ancestral residues (that would
 * double-count for the TKF92 target); they are read only by the summed-out READOUT.
 *
 * ## The summed-out readout
 *
 * The summed-out-MSA target B (per-branch pairwise pair-HMM Forward over EXPLICIT
 * residues) plus the Service-A alignment auxiliary compose to `base_explicit(H_full)`
 * (`alignment-auxiliary.test.ts`: `summedOut_B + Service_A == base_explicit`, ≤1e-8).
 * That value is REPORTED as the per-run "summed-out log-likelihood" readout via
 * {@link summedOutReadout}; it is NOT the sampled `H`-marginal (which is
 * `base_TKF92`).  `base_explicit` and `base_TKF92` share the SAME ancestral
 * conditional (they differ only in the residue-INDEPENDENT alignment/indel scoring,
 * so their anc-conditionals coincide — the match-cell substitution structure is
 * identical), which is exactly why the ancestral Gibbs draw is the correct
 * conditional for both.  (Making `base_explicit` itself the sampled `H`-marginal is a
 * clean follow-up: it needs the augmented-MH ancestral-draw DENSITY ratio folded into
 * the alignment move — the `withIndelOrdering`-style telescoping — deferred here to
 * keep the shipped move provably DB-correct.)
 */
import { Real } from '../mathutil';
import { History } from '../history';
import { TKF92Params } from '../tkf';
import { StateSlot, LogTargetTerm } from '../priors';
import { summedOutMSATarget } from '../mcmc';
import {
  AlignmentAuxiliaryForwardCache, tkf92AlignmentAuxTotal, logUniformMatchesAuxForAlignment,
} from '../alignment-auxiliary';
import { parseBranch } from '../tree';
import { ancestralSequencesTerm, historyWithAncestralSeqs } from '../ancestral-sampling';
import { RateMatrix } from '../submat';

/** The `--align-aux` reference measure carried as the explicit-alignment nuisance. */
export type AlignAuxMode = 'uniform' | 'tkf92';

/** Service A total (`Σ_branches log q(a | x, y)`) under the chosen reference measure.
 *  `uniform` depends on the alignment only through match count + endpoint lengths;
 *  `tkf92` is the substitution-aware TKF92 conditional over EXPLICIT residues. */
function serviceATotal(
  mode: AlignAuxMode, fullHistory: History, params: TKF92Params, cache: AlignmentAuxiliaryForwardCache,
): Real {
  if (mode === 'tkf92') return tkf92AlignmentAuxTotal(fullHistory, params, cache);
  let total = 0;
  for (const [branch, alignment] of fullHistory.pairwise) {
    const [m, n] = parseBranch(branch);
    total += logUniformMatchesAuxForAlignment(alignment, fullHistory.seqLen.get(m)!, fullHistory.seqLen.get(n)!);
  }
  return total;
}

/**
 * The summed-out readout `base_explicit(H_full)` = summed-out-MSA target B (per-branch
 * pairwise Forward over the EXPLICIT residues resolved from the `'ancestral.sequences'`
 * slot) + the Service-A alignment auxiliary.  Reported per run; NOT the sampled
 * `H`-marginal.  Reuses {@link summedOutMSATarget}'s math verbatim (only the seqs
 * source is redirected to the full-node slot view) so the readout matches the
 * validated Service-B/A identity.
 */
export function summedOutReadout(alignAux: AlignAuxMode): (
  history: History, params: TKF92Params, extra: Map<string, StateSlot>,
) => Promise<Real> {
  const base = summedOutMSATarget();
  const auxCache = new Map<string, AlignmentAuxiliaryForwardCache>();
  return async (history: History, params: TKF92Params, extra: Map<string, StateSlot>): Promise<Real> => {
    const full = historyWithAncestralSeqs(history, extra);
    const subEmpty = new Map<string, StateSlot>();
    const b = await base.substitutionLogL!(full, params, subEmpty) + await base.indelLogL!(full, params, subEmpty);
    let cache = auxCache.get('c'); if (cache === undefined) { cache = new AlignmentAuxiliaryForwardCache(params); auxCache.set('c', cache); }
    return b + serviceATotal(alignAux, full, params, cache);
  };
}

/**
 * Assemble the `--summed-out-msa` mode.  Returns the ancestral Gibbs term to push
 * onto `priorTerms` and the summed-out readout scorer.  The term declares
 * `realignDecoupledFactors` so that alignment/topology moves fire its
 * `onHistoryProposed` reconcile (keeping the ancestral residues length-valid under
 * the changed alignment); because the chain sets NO summed-out finalTarget as its
 * sampled target, the realign has nothing to strip and scores the ordinary
 * `base_TKF92` — exactly the joint's `H`-marginal (see the module doc).
 */
export function summedOutAncestralAssembly(
  sub: RateMatrix, alignAux: AlignAuxMode, opts: { resampleWeight?: Real } = {},
): { term: LogTargetTerm; readout: ReturnType<typeof summedOutReadout> } {
  const baseTerm = ancestralSequencesTerm(sub, opts);
  const term: LogTargetTerm = {
    ...baseTerm,
    realignDecoupledFactors: ['substitution-felsenstein', 'indel-pairhmm'],
  };
  return { term, readout: summedOutReadout(alignAux) };
}

// NOTE (zero-column ancestral node): a tree node present in NO MSA column has
// seqLen 0 and an empty ancestral residue array — the summed-out per-branch Forward
// over an empty sequence is a well-defined all-gap branch factor (the i===0 / j===0
// branch of logGapProb), so this is not an error; it needs no special handling.
