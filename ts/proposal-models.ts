/**
 * Proposal-ready substitution models — the kernel side of the "proposal-init layer"
 * (`doc/plans/parametric-models-alphabets-proposal-init.md`, Case B).
 *
 * When the TARGET substitution model is not itself usable as a fixed alignment PROPOSAL (e.g. CAT's
 * DP-over-profiles), the sampler still needs a *constant* proposal Q.  A **proposal-ready** model can
 * produce one from `{alphabet, empirical frequencies from the data, defaulted/overridable rate
 * knobs}` — its parameters never vary (MH-invariant), so they are NOT sampled.  This module is the
 * registry of such models + the per-alphabet **auto-pick** default; the alignment-based init pass
 * (run setup) computes the empirical frequencies and calls `buildProposalQ`.
 *
 * (Kernel-side by design — it pulls in the matrix builders.  The EvolBrew descriptor carries only a
 * lightweight `proposalReady` flag + the model name, matched here by name.)
 */

import { Real } from './mathutil';
import { RateMatrix, denseRateMatrixFromJSON } from './submat';
import { Alphabet } from './sequence';
import { buildNucleotideRateMatrix } from './substmodels/nucleotide';
import { buildGY94RateMatrix } from './substmodels/goldman-yang';
import { buildBuiltInMatrix } from './io/protein-matrices';

export type AlphabetKind = 'dna' | 'rna' | 'protein' | 'codon' | 'other';

/**
 * Classify an alphabet by shape: exactly `{A,C,G,T}` ⇒ `dna`; `{A,C,G,U}` ⇒ `rna`; 20 single-char
 * tokens ⇒ `protein`; any multi-character token (e.g. codon triplets) ⇒ `codon`; otherwise `other`.
 */
export function alphabetKind(alphabet: Alphabet): AlphabetKind {
  const single = alphabet.every((t) => t.length === 1);
  if (single && alphabet.length === 4) {
    const set = new Set(alphabet.map((t) => t.toUpperCase()));
    if (['A', 'C', 'G', 'T'].every((x) => set.has(x))) return 'dna';
    if (['A', 'C', 'G', 'U'].every((x) => set.has(x))) return 'rna';
  }
  if (single && alphabet.length === 20) return 'protein';
  if (alphabet.some((t) => t.length > 1)) return 'codon';
  return 'other';
}

/** What the init pass hands a proposal model. */
export interface ProposalModelCtx {
  /** The model alphabet (proposal Q is built over this). */
  alphabet: Alphabet;
  /** Empirical per-symbol frequencies from the alignment, in `alphabet` order — used where the model
   *  exposes a settable stationary (nucleotide π, codon π).  Empirical matrices (WAG) use their own. */
  observedFreqs: Real[];
  /** UX/default overrides for the MH-invariant rate knobs. */
  overrides?: { kappa?: Real; omega?: Real };
}

/** A substitution model that can serve as a fixed alignment proposal. */
export interface ProposalReadyModel {
  name: string;
  displayName: string;
  /** Which alphabet kinds it serves. */
  kinds: AlphabetKind[];
  /** The auto-pick default for its alphabet kind(s) when the target is not proposal-ready. */
  autoPick?: boolean;
  /** Build the constant proposal rate matrix from the context. */
  buildProposalQ(ctx: ProposalModelCtx): RateMatrix;
  /** The PROMOTE path: how this fixed proposal-only model becomes a SAMPLEABLE parametric TARGET (the
   *  well-defined preset→parametric move). ABSENT ⇒ non-promotable ⇒ the UI shows "no MCMC sampling
   *  moves are currently implemented for this model". `targetPlugin` is the substitution-factor plugin
   *  the promote activates: 'gtr' seeds its rates from THIS model's matrix (cli/evolmoves.ts's
   *  `gtrParamsFromRateMatrix` extracts exchangeabilities+π from any reversible Q — so HKY/K80/WAG/LG
   *  all promote to a GTR seeded exactly from their matrix). `exchOptIn`: GTR samples π by default and
   *  exposes an opt-in to ALSO sample the exchangeabilities. */
  promote?: { targetPlugin: 'gtr' | 'goldman-yang'; label: string; exchOptIn?: boolean };
}

/** The GTR promote descriptor shared by every reversible base model (nucleotide + empirical protein). */
const GTR_PROMOTE = { targetPlugin: 'gtr', label: 'Sample GTR substitution parameters', exchOptIn: true } as const;

const DEFAULT_KAPPA = 2;      // typical transition/transversion bias
const DEFAULT_OMEGA = 0.4;    // mild purifying selection (a common codon default)

const EQUAL_DNA_FREQS = [0.25, 0.25, 0.25, 0.25];

export const proposalModelRegistry: ProposalReadyModel[] = [
  {
    name: 'hky85', displayName: 'HKY85 (empirical π, default ti/tv)', kinds: ['dna', 'rna'], autoPick: true,
    buildProposalQ: (ctx) => buildNucleotideRateMatrix(ctx.overrides?.kappa ?? DEFAULT_KAPPA, ctx.observedFreqs, ctx.alphabet),
    promote: GTR_PROMOTE,
  },
  {
    // K80: equal base frequencies + a ti/tv ratio (Kimura 2-parameter) — the flat-π sibling of HKY85.
    name: 'k80', displayName: 'K80 (equal π, default ti/tv)', kinds: ['dna', 'rna'],
    buildProposalQ: (ctx) => buildNucleotideRateMatrix(ctx.overrides?.kappa ?? DEFAULT_KAPPA, EQUAL_DNA_FREQS, ctx.alphabet),
    promote: GTR_PROMOTE,
  },
  {
    name: 'gy94', displayName: 'Goldman-Yang M0 (empirical π, default ω/κ)', kinds: ['codon'], autoPick: true,
    buildProposalQ: (ctx) => buildGY94RateMatrix(ctx.overrides?.omega ?? DEFAULT_OMEGA, ctx.overrides?.kappa ?? DEFAULT_KAPPA, ctx.observedFreqs),
    promote: { targetPlugin: 'goldman-yang', label: 'Sample codon dN/dS ratio ω (Ka/Ks)' },
  },
  {
    name: 'wag', displayName: 'WAG (empirical protein)', kinds: ['protein'], autoPick: true,
    // An empirical matrix carries its own π; a proposal doesn't need data-fit frequencies here.
    buildProposalQ: (_ctx) => denseRateMatrixFromJSON(buildBuiltInMatrix('wag')),
    promote: GTR_PROMOTE,
  },
];

/** Look a proposal-ready model up by name. */
export function proposalModelByName(name: string): ProposalReadyModel | undefined {
  return proposalModelRegistry.find((m) => m.name === name);
}

/** The auto-pick proposal-ready default for an alphabet kind (used when the target is not itself a
 *  usable proposal).  Undefined for `other` (no built-in default — the user must supply one). */
export function autoPickProposalModel(kind: AlphabetKind): ProposalReadyModel | undefined {
  return proposalModelRegistry.find((m) => m.autoPick && m.kinds.includes(kind));
}
