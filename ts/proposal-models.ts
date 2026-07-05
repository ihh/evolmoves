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
import { RateMatrix, DenseRateMatrix, denseRateMatrixFromJSON } from './submat';
import { Alphabet, createDummyAlphabetMapping } from './sequence';
import { buildNucleotideRateMatrix } from './substmodels/nucleotide';
import { buildGY94RateMatrix, N_SENSE_CODONS } from './substmodels/goldman-yang';
import { buildF81PoissonQ } from './cluster/cat';
import { buildBuiltInMatrix, BuiltInProteinMatrix } from './io/protein-matrices';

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
  /** For a non-promotable model whose fixedness is INTRINSIC (e.g. JC69 — no free parameters at all),
   *  the specific reason to show in the UI INSTEAD of the generic "no MCMC sampling moves…" warning. */
  noParamsNote?: string;
}

/** The GTR promote descriptor shared by every reversible base model (nucleotide + empirical protein). */
const GTR_PROMOTE = { targetPlugin: 'gtr', label: 'Sample GTR substitution parameters', exchOptIn: true } as const;

/** An empirical protein matrix (WAG/JTT/Dayhoff/mtREV/HIVb) as a fixed proposal.  Each carries its own
 *  π + exchangeabilities, so it needs no data-fit frequencies; all are reversible ⇒ promote to GTR. */
function empiricalProteinModel(name: BuiltInProteinMatrix, displayName: string): ProposalReadyModel {
  return {
    name, displayName, kinds: ['protein'],
    buildProposalQ: (_ctx) => denseRateMatrixFromJSON(buildBuiltInMatrix(name)),
    promote: GTR_PROMOTE,
  };
}

const DEFAULT_KAPPA = 2;      // typical transition/transversion bias
const DEFAULT_OMEGA = 0.4;    // mild purifying selection (a common codon default)

const EQUAL_DNA_FREQS = [0.25, 0.25, 0.25, 0.25];

/**
 * Build a base rate matrix over the ctx alphabet whose ONLY use is its alphabet mapping — the
 * uniform-exchangeability F81/Poisson generator ({@link buildF81PoissonQ}) ignores the base rates
 * and reads only the alphabet size + symbol mapping.  Dispatching to the canonical per-kind builder
 * lets JC69/F81 be formed over ANY alphabet (DNA/RNA/protein/codon), not just nucleotides.  The
 * per-kind carrier uses the standard EvolMoves ordering for that kind (PAML order for protein via an
 * empirical matrix, {@link STANDARD_CODON_ORDER} for codons), which matches the order the empirical
 * `ctx.observedFreqs` are supplied in.  A `'custom'`/`'other'` alphabet has no built-in carrier, so it
 * gets a minimal one built directly over `ctx.alphabet` (see below).
 */
function baseSubForAlphabet(ctx: ProposalModelCtx): RateMatrix {
  const kind = alphabetKind(ctx.alphabet);
  switch (kind) {
    case 'dna':
    case 'rna':
      return buildNucleotideRateMatrix(1, EQUAL_DNA_FREQS, ctx.alphabet);
    case 'protein':
      // Any 20-aa reversible matrix serves as the alphabet carrier (LG is PAML-ordered, matching the
      // standard EvolMoves protein alphabet); only its alphabet mapping is used.
      return denseRateMatrixFromJSON(buildBuiltInMatrix('lg'));
    case 'codon':
      return buildGY94RateMatrix(DEFAULT_OMEGA, DEFAULT_KAPPA, new Array(N_SENSE_CODONS).fill(1 / N_SENSE_CODONS));
    default:
      // A custom ('other') alphabet has no canonical built-in carrier, so build the smallest correct
      // one directly over ctx.alphabet: a uniform-exchangeability, uniform-π dense generator (Q_ij = 1/A
      // off-diagonal, negative diagonal).  buildF81PoissonQ reads only this matrix's alphabet mapping +
      // size (its rates are ignored — buildGtrRateMatrix rebuilds them from the supplied π and uniform
      // exchangeabilities), so a uniform placeholder over the identity (observed = augmented) mapping is
      // sufficient and correct for ANY custom token set.
      return baseSubForCustomAlphabet(ctx.alphabet);
  }
}

/** Minimal alphabet carrier for a custom (`'other'`) alphabet: a uniform-exchangeability, uniform-π
 *  dense generator over `alphabet` (size `A = alphabet.length`), on the identity observed/augmented
 *  mapping.  Only its alphabet mapping + size are read by {@link buildF81PoissonQ}, so the rates are a
 *  neutral placeholder; it is nonetheless a valid rate matrix (uniform F81/Poisson generator). */
function baseSubForCustomAlphabet(alphabet: Alphabet): DenseRateMatrix {
  const A = alphabet.length;
  const dense = new DenseRateMatrix(createDummyAlphabetMapping(alphabet), new Array(A).fill(1 / A));
  for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) dense.setRate(i, j, 1 / A);
  dense.setNegativeDiagonal();
  return dense;
}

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
    // F81: empirical π + uniform (Poisson) exchangeabilities — the empirical-π sibling of JC69.  Over
    // DNA/RNA this is Felsenstein-81; over protein/codon/custom it is the empirical-frequency Poisson
    // model (uniform exchangeabilities, data-fit π).  buildF81PoissonQ(π=observed) serves any alphabet
    // (incl. a custom 'other' set, via the minimal alphabet carrier baseSubForAlphabet builds).  It is
    // the FIXED simpler sibling of the custom-alphabet GTR default below; it keeps its GTR promote on
    // every alphabet (a reversible F81 seeds a GTR exactly), so on 'other' too it is promotable.
    name: 'f81', displayName: 'F81 (empirical π, uniform exchangeabilities)', kinds: ['dna', 'rna', 'protein', 'codon', 'other'],
    buildProposalQ: (ctx) => buildF81PoissonQ(ctx.observedFreqs, baseSubForAlphabet(ctx)),
    promote: GTR_PROMOTE,
  },
  {
    // JC69: equal π + uniform (Poisson) exchangeabilities — the parameter-free minimal model.  Over
    // DNA/RNA this is Jukes-Cantor; over protein/codon/custom it is the Poisson (flat-π, equal-rates)
    // model.  No promote: it has no free parameters to sample (promoting it would just re-derive an
    // unconstrained GTR from scratch).  buildF81PoissonQ(π=1/A) serves any alphabet.
    name: 'jc69', displayName: 'JC69 (equal π, no free parameters)', kinds: ['dna', 'rna', 'protein', 'codon', 'other'],
    buildProposalQ: (ctx) => buildF81PoissonQ(new Array(ctx.alphabet.length).fill(1 / ctx.alphabet.length), baseSubForAlphabet(ctx)),
    noParamsNote: 'The Jukes-Cantor (Poisson) model has no free parameters that can be sampled.',
  },
  {
    // GTR (custom-alphabet auto-pick default): warm-initialised as a "scaled F81" — empirical π +
    // CONSTANT (uniform) exchangeabilities — so the initial proposal Q is exactly F81's, but promoting
    // SAMPLES the exchangeabilities (the full general reversible model).  This is the natural default
    // for a custom ('other') alphabet, where GTR is the most general reversible substitution model and
    // no domain-specific empirical matrix exists.  It sits alongside F81 (the fixed simpler model) and
    // JC69 (parameter-free): all three share the F81/Poisson warm-init machinery, but GTR is the one
    // whose promote is framed as sampling the full exchangeability matrix.  ('other' only — the
    // per-alphabet auto-pick defaults for dna/rna/protein/codon are unchanged: HKY85/LG08/GY94.)
    name: 'gtr', displayName: 'GTR (warm-init π, sampled exchangeabilities)', kinds: ['other'], autoPick: true,
    buildProposalQ: (ctx) => buildF81PoissonQ(ctx.observedFreqs, baseSubForAlphabet(ctx)),
    promote: GTR_PROMOTE,
  },
  {
    name: 'gy94', displayName: 'Goldman-Yang M0 (empirical π, default ω/κ)', kinds: ['codon'], autoPick: true,
    buildProposalQ: (ctx) => buildGY94RateMatrix(ctx.overrides?.omega ?? DEFAULT_OMEGA, ctx.overrides?.kappa ?? DEFAULT_KAPPA, ctx.observedFreqs),
    promote: { targetPlugin: 'goldman-yang', label: 'Sample codon dN/dS ratio ω (Ka/Ks)' },
  },
  // LG08 (Le & Gascuel 2008) — the modern empirical-protein standard; the protein auto-pick default.
  { ...empiricalProteinModel('lg', 'LG08 (empirical protein)'), autoPick: true },
  {
    // WAG stays a selectable option (no longer the default — LG08 supersedes it).  An empirical matrix
    // carries its own π; a proposal doesn't need data-fit frequencies here.
    name: 'wag', displayName: 'WAG (empirical protein)', kinds: ['protein'],
    buildProposalQ: (_ctx) => denseRateMatrixFromJSON(buildBuiltInMatrix('wag')),
    promote: GTR_PROMOTE,
  },
  empiricalProteinModel('jtt', 'JTT (empirical protein)'),
  empiricalProteinModel('dayhoff', 'Dayhoff (empirical protein)'),
  empiricalProteinModel('mtrev', 'mtREV (empirical mitochondrial protein)'),
  empiricalProteinModel('hivb', 'HIVb (empirical HIV protein)'),
];

/** Look a proposal-ready model up by name. */
export function proposalModelByName(name: string): ProposalReadyModel | undefined {
  return proposalModelRegistry.find((m) => m.name === name);
}

/** The auto-pick proposal-ready default for an alphabet kind (used when the target is not itself a
 *  usable proposal): HKY85 (dna/rna), LG08 (protein), GY94 (codon), GTR (custom 'other'). */
export function autoPickProposalModel(kind: AlphabetKind): ProposalReadyModel | undefined {
  return proposalModelRegistry.find((m) => m.autoPick && m.kinds.includes(kind));
}
