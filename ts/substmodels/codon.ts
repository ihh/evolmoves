/**
 * Codon-model support (F2.3) — the multi-character-token alphabet worked
 * example.
 *
 * Design (Ian, 2026-06-23): a codon sequence is an ordinary sequence of TOKENS
 * where one alphabet token spans three characters (e.g. `"TTT"` → one token).
 * The kernel is NOT taught to find reading frames, and TKF92 does NOT emit
 * triplet fragments; only the ALPHABET machinery is upgraded (a prefix-code
 * multi-char alphabet, {@link tokenizePrefixCode} / {@link validatePrefixCode}
 * in `ts/sequence.ts`).  The 61-codon substitution matrix then drops into the
 * existing `DenseRateMatrix` + Felsenstein + #163-unit-rate machinery unchanged.
 *
 * This module provides:
 *   - {@link STANDARD_CODON_ORDER}: the 61 sense codons of the standard genetic
 *     code, in the KGH07 (`ECMrest.dat`) ordering — the canonical order the
 *     empirical codon models are published in;
 *   - {@link STOP_CODONS}: the three stops (TAA, TAG, TGA), excluded from the
 *     sense alphabet;
 *   - {@link STANDARD_GENETIC_CODE}: the codon→amino-acid translation table (all
 *     64 codons), needed by the later Goldman–Yang (ω = dN/dS) example;
 *   - {@link tokenizeCodons}: parse a DNA/RNA leaf string into codon tokens
 *     (length a multiple of 3, no stop codon), the input-boundary adapter.
 */

import { Alphabet, tokenizePrefixCode, validatePrefixCode } from '../sequence';

/**
 * Split an ALIGNED codon-sequence row (nucleotides, possibly with gaps) into an
 * array of per-column tokens of width 3 — one 3-character codon or a
 * 3-character gap (`"---"`) per column.  This is the {@link parseMSA}
 * `tokenizeRow` splitter for the codon path: a codon alignment is written with
 * whole-codon columns (gaps are triples of the gap char), so each MSA column
 * spans three characters, and {@link historyToStockholm} pads gap/wildcard
 * columns to the codon width so output round-trips through this splitter.
 *
 * The internal-node placeholder `'*'` written by `historyToStockholm` is
 * recognised in two forms: a width-3 run `'***'` (a whole placeholder codon
 * column, the form the codon-aware writer emits), consumed as one `'***'` token;
 * and a lone `'*'` (legacy single-char placeholder), consumed as one `'*'` token.
 * Neither is ever a real codon column.
 *
 * @param row An aligned row (e.g. `"TTT---GGG"` or `"TTT***"`).
 * @param gapChar The gap character (default `'-'`).
 * @throws Error if a non-placeholder segment's length is not a multiple of 3.
 */
export function tokenizeCodonRow(row: string, _gapChar: string = '-'): string[] {
  const tokens: string[] = [];
  let i = 0;
  while (i < row.length) {
    if (row[i] === '*') {
      // A whole placeholder codon column is written as '***' (width 3); consume
      // it as one token.  A lone/odd '*' (legacy single-char placeholder) is
      // consumed one char at a time so the column scan still recognises it.
      if (row.startsWith('***', i)) { tokens.push('***'); i += 3; continue; }
      tokens.push('*'); i += 1; continue;
    }
    if (i + 3 > row.length) {
      throw new Error(
        `tokenizeCodonRow: row length ${row.length} is not a whole number of ` +
        `3-character codon columns (dangling '${row.slice(i)}').`);
    }
    tokens.push(row.slice(i, i + 3));
    i += 3;
  }
  return tokens;
}

/**
 * The 61 sense codons of the standard genetic code, in the KGH07 ordering — the
 * exact codon list printed in the footer of the Kosiol–Holmes–Goldman (2007)
 * `ECMrest.dat` empirical-codon-model file:
 *
 *   `TTT TTC TTA TTG TCT TCC TCA TCG TAT TAC TGT TGC TGG CTT … GGG`
 *
 * The three stop codons (TAA, TAG, TGA) are excluded (they are not in this
 * list).  This ordering is load-bearing: the empirical ECM matrices index their
 * rows/columns by this order, so the codon model JSON's `rootprob` / `subrate`
 * are keyed by these codon strings in this order.  DO NOT re-sort.
 */
export const STANDARD_CODON_ORDER: readonly string[] = [
  'TTT', 'TTC', 'TTA', 'TTG', 'TCT', 'TCC', 'TCA', 'TCG', 'TAT', 'TAC',
  'TGT', 'TGC', 'TGG', 'CTT', 'CTC', 'CTA', 'CTG', 'CCT', 'CCC', 'CCA',
  'CCG', 'CAT', 'CAC', 'CAA', 'CAG', 'CGT', 'CGC', 'CGA', 'CGG', 'ATT',
  'ATC', 'ATA', 'ATG', 'ACT', 'ACC', 'ACA', 'ACG', 'AAT', 'AAC', 'AAA',
  'AAG', 'AGT', 'AGC', 'AGA', 'AGG', 'GTT', 'GTC', 'GTA', 'GTG', 'GCT',
  'GCC', 'GCA', 'GCG', 'GAT', 'GAC', 'GAA', 'GAG', 'GGT', 'GGC', 'GGA',
  'GGG',
];

/** The three stop codons of the standard genetic code (TAA, TAG, TGA), excluded
 *  from the 61-codon sense alphabet. */
export const STOP_CODONS: readonly string[] = ['TAA', 'TAG', 'TGA'];

/**
 * The standard genetic-code translation table: all 64 DNA codons → the
 * single-letter amino-acid code, with `'*'` for the three stop codons.  Built
 * from the canonical NCBI translation table 1.  Needed by the later
 * Goldman–Yang codon model (ω = dN/dS partitions synonymous vs non-synonymous
 * substitutions by comparing the amino acids two codons translate to).
 *
 * Codons are keyed in uppercase DNA (T, not U); use {@link translateCodon} for
 * a case- and RNA-tolerant lookup.
 */
export const STANDARD_GENETIC_CODE: Readonly<Record<string, string>> = (() => {
  // NCBI table 1, laid out in TCAG×TCAG×TCAG order (the standard textbook grid),
  // then keyed by the actual codon triplet.  This construction is programmatic
  // (no hand-transcribed per-codon table) so a typo is structurally impossible.
  const bases = ['T', 'C', 'A', 'G'];
  // Amino acids in TCAG codon order (standard code, 64 entries).  This string is
  // the canonical NCBI "AAs" field for translation table 1.
  const aas = 'FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG';
  const code: Record<string, string> = {};
  let k = 0;
  for (const b1 of bases) {
    for (const b2 of bases) {
      for (const b3 of bases) {
        code[b1 + b2 + b3] = aas[k++];
      }
    }
  }
  return code;
})();

/** Normalise a codon string to uppercase DNA (U→T) for translation lookup. */
function normaliseCodon(codon: string): string {
  return codon.toUpperCase().replace(/U/g, 'T');
}

/**
 * Translate a single codon to its amino-acid single-letter code (`'*'` = stop),
 * case- and RNA-tolerant (accepts lowercase and `U` for `T`).
 * @throws Error if the codon is not a 3-letter A/C/G/T(/U) string.
 */
export function translateCodon(codon: string): string {
  const c = normaliseCodon(codon);
  const aa = STANDARD_GENETIC_CODE[c];
  if (aa === undefined) {
    throw new Error(`translateCodon: '${codon}' is not a valid DNA/RNA codon.`);
  }
  return aa;
}

/** True iff the (case/RNA-tolerant) codon is one of the three stops. */
export function isStopCodon(codon: string): boolean {
  return translateCodon(codon) === '*';
}

/** The 61-codon sense alphabet, as a fresh mutable {@link Alphabet} (the tokens
 *  of {@link STANDARD_CODON_ORDER}).  A prefix code trivially (61 distinct
 *  length-3 strings, none a prefix of another). */
export function codonAlphabet(): Alphabet {
  return [...STANDARD_CODON_ORDER];
}

/**
 * Parse a DNA/RNA leaf sequence string into a sequence of codon tokens.
 *
 * Input-boundary adapter for the codon-model path: a leaf sequence is given as a
 * character stream of nucleotides, which must be split into triplet tokens
 * before it can index the 61-state codon alphabet.  Uses the generic
 * {@link tokenizePrefixCode} greedy parser against the sense-codon alphabet, so:
 *   - the length MUST be a multiple of 3 (a trailing partial codon is
 *     undecodable → clear error);
 *   - every triplet MUST be a sense codon (a STOP codon in the data is rejected
 *     with a clear message — a stop in a coding leaf sequence is a
 *     frame/annotation error, not a silently-scoreable observation).
 *
 * RNA (`U`) and lowercase are accepted (normalised to uppercase DNA first).
 *
 * @param dna The raw nucleotide string (gaps must already be removed — this is
 *   an ungapped leaf sequence).
 * @returns The array of codon token strings (each ∈ {@link STANDARD_CODON_ORDER}).
 * @throws Error with a clear message on a non-multiple-of-3 length, an
 *   out-of-alphabet nucleotide, or a stop codon.
 */
export function tokenizeCodons(dna: string): string[] {
  const norm = normaliseCodon(dna);
  if (norm.length % 3 !== 0) {
    throw new Error(
      `tokenizeCodons: sequence length ${norm.length} is not a multiple of 3 ` +
      `(a codon sequence must be whole codons; a trailing partial codon means a ` +
      `frame or truncation error).`);
  }
  // Detect a stop codon FIRST for a clear, codon-specific message (the generic
  // prefix-code tokenizer would otherwise just say "no token matches").
  for (let i = 0; i < norm.length; i += 3) {
    const triplet = norm.slice(i, i + 3);
    if (STOP_CODONS.includes(triplet)) {
      throw new Error(
        `tokenizeCodons: stop codon '${triplet}' at codon position ${i / 3} ` +
        `(nucleotide ${i}). Stop codons are not part of the 61-codon sense ` +
        `alphabet — check the reading frame / that the sequence is a coding ORF.`);
    }
  }
  // Greedy prefix-code parse into the 61 sense codons.  Any remaining failure
  // (e.g. an 'N' or other non-ACGT character) surfaces as an undecodable stream.
  // Validate the prefix-code property first (defensive — the 61 fixed-length
  // codon tokens trivially satisfy it, but this guards a future caller that
  // reaches tokenizeCodons through a mutated alphabet).
  const alph = codonAlphabet();
  validatePrefixCode(alph);
  return tokenizePrefixCode(norm, alph);
}
