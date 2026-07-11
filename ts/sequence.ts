import { Integer, Real } from './mathutil';
import { Node } from './tree';
import { getGapChars } from './gap-config';

/**
 * Represents a single symbol in an alphabet (e.g., 'A', 'C', 'G', 'T').
 */
export type AlphSym = string;

/**
 * Represents an alphabet as an array of string labels.
 * Example: ['A', 'C', 'G', 'T'] for DNA sequences.
 */
export type Alphabet = AlphSym[];

/**
 * Represents a symbol's position in the alphabet as a 0-based integer index.
 * Must satisfy: 0 <= SymIndex < Alphabet.length
 */
export type SymIndex = Integer; // should satisfy 0 <= SymIndex < Alphabet.length

/**
 * Represents a probability distribution over alphabet symbols.
 * Index i corresponds to the probability of symbol i in the alphabet.
 */
export type SymDistribution = Real[];

/**
 * Represents log-likelihoods for each symbol in an alphabet.
 * Index i corresponds to the log-likelihood of symbol i.
 */
export type SymLogDistribution = Real[];

/**
 * Represents a sequence as an array of symbol indices.
 * Each element is a SymIndex pointing to a symbol in the alphabet.
 */
export type Sequence = SymIndex[];

/**
 * Represents a 0-based position within a sequence.
 */
export type SeqPos = Integer;

/**
 * Represents the length of a sequence.
 */
export type SeqLen = Integer;

/**
 * Maps phylogenetic tree nodes to their associated sequences.
 */
export type NodeSeqMap = Map<Node, Sequence>;

/**
 * Maps phylogenetic tree nodes to specific symbol indices.
 */
export type NodeSymMap = Map<Node, SymIndex>;

/**
 * Maps phylogenetic tree nodes to their sequence lengths.
 */
export type SeqLenMap = Map<Node, SeqLen>;

/**
 * Function that maps symbols from an augmented alphabet to an observed alphabet.
 * Used for handling latent variables in evolutionary models.
 */
export type ObservedFunction = (sym: SymIndex) => SymIndex;

/**
 * Structure holding the relationship between observed and augmented alphabets.
 * The augmented alphabet may include latent variables (e.g., rate categories),
 * while the observed alphabet contains only directly observable symbols.
 */
export interface AlphabetMapping {
  observedAlph: Alphabet;
  augmentedAlph: Alphabet;
  observedSym: ObservedFunction;
}

/**
 * Looks up the index of a symbol in an alphabet.
 * 
 * @param alphabet The alphabet to search
 * @param sym The symbol to find
 * @returns The index of the symbol, or null if not found
 */
export function lookupSymIndex(alphabet: Alphabet, sym: AlphSym): SymIndex | null {
  const idx = alphabet.indexOf(sym);
  return idx === -1 ? null : idx;
}

/**
 * Validates that an alphabet forms a PREFIX CODE: no token is a proper prefix
 * of another token.  Under this condition the greedy left-to-right parse of a
 * character stream into tokens (see {@link tokenizePrefixCode}) is UNIQUE, so a
 * multi-character-token alphabet (e.g. the 61 codon triplets `"TTT"`, `"TTC"`,
 * …) can back a sequence-of-tokens model with no ambiguity in the character →
 * token decode.
 *
 * Single-character alphabets pass trivially (a 1-char token can only be a prefix
 * of a longer token, and if all tokens are length 1 none can be — the check is a
 * no-op for the DNA / protein / structural alphabets already in use).
 * Fixed-length codon alphabets pass trivially for the same reason (equal-length
 * distinct strings, none a prefix of another).  The check is what makes the
 * variable-length / mixed-length custom-alphabet case safe.
 *
 * Also rejects an empty-string token and duplicate tokens (a duplicate makes the
 * character → index map non-injective, which is a different but equally fatal
 * ambiguity).
 *
 * @param alphabet The alphabet whose tokens to check.
 * @throws Error naming the offending prefix/token pair if the prefix-code
 *   property is violated.
 */
export function validatePrefixCode(alphabet: Alphabet): void {
  const seen = new Set<AlphSym>();
  for (const tok of alphabet) {
    if (tok.length === 0) {
      throw new Error('validatePrefixCode: alphabet contains an empty-string token');
    }
    if (seen.has(tok)) {
      throw new Error(`validatePrefixCode: alphabet contains a duplicate token '${tok}'`);
    }
    seen.add(tok);
  }
  for (let i = 0; i < alphabet.length; i++) {
    for (let j = 0; j < alphabet.length; j++) {
      if (i === j) continue;
      const a = alphabet[i];
      const b = alphabet[j];
      // a is a PROPER prefix of b (a shorter than b, and b starts with a).
      if (a.length < b.length && b.startsWith(a)) {
        throw new Error(
          `validatePrefixCode: token '${a}' is a prefix of token '${b}' — ` +
          `the character→token parse would be ambiguous. An alphabet must be a ` +
          `prefix code (no token a prefix of another).`);
      }
    }
  }
}

/**
 * The canonical built-in alphabets, as raw {@link parseAlphabet} inputs.  DNA/RNA/protein are plain
 * character strings; a codon preset is a comma-separated token list (added with the codon models).
 */
export const ALPHABET_PRESETS: Record<string, string> = {
  dna: 'ACGT',
  rna: 'ACGU',
  // PAML amino-acid order — the order the bundled empirical matrices (WAG/JTT/…) use, so a protein
  // proposal Q lines up with the alphabet.
  protein: 'ARNDCQEGHILKMFPSTWYV',
};

/**
 * Parse a user-supplied alphabet string into an {@link Alphabet} (token list).  This is the SHARED
 * parser for the CLI and the EvolBrew UI, so a custom alphabet typed in the browser and one given on
 * the command line mean the same thing.
 *
 * Rule:
 *   - if the input contains an **unescaped comma**, it is a comma-separated list of **tokens** — a
 *     `\,` escapes a literal comma inside a token (for prefix-code / codon-style alphabets), and
 *     whitespace around each token is trimmed;
 *   - otherwise every **character** is its own single-character token (DNA / RNA / protein / …).
 *
 * The result is validated as a prefix code ({@link validatePrefixCode}), so multi-character token
 * alphabets are unambiguous to decode.
 *
 * @throws Error on an empty alphabet or a prefix-code violation.
 */
export function parseAlphabet(input: string): Alphabet {
  let hasUnescapedComma = false;
  for (let i = 0; i < input.length; i++) {
    if (input[i] === ',' && (i === 0 || input[i - 1] !== '\\')) { hasUnescapedComma = true; break; }
  }
  let tokens: string[];
  if (hasUnescapedComma) {
    // Split on UNESCAPED commas (keeping `\,` intact), then unescape `\,` → `,` and trim.
    const parts: string[] = [];
    let cur = '';
    for (let i = 0; i < input.length; i++) {
      if (input[i] === '\\' && input[i + 1] === ',') { cur += ','; i++; continue; }
      if (input[i] === ',') { parts.push(cur); cur = ''; continue; }
      cur += input[i];
    }
    parts.push(cur);
    tokens = parts.map((t) => t.trim()).filter((t) => t.length > 0);
  } else {
    tokens = Array.from(input);   // one code point per token (handles surrogate pairs)
  }
  if (tokens.length === 0) throw new Error('parseAlphabet: empty alphabet');
  validatePrefixCode(tokens);
  return tokens;
}

/**
 * Greedily parse a character stream into a sequence of alphabet TOKENS,
 * left-to-right.  At each position it consumes the (unique, by the prefix-code
 * property) matching token.  Because the alphabet is a prefix code, the greedy
 * choice is the only choice: no token is a prefix of another, so the shortest
 * matching token at a position is the only matching token that can lead to a
 * complete parse.
 *
 * @param text The raw character stream (e.g. a DNA string `"TTTAAAGGG"`).
 * @param alphabet A prefix-code alphabet (validate it with
 *   {@link validatePrefixCode} first; this function assumes the property and
 *   picks the FIRST matching token, which is unambiguous under it).
 * @returns The array of token strings (NOT indices).  Use
 *   {@link symbolsToSequence} to convert to indices if needed.
 * @throws Error if the stream cannot be fully decoded (an undecodable suffix —
 *   no alphabet token matches at some position, e.g. a trailing partial codon or
 *   an out-of-alphabet character).
 */
export function tokenizePrefixCode(text: string, alphabet: Alphabet): AlphSym[] {
  const tokens: AlphSym[] = [];
  let pos = 0;
  while (pos < text.length) {
    let matched: AlphSym | null = null;
    for (const tok of alphabet) {
      if (tok.length > 0 && text.startsWith(tok, pos)) {
        matched = tok;
        break;   // prefix code ⇒ the first match is the unique valid one
      }
    }
    if (matched === null) {
      const context = text.slice(pos, pos + 8);
      throw new Error(
        `tokenizePrefixCode: cannot decode character stream at position ${pos} ` +
        `('${context}${text.length - pos > 8 ? '…' : ''}') — no alphabet token ` +
        `matches. (A partial final token, e.g. a sequence length not a multiple ` +
        `of the codon width, or an out-of-alphabet character, will trigger this.)`);
    }
    tokens.push(matched);
    pos += matched.length;
  }
  return tokens;
}

/**
 * The common per-token width N of a FIXED-WIDTH alphabet: single-character
 * alphabets are the N=1 case, codons the N=3 case, and any custom equal-length
 * token set the N=k case.  This is the width the aligned-MSA per-column
 * tokenizer ({@link tokenizeFixedWidth}) uses: an aligned row is a whole number
 * of N-character columns.
 *
 * @throws Error on an empty alphabet, or if the tokens are NOT all the same
 *   length (the aligned-MSA tokenizer requires a uniform token width — a
 *   variable-length prefix-code alphabet must be decoded with the greedy
 *   {@link tokenizePrefixCode} on an UNaligned stream, not column-tokenized).
 */
export function alphabetTokenWidth(alphabet: Alphabet): Integer {
  if (alphabet.length === 0) throw new Error('alphabetTokenWidth: empty alphabet');
  const w = alphabet[0].length;
  for (const tok of alphabet) {
    if (tok.length !== w) {
      throw new Error(
        `alphabetTokenWidth: alphabet is not fixed-width — token '${alphabet[0]}' has length ${w} ` +
        `but token '${tok}' has length ${tok.length}. The aligned-MSA per-column tokenizer requires ` +
        `all tokens to be the same length N (single characters = N=1, codons = N=3).`);
    }
  }
  return w;
}

/**
 * Split an ALIGNED row into an array of per-column tokens of a FIXED width N —
 * the general (any-N) aligned-MSA column tokenizer.  Single-character alphabets
 * are the N=1 case, codons the N=3 case; the codon `tokenizeCodonRow` and the
 * warm-init `tokenizerFor` both delegate here so there is ONE column-tokenizer.
 *
 * Rules:
 *   - The row must be a whole number of N-character columns; a dangling partial
 *     final column throws (`/whole number/`) — no silent truncation.
 *   - A column that is ALL gap characters (e.g. `'---'`) is a GAP column; a
 *     column that is ALL non-gap is a residue token.  A column that MIXES gap
 *     and non-gap characters (e.g. `'A-A'`) is malformed and throws an error
 *     naming the row and column — a gap in one row of a token-column is a gap in
 *     the whole column, so a partial gap is a data error, not a residue.
 *   - The internal-node placeholder written by `historyToStockholm` is passed
 *     through: a width-N run of `'*'` (e.g. `'***'`) is one placeholder token; a
 *     lone/odd `'*'` is consumed singly (legacy single-char placeholder).  `'*'`
 *     is not a gap character, so a placeholder column never trips the mixed
 *     check.  (Downstream, `msa.ts` recognises any all-`'*'` token as the
 *     placeholder.)
 *
 * @param row The aligned row string (e.g. `'TTT---GGG'`, `'TTT***'`).
 * @param width The token width N (see {@link alphabetTokenWidth}).
 * @param opts.gapChars Gap-char set (default: the central {@link getGapChars}).
 * @param opts.rowLabel Optional row name, included in error messages.
 * @throws Error on a dangling partial column or a mixed gap/non-gap column.
 */
export function tokenizeFixedWidth(
  row: string,
  width: Integer,
  opts: { gapChars?: ReadonlySet<string>; rowLabel?: string } = {},
): string[] {
  if (!Number.isInteger(width) || width < 1) {
    throw new Error(`tokenizeFixedWidth: width must be a positive integer, got ${width}`);
  }
  const gapChars = opts.gapChars ?? getGapChars();
  const label = opts.rowLabel ? ` (row ${opts.rowLabel})` : '';
  const placeholder = '*'.repeat(width);
  const tokens: string[] = [];
  let i = 0;
  let col = 0;
  while (i < row.length) {
    // Internal-node placeholder: a width-N run of '*' is one placeholder column;
    // a lone/odd '*' is consumed one character at a time (legacy single-char
    // placeholder).  Never a gap or residue — passed straight through.
    if (row[i] === '*') {
      if (row.startsWith(placeholder, i)) { tokens.push(placeholder); i += width; }
      else { tokens.push('*'); i += 1; }
      col++;
      continue;
    }
    if (i + width > row.length) {
      throw new Error(
        `tokenizeFixedWidth${label}: row length ${row.length} is not a whole number of ` +
        `${width}-character columns (dangling '${row.slice(i)}' at column ${col}).`);
    }
    const tok = row.slice(i, i + width);
    // A column is all-gap or all-residue; a mix of gap and non-gap characters
    // within one token column is a data error (name the row + column).
    let nGap = 0;
    for (const ch of tok) if (gapChars.has(ch)) nGap++;
    if (nGap > 0 && nGap < width) {
      throw new Error(
        `tokenizeFixedWidth${label}: token column ${col} '${tok}' mixes gap and non-gap characters — ` +
        `a width-${width} column must be either all-gap (a gap column) or all-residue.`);
    }
    tokens.push(tok);
    i += width;
    col++;
  }
  return tokens;
}

/**
 * Case-insensitive index of a residue symbol in an alphabet.
 *
 * Tries the symbol as given, then its lower- and upper-case forms, so that
 * sequence readers accept conventionally-uppercase FASTA/Stockholm input
 * (e.g. BAliBASE) against the project's lowercase alphabets without the caller
 * having to case-fold first.  Returns -1 when the symbol is absent in any case
 * (matching `Array.indexOf`'s convention, unlike {@link lookupSymIndex}).
 */
export function indexOfResidue(alphabet: Alphabet, sym: AlphSym): SymIndex {
  let idx = alphabet.indexOf(sym);
  if (idx === -1) idx = alphabet.indexOf(sym.toLowerCase());
  if (idx === -1) idx = alphabet.indexOf(sym.toUpperCase());
  return idx;
}

/**
 * Converts an array of symbol strings to a sequence of indices.
 * 
 * @param alphabet The alphabet defining the symbol-to-index mapping
 * @param syms Array of symbol strings to convert
 * @returns Array of symbol indices, or null if any symbol is not found in the alphabet
 */
export function symbolsToSequence(alphabet: Alphabet, syms: AlphSym[]): Sequence | null {
  const seq: Sequence = [];
  for (const sym of syms) {
    const idx = lookupSymIndex(alphabet, sym);
    if (idx === null) return null;
    seq.push(idx);
  }
  return seq;
}

/**
 * Creates a simple AlphabetMapping where observed and augmented alphabets are identical.
 * 
 * This is useful for basic cases where no latent variables are needed.
 * 
 * @param alphabet The alphabet to use for both observed and augmented
 * @returns An AlphabetMapping with identity mapping
 */
export function createDummyAlphabetMapping(alphabet: Alphabet): AlphabetMapping {
  return {
    observedAlph: alphabet,
    augmentedAlph: alphabet,
    observedSym: (sym: SymIndex) => sym, // Identity function
  };
}

/**
 * Maps observed symbols to their corresponding augmented symbols.
 */
export type AugmentedSymMap = Map<SymIndex, SymIndex[]>;

/**
 * Inverts an observed symbol function to create a mapping from observed to augmented symbols.
 * 
 * This is useful for likelihood calculations where we need to sum over all possible
 * augmented symbols that could have generated an observed symbol.
 * 
 * @param observedSym The function mapping augmented to observed symbols
 * @param augmentedAlphSize The size of the augmented alphabet
 * @returns A map from observed symbols to arrays of possible augmented symbols
 */
export function invertObservedSym(observedSym: ObservedFunction, augmentedAlphSize: Integer): AugmentedSymMap {
  const invertedMap: AugmentedSymMap = new Map();
  for (let j = 0; j < augmentedAlphSize; j++) {
    const i = observedSym(j);
    if (!invertedMap.has(i)) {
      invertedMap.set(i, []);
    }
    invertedMap.get(i)!.push(j);
  }
  return invertedMap;
}

/**
 * Implements an AlphabetMapping with latent rate categories.
 * 
 * This class creates an augmented alphabet where each observed symbol
 * is replicated across multiple latent states (e.g., different rate categories
 * in phylogenetic models). The augmented alphabet has size |observed| × latentStates.
 */
export class LatentAlphabetMapping implements AlphabetMapping {
  observedAlph: Alphabet;
  augmentedAlph: Alphabet;
  observedSym: ObservedFunction;

  /**
   * Creates a new LatentAlphabetMapping.
   * 
   * @param alphabet The base observed alphabet
   * @param latentStates The number of latent states per observed symbol
   */
  constructor(alphabet: Alphabet, latentStates: Integer) {
    this.observedAlph = alphabet;
    this.augmentedAlph = this.generateAugmentedAlphabet(alphabet, latentStates);
    this.observedSym = (sym: SymIndex) => (sym % alphabet.length);
  }

  /**
   * Generates an augmented alphabet with latent state labels.
   * 
   * For each observed symbol, creates latentStates copies with numeric suffixes.
   * 
   * @param alphabet The base alphabet
   * @param latentStates Number of latent states per symbol
   * @returns The augmented alphabet
   */
  private generateAugmentedAlphabet(alphabet: Alphabet, latentStates: Integer): Alphabet {
    const augmentedAlph: Alphabet = [];
    for (let i = 0; i < latentStates; i++) {
      for (const sym of alphabet) {
        augmentedAlph.push(`${sym}${i+1}`);
      }
    }
    return augmentedAlph;
  }
}
