/**
 * IUPAC degenerate-character support + tolerant input decoding.
 *
 * Real-world sequence files (BAliBASE, GenBank, ...) carry lowercase insert
 * regions and IUPAC ambiguity codes (R/Y/N in DNA, B/Z/X in protein).  The
 * EvolMoves likelihood treats a tip residue as a *set* of base states it might
 * be — a multi-one-hot leaf observation — and the Felsenstein pruning machinery
 * already lights up all augmented states consistent with an observed symbol
 * (felsenstein.ts `computeFelsensteinMatrix`, `logHistoryRootPSWM`).  This
 * module supplies, for a given base alphabet:
 *
 *   - an **extended observed alphabet** = base symbols ++ the applicable IUPAC
 *     degenerate symbols ++ a full-wildcard symbol.  Parsing uses this so
 *     degenerate codes get valid indices (>= baseSize) instead of -Infinity;
 *   - the **expansion** map (degenerate/wildcard index -> base symbol indices)
 *     that the leaf encoders consult to build the multi-one-hot.
 *
 * Degenerate indices are pure observation labels: they appear only at tips, are
 * never internal/ancestral states, and never index the rate matrix.
 */

import { Alphabet, SymIndex, indexOfResidue } from './sequence';
import { DEFAULT_GAP_CHARS, isGapChar } from './gap-config';

export type InputTolerance = 'strict' | 'lenient';

/**
 * Characters treated as alignment gaps.  Re-exported from the central
 * {@link DEFAULT_GAP_CHARS} (gap-config.ts) — the ONE source of truth — for
 * back-compatibility with existing importers.  The actual gap TEST in
 * {@link decodeResidue} routes through the central {@link isGapChar} so a
 * reconfigured gap set (via `setGapChars`) takes effect here too.
 */
export const GAP_CHARS: ReadonlySet<string> = DEFAULT_GAP_CHARS;

/** IUPAC nucleotide ambiguity codes -> constituent bases (uppercase). */
export const IUPAC_DNA: Record<string, string[]> = {
  R: ['A', 'G'], Y: ['C', 'T'], S: ['G', 'C'], W: ['A', 'T'],
  K: ['G', 'T'], M: ['A', 'C'],
  B: ['C', 'G', 'T'], D: ['A', 'G', 'T'], H: ['A', 'C', 'T'], V: ['A', 'C', 'G'],
  N: ['A', 'C', 'G', 'T'],
  U: ['T'],                 // RNA uracil -> thymine
};

/**
 * Protein ambiguity / non-standard codes -> constituent standard residues.
 *  - B (Asx) = {D,N}, Z (Glx) = {E,Q}, J (Xle) = {I,L}: genuine ambiguity.
 *  - U (selenocysteine) -> {C}, O (pyrrolysine) -> {K}: nearest-standard
 *    convention (these are specific non-standard residues, not ambiguity codes).
 *  - X: any of the 20 standard residues (filled in at build time).
 */
export const IUPAC_PROTEIN: Record<string, string[]> = {
  B: ['D', 'N'], Z: ['E', 'Q'], J: ['I', 'L'],
  U: ['C'], O: ['K'],
  // X handled specially (all 20) in degenerateCodesFor.
};

const STANDARD_AA = 'ACDEFGHIKLMNPQRSTVWY'.split('');
const STANDARD_DNA = ['A', 'C', 'G', 'T'];

export type AlphabetKind = 'dna' | 'protein' | 'other';

/** Classify a base alphabet (case-insensitive) as DNA, protein, or other. */
export function detectAlphabetKind(baseAlph: Alphabet): AlphabetKind {
  const up = baseAlph.map((s) => s.toUpperCase());
  const set = new Set(up);
  if (up.length === 4 && STANDARD_DNA.every((b) => set.has(b))) return 'dna';
  if (up.length === 20 && STANDARD_AA.every((a) => set.has(a))) return 'protein';
  return 'other';
}

/**
 * The IUPAC degenerate codes applicable to a base alphabet, each as
 * (uppercase symbol, list of base symbol indices it expands to).  Only codes
 * whose every constituent base resolves in `baseAlph` are included.  The
 * full-wildcard code (N for DNA, X for protein, '?' otherwise) is always last.
 */
export function degenerateCodesFor(baseAlph: Alphabet): { sym: string; baseIdx: SymIndex[] }[] {
  const kind = detectAlphabetKind(baseAlph);
  const allBaseIdx = baseAlph.map((_, i) => i);
  const out: { sym: string; baseIdx: SymIndex[] }[] = [];
  const seen = new Set<string>();
  const add = (sym: string, baseChars: string[]) => {
    if (seen.has(sym)) return;
    const idx = baseChars.map((c) => indexOfResidue(baseAlph, c));
    if (idx.some((i) => i < 0)) return;            // skip codes the base can't express
    seen.add(sym);
    out.push({ sym, baseIdx: idx });
  };
  const table = kind === 'dna' ? IUPAC_DNA : kind === 'protein' ? IUPAC_PROTEIN : {};
  for (const [sym, bases] of Object.entries(table)) add(sym, bases);
  // Full wildcard symbol -> every base state.
  const wildcardSym = kind === 'dna' ? 'N' : kind === 'protein' ? 'X' : '?';
  if (seen.has(wildcardSym)) {
    // 'N' already added for DNA (all four) — reuse it as the wildcard.
  } else {
    out.push({ sym: wildcardSym, baseIdx: allBaseIdx });
  }
  return out;
}

export interface ExtendedAlphabet {
  /** base symbols ++ degenerate symbols ++ wildcard (no duplicates). */
  alphabet: Alphabet;
  /** number of leading base symbols (degenerate indices are >= this). */
  baseSize: number;
  /** extended index -> base symbol indices (identity for base; sets for the rest). */
  expansion: Map<SymIndex, SymIndex[]>;
  /** index of the full-wildcard symbol (all base states). */
  wildcardIndex: SymIndex;
  kind: AlphabetKind;
}

/**
 * Build the extended observed alphabet for a base alphabet.  Deterministic:
 * the same `baseAlph` always yields the same symbol order and indices, so
 * parsing (which stores indices) and the Felsenstein leaf encoders (which look
 * them up) agree without sharing an object.
 */
export function extendedObservedAlphabet(baseAlph: Alphabet): ExtendedAlphabet {
  // IUPAC degeneracy is a single-CHARACTER concept (a nucleotide/residue letter
  // standing for a set of bases).  A multi-char-token alphabet (F2.3 codons) has
  // no IUPAC degenerate codes, so the extension is DEGENERACY-FREE: the base
  // tokens plus one synthetic all-base wildcard.  This keeps the CORE Felsenstein
  // path (`buildObservationMap`) working for codons — the degenerate augmentation
  // is simply empty — while not fabricating single-char degeneracy tokens that
  // would collide with codon strings.  (The CLI single-char INPUT pipeline
  // guards multi-char alphabets separately, where a per-character decode is
  // genuinely required.)
  if (baseAlph.some(tok => tok.length !== 1)) {
    const alphabet: Alphabet = [...baseAlph];
    const expansion = new Map<SymIndex, SymIndex[]>();
    baseAlph.forEach((_, i) => expansion.set(i, [i]));
    const wildcardIndex = alphabet.length;
    alphabet.push('?');   // synthetic full-wildcard token (never collides — no codon is '?')
    expansion.set(wildcardIndex, baseAlph.map((_, i) => i));
    return { alphabet, baseSize: baseAlph.length, expansion, wildcardIndex, kind: 'other' };
  }
  const codes = degenerateCodesFor(baseAlph);
  const alphabet: Alphabet = [...baseAlph];
  const expansion = new Map<SymIndex, SymIndex[]>();
  baseAlph.forEach((_, i) => expansion.set(i, [i]));
  let wildcardIndex = -1;
  const kind = detectAlphabetKind(baseAlph);
  const wildcardSym = kind === 'dna' ? 'N' : kind === 'protein' ? 'X' : '?';
  for (const { sym, baseIdx } of codes) {
    const idx = alphabet.length;
    alphabet.push(sym);
    expansion.set(idx, baseIdx);
    if (sym === wildcardSym) wildcardIndex = idx;
  }
  if (wildcardIndex < 0) {
    // Defensive: ensure a wildcard always exists.
    wildcardIndex = alphabet.length;
    alphabet.push(wildcardSym);
    expansion.set(wildcardIndex, baseAlph.map((_, i) => i));
  }
  return { alphabet, baseSize: baseAlph.length, expansion, wildcardIndex, kind };
}

/**
 * Decode a single input character to a symbol index against an extended
 * alphabet.  Gap characters ('-', '.', '~') return -1.  Unknown characters
 * throw in `strict` mode, or map to the full wildcard in `lenient` mode.
 * Case-insensitive (BAliBASE lowercase inserts).
 *
 * F1.7 BEAST fast mode: when `gapsAsMissing` is true a gap character decodes to
 * the full-wildcard index (all-ones observation = missing data) instead of -1
 * (absence).  This makes every leaf present in every column, so the alignment is
 * gap-free/rectangular and the Felsenstein peel spans the whole tree at every
 * column (BEAST/RevBayes gap-as-missing semantics).  This is STRICTLY mode-gated
 * at ingest so gaps never enter the statistical-alignment path as wildcards.
 */
export function decodeResidue(c: string, ext: ExtendedAlphabet, mode: InputTolerance, gapsAsMissing = false): SymIndex {
  if (isGapChar(c)) return gapsAsMissing ? ext.wildcardIndex : -1;
  const idx = indexOfResidue(ext.alphabet, c);
  if (idx >= 0) return idx;
  if (mode === 'strict') {
    throw new Error(`Unknown residue '${c}' not in alphabet '${ext.alphabet.join('')}' ` +
      `(run without --strict-input to decode unknown characters as wildcards)`);
  }
  return ext.wildcardIndex;
}
