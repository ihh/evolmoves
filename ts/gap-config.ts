/**
 * Central alignment-gap-character configuration — the ONE source of truth for
 * "which characters count as an alignment gap" across the whole input pipeline
 * (Stockholm / FASTA ingest, codon tokenization, the warm-init BioNJ reducer,
 * the tolerant IUPAC decoder).
 *
 * The hyphen `'-'` is the DEFAULT gap character, but it is NOT hardcoded at each
 * call site: every gap test routes through {@link isGapChar} / {@link isGapToken}
 * (or the {@link getGapChars} set), so an alternative gap convention can be set
 * once via {@link setGapChars} and takes effect everywhere.  The historical
 * default set is `{'-', '.', '~'}` (hyphen, dot, tilde — all three previously
 * treated as gaps by the parsers) and is preserved by {@link DEFAULT_GAP_CHARS}.
 *
 * This module has no dependencies (a leaf of the import graph) so any layer can
 * consume it without a cycle.
 */

/**
 * The default alignment-gap characters: hyphen, dot and tilde.  This is the set
 * every parser treated as gaps before gap configuration was centralised; it is
 * the initial value of the central set and the fallback for callers that do not
 * pass an explicit gap-char set.  Frozen (read-only) so it cannot be mutated in
 * place — reconfigure via {@link setGapChars} instead.
 */
export const DEFAULT_GAP_CHARS: ReadonlySet<string> = new Set(['-', '.', '~']);

/** The current central gap-char set (defaults to {@link DEFAULT_GAP_CHARS}). */
let currentGapChars: ReadonlySet<string> = DEFAULT_GAP_CHARS;

/**
 * The characters currently treated as alignment gaps.  Consumers that want to
 * honour the central configuration read this (or, preferably, call
 * {@link isGapChar} / {@link isGapToken}).
 */
export function getGapChars(): ReadonlySet<string> {
  return currentGapChars;
}

/**
 * Override the central gap-char set.  A copy is taken, so the caller's iterable
 * is not retained.  An empty set is rejected (an alignment with no gap character
 * cannot represent indels).  Use {@link resetGapChars} to restore the default.
 */
export function setGapChars(chars: Iterable<string>): void {
  const set = new Set(chars);
  if (set.size === 0) throw new Error('setGapChars: the gap-char set must be non-empty');
  currentGapChars = set;
}

/** Restore the central gap-char set to {@link DEFAULT_GAP_CHARS}. */
export function resetGapChars(): void {
  currentGapChars = DEFAULT_GAP_CHARS;
}

/**
 * True iff `c` is a gap character.  Defaults to the central set
 * ({@link getGapChars}); pass an explicit `gapChars` to test against a specific
 * convention without touching the central configuration.
 */
export function isGapChar(c: string, gapChars: ReadonlySet<string> = currentGapChars): boolean {
  return gapChars.has(c);
}

/**
 * True iff a whole per-column TOKEN is a gap column — i.e. it is non-empty and
 * EVERY character is a gap character (`'-'`, or a codon gap `'---'`, …).  A token
 * that mixes gap and non-gap characters is neither a gap nor a residue column and
 * is rejected upstream by the fixed-width tokenizer (see
 * `sequence.ts:tokenizeFixedWidth`), so this only ever returns true for an
 * all-gap token.  Defaults to the central set; pass `gapChars` to override.
 */
export function isGapToken(tok: string, gapChars: ReadonlySet<string> = currentGapChars): boolean {
  if (tok.length === 0) return false;
  for (const ch of tok) if (!gapChars.has(ch)) return false;
  return true;
}
