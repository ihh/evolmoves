/**
 * Task #36 — generalise MSA tokenization + centralise gap configuration.
 *
 * Gates:
 *  (1) BYTE-IDENTITY: the generic fixed-width tokenizer reproduces the old
 *      hardcoded codon tokenizer (width-3), and the single-char (width-1) path is
 *      unchanged (the default `Array.from` splitter, tokenizeRow === undefined).
 *  (2) EDGE CASES: a mixed gap/non-gap token column throws naming row+column; an
 *      all-gap column is a gap; a ragged final column throws (/whole number/); a
 *      custom central gap char is honoured everywhere.
 *  (3) The central gap-config is the ONE source of truth (setGapChars/reset).
 */

import { tokenizeFixedWidth, alphabetTokenWidth, parseAlphabet, ALPHABET_PRESETS } from '../sequence';
import {
  DEFAULT_GAP_CHARS, getGapChars, setGapChars, resetGapChars, isGapChar, isGapToken,
} from '../gap-config';
import { tokenizeCodonRow, codonAlphabet } from '../substmodels/codon';
import { tolerantInput } from '../evolbrew/build-run';
import { tokenizerFor } from '../io/warm-init-input';
import { decodeResidue, extendedObservedAlphabet, GAP_CHARS } from '../iupac';

/** The PRE-REFACTOR codon tokenizer, inlined here as the byte-identity oracle. */
function oldTokenizeCodonRow(row: string): string[] {
  const tokens: string[] = [];
  let i = 0;
  while (i < row.length) {
    if (row[i] === '*') {
      if (row.startsWith('***', i)) { tokens.push('***'); i += 3; continue; }
      tokens.push('*'); i += 1; continue;
    }
    if (i + 3 > row.length) throw new Error('dangling');
    tokens.push(row.slice(i, i + 3));
    i += 3;
  }
  return tokens;
}

afterEach(() => resetGapChars());

describe('central gap-config (gap-config.ts)', () => {
  test('default set is the historical {-, ., ~}, and GAP_CHARS re-exports it', () => {
    expect([...DEFAULT_GAP_CHARS].sort()).toEqual(['-', '.', '~']);
    expect(GAP_CHARS).toBe(DEFAULT_GAP_CHARS);   // iupac re-exports the central default
    for (const g of ['-', '.', '~']) expect(isGapChar(g)).toBe(true);
    expect(isGapChar('A')).toBe(false);
  });

  test('isGapToken: all-gap true, mixed/residue false, empty false', () => {
    expect(isGapToken('---')).toBe(true);
    expect(isGapToken('-')).toBe(true);
    expect(isGapToken('A-A')).toBe(false);
    expect(isGapToken('TTT')).toBe(false);
    expect(isGapToken('')).toBe(false);
  });

  test('setGapChars reconfigures every consumer; reset restores; empty rejected', () => {
    setGapChars(['#']);
    expect(isGapChar('#')).toBe(true);
    expect(isGapChar('-')).toBe(false);          // '-' is no longer a gap
    expect(isGapToken('###')).toBe(true);
    expect(getGapChars().has('#')).toBe(true);
    // decodeResidue honours the reconfigured set…
    const ext = extendedObservedAlphabet(['A', 'C', 'G', 'T']);
    expect(decodeResidue('#', ext, 'lenient')).toBe(-1);       // custom gap → -1
    resetGapChars();
    expect(isGapChar('-')).toBe(true);
    expect(isGapChar('#')).toBe(false);
    expect(() => setGapChars([])).toThrow(/non-empty/);
  });
});

describe('alphabetTokenWidth', () => {
  test('single-char = 1, codon = 3, throws on ragged widths', () => {
    expect(alphabetTokenWidth(['A', 'C', 'G', 'T'])).toBe(1);
    expect(alphabetTokenWidth(codonAlphabet())).toBe(3);
    expect(() => alphabetTokenWidth(['A', 'GG'])).toThrow(/not fixed-width/);
    expect(() => alphabetTokenWidth([])).toThrow(/empty/);
  });
});

describe('tokenizeFixedWidth — byte-identity with the old codon tokenizer', () => {
  const rows = ['TTT---GGG', 'TTTGGGAAACCC', '', 'TTT***', 'TTT*', 'GGG---', '******'];
  test('width-3 matches the pre-refactor tokenizeCodonRow oracle', () => {
    for (const r of rows) {
      expect(tokenizeFixedWidth(r, 3)).toEqual(oldTokenizeCodonRow(r));
      expect(tokenizeCodonRow(r)).toEqual(oldTokenizeCodonRow(r));   // public API delegates
    }
  });
  test("placeholder pass-through ('***' one token, lone '*' singly)", () => {
    expect(tokenizeFixedWidth('TTT***', 3)).toEqual(['TTT', '***']);
    expect(tokenizeFixedWidth('TTT*', 3)).toEqual(['TTT', '*']);
  });
  test('generalises to any width N (not hardcoded 3)', () => {
    expect(tokenizeFixedWidth('AACCGGTT', 2)).toEqual(['AA', 'CC', 'GG', 'TT']);
    expect(tokenizeFixedWidth('AAAABBBB', 4)).toEqual(['AAAA', 'BBBB']);
    expect(tokenizeFixedWidth('AB--CD', 2)).toEqual(['AB', '--', 'CD']);
  });
});

describe('tokenizeFixedWidth — edge cases (task #36 requirements)', () => {
  test('mixed gap/non-gap column throws naming the row + column', () => {
    expect(() => tokenizeFixedWidth('TTTA-AGGG', 3, { rowLabel: 'seqX' }))
      .toThrow(/row seqX.*column 1.*'A-A'.*mixes gap and non-gap/);
    expect(() => tokenizeFixedWidth('-A', 2)).toThrow(/mixes gap and non-gap/);
    expect(() => tokenizeFixedWidth('A-', 2)).toThrow(/mixes gap and non-gap/);
  });
  test('all-gap column is a gap token (not an error)', () => {
    expect(tokenizeFixedWidth('---', 3)).toEqual(['---']);
    expect(tokenizeFixedWidth('...', 3)).toEqual(['...']);   // '.' is a gap char
    expect(tokenizeFixedWidth('~~~', 3)).toEqual(['~~~']);
  });
  test('ragged final column throws (/whole number/) — codon width regression', () => {
    expect(() => tokenizeFixedWidth('TTTGG', 3)).toThrow(/whole number/i);
    expect(() => tokenizeCodonRow('TTTGG')).toThrow(/whole number/i);
    expect(() => tokenizeFixedWidth('ABC', 2)).toThrow(/whole number/i);
  });
  test('a custom central gap char flows into the mixed/all-gap classification', () => {
    setGapChars(['#']);
    expect(tokenizeFixedWidth('###', 3)).toEqual(['###']);         // custom gap column
    expect(() => tokenizeFixedWidth('A#A', 3)).toThrow(/mixes gap and non-gap/);
    // '-' is no longer a gap under the custom set, so '-' chars are plain residues
    // and '---' is now an all-residue token (no throw, no gap classification).
    expect(tokenizeFixedWidth('---', 3)).toEqual(['---']);
    expect(isGapToken('---')).toBe(false);
  });
  test('invalid width rejected', () => {
    expect(() => tokenizeFixedWidth('AAA', 0)).toThrow(/positive integer/);
    expect(() => tokenizeFixedWidth('AAA', 1.5)).toThrow(/positive integer/);
  });
});

describe('ingest byte-identity through the generic path', () => {
  test('single-char (DNA) alphabet keeps the default one-char splitter (tokenizeRow undefined)', () => {
    const dna = parseAlphabet(ALPHABET_PRESETS.dna);
    const { tokenizeRow } = tolerantInput(dna, false);
    expect(tokenizeRow).toBeUndefined();                 // width-1 → default Array.from path
    expect(tokenizerFor(dna)).toBeUndefined();           // warm-init: same
  });

  test('codon alphabet decodes a whole-token row identically (TTT→0, GGG→60)', () => {
    const codons = codonAlphabet();
    const { decodeChar, tokenizeRow } = tolerantInput(codons, false);
    expect(tokenizeRow).toBeDefined();
    const toks = tokenizeRow!('TTT---GGG');
    expect(toks).toEqual(['TTT', '---', 'GGG']);
    expect(decodeChar('TTT')).toBe(0);                   // first sense codon
    expect(decodeChar('---')).toBe(-1);                  // gap column → -1
    expect(decodeChar('GGG')).toBe(codons.length - 1);   // last sense codon (index 60)
  });

  test('warm-init tokenizerFor generalises beyond codons (width-2)', () => {
    const alph2 = parseAlphabet('AA,CC,GG,TT');
    const tk = tokenizerFor(alph2);
    expect(tk).toBeDefined();
    expect(tk!('AACCGG')).toEqual(['AA', 'CC', 'GG']);
    expect(() => tk!('AA-CGG')).toThrow(/mixes gap and non-gap/);   // '-C' mixed column
  });
});
