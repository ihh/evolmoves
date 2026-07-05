import { Alphabet, lookupSymIndex, indexOfResidue, symbolsToSequence, LatentAlphabetMapping, invertObservedSym, parseAlphabet, ALPHABET_PRESETS } from '../sequence';

describe('indexOfResidue (case-insensitive)', () => {
  const alphabet: Alphabet = ['a', 'c', 'g', 't'];   // lowercase, as the project uses

  test('matches residues regardless of case', () => {
    expect(indexOfResidue(alphabet, 'a')).toBe(0);
    expect(indexOfResidue(alphabet, 'A')).toBe(0);   // uppercase input folds to the alphabet
    expect(indexOfResidue(alphabet, 't')).toBe(3);
    expect(indexOfResidue(alphabet, 'T')).toBe(3);
  });

  test('returns -1 for symbols absent in any case', () => {
    expect(indexOfResidue(alphabet, 'x')).toBe(-1);
    expect(indexOfResidue(alphabet, 'N')).toBe(-1);
  });
});

describe('lookupSymIndex', () => {
  const alphabet: Alphabet = ['A', 'C', 'G', 'T'];

  test('returns correct index for present symbol', async () => {
    expect(lookupSymIndex(alphabet, 'A')).toBe(0);
    expect(lookupSymIndex(alphabet, 'C')).toBe(1);
    expect(lookupSymIndex(alphabet, 'G')).toBe(2);
    expect(lookupSymIndex(alphabet, 'T')).toBe(3);
  });

  test('returns null for absent symbol', async () => {
    expect(lookupSymIndex(alphabet, 'X')).toBeNull();
    expect(lookupSymIndex(alphabet, '')).toBeNull();
  });
});

describe('symbolsToSequence', () => {
  const alphabet: Alphabet = ['A', 'C', 'G', 'T'];

  test('converts valid symbol array to sequence', async () => {
    expect(symbolsToSequence(alphabet, ['A', 'C', 'T'])).toEqual([0, 1, 3]);
    expect(symbolsToSequence(alphabet, ['G', 'G', 'A'])).toEqual([2, 2, 0]);
  });

  test('returns null if any symbol is not in alphabet', async () => {
    expect(symbolsToSequence(alphabet, ['A', 'X', 'T'])).toBeNull();
    expect(symbolsToSequence(alphabet, ['Z'])).toBeNull();
  });

  test('returns empty array for empty input', async () => {
    expect(symbolsToSequence(alphabet, [])).toEqual([]);
  });
});

describe('LatentAlphabetMapping', () => {
  test('creates an augmented alphabet and map', async () => {
    const alph: Alphabet = ['A', 'C', 'G', 'T'];
    const alphabetMapping = new LatentAlphabetMapping(alph, 2);
    expect(alphabetMapping.observedAlph).toEqual(['A', 'C', 'G', 'T']);
    expect(alphabetMapping.augmentedAlph).toEqual(['A1', 'C1', 'G1', 'T1', 'A2', 'C2', 'G2', 'T2']);
    expect(alphabetMapping.observedSym(0)).toBe(0); // A1
    expect(alphabetMapping.observedSym(1)).toBe(1); // C1
    expect(alphabetMapping.observedSym(2)).toBe(2); // G1
    expect(alphabetMapping.observedSym(3)).toBe(3); // T1
    expect(alphabetMapping.observedSym(4)).toBe(0); // A2
    expect(alphabetMapping.observedSym(5)).toBe(1); // C2
    expect(alphabetMapping.observedSym(6)).toBe(2); // G2
    expect(alphabetMapping.observedSym(7)).toBe(3); // T2
  });
});

describe('invertObservedSym', () => {
  it('should correctly invert the observedSym function', async () => {
    const observedSym = (sym: number) => sym % 3; // Example observedSym function
    const augmentedAlphSize = 9; // Example augmented alphabet size
    const result = invertObservedSym(observedSym, augmentedAlphSize);

    const expected = new Map<number, number[]>([
      [0, [0, 3, 6]],
      [1, [1, 4, 7]],
      [2, [2, 5, 8]],
    ]);

    expect(result).toEqual(expected);
  });
});


describe('parseAlphabet (shared CLI + UI alphabet parser)', () => {
  test('a plain character string is one token per character', () => {
    expect(parseAlphabet('ACGT')).toEqual(['A', 'C', 'G', 'T']);
    expect(parseAlphabet('ACGU')).toEqual(['A', 'C', 'G', 'U']);
    expect(parseAlphabet('ACDEFGHIKLMNPQRSTVWY')).toHaveLength(20);
  });

  test('an unescaped comma switches to a comma-separated TOKEN list', () => {
    expect(parseAlphabet('TTT,TTC,TTA')).toEqual(['TTT', 'TTC', 'TTA']);
    // whitespace around tokens is trimmed
    expect(parseAlphabet('AAA, AAC , AAG')).toEqual(['AAA', 'AAC', 'AAG']);
  });

  test('\\, escapes a literal comma inside a token', () => {
    expect(parseAlphabet('a\\,b,c')).toEqual(['a,b', 'c']);
  });

  test('the built-in presets parse to the expected sizes', () => {
    expect(parseAlphabet(ALPHABET_PRESETS.dna)).toEqual(['A', 'C', 'G', 'T']);
    expect(parseAlphabet(ALPHABET_PRESETS.rna)).toEqual(['A', 'C', 'G', 'U']);
    expect(parseAlphabet(ALPHABET_PRESETS.protein)).toHaveLength(20);
  });

  test('rejects an empty alphabet', () => {
    expect(() => parseAlphabet('')).toThrow(/empty/i);
    expect(() => parseAlphabet('  ,  ')).toThrow(/empty/i);   // all-blank token list
  });

  test('rejects a non-prefix-code token alphabet', () => {
    // "A" is a proper prefix of "AB" — ambiguous decode
    expect(() => parseAlphabet('A,AB')).toThrow(/prefix/i);
  });

  test('a fixed-length token alphabet (codons) is a valid prefix code', () => {
    expect(() => parseAlphabet('TTT,TTC,TTA,TTG')).not.toThrow();
  });
});
