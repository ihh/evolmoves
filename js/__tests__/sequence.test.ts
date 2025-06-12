import { Alphabet, AlphSym, SymIndex, Sequence, lookupSymIndex, symbolsToSequence } from '../sequence';

describe('lookupSymIndex', () => {
  const alphabet: Alphabet = ['A', 'C', 'G', 'T'];

  test('returns correct index for present symbol', () => {
    expect(lookupSymIndex(alphabet, 'A')).toBe(0);
    expect(lookupSymIndex(alphabet, 'C')).toBe(1);
    expect(lookupSymIndex(alphabet, 'G')).toBe(2);
    expect(lookupSymIndex(alphabet, 'T')).toBe(3);
  });

  test('returns null for absent symbol', () => {
    expect(lookupSymIndex(alphabet, 'X')).toBeNull();
    expect(lookupSymIndex(alphabet, '')).toBeNull();
  });
});

describe('symbolsToSequence', () => {
  const alphabet: Alphabet = ['A', 'C', 'G', 'T'];

  test('converts valid symbol array to sequence', () => {
    expect(symbolsToSequence(alphabet, ['A', 'C', 'T'])).toEqual([0, 1, 3]);
    expect(symbolsToSequence(alphabet, ['G', 'G', 'A'])).toEqual([2, 2, 0]);
  });

  test('returns null if any symbol is not in alphabet', () => {
    expect(symbolsToSequence(alphabet, ['A', 'X', 'T'])).toBeNull();
    expect(symbolsToSequence(alphabet, ['Z'])).toBeNull();
  });

  test('returns empty array for empty input', () => {
    expect(symbolsToSequence(alphabet, [])).toEqual([]);
  });
});
