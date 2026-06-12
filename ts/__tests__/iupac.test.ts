import {
  extendedObservedAlphabet, decodeResidue, detectAlphabetKind, degenerateCodesFor,
  GAP_CHARS,
} from '../iupac';
import { indexOfResidue } from '../sequence';

const DNA = ['A', 'C', 'G', 'T'];
const AA = ['A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I', 'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V'];

describe('detectAlphabetKind', () => {
  test('classifies DNA / protein / other', () => {
    expect(detectAlphabetKind(DNA)).toBe('dna');
    expect(detectAlphabetKind('acgt'.split(''))).toBe('dna');       // case-insensitive
    expect(detectAlphabetKind(AA)).toBe('protein');
    expect(detectAlphabetKind('arndcqeghilkmfpstwyv'.split(''))).toBe('protein');
    expect(detectAlphabetKind(['X', 'Y', 'Z'])).toBe('other');
  });
});

describe('extendedObservedAlphabet (DNA)', () => {
  const ext = extendedObservedAlphabet(DNA);
  test('keeps base symbols first, identity expansion', () => {
    expect(ext.baseSize).toBe(4);
    expect(ext.kind).toBe('dna');
    expect(ext.alphabet.slice(0, 4)).toEqual(DNA);
    for (let i = 0; i < 4; i++) expect(ext.expansion.get(i)).toEqual([i]);
  });
  test('IUPAC codes expand to the right base sets', () => {
    const idxOf = (s: string) => ext.alphabet.indexOf(s);
    expect(ext.expansion.get(idxOf('R'))).toEqual([0, 2]);          // A,G
    expect(ext.expansion.get(idxOf('Y'))).toEqual([1, 3]);          // C,T
    expect(ext.expansion.get(idxOf('N'))!.slice().sort()).toEqual([0, 1, 2, 3]);
    expect(ext.expansion.get(idxOf('U'))).toEqual([3]);            // U -> T
  });
  test('wildcard is N and covers all bases', () => {
    expect(ext.alphabet[ext.wildcardIndex]).toBe('N');
    expect(ext.expansion.get(ext.wildcardIndex)!.slice().sort()).toEqual([0, 1, 2, 3]);
  });
});

describe('extendedObservedAlphabet (protein)', () => {
  const ext = extendedObservedAlphabet(AA);
  const idxOf = (s: string) => ext.alphabet.indexOf(s);
  test('B/Z/J ambiguity + X wildcard', () => {
    expect(ext.expansion.get(idxOf('B'))).toEqual([indexOfResidue(AA, 'D'), indexOfResidue(AA, 'N')]);
    expect(ext.expansion.get(idxOf('Z'))).toEqual([indexOfResidue(AA, 'E'), indexOfResidue(AA, 'Q')]);
    expect(ext.expansion.get(idxOf('J'))).toEqual([indexOfResidue(AA, 'I'), indexOfResidue(AA, 'L')]);
    expect(ext.alphabet[ext.wildcardIndex]).toBe('X');
    expect(ext.expansion.get(ext.wildcardIndex)!.length).toBe(20);
  });
  test('U->C and O->K nearest-standard', () => {
    expect(ext.expansion.get(idxOf('U'))).toEqual([indexOfResidue(AA, 'C')]);
    expect(ext.expansion.get(idxOf('O'))).toEqual([indexOfResidue(AA, 'K')]);
  });
});

describe('decodeResidue', () => {
  const ext = extendedObservedAlphabet(DNA);
  test('gaps -> -1', () => {
    for (const g of GAP_CHARS) expect(decodeResidue(g, ext, 'lenient')).toBe(-1);
  });
  test('base residues, case-insensitive', () => {
    expect(decodeResidue('A', ext, 'lenient')).toBe(0);
    expect(decodeResidue('a', ext, 'lenient')).toBe(0);
    expect(decodeResidue('t', ext, 'lenient')).toBe(3);
  });
  test('degenerate codes resolve to their index', () => {
    expect(decodeResidue('R', ext, 'lenient')).toBe(ext.alphabet.indexOf('R'));
    expect(decodeResidue('n', ext, 'lenient')).toBe(ext.wildcardIndex);
  });
  test('unknown -> wildcard (lenient) / throws (strict)', () => {
    expect(decodeResidue('Z', ext, 'lenient')).toBe(ext.wildcardIndex);   // Z not a DNA code
    expect(decodeResidue('@', ext, 'lenient')).toBe(ext.wildcardIndex);
    expect(() => decodeResidue('Z', ext, 'strict')).toThrow(/Unknown residue/);
    expect(() => decodeResidue('@', ext, 'strict')).toThrow(/Unknown residue/);
  });
});

describe('degenerateCodesFor', () => {
  test('omits codes the base alphabet cannot express', () => {
    // A 2-symbol toy alphabet {A,C}: no DNA/protein detection -> only wildcard.
    const codes = degenerateCodesFor(['A', 'C']);
    expect(codes.length).toBe(1);
    expect(codes[0].sym).toBe('?');
    expect(codes[0].baseIdx).toEqual([0, 1]);
  });
});
