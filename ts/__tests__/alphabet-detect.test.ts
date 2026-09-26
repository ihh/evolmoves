/**
 * Issue #50 — the shared nucleotide-vs-protein auto-detector.  DNA carrying standard IUPAC ambiguity
 * codes (R, Y, S, W, K, M, B, D, H, V, N) must be detected as nucleotide by EVERY detector (the shared
 * rule + the warm-init reader, the CLI modelless build, and ModelFinder), not silently as protein.
 */
import { classifyResidues, NUCLEOTIDE_CORE_FRACTION } from '../alphabet-detect';
import { detectAlphabet as warmInitDetect } from '../io/warm-init-input';
import { detectAlphabet as buildRunDetect } from '../evolbrew/build-run';
import { detectSeqType } from '../model-finder';

const AMBIG_FASTA = '>A\nACGTRYACGTACGTACGTAC\n>B\nACGTACGTACGTACGTACGT\n';
const AMBIG_STK = '# STOCKHOLM 1.0\nA ACGTRYACGTACGTACGTAC\nB ACGTACGTACGTACGTACGT\n//\n';

describe('classifyResidues (shared rule)', () => {
    it('plain DNA / RNA / protein', () => {
        expect(classifyResidues(['ACGT-ACGT'])).toBe('dna');
        expect(classifyResidues(['ACGU-ACGU'])).toBe('rna');
        expect(classifyResidues(['MKLPWYEEQ'])).toBe('protein');
    });
    it('DNA with every IUPAC ambiguity code (a minority) is still DNA', () => {
        const row = 'ACGT'.repeat(30) + 'RYSWKMBDHVN';
        expect(classifyResidues([row])).toBe('dna');
        expect(classifyResidues([row.toLowerCase()])).toBe('dna');
        expect(classifyResidues(['ACGTRY', 'ACGTAC'])).toBe('dna');   // the issue's exact repro
    });
    it('a non-nucleotide letter ⇒ protein', () => {
        expect(classifyResidues(['ACGT'.repeat(30) + 'E'])).toBe('protein');
    });
    it('mostly-ambiguity letters (protein made of nucleotide-code letters) ⇒ protein', () => {
        expect(classifyResidues(['MKVHDSWRY'])).toBe('protein');
        expect(NUCLEOTIDE_CORE_FRACTION).toBe(0.75);
    });
    it('gaps and non-letters are skipped; empty ⇒ null', () => {
        expect(classifyResidues(['--..~~??'])).toBeNull();
        expect(classifyResidues([])).toBeNull();
    });
});

describe('every detector agrees on ambiguous DNA (issue #50)', () => {
    it('warm-init reader', () => {
        expect(warmInitDetect(AMBIG_FASTA, 'fasta')).toEqual(['A', 'C', 'G', 'T']);
        expect(warmInitDetect(AMBIG_STK, 'stockholm')).toEqual(['A', 'C', 'G', 'T']);
    });
    it('CLI modelless build (Stockholm and FASTA)', () => {
        expect(buildRunDetect(AMBIG_STK)).toBe('dna');
        expect(buildRunDetect(AMBIG_FASTA)).toBe('dna');
        expect(buildRunDetect('# STOCKHOLM 1.0\nA MKLPWYEEQ\n//\n')).toBe('protein');
    });
    it('ModelFinder', () => {
        const rows = new Map([['A', 'ACGTRYACGTACGTACGTAC'], ['B', 'ACGTACGTACGTACGTACGT']]);
        expect(detectSeqType(rows)).toBe('nucleotide');
    });
});
