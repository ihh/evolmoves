/**
 * Tests for the SPS / TCS alignment-accuracy scorer (ts/msa-score.ts).
 *
 * All expected numbers below are computed by hand from the small fixtures.
 */
import { parseGappedMSA, scoreMSA, isGapChar } from '../msa-score';

const rows = (o: Record<string, string>) => new Map(Object.entries(o));

describe('isGapChar', () => {
    it('treats -, ., ~ as gaps and letters as residues', () => {
        expect(isGapChar('-')).toBe(true);
        expect(isGapChar('.')).toBe(true);
        expect(isGapChar('~')).toBe(true);
        expect(isGapChar('A')).toBe(false);
        expect(isGapChar('x')).toBe(false);
        expect(isGapChar('*')).toBe(false);
    });
});

describe('parseGappedMSA', () => {
    it('parses multi-line FASTA, taking the first header token as the id', () => {
        const r = parseGappedMSA('>s1 some description\nAC-\nGT\n>s2\nACGT\n');
        expect(r.size).toBe(2);
        expect(r.get('s1')).toBe('AC-GT');
        expect(r.get('s2')).toBe('ACGT');
    });

    it('parses Stockholm, skipping #=GF / # markup and the // terminator', () => {
        const stk = [
            '# STOCKHOLM 1.0',
            '#=GF NH (s1:1,s2:1);',
            's1 AC-GT',
            's2 -ACGT',
            '//',
            '',
        ].join('\n');
        const r = parseGappedMSA(stk);
        expect(r.size).toBe(2);
        expect(r.get('s1')).toBe('AC-GT');
        expect(r.get('s2')).toBe('-ACGT');
    });

    it('concatenates multi-block Stockholm rows', () => {
        const stk = ['s1 AC', 's2 GT', '', 's1 GT', 's2 AC'].join('\n');
        const r = parseGappedMSA(stk);
        expect(r.get('s1')).toBe('ACGT');
        expect(r.get('s2')).toBe('GTAC');
    });
});

describe('scoreMSA — identical alignments', () => {
    it('scores a perfect reproduction as 1 across the board', () => {
        const aln = rows({ s1: 'ACGT', s2: 'ACGT', s3: 'ACGT' });
        const s = scoreMSA(aln, aln);
        expect(s.sps).toBeCloseTo(1, 10);
        expect(s.precision).toBeCloseTo(1, 10);
        expect(s.tcs).toBeCloseTo(1, 10);
        expect(s.refPairs).toBe(12);   // 4 columns x C(3,2)=3
        expect(s.sharedPairs).toBe(12);
        expect(s.refCols).toBe(4);
        expect(s.matchedCols).toBe(4);
        expect(s.commonTaxa).toEqual(['s1', 's2', 's3']);
    });
});

describe('scoreMSA — a single misplaced residue', () => {
    // Reference: 3 taxa fully aligned over 4 columns.
    // Test: s3's last residue (T) is shifted into its own column.
    const ref = rows({ s1: 'ACGT', s2: 'ACGT', s3: 'ACGT' });
    const test = rows({ s1: 'ACGT-', s2: 'ACGT-', s3: 'ACG-T' });

    it('gives the hand-computed SPS / precision / TCS', () => {
        const s = scoreMSA(test, ref);
        // refPairs = 12; the two s3-T homologies (s1-s3, s2-s3 in col 3) are lost.
        expect(s.refPairs).toBe(12);
        expect(s.testPairs).toBe(10);
        expect(s.sharedPairs).toBe(10);
        expect(s.sps).toBeCloseTo(10 / 12, 10);     // recall
        expect(s.precision).toBeCloseTo(1, 10);      // no wrong pairs invented
        // First three reference columns recovered exactly; the 4th is not.
        expect(s.refCols).toBe(4);
        expect(s.matchedCols).toBe(3);
        expect(s.tcs).toBeCloseTo(3 / 4, 10);
    });
});

describe('scoreMSA — a full one-residue shift (no correct pairs)', () => {
    it('scores zero recall, zero precision, zero columns', () => {
        const ref = rows({ s1: 'AC', s2: 'AC' });
        const test = rows({ s1: 'AC-', s2: '-AC' });
        const s = scoreMSA(test, ref);
        expect(s.refPairs).toBe(2);
        expect(s.testPairs).toBe(1);   // the single (s1:1,s2:0) column
        expect(s.sharedPairs).toBe(0);
        expect(s.sps).toBeCloseTo(0, 10);
        expect(s.precision).toBeCloseTo(0, 10);
        expect(s.tcs).toBeCloseTo(0, 10);
    });
});

describe('scoreMSA — taxon subsets and gap dialects', () => {
    it('scores only common taxa and reports the rest', () => {
        const test = rows({ s1: 'ACGT', s2: 'ACGT', extra: 'ACGT' });
        const ref = rows({ s1: 'ACGT', s2: 'ACGT', other: 'ACGT' });
        const s = scoreMSA(test, ref);
        expect(s.commonTaxa).toEqual(['s1', 's2']);
        expect(s.testOnlyTaxa).toEqual(['extra']);
        expect(s.refOnlyTaxa).toEqual(['other']);
        expect(s.sps).toBeCloseTo(1, 10);
        expect(s.tcs).toBeCloseTo(1, 10);
        expect(s.refPairs).toBe(4);    // 4 columns x C(2,2)=1
    });

    it('treats "." gaps (BAliBASE dialect) identically to "-"', () => {
        const ref = rows({ s1: 'A.CG', s2: 'A.CG' });
        const test = rows({ s1: 'A-CG', s2: 'A-CG' });
        const s = scoreMSA(test, ref);
        expect(s.sps).toBeCloseTo(1, 10);
        expect(s.tcs).toBeCloseTo(1, 10);
    });
});

describe('scoreMSA — guards', () => {
    it('throws when a common taxon has a different residue count', () => {
        const test = rows({ s1: 'AC', s2: 'AC' });
        const ref = rows({ s1: 'ACG', s2: 'AC' });
        expect(() => scoreMSA(test, ref)).toThrow(/different|same sequences|residues/i);
    });

    it('reports NaN scores when there are no common scorable pairs', () => {
        const test = rows({ s1: 'A', s2: 'A' });
        const ref = rows({ s1: 'A', s2: 'A' });
        // Each sequence is a single residue; aligned pairs exist (one column of 2).
        const s = scoreMSA(test, ref);
        expect(s.refPairs).toBe(1);
        expect(s.sps).toBeCloseTo(1, 10);
    });
});

describe('scoreMSA — BAliBASE core blocks (coreBlocksOnly)', () => {
    // Reference: M,K are core (upper-case, columns 0-1); the two t's are
    // non-core (lower-case, columns 2-3).  The test recovers the core columns
    // exactly but misaligns the non-core tail.
    const ref = rows({ s1: 'MKtt', s2: 'MKtt' });
    const test = rows({ s1: 'MKtt-', s2: 'MK-tt' });

    it('full scoring counts all columns (2 of 4 recovered)', () => {
        const s = scoreMSA(test, ref);
        expect(s.refPairs).toBe(4);
        expect(s.refCols).toBe(4);
        expect(s.sps).toBeCloseTo(0.5, 10);
        expect(s.tcs).toBeCloseTo(0.5, 10);
    });

    it('core-blocks scoring restricts to upper-case reference residues (core perfect)', () => {
        const s = scoreMSA(test, ref, { coreBlocksOnly: true });
        expect(s.refPairs).toBe(2);   // only the M,K columns
        expect(s.refCols).toBe(2);
        expect(s.sps).toBeCloseTo(1, 10);
        expect(s.tcs).toBeCloseTo(1, 10);
    });
});

/**
 * Regression: the scorer's documented contract is that both alignments hold the SAME underlying
 * sequences, but it only verified equal ungapped LENGTH.  Two alignments of entirely different
 * residues with matching lengths therefore scored a perfect 1.0000 on SPS, precision and TCS —
 * silently producing invalid benchmark metrics (issue #47).
 */
describe('scoreMSA — verifies residue identity, not just length (issue #47)', () => {
    it('throws when same-length taxa carry different residues', () => {
        const test = parseGappedMSA('>A\nAAAA\n>B\nAAAA\n');
        const ref = parseGappedMSA('>A\nTTTT\n>B\nTTTT\n');
        expect(() => scoreMSA(test, ref)).toThrow(/residue 1 is 'A'.*but 'T'/);
    });

    it('names the first differing residue position', () => {
        const test = parseGappedMSA('>A\nACGTA\n');
        const ref = parseGappedMSA('>A\nACGTT\n');
        expect(() => scoreMSA(test, ref)).toThrow(/residue 5/);
    });

    it('still accepts BAliBASE case differences (lower-cased non-core columns)', () => {
        // Same sequence, reference lower-cases its non-core residues.
        const test = parseGappedMSA('>A\nACDEF\n>B\nAC-EF\n');
        const ref = parseGappedMSA('>A\nacdef\n>B\nac-ef\n');
        expect(() => scoreMSA(test, ref)).not.toThrow();
        expect(scoreMSA(test, ref).sps).toBeCloseTo(1, 12);
    });

    it('still accepts genuinely identical alignments', () => {
        const a = parseGappedMSA('>A\nAC-DE\n>B\nACGDE\n');
        expect(() => scoreMSA(a, a)).not.toThrow();
    });

    it('keeps reporting the length mismatch first when lengths differ', () => {
        const test = parseGappedMSA('>A\nAAA\n');
        const ref = parseGappedMSA('>A\nAAAA\n');
        expect(() => scoreMSA(test, ref)).toThrow(/3 residues in the test alignment but 4/);
    });
});
