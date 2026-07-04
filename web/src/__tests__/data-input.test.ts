/**
 * Tests for the EvolBrew direct-data-entry parser (`web/src/data-input.ts`): format sniffing,
 * alphabet auto-detection, and the client-side Stockholm / FASTA+Newick parse paths, including the
 * `needs`/`error` branches that route the user to the CLI instead of failing cryptically.
 */
import {
    detectFormat,
    detectAlphabet,
    resolveAlphabet,
    parseData,
    splitCombinedFastaNewick,
} from '../data-input';
import { historyToStockholm } from '../../../ts/history';

// --- fixtures ---------------------------------------------------------------

const NEWICK = '((A:0.1,B:0.1):0.1,C:0.2);';

const FASTA = [
    '>A', 'ACGT',
    '>B', 'ACGA',
    '>C', 'ACTT',
].join('\n');

const PROTEIN_FASTA = [
    '>A', 'MKWL',
    '>B', 'MKWV',
].join('\n');

const STOCKHOLM = [
    '# STOCKHOLM 1.0',
    '#=GF NH ((A:0.1,B:0.1):0.1,C:0.2);',
    'A ACGT',
    'B ACGA',
    'C ACTT',
    '//',
].join('\n');

const STOCKHOLM_NO_TREE = [
    '# STOCKHOLM 1.0',
    'A ACGT',
    'B ACGA',
    '//',
].join('\n');

// --- detectFormat -----------------------------------------------------------

describe('detectFormat', () => {
    test('Stockholm iff it starts with "# STOCKHOLM" (case-insensitive, after trim)', () => {
        expect(detectFormat(STOCKHOLM)).toBe('stockholm');
        expect(detectFormat('   \n# stockholm 1.0\n')).toBe('stockholm');
    });
    test('FASTA iff the first non-blank char is ">"', () => {
        expect(detectFormat(FASTA)).toBe('fasta');
        expect(detectFormat('\n\n>x\nACGT')).toBe('fasta');
    });
    test('Newick iff it starts with "(" and ends with ";"', () => {
        expect(detectFormat(NEWICK)).toBe('newick');
        expect(detectFormat('(A:1,B:1);')).toBe('newick');
        expect(detectFormat('(A,B)')).toBe('unknown');   // no trailing ';'
    });
    test('unknown otherwise (and for empty input)', () => {
        expect(detectFormat('hello world')).toBe('unknown');
        expect(detectFormat('')).toBe('unknown');
        expect(detectFormat('   ')).toBe('unknown');
    });
});

// --- alphabet detection / resolution ---------------------------------------

describe('alphabet detection', () => {
    test('detectAlphabet: ACGT residues → DNA', () => {
        expect(detectAlphabet(FASTA, 'fasta')).toEqual(['A', 'C', 'G', 'T']);
    });
    test('detectAlphabet: ambiguity N ignored, still DNA', () => {
        expect(detectAlphabet('>x\nACGTN\n', 'fasta')).toEqual(['A', 'C', 'G', 'T']);
    });
    test('detectAlphabet: U present → RNA', () => {
        expect(detectAlphabet('>x\nACGU\n', 'fasta')).toEqual(['A', 'C', 'G', 'U']);
    });
    test('detectAlphabet: non-nucleotide residues → protein (20 tokens)', () => {
        expect(detectAlphabet(PROTEIN_FASTA, 'fasta')).toHaveLength(20);
    });
    test('resolveAlphabet: "auto" delegates to detection; presets/custom parse directly', () => {
        expect(resolveAlphabet('auto', FASTA, 'fasta')).toEqual(['A', 'C', 'G', 'T']);
        expect(resolveAlphabet('dna', '', 'unknown')).toEqual(['A', 'C', 'G', 'T']);
        expect(resolveAlphabet('ACGT', '', 'unknown')).toEqual(['A', 'C', 'G', 'T']);
    });
});

// --- splitCombinedFastaNewick ----------------------------------------------

describe('splitCombinedFastaNewick', () => {
    test('a combined FASTA + embedded Newick line splits into fasta + newick', () => {
        const combined = [FASTA, NEWICK].join('\n');
        const { fasta, newick } = splitCombinedFastaNewick(combined);
        expect(newick).toBe(NEWICK);
        expect(detectFormat(fasta)).toBe('fasta');
        expect(fasta).not.toContain('(');            // the tree line is gone from the FASTA half
        expect(fasta).toContain('>A');               // the sequence blocks remain
    });

    test('the Newick line may appear before / between the FASTA blocks (order-independent)', () => {
        const combined = ['>A', 'ACGT', NEWICK, '>B', 'ACGA'].join('\n');
        const { fasta, newick } = splitCombinedFastaNewick(combined);
        expect(newick).toBe(NEWICK);
        expect(fasta.split('\n').filter((l) => l.startsWith('>'))).toEqual(['>A', '>B']);
    });

    test('a pure FASTA is returned unchanged with newick undefined', () => {
        const { fasta, newick } = splitCombinedFastaNewick(FASTA);
        expect(newick).toBeUndefined();
        expect(fasta).toBe(FASTA);
    });

    test('Stockholm is left untouched (no ">" header ⇒ not combinable)', () => {
        const { fasta, newick } = splitCombinedFastaNewick(STOCKHOLM);
        expect(newick).toBeUndefined();
        expect(fasta).toBe(STOCKHOLM);
    });

    test('a bare Newick tree is left untouched (no ">" header)', () => {
        const { fasta, newick } = splitCombinedFastaNewick(NEWICK);
        expect(newick).toBeUndefined();
        expect(fasta).toBe(NEWICK);
    });
});

// --- parseData --------------------------------------------------------------

describe('parseData', () => {
    const dna = ['A', 'C', 'G', 'T'];

    test('a single combined FASTA+Newick paste parses without the separate tree box', () => {
        const combined = [FASTA, NEWICK].join('\n');
        const r = parseData(combined, undefined, dna);        // NO separate treeText
        expect(r.error).toBeUndefined();
        expect(r.needs).toBeUndefined();
        expect(r.history).toBeDefined();
        expect(r.summary).toEqual({ nSeqs: 3, nCols: 4, leafNames: ['A', 'B', 'C'] });
    });

    test('Stockholm with an embedded tree → history + summary', () => {
        const r = parseData(STOCKHOLM, undefined, dna);
        expect(r.error).toBeUndefined();
        expect(r.needs).toBeUndefined();
        expect(r.history).toBeDefined();
        expect(r.summary).toEqual({ nSeqs: 3, nCols: 4, leafNames: ['A', 'B', 'C'] });
    });

    test('overview: matrix is leaves × columns; symbols[code] recovers each residue; gaps are -1', () => {
        const ov = parseData(STOCKHOLM, undefined, dna).overview!;
        expect(ov.names).toEqual(['A', 'B', 'C']);
        expect(ov.symbols).toEqual(['A', 'C', 'G', 'T']);
        expect(ov.matrix).toHaveLength(3);                                  // one row per leaf
        expect(ov.matrix.every((row) => row.length === 4)).toBe(true);      // cols = alignment width
        const decode = (m: number[][]) => m.map((row) => row.map((c) => (c < 0 ? '-' : ov.symbols[c])).join(''));
        expect(decode(ov.matrix)).toEqual(['ACGT', 'ACGA', 'ACTT']);        // rows in sorted-name order

        // A column-internal gap comes back as -1, NOT a residue.
        const gapStk = ['# STOCKHOLM 1.0', '#=GF NH (A:0.1,B:0.1);', 'A AC-T', 'B ACGT', '//'].join('\n');
        const g = parseData(gapStk, undefined, dna).overview!;
        expect(g.matrix.map((row) => row.map((c) => (c < 0 ? '-' : g.symbols[c])).join(''))).toEqual(['AC-T', 'ACGT']);
    });

    test('aligned FASTA + a separate Newick tree → history + summary', () => {
        const r = parseData(FASTA, NEWICK, dna);
        expect(r.error).toBeUndefined();
        expect(r.history).toBeDefined();
        expect(r.summary).toEqual({ nSeqs: 3, nCols: 4, leafNames: ['A', 'B', 'C'] });
    });

    test('FASTA with no tree → needs "tree" (no error, no history)', () => {
        const r = parseData(FASTA, undefined, dna);
        expect(r.needs).toBe('tree');
        expect(r.history).toBeUndefined();
        expect(r.error).toBeUndefined();
    });

    test('FASTA with a non-Newick companion → still needs "tree"', () => {
        const r = parseData(FASTA, 'not a tree', dna);
        expect(r.needs).toBe('tree');
    });

    test('a bare Newick tree → needs "alignment"', () => {
        const r = parseData(NEWICK, undefined, dna);
        expect(r.needs).toBe('alignment');
        expect(r.history).toBeUndefined();
    });

    test('unrecognised format → a clear error (never throws)', () => {
        const r = parseData('just some text', undefined, dna);
        expect(r.error).toBeTruthy();
        expect(r.history).toBeUndefined();
    });

    test('Stockholm without a #=GF NH tree → error surfaced, not thrown', () => {
        const r = parseData(STOCKHOLM_NO_TREE, undefined, dna);
        expect(r.error).toMatch(/NH/);
        expect(r.history).toBeUndefined();
    });

    test('a round-tripped, self-detected DNA alignment parses back consistently', () => {
        const alphabet = resolveAlphabet('auto', FASTA, detectFormat(FASTA));
        const r = parseData(FASTA, NEWICK, alphabet);
        expect(r.summary?.nSeqs).toBe(3);
        expect(r.summary?.nCols).toBe(4);
    });

    test('the prepared .stk preserves the alignment: FASTA+Newick → historyToStockholm → parse is faithful', () => {
        // Ancestral column presence is imputed (Fitch) so the alignment width survives the round trip
        // instead of "staircasing" to Σ(leaf lengths) — this is what makes the emitted .stk usable.
        const parsed = parseData(FASTA, NEWICK, dna);
        expect(parsed.history).toBeDefined();
        const stk = historyToStockholm(parsed.history!, dna);
        expect(detectFormat(stk)).toBe('stockholm');
        const back = parseData(stk, undefined, dna);
        expect(back.summary).toEqual(parsed.summary);
        expect(back.summary?.nCols).toBe(4);
    });
});
