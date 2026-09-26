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
    alignedInputToMSA,
    warmInitModelParams,
} from '../data-input';
import { historyToStockholm, isValidHistory } from '../../../ts/history';
import { degree, GetTreeNodes } from '../../../ts/tree';
import { distancesFromMSA } from '../../../ts/fsa/distance';
import { bionj } from '../../../ts/fsa/bionj';

// --- fixtures ---------------------------------------------------------------

const NEWICK = '((A:0.1,B:0.1):0.1,C:0.2);';

const FASTA = [
    '>A', 'ACGT',
    '>B', 'ACGA',
    '>C', 'ACTT',
].join('\n');

// A 4-taxon aligned FASTA (with a gap column) — enough leaves that BioNJ builds a proper unrooted
// binary tree (2 internal nodes of degree 3), used for the tree-less BioNJ structural + identity gates.
const FASTA4 = [
    '>A', 'ACGT-A',
    '>B', 'ACGA-A',
    '>C', 'ACTTGA',
    '>D', 'ACTTGC',
].join('\n');

// Genuinely UNALIGNED sequences (unequal row lengths) — the browser can't build a tree without the FSA
// annealing step, so this must still route to `needs: 'tree'`.
const UNALIGNED_FASTA = [
    '>A', 'ACGTACGT',
    '>B', 'ACGA',
    '>C', 'ACTTAC',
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

// A 4-taxon tree-less Stockholm (with a gap column) for the tree-less BioNJ structural + identity gates.
const STOCKHOLM_NO_TREE_4 = [
    '# STOCKHOLM 1.0',
    'A ACGT-A',
    'B ACGA-A',
    'C ACTTGA',
    'D ACTTGC',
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
    test('parseData rejects taxon identifiers with Newick syntax characters — issue #49', () => {
        const alph = detectAlphabet('>A\nACGT', 'fasta');
        for (const bad of ['A:one', 'A,x', 'A(1)', 'A;', "A'"]) {
            const r = parseData(`>${bad}\nACGT\n>B\nACGT`, undefined, alph);
            expect('error' in r && r.error).toContain(`'${bad}'`);
            expect('history' in r).toBe(false);
        }
        // With a companion tree, and in Stockholm, too.
        const withTree = parseData('>A:one\nACGT\n>B\nACGT', '(A,B);', alph);
        expect('error' in withTree && withTree.error).toContain("'A:one'");
        const stk = parseData('# STOCKHOLM 1.0\nA:one ACGT\nB ACGT\n//\n', undefined, alph);
        expect('error' in stk && stk.error).toContain("'A:one'");
    });
    test('detectAlphabet: IUPAC ambiguity codes (R, Y, …) still DNA — issue #50', () => {
        expect(detectAlphabet('>A\nACGTRY\n>B\nACGTAC', 'fasta')).toEqual(['A', 'C', 'G', 'T']);
        expect(detectAlphabet('>A\n' + 'ACGT'.repeat(10) + 'RYSWKMBDHVN\n', 'fasta')).toEqual(['A', 'C', 'G', 'T']);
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

    test('aligned FASTA with no tree → BioNJ history (no needs, no error)', () => {
        const r = parseData(FASTA, undefined, dna);
        expect(r.error).toBeUndefined();
        expect(r.needs).toBeUndefined();
        expect(r.history).toBeDefined();
        expect(r.summary).toEqual({ nSeqs: 3, nCols: 4, leafNames: ['A', 'B', 'C'] });
    });

    test('aligned FASTA with a non-Newick companion → still builds a BioNJ history (junk companion ignored)', () => {
        const r = parseData(FASTA, 'not a tree', dna);
        expect(r.error).toBeUndefined();
        expect(r.needs).toBeUndefined();
        expect(r.history).toBeDefined();
    });

    test('UNALIGNED FASTA (unequal row lengths) → needs "tree" (needs the FSA annealing step)', () => {
        const r = parseData(UNALIGNED_FASTA, undefined, dna);
        expect(r.needs).toBe('tree');
        expect(r.history).toBeUndefined();
        expect(r.error).toBeUndefined();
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

    test('Stockholm without a #=GF NH tree → BioNJ history (tree is optional, built by warm-init)', () => {
        const r = parseData(STOCKHOLM_NO_TREE, undefined, dna);
        expect(r.error).toBeUndefined();
        expect(r.needs).toBeUndefined();
        expect(r.history).toBeDefined();
        expect(r.summary).toEqual({ nSeqs: 2, nCols: 4, leafNames: ['A', 'B'] });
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

// --- BioNJ starting tree for tree-less aligned input ------------------------

describe('BioNJ starting tree (tree-less aligned input)', () => {
    const dna = ['A', 'C', 'G', 'T'];

    /** Leaf (degree-1) and internal (degree≥2) node partition of a History's tree. */
    const partition = (history: import('../../../ts/history').History) => {
        const nodes = [...GetTreeNodes(history.tree)];
        return {
            leaves: nodes.filter((n) => degree(n, history.tree) === 1),
            internal: nodes.filter((n) => degree(n, history.tree) >= 2),
        };
    };

    test('tree-less aligned FASTA → a valid History with a proper BioNJ tree (4 leaves, 2 internal, finite +ve lengths)', () => {
        const r = parseData(FASTA4, undefined, dna);
        expect(r.error).toBeUndefined();
        expect(r.needs).toBeUndefined();
        expect(r.history).toBeDefined();
        const h = r.history!;
        expect(isValidHistory(h)).toBe(true);
        const { leaves, internal } = partition(h);
        expect(leaves).toHaveLength(4);                 // n leaves
        expect(internal).toHaveLength(2);               // unrooted binary on 4 leaves ⇒ n−2 internal nodes
        for (const n of internal) expect(degree(n, h.tree)).toBe(3);   // binary (every internal node degree 3)
        expect(h.tree.size).toBe(5);                    // 2n−3 edges
        for (const bl of h.branchLength.values()) {
            expect(Number.isFinite(bl)).toBe(true);
            expect(bl).toBeGreaterThan(0);
        }
        expect(r.summary).toEqual({ nSeqs: 4, nCols: 6, leafNames: ['A', 'B', 'C', 'D'] });
    });

    test('tree-less Stockholm → a valid History with a proper BioNJ tree', () => {
        const r = parseData(STOCKHOLM_NO_TREE_4, undefined, dna);
        expect(r.error).toBeUndefined();
        expect(r.needs).toBeUndefined();
        expect(r.history).toBeDefined();
        const h = r.history!;
        expect(isValidHistory(h)).toBe(true);
        const { leaves, internal } = partition(h);
        expect(leaves).toHaveLength(4);
        expect(internal).toHaveLength(2);
        for (const bl of h.branchLength.values()) expect(bl).toBeGreaterThan(0);
        expect(r.summary).toEqual({ nSeqs: 4, nCols: 6, leafNames: ['A', 'B', 'C', 'D'] });
    });

    // STRONGEST gate: the browser path must NOT diverge from the warm-init BioNJ code — the distance
    // matrix + BioNJ tree it produces must be IDENTICAL to calling distancesFromMSA + bionj directly with
    // the same inputs (the whole point of "reuse the same code + settings").
    test.each([
        ['FASTA', FASTA4, 'fasta' as const],
        ['Stockholm', STOCKHOLM_NO_TREE_4, 'stockholm' as const],
    ])('tree-less %s: History tree is IDENTICAL to a direct distancesFromMSA + bionj call', (_label, text, format) => {
        // Reproduce the exact inputs the browser path builds…
        const enc = alignedInputToMSA(text, format, dna)!;
        expect(enc).toBeDefined();
        const params = warmInitModelParams(dna);
        // …call the warm-init functions directly (no divergence from the browser wrapper allowed).
        const dist = distancesFromMSA({ ...enc, ...params });
        const built = bionj({ distances: dist.d, taxonNames: enc.names });

        // Distance matrix is a well-formed symmetric matrix (the input to bionj is deterministic).
        expect(dist.d).toHaveLength(4);
        for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) expect(dist.d[i][j]).toBeCloseTo(dist.d[j][i], 12);

        const h = parseData(text, undefined, dna).history!;
        // Topology is bit-identical (the BioNJ branch-key set), independent of the length floor.
        expect(new Set(h.tree)).toEqual(new Set(built.tree));
        // Branch lengths are the SAME bionj output, only floored to the warm-init minimum (1e-3).
        const MIN = 1e-3;
        for (const bk of built.tree) {
            const direct = Number(built.branchLengths.get(bk));
            const inHistory = Number(h.branchLength.get(bk));
            expect(inHistory).toBeCloseTo(Math.max(direct, MIN), 12);
        }
        // Leaf names carry through identically.
        for (let i = 0; i < enc.names.length; i++) {
            expect(built.nodeNames.nodeToName.get(i)).toBe(enc.names[i]);
        }
    });
});
