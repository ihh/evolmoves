/**
 * Issue #49 — taxon identifiers containing Newick metacharacters must be rejected at ingest
 * (they would otherwise be written raw into the embedded `#=GF NH` tree and re-read as syntax).
 */
import { assertNewickSafeTaxonNames, newickUnsafeChar } from '../io/taxon-names';
import { historyFromTreelessInput, detectAlphabet } from '../io/warm-init-input';
import { historyToStockholm, parseStockholm, isValidHistory } from '../history';

describe('assertNewickSafeTaxonNames', () => {
    it.each(['A:one', 'A,B', '(A)', 'A;', 'A[x]', "A'", 'A b', 'A\tb'])('rejects %j', (name) => {
        expect(newickUnsafeChar(name)).toBeDefined();
        expect(() => assertNewickSafeTaxonNames(['ok', name])).toThrow(name);
    });
    it('accepts ordinary identifiers (incl. | / . - _)', () => {
        expect(() => assertNewickSafeTaxonNames(['A', 'sp|P12345|HBB_HUMAN', 'seq/1-100', 'x.y_z'])).not.toThrow();
    });
});

describe('tree-less ingest (BioNJ path)', () => {
    it('rejects a FASTA identifier with Newick punctuation, naming it', () => {
        const fasta = '>A:one\nACGT\n>B\nACGT\n>C\nACGA\n';
        const alph = detectAlphabet(fasta, 'fasta');
        expect(() => historyFromTreelessInput(fasta, 'fasta', alph)).toThrow(/'A:one'/);
    });
    it('safe identifiers still round-trip through the embedded Newick', () => {
        const fasta = '>sp|P1|A_B\nACGT\n>B.2\nACGT\n>C-3\nACGA\n';
        const alph = detectAlphabet(fasta, 'fasta');
        const res = historyFromTreelessInput(fasta, 'fasta', alph);
        if ('needs' in res) throw new Error('expected a history');
        const back = parseStockholm(historyToStockholm(res.history, alph), alph);
        expect(isValidHistory(back.history)).toBe(true);
        const names = new Set(back.history.nodeName.nodeToName.values());
        for (const n of ['sp|P1|A_B', 'B.2', 'C-3']) expect(names.has(n)).toBe(true);
    });
});
