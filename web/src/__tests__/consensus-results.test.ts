/**
 * Tests for the post-run analysis decode path (`web/src/data-input.ts:computeConsensus`): given a set
 * of sampled histories (as the in-browser Worker retains them), it must produce a sane posterior
 * consensus — the MEA consensus alignment (right #leaves, correct-width matrix) + the MCC consensus
 * tree (non-empty Newick naming every leaf).  This is the browser-side mirror of the CLI
 * `consensus-alignment` / `consensus-tree` commands and pins the MsaSnapshot builder used by the
 * `ResultsPanel`.
 */
import { parseData, resolveAlphabet, computeConsensus } from '../data-input';
import type { History } from '../../../ts/history';

// Three leaves A,B,C with an embedded tree; two samples differ only in the gap column placement so
// the MEA has a genuine choice to decode (a shared backbone + one divergent column).
const stk = (aln: [string, string][]): string =>
    ['# STOCKHOLM 1.0', '#=GF NH ((A:0.1,B:0.1):0.1,C:0.2);', ...aln.map(([n, s]) => `${n} ${s}`), '//'].join('\n');

const SAMPLE_A = stk([['A', 'ACGT-'], ['B', 'ACGA-'], ['C', 'AC-TT']]);
const SAMPLE_B = stk([['A', 'ACGT-'], ['B', 'ACGA-'], ['C', 'ACTT-']]);

function historyFrom(text: string): History {
    const alphabet = resolveAlphabet('auto', text, 'stockholm');
    const r = parseData(text, undefined, alphabet);
    if (!r.history) throw new Error(`fixture did not parse: ${r.error}`);
    return r.history;
}

describe('computeConsensus (post-run analysis)', () => {
    const alphabet = ['A', 'C', 'G', 'T'];
    const histories = [historyFrom(SAMPLE_A), historyFrom(SAMPLE_B), historyFrom(SAMPLE_A)];

    test('MEA consensus alignment has the right leaves and a rectangular matrix', () => {
        const c = computeConsensus(histories, alphabet);
        expect(c.nSamples).toBe(3);
        // Three leaves, name-sorted.
        expect(c.consensusMsa.names).toEqual(['A', 'B', 'C']);
        expect(c.consensusMsa.matrix.length).toBe(3);
        const width = c.consensusMsa.matrix[0].length;
        expect(width).toBeGreaterThan(0);
        for (const row of c.consensusMsa.matrix) expect(row.length).toBe(width);
        // Every non-gap cell is a valid residue code into the 4-letter alphabet.
        for (const row of c.consensusMsa.matrix) {
            for (const code of row) {
                expect(code).toBeGreaterThanOrEqual(-1);
                expect(code).toBeLessThan(alphabet.length);
            }
        }
        // Each leaf's non-gap residue count equals its input sequence length (MEA never gains/loses
        // residues): A,B,C are all 4-long.
        for (const row of c.consensusMsa.matrix) {
            expect(row.filter((code) => code >= 0).length).toBe(4);
        }
        expect(c.consensusMsa.symbols).toEqual(alphabet);
        expect(Number.isFinite(c.meaScore)).toBe(true);
        expect(c.columnReliabilities.length).toBe(width);
    });

    test('MCC consensus tree is a non-empty Newick naming every leaf', () => {
        const c = computeConsensus(histories, alphabet);
        expect(typeof c.consensusNewick).toBe('string');
        expect(c.consensusNewick.length).toBeGreaterThan(0);
        expect(c.consensusNewick.trim().endsWith(';')).toBe(true);
        // Metadata brackets stripped (their internal commas would break the TreeGlyph parser).
        expect(c.consensusNewick).not.toContain('[');
        for (const name of ['A', 'B', 'C']) expect(c.consensusNewick).toContain(name);
        expect(Number.isFinite(c.mccScore)).toBe(true);
    });

    test('sampleScores (per-sample logL) are accepted and pick a backbone', () => {
        // Passing scores must not change the leaf set / dimensions — just the MEA backbone choice.
        const c = computeConsensus(histories, alphabet, [-10, -12, -11]);
        expect(c.consensusMsa.names).toEqual(['A', 'B', 'C']);
        expect(c.consensusMsa.matrix.every((r) => r.length === c.consensusMsa.matrix[0].length)).toBe(true);
    });
});
