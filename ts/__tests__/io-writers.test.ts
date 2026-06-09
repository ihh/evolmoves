/**
 * Tests for the F1.2 writers (`ts/io/writers.ts`).
 *
 * Each writer is a pure formatter that takes a typed input and emits a
 * string in the canonical format consumed by Tracer / TreeAnnotator /
 * BAli-Phy / MrBayes.  Round-trip parity tests are intentionally
 * coarse — they pin shape and key tokens, not byte-identity, since
 * downstream tools accept a range of equivalent layouts.
 */
import { describe, it, expect } from '@jest/globals';
import {
    renderBeastLog, renderTreeAnnotatorNexus, renderBaliPhyMAP,
    renderMrBayesT, renderMrBayesP,
} from '../io/writers';

describe('renderBeastLog (Tracer-compatible)', () => {
    it('emits header + tab-delimited rows', async () => {
        const out = renderBeastLog({
            columns: ['posterior', 'tree.height'],
            rows: [
                { state: 0, values: { posterior: -1234.5, 'tree.height': 0.12 } },
                { state: 1000, values: { posterior: -1230.1, 'tree.height': 0.14 } },
            ],
        });
        const lines = out.trim().split('\n');
        expect(lines[0]).toBe('state\tposterior\ttree.height');
        expect(lines[1]).toBe('0\t-1234.5\t0.12');
        expect(lines[2]).toBe('1000\t-1230.1\t0.14');
    });

    it('emits NA for non-finite values and prepends banner lines as comments', async () => {
        const out = renderBeastLog({
            banner: ['EvolMoves v1.0 trace', 'seed=42'],
            columns: ['x'],
            rows: [
                { state: 0, values: { x: 1.5 } },
                { state: 1, values: { x: NaN } },
            ],
        });
        const lines = out.trim().split('\n');
        expect(lines[0]).toBe('# EvolMoves v1.0 trace');
        expect(lines[1]).toBe('# seed=42');
        expect(lines[2]).toBe('state\tx');
        expect(lines[4]).toBe('1\tNA');
    });
});

describe('renderTreeAnnotatorNexus', () => {
    it('emits NEXUS TREES block with TRANSLATE and per-sample tree statements', async () => {
        const out = renderTreeAnnotatorNexus({
            trees: [
                { state: 0, newick: '((A:0.1,B:0.2):0.05,C:0.3)' },
                { state: 1000, newick: '((A:0.11,B:0.21):0.06,C:0.31)' },
            ],
            translate: [
                { id: 1, name: 'A' }, { id: 2, name: 'B' }, { id: 3, name: 'C' },
            ],
            title: 'EvolMoves posterior trees',
        });
        expect(out).toContain('#NEXUS');
        expect(out).toContain('[EvolMoves posterior trees]');
        expect(out).toContain('BEGIN TREES;');
        expect(out).toContain('TRANSLATE');
        expect(out).toContain('1 A');
        expect(out).toContain('STATE_0');
        expect(out).toContain('STATE_1000');
        expect(out).toContain('[&R]');
        expect(out).toContain('END;');
    });

    it('falls back to TREE_<i> labels when no state index is given', async () => {
        const out = renderTreeAnnotatorNexus({
            trees: [{ newick: '(A:0.1,B:0.2)' }],
        });
        expect(out).toContain('TREE_0');
    });
});

describe('renderBaliPhyMAP', () => {
    it('emits FASTA + side-car TSV', async () => {
        const out = renderBaliPhyMAP({
            rows: [
                { name: 'A', sequence: 'ACGT-ACG' },
                { name: 'B', sequence: 'ACG-AACG' },
            ],
            reliabilities: [1.0, 1.0, 0.9, 0.5, 0.5, 1.0, 1.0, 1.0],
        });
        expect(out.fasta).toContain('>A');
        expect(out.fasta).toContain('ACGT-ACG');
        expect(out.fasta).toContain('>B');
        const tsvLines = out.tsv.trim().split('\n');
        expect(tsvLines[0]).toBe('column\treliability');
        expect(tsvLines[1]).toBe('0\t1.000000');
        expect(tsvLines[4]).toBe('3\t0.500000');
    });

    it('wraps long FASTA lines', async () => {
        const out = renderBaliPhyMAP({
            rows: [{ name: 'A', sequence: 'A'.repeat(120) }],
            reliabilities: new Array(120).fill(1.0),
            wrap: 60,
        });
        const lines = out.fasta.trim().split('\n');
        // Header + 2 wrapped lines
        expect(lines.length).toBe(3);
        expect(lines[1].length).toBe(60);
        expect(lines[2].length).toBe(60);
    });
});

describe('renderMrBayesT and renderMrBayesP', () => {
    it('renders a NEXUS trees file with translate and gen.NNN tree lines', async () => {
        const out = renderMrBayesT({
            samples: [
                { generation: 0, newick: '(A:0.1,B:0.2)' },
                { generation: 1000, newick: '(A:0.11,B:0.21)' },
            ],
            translate: [{ id: 1, name: 'A' }, { id: 2, name: 'B' }],
        });
        expect(out).toContain('#NEXUS');
        expect(out).toContain('begin trees;');
        expect(out).toContain('tree gen.0');
        expect(out).toContain('tree gen.1000');
        expect(out).toContain('end;');
    });

    it('renders a parameter trace with Gen + per-column values', async () => {
        const out = renderMrBayesP({
            columns: ['LnL', 'kappa'],
            rows: [
                { generation: 0, values: { LnL: -1500.0, kappa: 2.0 } },
                { generation: 1000, values: { LnL: -1495.5, kappa: 2.1 } },
            ],
            title: 'EvolMoves param trace',
        });
        const lines = out.trim().split('\n');
        expect(lines[0]).toBe('[EvolMoves param trace]');
        expect(lines[1]).toBe('Gen\tLnL\tkappa');
        expect(lines[2]).toBe('0\t-1500\t2');
        expect(lines[3]).toBe('1000\t-1495.5\t2.1');
    });
});
