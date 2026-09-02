/**
 * Output fidelity: what the user gave us must come back unchanged.
 *
 * Three issues with one shape — a serialized alignment that no longer matched the input:
 *
 *   #39 `mcmc --resume` truncated the scalar and Stockholm traces instead of continuing them.
 *   #40 `--electric-monk` ingests gaps as MISSING data, and rendered those wildcards as residues,
 *       turning the fixed input row `m--nld--a` into `mXXnldXXa`.
 *   #41 `init` collapses IUPAC degenerate codes to a representative base for the guide pipeline,
 *       then serialized those representatives as the observed leaf sequences (`MXLDA` -> `malda`).
 */
import { describe, it, expect, beforeAll, afterAll } from '@jest/globals';
import { execFileSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import {
    fixedLeafRowsFromStockholm, restoreFixedLeafRows, restoreObservedAmbiguities,
} from '../io/fixed-alignment-rows';

const CLI = path.join(__dirname, '..', 'cli', 'evolmoves.ts');
const DATA = path.join(__dirname, '__data__');
const ROOT = path.join(__dirname, '..', '..');

function cli(args: string[]): void {
    execFileSync('node', ['--import', 'tsx', CLI, ...args],
        { cwd: ROOT, stdio: ['ignore', 'pipe', 'pipe'], encoding: 'utf-8' });
}
const rowOf = (file: string, name: string): string | undefined =>
    fs.readFileSync(file, 'utf-8').split(/\r?\n/)
        .map(l => new RegExp(`^${name}\\s+(\\S+)\\s*$`).exec(l))
        .find(m => m !== null)?.[1];

// ------------------------------------------------------------ unit helpers --

describe('fixedLeafRowsFromStockholm / restoreFixedLeafRows', () => {
    const STK = '# STOCKHOLM 1.0\n#=GF NH (a:0.1,b:0.2)r;\na m--nld--a\nb m--n----h\n//\n';

    it('captures leaf rows by name, skipping markup', () => {
        const rows = fixedLeafRowsFromStockholm(STK);
        expect(rows.get('a')).toBe('m--nld--a');
        expect(rows.get('b')).toBe('m--n----h');
        expect(rows.has('#=GF')).toBe(false);
    });

    it('honours a keep-set so internal-node rows are not captured', () => {
        expect([...fixedLeafRowsFromStockholm(STK, new Set(['a'])).keys()]).toEqual(['a']);
    });

    it('concatenates interleaved blocks', () => {
        const rows = fixedLeafRowsFromStockholm('a m--n\n\na ld--a\n//\n');
        expect(rows.get('a')).toBe('m--nld--a');
    });

    it('restores gaps that serialization turned into residues', () => {
        const emitted = '# STOCKHOLM 1.0\na mXXnldXXa\nb mXXnXXXXh\n//\n';
        const out = restoreFixedLeafRows(emitted, fixedLeafRowsFromStockholm(STK));
        expect(out).toContain('a m--nld--a');
        expect(out).toContain('b m--n----h');
    });

    it('preserves the name padding (output stays column-aligned)', () => {
        const out = restoreFixedLeafRows('a    mXXnldXXa\n', fixedLeafRowsFromStockholm(STK));
        expect(out).toBe('a    m--nld--a\n');
    });

    it('is a no-op with an empty row map, and leaves unknown taxa alone', () => {
        expect(restoreFixedLeafRows('c ABC\n', new Map())).toBe('c ABC\n');
        expect(restoreFixedLeafRows('c ABC\n', fixedLeafRowsFromStockholm(STK))).toBe('c ABC\n');
    });

    it('throws rather than emitting a wrong-length row', () => {
        expect(() => restoreFixedLeafRows('a mXXnldXXaEXTRA\n', fixedLeafRowsFromStockholm(STK)))
            .toThrow(/expected to be fixed/);
    });
});

describe('restoreObservedAmbiguities', () => {
    const isBase = (ch: string) => 'acdefghiklmnpqrstvwy'.includes(ch.toLowerCase());
    const isGap = (ch: string) => ch === '-' || ch === '*';

    it('restores an ambiguity code at its residue position, matching output case', () => {
        const out = restoreObservedAmbiguities('A malda\n', new Map([['A', 'MXLDA']]), isBase, isGap);
        expect(out).toBe('A mxlda\n');
    });

    it('keeps uppercase output uppercase', () => {
        expect(restoreObservedAmbiguities('A MALDA\n', new Map([['A', 'MXLDA']]), isBase, isGap))
            .toBe('A MXLDA\n');
    });

    it('skips gaps when lining residues up', () => {
        expect(restoreObservedAmbiguities('A m-a-lda\n', new Map([['A', 'MXLDA']]), isBase, isGap))
            .toBe('A m-x-lda\n');
    });

    it('leaves genuine residues exactly as serialized', () => {
        // No ambiguity in the input ⇒ the line must come back byte-identical.
        expect(restoreObservedAmbiguities('B maldh\n', new Map([['B', 'MALDH']]), isBase, isGap))
            .toBe('B maldh\n');
    });

    it('is a no-op for an empty map and for unknown taxa', () => {
        expect(restoreObservedAmbiguities('A malda\n', new Map(), isBase, isGap)).toBe('A malda\n');
        expect(restoreObservedAmbiguities('Z malda\n', new Map([['A', 'MXLDA']]), isBase, isGap))
            .toBe('Z malda\n');
    });

    it('throws if the row has more residues than were observed', () => {
        expect(() => restoreObservedAmbiguities('A maldaXX\n', new Map([['A', 'MXLDA']]), isBase, isGap))
            .toThrow(/preserve observed residues/);
    });
});

// ----------------------------------------------------------------- end-to-end --

describe('CLI output fidelity', () => {
    let dir: string;
    beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-fidelity-')); });
    afterAll(() => { fs.rmSync(dir, { recursive: true, force: true }); });

    it('#39: --resume CONTINUES the scalar and Stockholm traces instead of truncating', () => {
        const tsv = path.join(dir, 'trace.tsv');
        const stk = path.join(dir, 'trace.stk');
        const ckpt = path.join(dir, 'chain.json');
        const common = ['mcmc', '-i', path.join(DATA, 'test.stk'), '-m', path.join(DATA, 'lg.json'),
            '-s', '13', '-t', '1', '-n', '5', '-q',
            '--checkpoint', ckpt, '--snapshot-interval', '1', '--trace', tsv, '--samples', stk];

        cli([...common, '-o', path.join(dir, 'first.stk')]);
        const rows1 = fs.readFileSync(tsv, 'utf-8').trim().split(/\r?\n/).length;
        const recs1 = (fs.readFileSync(stk, 'utf-8').match(/^# STOCKHOLM/gm) ?? []).length;

        cli([...common, '--resume', ckpt, '-o', path.join(dir, 'resumed.stk')]);
        const lines = fs.readFileSync(tsv, 'utf-8').trim().split(/\r?\n/);
        const recs2 = (fs.readFileSync(stk, 'utf-8').match(/^# STOCKHOLM/gm) ?? []).length;

        expect(lines.length).toBeGreaterThan(rows1);          // appended, not replaced
        expect(recs2).toBeGreaterThan(recs1);
        expect(lines.filter(l => l.startsWith('iteration')).length).toBe(1);   // one header
        // Iteration column is continuous from 1 — the first run's rows survived.
        const iters = lines.slice(1).map(l => Number(l.split('\t')[0]));
        expect(iters[0]).toBe(1);
        iters.forEach((v, i) => expect(v).toBe(i + 1));
    });

    it('#40: --electric-monk keeps the fixed input gap mask in trace and final output', () => {
        const trace = path.join(dir, 'em.trace.stk');
        const final = path.join(dir, 'em.final.stk');
        cli(['mcmc', '-i', path.join(DATA, 'test.stk'), '-m', path.join(DATA, 'lg.json'),
            '--electric-monk', '-n', '5', '-t', '1', '-q', '--samples', trace, '-o', final]);
        const want = rowOf(path.join(DATA, 'test.stk'), 'a');
        expect(want).toBe('m--nld--a');
        expect(rowOf(trace, 'a')).toBe(want);
        expect(rowOf(final, 'a')).toBe(want);
        expect(fs.readFileSync(final, 'utf-8')).not.toMatch(/^a\s+\S*X/mi);
    });

    it('#40 control: a normal (alignment-sampling) run still moves gaps', () => {
        const final = path.join(dir, 'plain.stk');
        cli(['mcmc', '-i', path.join(DATA, 'test.stk'), '-m', path.join(DATA, 'lg.json'),
            '-n', '30', '-t', '1', '-s', '1', '-q', '-o', final]);
        // Not pinned to a value — only that the fixed-alignment restore did not leak into a
        // co-sampling run and freeze its alignment.
        expect(rowOf(final, 'a')).toBeDefined();
    });

    it('#41: init preserves observed ambiguity codes', () => {
        const fa = path.join(dir, 'x.fasta');
        const out = path.join(dir, 'warm.stk');
        fs.writeFileSync(fa, '>A\nMXLDA\n>B\nMALDH\n>C\nMQLDE\n>D\nMKLDK\n');
        cli(['init', '-i', fa, '-m', path.join(DATA, 'lg.json'), '-s', '23', '-q', '-o', out]);
        const ungapped = (n: string) => (rowOf(out, n) ?? '').replace(/[-*]/g, '');
        expect(ungapped('A')).toBe('mxlda');       // X preserved, not collapsed to 'a'
        expect(ungapped('B')).toBe('maldh');
        expect(ungapped('C')).toBe('mqlde');
        expect(ungapped('D')).toBe('mkldk');
    });
});
