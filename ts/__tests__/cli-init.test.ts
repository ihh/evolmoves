/**
 * `evolmoves init` warm-start output regressions: the written Stockholm must
 * carry each input sequence on the leaf of the same name, unchanged.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';

const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const TEST_DATA = path.resolve(__dirname, '__data__');
const PROT_MODEL = path.join(TEST_DATA, 'prot1-4.json');
const NEWICK = path.join(TEST_DATA, 'test.newick');   // ((a,b)x,(c,d)y)z;
const LG_MODEL = path.join(TEST_DATA, 'lg.json');

let tmpDir: string;
beforeAll(() => { tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'evolmoves-init-')); });
afterAll(() => { fs.rmSync(tmpDir, { recursive: true, force: true }); });

function writeTmp(name: string, text: string): string {
    const p = path.join(tmpDir, name);
    fs.writeFileSync(p, text);
    return p;
}

function runInit(args: string[]): { status: number | null; stderr: string } {
    const r = spawnSync('npx', ['tsx', CLI, 'init', ...args], {
        cwd: path.resolve(__dirname, '..', '..'), timeout: 60000, encoding: 'utf-8',
    });
    return { status: r.status, stderr: r.stderr };
}

/** Stockholm `name row` lines → name → concatenated row (markup skipped). */
function stockholmRows(text: string): Map<string, string> {
    const rows = new Map<string, string>();
    for (const line of text.split('\n')) {
        if (line.startsWith('#') || line.startsWith('//') || !line.trim()) continue;
        const [name, row] = line.trim().split(/\s+/);
        rows.set(name, (rows.get(name) ?? '') + row);
    }
    return rows;
}

const ungap = (s: string) => s.replace(/[-.~]/g, '');

describe('init --newick maps sequences to leaves by name (issue #38)', () => {
    const fasta = '>a\nm--nld--a\n>b\nm--n----h\n>c\nmthvldqea\n>d\nmtcsfv--k\n';
    const input = new Map([['a', 'mnlda'], ['b', 'mnh'], ['c', 'mthvldqea'], ['d', 'mtcsfvk']]);

    it('writes every input sequence on the leaf of the same name', () => {
        const inFile = writeTmp('four.fa', fasta);
        const outFile = path.join(tmpDir, 'four.stk');
        const { status, stderr } = runInit(['-i', inFile, '-m', PROT_MODEL, '--newick', NEWICK, '-o', outFile, '-q']);
        expect(stderr).not.toMatch(/Error/);
        expect(status).toBe(0);
        const rows = stockholmRows(fs.readFileSync(outFile, 'utf-8'));
        for (const [name, seq] of input) {
            expect(rows.has(name)).toBe(true);
            expect(ungap(rows.get(name)!).toLowerCase()).toBe(seq);
        }
        // Internal nodes carry no observed residues (only '*' placeholders).
        for (const internal of ['x', 'y', 'z']) {
            expect(rows.get(internal)).toMatch(/^[*\-]+$/);
        }
    });

    it('rejects a tree whose leaf names do not match the input names', () => {
        const inFile = writeTmp('four-e.fa', fasta.replace('>d', '>e'));
        const { status, stderr } = runInit(['-i', inFile, '-m', PROT_MODEL, '--newick', NEWICK, '-q']);
        expect(status).toBe(1);
        expect(stderr).toMatch(/not tree leaves: e/);
        expect(stderr).toMatch(/no input sequence: d/);
    });

    it('rejects duplicate input names and duplicated Newick leaf names', () => {
        const dupIn = writeTmp('dup.fa', fasta + '>a\nmnlda\n');
        const r1 = runInit(['-i', dupIn, '-m', PROT_MODEL, '--newick', NEWICK, '-q']);
        expect(r1.status).toBe(1);
        expect(r1.stderr).toMatch(/Duplicate sequence name\(s\) in input: a/);

        const dupTree = writeTmp('dup.newick', '((a:.1,b:.3)x:.2,(c:.4,a:.2)y:.1)z;\n');
        const threeFa = writeTmp('three.fa', '>a\nmnlda\n>b\nmnh\n>c\nmthvldqea\n');
        const r2 = runInit(['-i', threeFa, '-m', PROT_MODEL, '--newick', dupTree, '-q']);
        expect(r2.status).toBe(1);
        expect(r2.stderr).toMatch(/single child/);
    });
});

describe('init preserves observed ambiguity codes (issue #41)', () => {
    it('keeps X / B in the written leaf rows (unaligned and pre-aligned input)', () => {
        const unaligned = writeTmp('amb.fa', '>A\nMXLDA\n>B\nMALDH\n>C\nMQLDE\n>D\nMKLDK\n');
        const aligned = writeTmp('amb-aln.fa', '>A\nMX-LDA\n>B\nMA-LDH\n>C\nMQ-LDE\n>D\nMKBLDK\n');
        const cases: Array<[string, Record<string, string>]> = [
            [unaligned, { A: 'mxlda', B: 'maldh', C: 'mqlde', D: 'mkldk' }],
            [aligned, { A: 'mxlda', B: 'maldh', C: 'mqlde', D: 'mkbldk' }],
        ];
        for (const [inFile, expected] of cases) {
            const outFile = `${inFile}.stk`;
            const { status } = runInit(['-i', inFile, '-m', LG_MODEL, '-s', '23', '-o', outFile, '-q']);
            expect(status).toBe(0);
            const rows = stockholmRows(fs.readFileSync(outFile, 'utf-8'));
            for (const [name, seq] of Object.entries(expected)) {
                expect(ungap(rows.get(name)!)).toBe(seq);
            }
        }
    });
});
