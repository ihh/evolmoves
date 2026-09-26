/**
 * Issue #54 item 8: an input alignment with no residues at all (every row empty or all gaps) used to
 * be accepted — the CLI exited 0 and wrote an empty, prior-only history (a star tree with branch
 * lengths ~5 and no alignment columns).  Ingest must refuse it with a clear error (exit 1, no output).
 *
 * An INDIVIDUAL all-gap row is still accepted (a zero-length sequence is a legitimate TKF92
 * observation) — pinned by the control case.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { inputHasNoResidues } from '../evolbrew/build-run';
import { parseStockholm } from '../history';
import { parseAlphabet } from '../sequence';

const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');

function runCLI(args: string[]): { stderr: string; status: number | null } {
    const errFile = path.join(os.tmpdir(), `evolmoves-allgap-${Date.now()}-${Math.random().toString(36).slice(2)}.err`);
    const errFd = fs.openSync(errFile, 'w');
    try {
        const result = spawnSync('npx', ['tsx', CLI, ...args], {
            timeout: 120000, cwd: path.resolve(__dirname, '..', '..'), stdio: ['ignore', 'ignore', errFd],
        });
        return { stderr: fs.readFileSync(errFile, 'utf-8'), status: result.status };
    } finally {
        fs.closeSync(errFd);
        try { fs.unlinkSync(errFile); } catch { /* best-effort */ }
    }
}

let dir: string;
beforeEach(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evolmoves-allgap-')); });
afterEach(() => fs.rmSync(dir, { recursive: true, force: true }));

function runOn(name: string, content: string, extra: string[] = []) {
    const input = path.join(dir, name);
    fs.writeFileSync(input, content);
    const out = path.join(dir, 'out.stk');
    const res = runCLI(['mcmc', '-i', input, '--alphabet', 'dna', '-n', '5', '-s', '1', '-o', out, ...extra]);
    return { ...res, wroteOutput: fs.existsSync(out) };
}

describe('all-gap input is refused at ingest (issue #54 item 8)', () => {
    it('inputHasNoResidues: pure predicate', () => {
        const stk = '# STOCKHOLM 1.0\n#=GF NH ((a:.1,b:.1):.1,c:.1);\na AC\nb --\nc A-\n//\n';
        const { history } = parseStockholm(stk, parseAlphabet('ACGT'), '-');
        expect(inputHasNoResidues([{ name: 'a', row: '--' }, { name: 'b', row: '..' }, { name: 'c', row: '~-' }], history)).toBe(true);
        expect(inputHasNoResidues([{ name: 'a', row: '-A' }, { name: 'b', row: '--' }, { name: 'c', row: '--' }], history)).toBe(false);
        // Non-leaf / unknown rows are ignored (a joint-history file's internal placeholder rows).
        expect(inputHasNoResidues([{ name: 'a', row: '--' }, { name: 'b', row: '--' }, { name: 'c', row: '--' },
            { name: 'anc', row: '**' }], history)).toBe(true);
        // No leaf row matched: fall back to the parsed leaf sequences (here non-empty ⇒ not refused).
        expect(inputHasNoResidues([{ name: 'zzz', row: '--' }], history)).toBe(false);
    });

    it('refuses an all-gap aligned FASTA (tree-less path)', () => {
        const r = runOn('allgap.fa', '>a\n----\n>b\n----\n>c\n----\n');
        expect(r.status).toBe(1);
        expect(r.stderr).toMatch(/contains no residues/);
        expect(r.wroteOutput).toBe(false);
    }, 120000);

    it('refuses an all-gap Stockholm with a tree', () => {
        const r = runOn('allgap.stk', '# STOCKHOLM 1.0\n#=GF NH ((a:.1,b:.1):.1,c:.1);\na ----\nb ----\nc ----\n//\n');
        expect(r.status).toBe(1);
        expect(r.stderr).toMatch(/contains no residues/);
        expect(r.wroteOutput).toBe(false);
    }, 120000);

    it('refuses an all-gap Stockholm under the fixed-alignment (gaps-as-missing) profile too', () => {
        const r = runOn('allgap-monk.stk', '# STOCKHOLM 1.0\n#=GF NH ((a:.1,b:.1):.1,c:.1);\na ----\nb ----\nc ----\n//\n',
            ['--electric-monk']);
        expect(r.status).toBe(1);
        expect(r.stderr).toMatch(/contains no residues/);
        expect(r.wroteOutput).toBe(false);
    }, 120000);

    it('still accepts an alignment where only ONE row is all gaps', () => {
        const r = runOn('onegap.fa', '>a\nACGT\n>b\n----\n>c\nACGA\n');
        expect(r.stderr).not.toMatch(/contains no residues/);
        expect(r.status).toBe(0);
        expect(r.wroteOutput).toBe(true);
    }, 120000);
});
