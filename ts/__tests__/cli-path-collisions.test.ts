/**
 * #45 — the `mcmc` CLI refuses path collisions BEFORE opening any sink: an output that is the same
 * file as an input (which would destroy the input), or two outputs sharing a file (one requested
 * artifact would silently overwrite the other).  `--checkpoint` == `--resume` stays allowed.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';
import { findPathCollision } from '../cli/path-collisions';

const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const TEST_DATA = path.resolve(__dirname, '__data__');
const STK_FILE = path.join(TEST_DATA, 'test.stk');
const MODEL_FILE = path.join(TEST_DATA, 'lg.json');

function runCLI(args: string[], cwd = path.resolve(__dirname, '..', '..')): { stderr: string; status: number | null } {
    const r = spawnSync('npx', ['tsx', CLI, ...args], { encoding: 'utf-8', timeout: 120000, cwd });
    return { stderr: (r.stderr || '').toString(), status: r.status };
}

let dir: string;
beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evolmoves-paths-')); });
afterAll(() => { fs.rmSync(dir, { recursive: true, force: true }); });

const BASE = ['-m', MODEL_FILE, '-n', '4', '-t', '1', '-b', '0', '-s', '42', '-q'];

describe('#45 — CLI path collisions are refused before any sink is opened', () => {
    it('--trace equal to the input is refused and the input is left intact', () => {
        const input = path.join(dir, 'input-copy.stk');
        fs.copyFileSync(STK_FILE, input);
        const before = fs.readFileSync(input, 'utf-8');
        const r = runCLI(['-i', input, ...BASE, '--trace', input, '-o', path.join(dir, 'final.stk')]);
        expect(r.status).toBe(1);
        expect(r.stderr).toMatch(/--trace .*same file as the input -i\/--input/);
        expect(fs.readFileSync(input, 'utf-8')).toBe(before);
        expect(fs.existsSync(path.join(dir, 'final.stk'))).toBe(false);
    }, 60000);

    it('an output aliasing the input through a different spelling (relative, ./, ..) is refused', () => {
        const input = path.join(dir, 'alias.stk');
        fs.copyFileSync(STK_FILE, input);
        const before = fs.readFileSync(input, 'utf-8');
        const r = runCLI(['-i', 'alias.stk', ...BASE, '-o', `./sub/../alias.stk`], dir);
        expect(r.status).toBe(1);
        expect(r.stderr).toMatch(/same file as the input/);
        expect(fs.readFileSync(input, 'utf-8')).toBe(before);
    }, 60000);

    it('--trace equal to --samples is refused (no output written)', () => {
        const combined = path.join(dir, 'combined.out');
        const r = runCLI(['-i', STK_FILE, ...BASE, '--trace', combined, '--samples', combined, '-o', path.join(dir, 'final-2.stk')]);
        expect(r.status).toBe(1);
        expect(r.stderr).toMatch(/--trace and --samples both write to/);
        expect(fs.existsSync(combined)).toBe(false);
    }, 60000);

    it('--manifest equal to the model file is refused (the manifest is the first sink)', () => {
        const model = path.join(dir, 'model-copy.json');
        fs.copyFileSync(MODEL_FILE, model);
        const before = fs.readFileSync(model, 'utf-8');
        const r = runCLI(['-i', STK_FILE, '-m', model, '-n', '4', '-q', '--manifest', model]);
        expect(r.status).toBe(1);
        expect(fs.readFileSync(model, 'utf-8')).toBe(before);
    }, 60000);

    it('a per-plugin <output>.<name>.tsv report sidecar may not overwrite an input', () => {
        // --rate4site writes <output>.rate4site.tsv; here that path is the --dates input.
        const out = path.join(dir, 'r4s.sto');
        const dates = `${out}.rate4site.tsv`;
        fs.writeFileSync(dates, 'a\t2000\nb\t2000\nc\t2000\nd\t2000\n');
        const before = fs.readFileSync(dates, 'utf-8');
        const r = runCLI(['-i', STK_FILE, ...BASE, '--rate4site', '--dates', dates, '-o', out]);
        expect(r.status).toBe(1);
        expect(r.stderr).toMatch(/rate4site report .*same file as the input --dates/);
        expect(fs.readFileSync(dates, 'utf-8')).toBe(before);
    }, 60000);

    it('--checkpoint and --resume sharing one file is still allowed', () => {
        const ck = path.join(dir, 'chain.json');
        expect(runCLI(['-i', STK_FILE, ...BASE, '--checkpoint', ck]).status).toBe(0);
        const r = runCLI(['-i', STK_FILE, ...BASE, '--checkpoint', ck, '--resume', ck, '-o', path.join(dir, 'resumed.stk')]);
        expect(r.status).toBe(0);
    }, 120000);
});

describe('findPathCollision', () => {
    it('allows distinct paths and shared inputs; flags input/output and output/output clashes', () => {
        expect(findPathCollision([{ label: 'A', path: 'x' }, { label: 'B', path: 'x' }], [{ label: 'O', path: 'y' }], [], '/tmp')).toBeNull();
        expect(findPathCollision([{ label: 'A', path: 'x' }], [{ label: 'O', path: '/tmp/x' }], [], '/tmp')).toMatch(/O .*same file as the input A/);
        expect(findPathCollision([], [{ label: 'O1', path: 'y' }, { label: 'O2', path: './y' }], [], '/tmp')).toMatch(/O1 and O2 both write/);
        expect(findPathCollision([{ label: 'R', path: 'c' }], [{ label: 'C', path: 'c' }], [['R', 'C']], '/tmp')).toBeNull();
    });
});
