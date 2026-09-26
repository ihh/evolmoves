/**
 * #39 — `mcmc --resume` must preserve the WHOLE observation history, and burn-in must be
 * SEAMLESS across a resume: a checkpointed-then-resumed run behaves as one continuous run.
 *
 *   - the scalar trace (--trace) and the Stockholm sample trace (--samples) are CONTINUED,
 *     not truncated: one header, the pre-checkpoint rows kept, iteration numbering continuous;
 *   - fixed --burn-in is judged on the ABSOLUTE iteration index, so a checkpoint taken before
 *     burn-in ends discards only the REMAINING burn-in, and one taken after discards none;
 *   - --auto-burn-in computes its cut over the WHOLE combined trace (the checkpoint carries the
 *     pre-checkpoint records), so the cut lands where an uninterrupted run's would;
 *   - an adaptive operator's burn-in adaptation window straddling the checkpoint continues
 *     bit-for-bit (the snapshot carries the mid-window counters).
 *
 * The gate: straight N iterations == N/2 --checkpoint + --resume N/2, byte-identical trace,
 * samples and final history.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';

const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const TEST_DATA = path.resolve(__dirname, '__data__');
const STK_FILE = path.join(TEST_DATA, 'test.stk');
const MODEL_FILE = path.join(TEST_DATA, 'lg.json');

function runCLI(args: string[]): { stderr: string; status: number | null } {
    const r = spawnSync('npx', ['tsx', CLI, ...args], {
        encoding: 'utf-8', timeout: 120000, cwd: path.resolve(__dirname, '..', '..'),
    });
    return { stderr: (r.stderr || '').toString(), status: r.status };
}

let dir: string;
beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evolmoves-resume-trace-')); });
afterAll(() => { fs.rmSync(dir, { recursive: true, force: true }); });

const read = (f: string) => fs.readFileSync(f, 'utf-8');
const nRecords = (sto: string) => (sto.match(/^# STOCKHOLM/gm) ?? []).length;

/** Straight N vs N/2 + resume N/2; returns the outputs of both for comparison. */
function straightVsSplit(tag: string, extra: string[], N: number, first: number, seed = 13): {
    straight: Record<string, string>; split: Record<string, string>;
} {
    const base = ['-i', STK_FILE, '-m', MODEL_FILE, '-s', String(seed), '-t', '1', '-q', ...extra];
    const f = (k: string) => path.join(dir, `${tag}-${k}`);
    const s = runCLI([...base, '-n', String(N), '-o', f('s.sto'), '--trace', f('s.tsv'), '--samples', f('s.samples')]);
    expect(s.status).toBe(0);
    const common = ['--trace', f('p.tsv'), '--samples', f('p.samples')];
    const a = runCLI([...base, '-n', String(first), '--checkpoint', f('ck.json'), '--snapshot-interval', '1000', ...common]);
    expect(a.status).toBe(0);
    const b = runCLI([...base, '-n', String(N - first), '--resume', f('ck.json'), '-o', f('p.sto'), ...common]);
    expect(b.status).toBe(0);
    return {
        straight: { out: read(f('s.sto')), trace: read(f('s.tsv')), samples: read(f('s.samples')) },
        split: { out: read(f('p.sto')), trace: read(f('p.tsv')), samples: read(f('p.samples')) },
    };
}

describe('#39 — --resume continues the trace + samples (seamless burn-in)', () => {
    it('issue repro: two 5-iteration segments keep all 10 rows / records, one header', () => {
        const trace = path.join(dir, 'r.tsv');
        const samples = path.join(dir, 'r.stk');
        const ck = path.join(dir, 'r.json');
        const common = ['-i', STK_FILE, '-m', MODEL_FILE, '-s', '13', '-t', '1', '-n', '5', '-q',
            '--checkpoint', ck, '--snapshot-interval', '1', '--trace', trace, '--samples', samples];
        expect(runCLI([...common, '-o', path.join(dir, 'r1.sto')]).status).toBe(0);
        expect(runCLI([...common, '--resume', ck, '-o', path.join(dir, 'r2.sto')]).status).toBe(0);
        const lines = read(trace).trim().split('\n');
        expect(lines.length).toBe(11);
        expect(lines.filter((l) => l.startsWith('iteration')).length).toBe(1);
        expect(lines.slice(1).map((l) => Number(l.split('\t')[0]))).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        expect(nRecords(read(samples))).toBe(10);
    }, 120000);

    it('fixed --burn-in finished BEFORE the checkpoint: straight == split', () => {
        const { straight, split } = straightVsSplit('b8', ['-b', '8'], 40, 20);
        expect(split.trace).toBe(straight.trace);
        expect(split.samples).toBe(straight.samples);
        expect(split.out).toBe(straight.out);
        expect(Number(straight.trace.split('\n')[1].split('\t')[0])).toBe(9);
    }, 150000);

    it('fixed --burn-in still running AT the checkpoint: only the remaining burn-in is discarded', () => {
        const { straight, split } = straightVsSplit('b28', ['-b', '28'], 40, 20);
        expect(split.trace).toBe(straight.trace);
        expect(split.samples).toBe(straight.samples);
        expect(split.out).toBe(straight.out);
        expect(straight.trace.trim().split('\n').length).toBe(1 + 12);
    }, 150000);

    it('--auto-burn-in: combined cut LATER than the first segment\'s (falls into the resumed part)', () => {
        // seed 13: the first 20 iterations alone cut 1 of 17 records; the whole 40 cut 18 of 37.
        const { straight, split } = straightVsSplit('ab13', ['--auto-burn-in', '-b', '3'], 40, 20, 13);
        expect(split.trace).toBe(straight.trace);
        expect(split.samples).toBe(straight.samples);
        expect(split.out).toBe(straight.out);
    }, 150000);

    it('--auto-burn-in: combined cut EARLIER than the first segment\'s (records the first segment trimmed come back)', () => {
        // seed 5: the first 20 iterations alone cut 4 of 17 records; the whole 40 cut 0 — so the
        // resumed output needs pre-checkpoint records the first segment's files no longer hold.
        const { straight, split } = straightVsSplit('ab5', ['--auto-burn-in', '-b', '3'], 40, 20, 5);
        expect(split.trace).toBe(straight.trace);
        expect(split.samples).toBe(straight.samples);
        expect(nRecords(split.samples)).toBe(37);
    }, 150000);

    it('adaptive op whose burn-in adaptation window straddles the checkpoint stays bit-identical', () => {
        // --sample-indel's slides adapt every 100 iterations during burn-in.  With -b 250 the
        // checkpoint at iteration 160 lands part-way through burn-in AND mid-window, so the
        // resumed adapt at iteration 200 must also see the window's pre-checkpoint counts.
        const { straight, split } = straightVsSplit('adapt', ['--sample-indel', '-b', '250'], 300, 160);
        expect(split.trace).toBe(straight.trace);
        expect(split.samples).toBe(straight.samples);
        expect(split.out).toBe(straight.out);
    }, 150000);

    it('refuses a resume under a different --burn-in', () => {
        const ck = path.join(dir, 'bb.json');
        const base = ['-i', STK_FILE, '-m', MODEL_FILE, '-s', '13', '-t', '1', '-q', '-n', '5'];
        expect(runCLI([...base, '-b', '2', '--checkpoint', ck]).status).toBe(0);
        const r = runCLI([...base, '-b', '4', '--resume', ck]);
        expect(r.status).not.toBe(0);
        expect(r.stderr).toMatch(/different run|burn-in/i);
    }, 120000);
});
