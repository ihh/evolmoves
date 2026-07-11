/**
 * End-to-end CLI wiring for the trace/diagnostics dashboard: `evolmoves mcmc
 * --trace-dashboard <file.html>` (the F4.6 task-#26 deferral).
 *
 * The RENDERER itself is unit-pinned by `trace-dashboard.test.ts`; this file pins the
 * CLI FLAG — that spawning the `mcmc` command with the flag writes a self-contained
 * HTML file (no external network reference, data blob present, per-parameter traces
 * captured when a parameter is sampled), and that omitting the flag writes nothing.
 */
import { spawnSync, SpawnSyncOptions } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';

const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const TEST_DATA = path.resolve(__dirname, '__data__');
const STK_FILE = path.join(TEST_DATA, 'test.stk');
const MODEL_FILE = path.join(TEST_DATA, 'lg.json');

function runCLI(args: string[], opts: SpawnSyncOptions = {}): { stdout: string; stderr: string; status: number | null } {
    const result = spawnSync('npx', ['tsx', CLI, ...args], {
        encoding: 'utf-8',
        timeout: 90000,
        cwd: path.resolve(__dirname, '..', '..'),
        ...opts,
    });
    return {
        stdout: (result.stdout || '').toString(),
        stderr: (result.stderr || '').toString(),
        status: result.status,
    };
}

function tmpFile(ext: string): string {
    return path.join(os.tmpdir(), `evolmoves-dash-${Date.now()}-${Math.random().toString(36).slice(2)}${ext}`);
}

describe('evolmoves CLI — --trace-dashboard', () => {
    it('writes a self-contained HTML dashboard with the trace embedded', () => {
        const htmlFile = tmpFile('.html');
        try {
            runCLI([
                '-i', STK_FILE, '-m', MODEL_FILE,
                '-n', '80', '-s', '3', '-t', '4',
                '--trace-dashboard', htmlFile, '-q',
            ]);

            expect(fs.existsSync(htmlFile)).toBe(true);
            const html = fs.readFileSync(htmlFile, 'utf-8');

            // Self-contained document.
            expect(html.startsWith('<!DOCTYPE html>')).toBe(true);
            expect(html).toContain('</html>');
            expect(html).toContain('<style>');
            expect(html).toContain('<canvas');
            expect(html).toContain('id="trace-data"');

            // No external network references (offline / reproducibility).
            expect(/\bsrc\s*=/.test(html)).toBe(false);
            expect(/\bhref\s*=/.test(html)).toBe(false);
            expect(/https?:\/\//.test(html)).toBe(false);

            // The embedded blob carries a real per-iteration logL trace.
            const m = html.match(/id="trace-data">\s*([\s\S]*?)\s*<\/script>/);
            expect(m).not.toBeNull();
            const data = JSON.parse(m![1].replace(/\\u003c/g, '<'));
            expect(Array.isArray(data.logLikelihoods)).toBe(true);
            expect(data.logLikelihoods.length).toBeGreaterThan(0);
            expect(data.moves.length).toBeGreaterThan(0);   // acceptance tallies present
        } finally {
            if (fs.existsSync(htmlFile)) fs.unlinkSync(htmlFile);
        }
    }, 120000);

    it('captures per-parameter scalar traces when a parameter is sampled (--sample-indel)', () => {
        const htmlFile = tmpFile('.html');
        try {
            runCLI([
                '-i', STK_FILE, '-m', MODEL_FILE,
                '-n', '80', '-s', '5', '-t', '4',
                '--sample-indel', '--weight-indel-rate', '5',
                '--trace-dashboard', htmlFile, '-q',
            ]);
            expect(fs.existsSync(htmlFile)).toBe(true);
            const html = fs.readFileSync(htmlFile, 'utf-8');
            const m = html.match(/id="trace-data">\s*([\s\S]*?)\s*<\/script>/)!;
            const data = JSON.parse(m[1].replace(/\\u003c/g, '<'));
            // The sampled indel rates should surface as at least one scalar param series.
            expect(Array.isArray(data.params)).toBe(true);
            expect(data.params.length).toBeGreaterThan(0);
            expect(data.params[0].values.length).toBe(data.logLikelihoodThinned.length);
        } finally {
            if (fs.existsSync(htmlFile)) fs.unlinkSync(htmlFile);
        }
    }, 120000);

    it('writes nothing when the flag is absent', () => {
        const htmlFile = tmpFile('.html');
        runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '40', '-s', '3', '-t', '4', '-q',
        ]);
        expect(fs.existsSync(htmlFile)).toBe(false);
    }, 120000);
});
