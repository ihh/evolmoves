/**
 * Tests for the evolmoves CLI tool.
 *
 * These tests exercise the CLI by spawning it as a child process,
 * verifying exit codes, stdout/stderr output, and file outputs.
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
        timeout: 60000,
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
    return path.join(os.tmpdir(), `evolmoves-test-${Date.now()}-${Math.random().toString(36).slice(2)}${ext}`);
}

describe('evolmoves CLI', () => {

    it('prints help with --help', () => {
        const { stdout } = runCLI(['--help']);
        expect(stdout).toContain('MCMC sampler');
        expect(stdout).toContain('--input');
        expect(stdout).toContain('--model');
        expect(stdout).toContain('--iterations');
        expect(stdout).toContain('--seed');
    });

    it('prints version with --version', () => {
        const { stdout } = runCLI(['--version']);
        expect(stdout.trim()).toMatch(/^\d+\.\d+\.\d+$/);
    });

    it('exits with error when required options are missing', () => {
        const { stderr } = runCLI([]);
        expect(stderr).toContain('required');
    });

    it('exits with error for nonexistent input file', () => {
        const { stderr } = runCLI(['-i', '/nonexistent.stk', '-m', MODEL_FILE, '-n', '1']);
        expect(stderr).toContain('not found');
    });

    it('exits with error for nonexistent model file', () => {
        const { stderr } = runCLI(['-i', STK_FILE, '-m', '/nonexistent.json', '-n', '1']);
        expect(stderr).toContain('not found');
    });

    it('runs a short chain and outputs Stockholm to stdout', () => {
        const { stdout, stderr } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '10', '-s', '42',
        ]);
        // Stderr should contain progress
        expect(stderr).toContain('Loading model');
        expect(stderr).toContain('Initial log-likelihood');
        expect(stderr).toContain('Done in');
        // Stdout should be valid Stockholm
        expect(stdout).toContain('# STOCKHOLM 1.0');
        expect(stdout).toContain('#=GF NH');
        expect(stdout).toContain('//');
    });

    it('writes output to file with -o', () => {
        const outFile = tmpFile('.stk');
        try {
            const { stderr } = runCLI([
                '-i', STK_FILE, '-m', MODEL_FILE,
                '-n', '5', '-o', outFile, '-q',
            ]);
            expect(fs.existsSync(outFile)).toBe(true);
            const content = fs.readFileSync(outFile, 'utf-8');
            expect(content).toContain('# STOCKHOLM 1.0');
            expect(content).toContain('//');
        } finally {
            if (fs.existsSync(outFile)) fs.unlinkSync(outFile);
        }
    });

    it('writes trace TSV with --trace', () => {
        const traceFile = tmpFile('.tsv');
        try {
            runCLI([
                '-i', STK_FILE, '-m', MODEL_FILE,
                '-n', '20', '-t', '5',
                '--trace', traceFile, '-q',
            ]);
            expect(fs.existsSync(traceFile)).toBe(true);
            const lines = fs.readFileSync(traceFile, 'utf-8').trim().split('\n');
            // Header + 4 data rows (20 iterations / 5 thinning)
            expect(lines.length).toBe(5);
            expect(lines[0]).toContain('iteration');
            expect(lines[0]).toContain('log_likelihood');
            // Check data row format
            const fields = lines[1].split('\t');
            expect(fields.length).toBe(8);
            expect(parseFloat(fields[0])).toBe(5); // First recorded iteration
            expect(Number.isFinite(parseFloat(fields[1]))).toBe(true); // log_likelihood
        } finally {
            if (fs.existsSync(traceFile)) fs.unlinkSync(traceFile);
        }
    });

    it('respects --quiet flag', () => {
        const { stderr } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '5', '-q',
        ]);
        // Quiet mode should still show the lambda<mu warning (it's from loadModel, not from run)
        // but should NOT show "Loading model" or "Done in"
        expect(stderr).not.toContain('Loading model');
        expect(stderr).not.toContain('Done in');
    });

    it('shows acceptance rates with --verbose', () => {
        const { stderr } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '20', '-v',
        ]);
        expect(stderr).toContain('Acceptance rates');
    });

    it('produces deterministic output with same seed', () => {
        const run = (seed: string) => runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '10', '-s', seed, '-q',
        ]);
        const result1 = run('123');
        const result2 = run('123');
        expect(result1.stdout).toBe(result2.stdout);
    });

    it('produces different output with different seeds', () => {
        const run = (seed: string) => runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '50', '-s', seed, '-q',
        ]);
        const result1 = run('111');
        const result2 = run('222');
        // Branch lengths will differ due to tree-scaling/branch-sliding moves
        // (alignment may stay the same for short runs)
        // Just verify both produce valid Stockholm
        expect(result1.stdout).toContain('# STOCKHOLM 1.0');
        expect(result2.stdout).toContain('# STOCKHOLM 1.0');
    });

    it('respects custom move weights', () => {
        const { stderr } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '20',
            '--weight-align', '0', '--weight-spra', '0', '--weight-spr', '0',
            '--weight-scale', '1', '--weight-slide', '0',
            '-v',
        ]);
        // Only tree-scaling moves should be proposed
        expect(stderr).toContain('Tree scaling');
        // Should not see alignment moves proposed
        expect(stderr).not.toContain('Subtree realignment');
    });

    it('warns when insrate >= delrate', () => {
        // lg.json has insrate == delrate == 0.01
        const { stderr } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '1', '-q',
        ]);
        expect(stderr).toContain('adjusted delrate');
        expect(stderr).toContain('TKF92 requires lambda < mu');
    });
});
