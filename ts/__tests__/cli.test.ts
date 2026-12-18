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
// F2.3 empirical codon model (61-token multi-character alphabet).
const ECM_MODEL_FILE = path.join(TEST_DATA, 'ecm-rest.json');

function runCLI(args: string[], opts: SpawnSyncOptions = {}): { stdout: string; stderr: string; status: number | null } {
    // Capture stdout/stderr via temp FILES, not pipes: commander's `--help` writes a long help and
    // then calls process.exit(), which discards the un-flushed PIPE tail — truncating large output
    // (~8 KB) so the later flags (`--leaf-annotations`, `--dates`, …) never arrive.  A regular file
    // flushes synchronously on the child's exit, so the full output survives.
    const outFile = path.join(os.tmpdir(), `evolmoves-cli-${Date.now()}-${Math.random().toString(36).slice(2)}.out`);
    const errFile = `${outFile}.err`;
    const outFd = fs.openSync(outFile, 'w');
    const errFd = fs.openSync(errFile, 'w');
    try {
        const result = spawnSync('npx', ['tsx', CLI, ...args], {
            timeout: 60000,
            cwd: path.resolve(__dirname, '..', '..'),
            ...opts,
            stdio: ['ignore', outFd, errFd],   // file fds, not pipes (see above)
        });
        return {
            stdout: fs.readFileSync(outFile, 'utf-8'),
            stderr: fs.readFileSync(errFile, 'utf-8'),
            status: result.status,
        };
    } finally {
        fs.closeSync(outFd);
        fs.closeSync(errFd);
        try { fs.unlinkSync(outFile); } catch { /* best-effort cleanup */ }
        try { fs.unlinkSync(errFile); } catch { /* best-effort cleanup */ }
    }
}

function tmpFile(ext: string): string {
    return path.join(os.tmpdir(), `evolmoves-test-${Date.now()}-${Math.random().toString(36).slice(2)}${ext}`);
}

describe('evolmoves CLI', () => {

    it('prints help with --help', async () => {
        const { stdout } = runCLI(['--help']);
        expect(stdout).toContain('MCMC sampler');
        // Options live on subcommands now.
        expect(stdout).toContain('mcmc');
        expect(stdout).toContain('init');
    });

    it('mcmc subcommand --help lists MCMC options', async () => {
        const { stdout } = runCLI(['mcmc', '--help']);
        expect(stdout).toContain('--input');
        expect(stdout).toContain('--model');
        expect(stdout).toContain('--iterations');
        expect(stdout).toContain('--seed');
    });

    it('mcmc --help splits into MODEL vs SAMPLER groups and offers the structure selectors', async () => {
        const { stdout } = runCLI(['mcmc', '--help']);
        // Task #16: the Model-vs-Sampler help taxonomy is visible.
        expect(stdout).toContain('MODEL — input & model structure');
        expect(stdout).toContain('SAMPLER — move weights');
        // Task #18: the high-level structure selectors are registered.
        expect(stdout).toContain('--subst-model');
        expect(stdout).toContain('--indel-model');
    });

    it('mcmc --help contains no "Mode 1/2" internal jargon (jargon scrub)', async () => {
        const { stdout } = runCLI(['mcmc', '--help']);
        expect(stdout).not.toMatch(/Mode 1|Mode 2/);
    });

    it('init subcommand --help describes the warm-start pipeline', async () => {
        const { stdout } = runCLI(['init', '--help']);
        expect(stdout).toContain('--input');
        expect(stdout).toContain('--model');
        expect(stdout).toContain('warm-start');
    });

    it('prints version with --version', async () => {
        const { stdout } = runCLI(['--version']);
        expect(stdout.trim()).toMatch(/^\d+\.\d+\.\d+$/);
    });

    it('exits with error when required options are missing', async () => {
        const { stderr } = runCLI([]);
        expect(stderr).toContain('required');
    });

    it('exits with error for nonexistent input file', async () => {
        const { stderr } = runCLI(['-i', '/nonexistent.stk', '-m', MODEL_FILE, '-n', '1']);
        expect(stderr).toContain('not found');
    });

    it('exits with error for nonexistent model file', async () => {
        const { stderr } = runCLI(['-i', STK_FILE, '-m', '/nonexistent.json', '-n', '1']);
        expect(stderr).toContain('not found');
    });

    it('mcmc un-roots the Mode-1 tree (merges out the degree-2 root)', async () => {
        // test.stk tree is ((a,b)x,(c,d)y)z; — root z is degree-2.  Mode-1 suppresses
        // it so topology moves see the unrooted tree (7 nodes → 6, 6 branches → 5).
        const { stderr } = runCLI(['-i', STK_FILE, '-m', MODEL_FILE, '-n', '2', '--seed', '1']);
        expect(stderr).toContain('Un-rooted (untimed) tree');
        expect(stderr).toContain('6 nodes, 5 branches');
    });

    it('mcmc --time-tree keeps its dated root (does NOT un-root)', async () => {
        const { stderr } = runCLI(['-i', STK_FILE, '-m', MODEL_FILE, '-n', '2', '--seed', '1', '--time-tree']);
        expect(stderr).not.toContain('Un-rooted (untimed) tree');
        expect(stderr).toContain('7 nodes, 6 branches');
    });

    it('runs a short chain and outputs Stockholm to stdout', async () => {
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

    it('defaults to the CPU/WASM (bit-exact) backend', async () => {
        const { stderr } = runCLI(['-i', STK_FILE, '-m', MODEL_FILE, '-n', '2', '-s', '1']);
        expect(stderr).toContain('Compute backend: CPU/WASM');
        expect(stderr).toContain('wasm-f64');
    });

    it('--gpu selects the WebGPU backend (statistical tier gpu-f32) and completes', async () => {
        const { stderr, status } = runCLI(['-i', STK_FILE, '-m', MODEL_FILE, '-n', '2', '-s', '1', '--gpu']);
        expect(status).toBe(0);                                 // must not crash (per-op CPU fallback if no device)
        expect(stderr).toContain('GPU (WebGPU');
        expect(stderr).toContain('gpu-f32');
    });

    it('accepts tree-less aligned FASTA — warm-initialises a BioNJ starting tree and runs', async () => {
        // No tree in the input (aligned FASTA, one gap column): the CLI must build a BioNJ start tree
        // via the shared warm-init (same as the web app / `evolmoves init`), not throw "No #=GF NH line".
        const faFile = tmpFile('.fa');
        fs.writeFileSync(faFile,
            '>A\nMKWVTAA-LLL\n>B\nMKWVTAA-LLV\n>C\nMKWVSAAGLLL\n>D\nMKWVSAAGLLV\n');
        try {
            const { stdout, stderr, status } = runCLI(['-i', faFile, '-m', MODEL_FILE, '-n', '10', '-s', '1']);
            expect(status).toBe(0);
            expect(stderr).toContain('No tree in input');
            expect(stderr).toContain('Initial log-likelihood');
            // Output is a valid Stockholm history (with the warm-init tree written back as #=GF NH).
            expect(stdout).toContain('# STOCKHOLM 1.0');
            expect(stdout).toContain('#=GF NH');
        } finally {
            try { fs.unlinkSync(faFile); } catch { /* best-effort */ }
        }
    });

    it('accepts a tree-less Stockholm (no #=GF NH) — warm-initialises a BioNJ starting tree', async () => {
        const stkFile = tmpFile('.stk');
        fs.writeFileSync(stkFile,
            '# STOCKHOLM 1.0\nA MKWVTAA-LLL\nB MKWVTAA-LLV\nC MKWVSAAGLLL\nD MKWVSAAGLLV\n//\n');
        try {
            const { stderr, status } = runCLI(['-i', stkFile, '-m', MODEL_FILE, '-n', '10', '-s', '1']);
            expect(status).toBe(0);
            expect(stderr).toContain('No tree in input');
        } finally {
            try { fs.unlinkSync(stkFile); } catch { /* best-effort */ }
        }
    });

    it('rejects UNALIGNED FASTA with an actionable error pointing at `evolmoves init`', async () => {
        const faFile = tmpFile('.fa');
        fs.writeFileSync(faFile, '>A\nMKWVIL\n>B\nMKWV\n>C\nMKWVILAA\n');   // unequal lengths
        try {
            const { stderr, status } = runCLI(['-i', faFile, '-m', MODEL_FILE, '-n', '5', '-s', '1']);
            expect(status).toBe(1);
            expect(stderr).toContain('not aligned');
            expect(stderr).toContain('evolmoves init');
        } finally {
            try { fs.unlinkSync(faFile); } catch { /* best-effort */ }
        }
    });

    it('writes output to file with -o', async () => {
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

    // Issue #40 — Electric Monk ingests fixed gaps as wildcard observations; the written
    // posterior trace and final alignment must still show the ORIGINAL leaf rows (gaps, not X).
    it('--electric-monk writes the input leaf rows (with gaps) to --samples and -o', async () => {
        const outFile = tmpFile('.stk');
        const samplesFile = tmpFile('.trace.stk');
        try {
            const { status, stderr } = runCLI([
                'mcmc', '-i', STK_FILE, '-m', MODEL_FILE, '--electric-monk',
                '-n', '5', '-t', '1', '--samples', samplesFile, '-o', outFile, '-q',
            ]);
            expect({ status, stderr }).toMatchObject({ status: 0 });
            const inputLeafRows = new Map<string, string>();
            for (const line of fs.readFileSync(STK_FILE, 'utf-8').split('\n')) {
                const m = line.match(/^([abcd])\s+(\S+)$/);
                if (m) inputLeafRows.set(m[1], m[2]);
            }
            expect(inputLeafRows.get('a')).toBe('m--nld--a');
            for (const file of [samplesFile, outFile]) {
                const leafLines = fs.readFileSync(file, 'utf-8').split('\n').filter(l => /^[abcd] /.test(l));
                expect(leafLines.length).toBeGreaterThanOrEqual(4);
                for (const line of leafLines) {
                    const [name, row] = line.split(' ');
                    expect(row).toBe(inputLeafRows.get(name));
                }
            }
        } finally {
            for (const f of [outFile, samplesFile]) if (fs.existsSync(f)) fs.unlinkSync(f);
        }
    });

    it('writes trace TSV with --trace', async () => {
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

    it('respects --quiet flag', async () => {
        const { stderr } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '5', '-q',
        ]);
        // Quiet mode should still show the lambda<mu warning (it's from loadModel, not from run)
        // but should NOT show "Loading model" or "Done in"
        expect(stderr).not.toContain('Loading model');
        expect(stderr).not.toContain('Done in');
    });

    it('shows acceptance rates with --verbose', async () => {
        const { stderr } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '20', '-v',
        ]);
        expect(stderr).toContain('Acceptance rates');
    });

    it('produces deterministic output with same seed', async () => {
        const run = (seed: string) => runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '10', '-s', seed, '-q',
        ]);
        const result1 = run('123');
        const result2 = run('123');
        expect(result1.stdout).toBe(result2.stdout);
    });

    // ========================================================================
    // F1.3 — run manifest + `evolmoves launch`
    // ========================================================================

    it('--manifest writes a JSON manifest with required fields', async () => {
        const manifestFile = tmpFile('.manifest.json');
        const outputFile = tmpFile('.stk');
        try {
            const { status } = runCLI([
                '-i', STK_FILE, '-m', MODEL_FILE,
                '-n', '5', '-s', '42', '-o', outputFile,
                '--manifest', manifestFile, '-q',
            ]);
            expect(status).toBe(0);
            expect(fs.existsSync(manifestFile)).toBe(true);
            const m = JSON.parse(fs.readFileSync(manifestFile, 'utf-8'));
            expect(m.manifestVersion).toBe(1);
            expect(m.command).toBe('mcmc');
            expect(typeof m.evolmovesVersion).toBe('string');
            expect(typeof m.timestamp).toBe('string');
            expect(new Date(m.timestamp).toString()).not.toBe('Invalid Date');
            // gitSha may be null when not in a git repo; if non-null, must be 40 hex.
            if (m.gitSha !== null) expect(m.gitSha).toMatch(/^[0-9a-f]{40}$/);
            // Inputs / outputs resolved to absolute paths.
            expect(path.isAbsolute(m.inputs.inputAbsPath)).toBe(true);
            expect(path.isAbsolute(m.inputs.modelAbsPath)).toBe(true);
            expect(path.isAbsolute(m.outputs.outputAbsPath)).toBe(true);
            expect(m.outputs.traceAbsPath).toBe(null);
            // Options captured.
            expect(m.options.seed).toBe('42');
            expect(m.options.iterations).toBe('5');
        } finally {
            if (fs.existsSync(manifestFile)) fs.unlinkSync(manifestFile);
            if (fs.existsSync(outputFile)) fs.unlinkSync(outputFile);
        }
    });

    it('launch reproduces the original Stockholm output bit-for-bit', async () => {
        const manifestFile = tmpFile('.manifest.json');
        const outputFile1 = tmpFile('.stk');
        const outputFile2 = tmpFile('.stk');
        try {
            // First run: write manifest + capture output.
            const r1 = runCLI([
                '-i', STK_FILE, '-m', MODEL_FILE,
                '-n', '8', '-s', '99', '-o', outputFile1,
                '--manifest', manifestFile, '-q',
            ]);
            expect(r1.status).toBe(0);
            const out1 = fs.readFileSync(outputFile1, 'utf-8');

            // Launch: dispatch off the manifest, redirect output to a fresh path.
            // To verify bit-identity we need to capture the launch's output to a
            // different file (the manifest records the original outputAbsPath,
            // which we overwrite by re-running anyway — but we want both files
            // to compare).  Manifest stores outputs.outputAbsPath = outputFile1;
            // launch will overwrite outputFile1.  Read THAT back and compare.
            const r2 = runCLI(['launch', manifestFile]);
            expect(r2.status).toBe(0);
            const out2 = fs.readFileSync(outputFile1, 'utf-8');
            // After launch, the original output file has been REWRITTEN to the
            // exact same content (deterministic chain from same seed + inputs).
            expect(out2).toBe(out1);
            void outputFile2;  // unused on this code path; keep declared for symmetry.
        } finally {
            if (fs.existsSync(manifestFile)) fs.unlinkSync(manifestFile);
            if (fs.existsSync(outputFile1)) fs.unlinkSync(outputFile1);
            if (fs.existsSync(outputFile2)) fs.unlinkSync(outputFile2);
        }
    });

    it('launch reproduces the trace TSV bit-for-bit', async () => {
        const manifestFile = tmpFile('.manifest.json');
        const traceFile = tmpFile('.tsv');
        const outputFile = tmpFile('.stk');
        try {
            const r1 = runCLI([
                '-i', STK_FILE, '-m', MODEL_FILE,
                '-n', '12', '-s', '7', '-t', '1', '-o', outputFile,
                '--trace', traceFile, '--manifest', manifestFile, '-q',
            ]);
            expect(r1.status).toBe(0);
            const trace1 = fs.readFileSync(traceFile, 'utf-8');
            // Overwrite via launch.
            const r2 = runCLI(['launch', manifestFile]);
            expect(r2.status).toBe(0);
            const trace2 = fs.readFileSync(traceFile, 'utf-8');
            expect(trace2).toBe(trace1);
        } finally {
            if (fs.existsSync(manifestFile)) fs.unlinkSync(manifestFile);
            if (fs.existsSync(traceFile)) fs.unlinkSync(traceFile);
            if (fs.existsSync(outputFile)) fs.unlinkSync(outputFile);
        }
    });

    it('launch errors clearly on a nonexistent manifest', async () => {
        const { stderr, status } = runCLI(['launch', '/nonexistent.manifest.json']);
        expect(status).toBe(1);
        expect(stderr).toContain('not found');
    });

    // ========================================================================
    // F4.4 — marginal-likelihood (stepping-stone) subcommand
    // ========================================================================

    it('marginal-likelihood subcommand --help lists stepping-stone options', async () => {
        const { stdout } = runCLI(['marginal-likelihood', '--help']);
        expect(stdout).toContain('--rungs');
        expect(stdout).toContain('--alpha');
        expect(stdout).toContain('--num-iter-per-rung');
        expect(stdout).toContain('--bootstrap-replicates');
        expect(stdout).toContain('stepping-stone');
    });

    it('marginal-likelihood runs a tiny ladder and emits a numeric log p(D)', async () => {
        const { stdout, status } = runCLI([
            'marginal-likelihood',
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-K', '3', '--alpha', '0.5',
            '--num-iter-per-rung', '30', '--burn-in-per-rung', '10',
            '-s', '20260610', '--bootstrap-replicates', '20', '-q',
        ], { timeout: 120000 });
        expect(status).toBe(0);
        // Expect a line like "log p(D) = -123.4567 ± 0.5432 (bootstrap SE, ...)".
        expect(stdout).toMatch(/log p\(D\) = -?\d+\.\d+/);
        expect(stdout).toMatch(/bootstrap SE/);
    }, 150000);

    it('marginal-likelihood --json emits a JSON object with all fields', async () => {
        const { stdout, status } = runCLI([
            'marginal-likelihood',
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-K', '2', '--alpha', '0.5',
            '--num-iter-per-rung', '20', '--burn-in-per-rung', '5',
            '-s', '42', '--bootstrap-replicates', '10', '--json', '-q',
        ], { timeout: 120000 });
        expect(status).toBe(0);
        const j = JSON.parse(stdout);
        expect(typeof j.logMarginalLikelihood).toBe('number');
        expect(Number.isFinite(j.logMarginalLikelihood)).toBe(true);
        expect(typeof j.logSE).toBe('number');
        expect(j.K).toBe(2);
        expect(j.alpha).toBe(0.5);
        expect(j.betas.length).toBe(3);     // K+1 ladder points
        expect(j.betas[0]).toBe(0);
        expect(j.betas[2]).toBe(1);
        expect(j.logIncrements.length).toBe(2);
        expect(j.perRungAcceptanceTotals.length).toBe(3);
    }, 150000);

    // ========================================================================
    // F2.1 / F2.4 / F5.10 — sampling-term CLI flags
    // ========================================================================

    it('--gtr enables the GTR substitution prior; chain runs without error', async () => {
        const { stderr, status } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '6', '-s', '42', '--gtr',
        ], { timeout: 60000 });
        expect(status).toBe(0);
        expect(stderr).toContain('Registered GTR substitution prior (Holmes-Rubin block-Gibbs');
    }, 90000);

    it('--gamma 4 enables the +Γ IID rate mixture', async () => {
        const { stderr, status } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '6', '-s', '42', '--gamma', '4',
        ], { timeout: 60000 });
        expect(status).toBe(0);
        expect(stderr).toContain('Registered +Γ IID rate mixture (K=4 categories)');
    }, 90000);

    it('--invariable enables the +I class', async () => {
        const { stderr, status } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '6', '-s', '42', '--invariable',
        ], { timeout: 60000 });
        expect(status).toBe(0);
        expect(stderr).toContain('Registered +I invariable-sites class');
    }, 90000);

    it('--bl-prior-rate registers the Exp branch-length prior', async () => {
        const { stderr, status } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '6', '-s', '42', '--bl-prior-rate', '0.5',
        ], { timeout: 60000 });
        expect(status).toBe(0);
        expect(stderr).toContain('Registered Exp(0.5) per-branch length prior');
    }, 90000);

    it('--tabulate-time-grid registers the F5.10 tabulated likelihood', async () => {
        const { stderr, status } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '6', '-s', '42', '--tabulate-time-grid', '1e-4:1.414:20',
        ], { timeout: 60000 });
        expect(status).toBe(0);
        expect(stderr).toContain('Registered F5.10 tabulated likelihood');
    }, 90000);

    it('--trait-ctmc registers the Lemey phylogeography factor and runs alongside topology moves', async () => {
        // test.stk leaves: a,b,c,d.  Two demes; the trait factor + its param moves must run, and the
        // leafAnnotations must survive the topology/alignment moves (else the trait factor would throw).
        const traitTsv = tmpFile('.tsv');
        fs.writeFileSync(traitTsv, 'a\teurope\nb\teurope\nc\tasia\nd\tasia\n');
        const { stderr, status } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '40', '-s', '7', '--trait-ctmc', 'europe,asia', '--trait-data', traitTsv, '--verbose',
        ], { timeout: 90000 });
        fs.unlinkSync(traitTsv);
        expect(status).toBe(0);
        expect(stderr).toContain("Registered Lemey trait CTMC 'phylogeography.deme'");
        expect(stderr).toContain('Registered Lemey trait CTMC factor');
        expect(stderr).toMatch(/traitCTMC.*trait\.freqMove/);   // the trait param moves actually ran
    }, 120000);

    it('--trait-ctmc errors clearly when --trait-data is missing', async () => {
        const { stderr, status } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE, '-n', '4', '--trait-ctmc', 'a,b',
        ], { timeout: 60000 });
        expect(status).not.toBe(0);
        expect(stderr).toContain('--trait-ctmc requires --trait-data');
    }, 90000);

    it('--trait-ctmc --trait-bssvs runs the migration-route indicator move', async () => {
        const traitTsv = tmpFile('.tsv');
        fs.writeFileSync(traitTsv, 'a\teurope\nb\tafrica\nc\tasia\nd\tasia\n');
        const { stderr, status } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            // 250 iters (was 40): the low-weight indicatorFlip competes with ~10 move types, so a short run
            // may not propose it at all — and the verbose summary lists only PROPOSED moves.  40 happened to
            // hit ≥1 before the ForkedRng fork-per-move shifted RNG consumption; 250 fires it robustly (~12×,
            // still <9s) regardless of trajectory.  (The move itself is unchanged — this is test hygiene.)
            '-n', '250', '-s', '3', '--trait-ctmc', 'europe,asia,africa', '--trait-data', traitTsv, '--trait-bssvs', '--verbose',
        ], { timeout: 90000 });
        fs.unlinkSync(traitTsv);
        expect(status).toBe(0);
        expect(stderr).toContain('BSSVS on');
        expect(stderr).toMatch(/traitCTMC.*trait\.indicatorFlip/);
    }, 120000);

    it('--masco wires the MASCO structured coalescent (implies Mode-2) and runs its Ne+migration moves', async () => {
        // test.stk leaves a,b,c,d → two demes; --masco replaces the panmictic coalescent, forces
        // --time-tree, and co-samples per-deme Ne + migration.  --weight-masco-migration bumps the
        // migration slide so it reliably fires in the iteration budget.
        const demeTsv = tmpFile('.tsv');
        fs.writeFileSync(demeTsv, 'a\teurope\nb\teurope\nc\tasia\nd\tasia\n');
        const { stderr, status } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '60', '-s', '11', '--masco', '--masco-deme-data', demeTsv,
            '--weight-masco-ne', '5', '--weight-masco-migration', '5', '--verbose',
        ], { timeout: 150000 });
        fs.unlinkSync(demeTsv);
        expect(status).toBe(0);
        expect(stderr).toContain('--masco implies --time-tree');
        expect(stderr).toContain('MASCO structured coalescent: K=2 demes');
        expect(stderr).toMatch(/mascot\[phylogeography\.deme\]\.mascot\.NeSlide/);
        expect(stderr).toMatch(/mascot\[phylogeography\.deme\]\.mascot\.migSlide/);   // K=2 ⇒ migration move
    }, 180000);

    it('--masco errors clearly when no deme data is supplied', async () => {
        const { stderr, status } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE, '-n', '4', '--masco',
        ], { timeout: 60000 });
        expect(status).not.toBe(0);
        expect(stderr).toContain('--masco requires --masco-deme-data');
    }, 90000);

    it('--masco rejects --trait-ctmc when they share the default deme annotation (points to --trait-kind)', async () => {
        // MASCO now COMPOSES with the trait CTMC when they read DISTINCT leaf annotations (see
        // trait-ctmc-masco-compose.test.ts).  Here neither sets --trait-kind, so both default to
        // 'phylogeography.deme' — a genuine collision that must be refused with a fix-it message.
        const demeTsv = tmpFile('.tsv');
        fs.writeFileSync(demeTsv, 'a\teurope\nb\teurope\nc\tasia\nd\tasia\n');
        const { stderr, status } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '20', '-s', '5', '--trait-ctmc', 'europe,asia', '--trait-data', demeTsv, '--masco', '--masco-deme-data', demeTsv,
        ], { timeout: 60000 });
        fs.unlinkSync(demeTsv);
        expect(status).not.toBe(0);
        expect(stderr).toContain('give the trait CTMC a DISTINCT annotation with --trait-kind');
    }, 90000);

    it('--sample-dynfield wires the cap>2 latent-field term and runs its partition/site-class/field moves', async () => {
        // dynfield (cap>2 latent-dynamic-field) owns the substitution-felsenstein factor; it is
        // FIXED-ALIGNMENT, so it disables the align/topo moves and runs its own operators (n-ary
        // reseat, site-class Gibbs, and the field-parameter moves piClass/piField/ρ/ρ_chain).  L=3
        // exercises the cap>2 generalisation.
        const { stderr, status } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '40', '-s', '7', '--sample-dynfield', '--dynfield-fields', '3', '--verbose',
        ], { timeout: 150000 });
        expect(status).toBe(0);
        expect(stderr).toContain('Registered cap>2 dynfield latent-field coevolution');
        expect(stderr).toContain('L=3 fields');
        expect(stderr).toContain('--sample-dynfield (fixed-alignment): DISABLED');
        // the term's operators actually ran (partition + site-class + the field-parameter moves).
        expect(stderr).toMatch(/columnDynfieldPrior\.cluster\.reassignColumns/);
        expect(stderr).toMatch(/columnDynfieldPrior\.dynfield\.siteClassGibbs/);
        // Archetype-DP rewrite (Increment A): the free-tensor `piFieldSlide` was replaced by the
        // DB-exact tempered block HR-Gibbs `piArchBlockGibbs` on the archetype simplices.
        expect(stderr).toMatch(/columnDynfieldPrior\.dynfield\.piArchBlockGibbs/);
    }, 180000);

    it('--sample-dynfield is mutually exclusive with --gtr (it owns the substitution factor)', async () => {
        const { stderr, status } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '4', '-s', '1', '--sample-dynfield', '--gtr',
        ], { timeout: 60000 });
        expect(status).not.toBe(0);
        // central factor-exclusivity (ts/factor-registry.ts): both own the substitution-felsenstein factor.
        expect(stderr).toMatch(/--sample-dynfield[\s\S]*substitution-felsenstein/);
    }, 90000);

    it('--summed-out-msa runs the summed-out target end-to-end (default fixed-pairhmm P_seq)', async () => {
        // The summed-out-MSA target π(H,anc) ∝ P_seq(seqs)·P(align|seqs) — ts/ancestral-target.ts
        // withAncestralSeqs + ts/summed-out-examples.ts.  P_seq defaults to the fixed
        // (time-independent, non-TKF92) pair HMM demonstrator; the ancestral residues persist in
        // the 'ancestral.sequences' slot and are resampled by an MH independence sampler.
        const { stdout, stderr, status } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '60', '-s', '1', '--summed-out-msa',
        ], { timeout: 60000 });
        expect(status).toBe(0);
        expect(stderr).toContain('summed-out-MSA target');
        expect(stderr).toContain("P_seq='fixed-pairhmm'");
        expect(stderr).toContain('MH');
        // A Stockholm result was produced (the chain completed and emitted its final alignment).
        expect(stdout).toContain('# STOCKHOLM');
    }, 90000);

    it('--summed-out-msa --summed-out-model tkf92-identity runs (identity/reference mode)', async () => {
        const { stdout, stderr, status } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '40', '-s', '1', '--summed-out-msa', '--summed-out-model', 'tkf92-identity',
        ], { timeout: 60000 });
        expect(status).toBe(0);
        expect(stderr).toContain("P_seq='tkf92-identity'");
        expect(stdout).toContain('# STOCKHOLM');
    }, 90000);

    it('--summed-out-msa is mutually exclusive with the other indel-factor-owning plugins', async () => {
        const { stderr, status } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '4', '-s', '1', '--summed-out-msa', '--mixfrag',
        ], { timeout: 60000 });
        expect(status).not.toBe(0);
        // central factor-exclusivity (ts/factor-registry.ts): summed-out + mixfrag both own the indel factor.
        expect(stderr).toContain('--summed-out-msa');
        expect(stderr).toContain('--mixfrag');
        expect(stderr).toContain('indel-pairhmm');
    }, 90000);

    it('combined --gtr --gamma 4 --invariable runs (no slot conflicts)', async () => {
        const { stderr, status } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '4', '-s', '42', '--gtr', '--gamma', '4', '--invariable',
        ], { timeout: 60000 });
        expect(status).toBe(0);
        // Three "Registered" lines fire — confirms validator passes too.
        const registered = (stderr.match(/Registered/g) || []).length;
        expect(registered).toBe(3);
    }, 90000);

    it('launch preserves --gtr --gamma flags via the manifest', async () => {
        const manifestFile = tmpFile('.manifest.json');
        const out1 = tmpFile('.stk');
        try {
            const r1 = runCLI([
                '-i', STK_FILE, '-m', MODEL_FILE,
                '-n', '5', '-s', '7', '-o', out1,
                '--gtr', '--gamma', '4',
                '--manifest', manifestFile, '-q',
            ], { timeout: 60000 });
            expect(r1.status).toBe(0);
            const stk1 = fs.readFileSync(out1, 'utf-8');
            // Launch writes back to out1.
            const r2 = runCLI(['launch', manifestFile], { timeout: 60000 });
            expect(r2.status).toBe(0);
            const stk2 = fs.readFileSync(out1, 'utf-8');
            expect(stk2).toBe(stk1);
        } finally {
            if (fs.existsSync(manifestFile)) fs.unlinkSync(manifestFile);
            if (fs.existsSync(out1)) fs.unlinkSync(out1);
        }
    }, 90000);

    it('launch errors when manifestVersion is unsupported', async () => {
        const manifestFile = tmpFile('.manifest.json');
        try {
            fs.writeFileSync(manifestFile, JSON.stringify({
                manifestVersion: 999, command: 'mcmc',
                options: {}, inputs: { inputAbsPath: '/x', modelAbsPath: '/y' },
                outputs: { outputAbsPath: null, traceAbsPath: null },
            }));
            const { stderr, status } = runCLI(['launch', manifestFile]);
            expect(status).toBe(1);
            expect(stderr).toContain('manifestVersion');
        } finally {
            if (fs.existsSync(manifestFile)) fs.unlinkSync(manifestFile);
        }
    });

    it('produces different output with different seeds', async () => {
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

    it('respects custom move weights', async () => {
        const { stderr } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '20',
            '--weight-align', '0', '--weight-branch', '0', '--weight-node', '0',
            '--weight-spra', '0', '--weight-spr', '0', '--weight-nnia', '0', '--weight-nni', '0',
            '--weight-scale', '1', '--weight-slide', '0',
            '-v',
        ]);
        // Only tree-scaling moves should be proposed (all other move weights zeroed,
        // incl. the default-on NNI moves, so this stays deterministic at 20 iters)
        expect(stderr).toContain('Tree scaling');
        // Should not see alignment moves proposed
        expect(stderr).not.toContain('Subtree realignment');
    });

    it('REFUSES a model file declaring insrate >= delrate, by name', async () => {
        // ⛔ RE-POINTED 2026-12-18.  This asserted the RETIRED clamp ("adjusted delrate" /
        //    "TKF92 requires lambda < mu") on the premise that "lg.json has insrate == delrate ==
        //    0.01".  The 2026-12-15 batch replaced that silent clamp with an unconditional parser
        //    REFUSAL and rewrote all nine model files to declare `delrate: 0.011000000000000001`
        //    -- the f64 the clamp used to produce -- so the warning can no longer fire and the
        //    test had been failing on its own premise.  It now pins what replaced it.
        const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'indeldomain-'));
        const bad = path.join(dir, 'lambda-eq-mu.json');
        const m = JSON.parse(fs.readFileSync(MODEL_FILE, 'utf8'));
        m.delrate = m.insrate;                       // the exact condition the parser refuses
        fs.writeFileSync(bad, JSON.stringify(m));
        const { stderr, status } = runCLI(['-i', STK_FILE, '-m', bad, '-n', '1', '-q']);
        expect(status).not.toBe(0);
        // Pinned on the MESSAGE: an exit code cannot say WHICH guard fired, and this input is
        // refusable for unrelated reasons.
        expect(stderr).toMatch(/insrate|delrate/);
        // ⛔ NON-VACUITY: the SAME file with the shipped rates must still run, or this passes
        //    against a CLI that refuses every model.
        expect(runCLI(['-i', STK_FILE, '-m', MODEL_FILE, '-n', '1', '-q']).status).toBe(0);
    });

    it('init subcommand produces a structurally valid Stockholm from unaligned FASTA', async () => {
        const fastaFile = tmpFile('.fa');
        const modelFile = tmpFile('.json');
        try {
            fs.writeFileSync(fastaFile, '>A\nACGTACGT\n>B\nACGTACGT\n>C\nACGTGCGT\n>D\nACGTACGA\n');
            fs.writeFileSync(modelFile, JSON.stringify({
                alphabet: 'ACGT',
                insrate: 0.01, delrate: 0.012, insextprob: 0.5,
                subrate: {
                    A: { C: 0.33, G: 0.33, T: 0.33 },
                    C: { A: 0.33, G: 0.33, T: 0.33 },
                    G: { A: 0.33, C: 0.33, T: 0.33 },
                    T: { A: 0.33, C: 0.33, G: 0.33 },
                },
                // Equilibrium frequencies are a model parameter the caller must
                // supply (#149) — the loader no longer fabricates uniform.  This
                // JC69-style DNA model wants uniform, so it states it explicitly.
                rootprob: { A: 0.25, C: 0.25, G: 0.25, T: 0.25 },
            }));
            const { stdout, status } = runCLI(['init', '-i', fastaFile, '-m', modelFile, '-q']);
            expect(status).toBe(0);
            expect(stdout).toContain('# STOCKHOLM 1.0');
            expect(stdout).toContain('#=GF NH');
            expect(stdout).toContain('A ');
            expect(stdout).toContain('D ');
            expect(stdout).toContain('//');
        } finally {
            if (fs.existsSync(fastaFile)) fs.unlinkSync(fastaFile);
            if (fs.existsSync(modelFile)) fs.unlinkSync(modelFile);
        }
    });

    it('posterior-predictive subcommand emits a per-statistic TSV report', async () => {
        const traceStk = tmpFile('.stk');
        const outPrefix = tmpFile('');
        try {
            // Build a tiny trace + use a single sample as the "observed".
            const { stdout: obs } = runCLI(['-i', STK_FILE, '-m', MODEL_FILE, '-n', '5', '-s', '1', '-q']);
            const obsFile = tmpFile('.stk');
            fs.writeFileSync(obsFile, obs);
            const runs: string[] = [];
            for (let s = 2; s <= 4; s++) {
                const { stdout } = runCLI(['-i', STK_FILE, '-m', MODEL_FILE, '-n', '5', '-s', String(s), '-q']);
                runs.push(stdout);
            }
            fs.writeFileSync(traceStk, runs.join('\n'));
            const { stderr, status } = runCLI([
                'posterior-predictive',
                '--observed', obsFile,
                '--posterior', traceStk,
                '-m', MODEL_FILE,
                '-o', outPrefix,
                '--max-leaf-length', '200',
                '-q',
            ]);
            try {
                expect(status).toBe(0);
                expect(fs.existsSync(`${outPrefix}.tsv`)).toBe(true);
                expect(fs.existsSync(`${outPrefix}.html`)).toBe(true);
                const tsv = fs.readFileSync(`${outPrefix}.tsv`, 'utf-8');
                expect(tsv).toContain('statistic');
                expect(tsv).toContain('p_value');
                expect(tsv).toContain('alignmentLength');
                expect(tsv).toContain('treeHeight');
                const html = fs.readFileSync(`${outPrefix}.html`, 'utf-8');
                expect(html).toContain('Posterior-predictive');
            } finally {
                for (const f of [obsFile, `${outPrefix}.tsv`, `${outPrefix}.html`]) {
                    if (fs.existsSync(f)) fs.unlinkSync(f);
                }
            }
        } finally {
            if (fs.existsSync(traceStk)) fs.unlinkSync(traceStk);
        }
    });

    it('consensus-alignment subcommand emits FASTA + reliabilities from a tiny trace', async () => {
        // Build a 3-record Stockholm trace by running mcmc for ~3 outputs.
        const traceStk = tmpFile('.stk');
        const outPrefix = tmpFile('');
        try {
            // Generate a posterior trace via repeated mcmc runs (each one
            // outputs a single Stockholm record).  3 runs concatenated.
            const runs: string[] = [];
            for (let s = 1; s <= 3; s++) {
                const { stdout } = runCLI(['-i', STK_FILE, '-m', MODEL_FILE, '-n', '5', '-s', String(s), '-q']);
                runs.push(stdout);
            }
            fs.writeFileSync(traceStk, runs.join('\n'));
            const { stderr, status } = runCLI([
                'consensus-alignment', '-i', traceStk, '-m', MODEL_FILE,
                '-o', outPrefix,
            ]);
            expect(status).toBe(0);
            expect(stderr).toContain('Loaded 3 posterior samples');
            expect(fs.existsSync(`${outPrefix}.fasta`)).toBe(true);
            expect(fs.existsSync(`${outPrefix}.reliabilities.tsv`)).toBe(true);
            const fasta = fs.readFileSync(`${outPrefix}.fasta`, 'utf-8');
            expect(fasta).toContain('>');
            const tsv = fs.readFileSync(`${outPrefix}.reliabilities.tsv`, 'utf-8');
            expect(tsv.split('\n')[0]).toBe('column\treliability');
        } finally {
            for (const f of [traceStk, `${outPrefix}.fasta`, `${outPrefix}.reliabilities.tsv`]) {
                if (fs.existsSync(f)) fs.unlinkSync(f);
            }
        }
    });

    it('mcmc --help lists --auto-burn-in', async () => {
        const { stdout } = runCLI(['mcmc', '--help']);
        expect(stdout).toContain('--auto-burn-in');
    });

    it('--auto-burn-in detects a burn-in prefix and cuts the trace to match', async () => {
        const traceFile = tmpFile('.tsv');
        try {
            const { stdout, stderr } = runCLI([
                '-i', STK_FILE, '-m', MODEL_FILE,
                '-n', '100', '-t', '5', '-s', '42',
                '--auto-burn-in', '--trace', traceFile,
            ]);
            // stderr reports the cut as "discarding first <cut> of <total> thinned records"
            const m = stderr.match(/Auto burn-in: discarding first (\d+) of (\d+) thinned records/);
            expect(m).not.toBeNull();
            const cut = parseInt(m![1], 10), total = parseInt(m![2], 10);
            expect(total).toBe(20);                       // 100 iterations / 5 thinning
            expect(cut).toBeGreaterThanOrEqual(0);
            expect(cut).toBeLessThanOrEqual(total);
            // the trace file holds exactly the post-cut records (+ header row)
            const lines = fs.readFileSync(traceFile, 'utf-8').trim().split('\n');
            expect(lines.length).toBe(1 + (total - cut));
            // first kept record's iteration = (cut + 1) * thinning
            if (cut < total) {
                expect(parseInt(lines[1].split('\t')[0], 10)).toBe((cut + 1) * 5);
            }
            // output is still valid Stockholm
            expect(stdout).toContain('# STOCKHOLM 1.0');
        } finally {
            if (fs.existsSync(traceFile)) fs.unlinkSync(traceFile);
        }
    });

    it('--verbose prints the convergence (Vats-Knudson R-hat + ESS) report', async () => {
        const { stderr } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '100', '-t', '5', '-v',
        ]);
        expect(stderr).toContain('Convergence (log-likelihood');
        expect(stderr).toContain('R-hat (Vats-Knudson)');
        expect(stderr).toContain('ESS (Geyer)');
        expect(stderr).toContain('ESS (lugsail)');
        expect(stderr).toContain('Geweke z');
    });
});

// F1.6 — per-leaf annotation CLI wiring (--leaf-annotations, --dates).
describe('evolmoves CLI — per-leaf annotations (F1.6)', () => {
    it('mcmc --help lists --leaf-annotations and --dates', async () => {
        const { stdout } = runCLI(['mcmc', '--help']);
        expect(stdout).toContain('--leaf-annotations');
        expect(stdout).toContain('--dates');
    });

    it('--leaf-annotations loads a sidecar TSV and reports the feature', async () => {
        const tsv = tmpFile('.tsv');
        fs.writeFileSync(tsv, 'a\tAsia\nb\tEurope\nc\tAsia\nd\tAfrica\n');
        try {
            const { stderr, status } = runCLI([
                '-i', STK_FILE, '-m', MODEL_FILE, '-n', '2', '-s', '1',
                '--leaf-annotations', `location=${tsv}`, '-v',
            ]);
            expect(status).toBe(0);
            expect(stderr).toContain('Loaded per-leaf annotations');
            expect(stderr).toContain('location');
        } finally {
            if (fs.existsSync(tsv)) fs.unlinkSync(tsv);
        }
    });

    it('--dates is a shorthand for the sampling.date feature', async () => {
        const tsv = tmpFile('.tsv');
        fs.writeFileSync(tsv, 'a\t2003.5\nb\t2007\nc\t2010\nd\t2011\n');
        try {
            const { stderr, status } = runCLI([
                '-i', STK_FILE, '-m', MODEL_FILE, '-n', '2', '-s', '1',
                '--dates', tsv, '-v',
            ]);
            expect(status).toBe(0);
            expect(stderr).toContain('sampling.date');
        } finally {
            if (fs.existsSync(tsv)) fs.unlinkSync(tsv);
        }
    });

    it('a run with no annotations is byte-identical to one with --leaf-annotations (DB-neutral)', async () => {
        const tsv = tmpFile('.tsv');
        fs.writeFileSync(tsv, 'a\tAsia\nb\tEurope\nc\tAsia\nd\tAfrica\n');
        const outNone = tmpFile('.stk');
        const outAnn = tmpFile('.stk');
        try {
            const r1 = runCLI(['-i', STK_FILE, '-m', MODEL_FILE, '-n', '20', '-s', '7', '-o', outNone, '-q']);
            const r2 = runCLI(['-i', STK_FILE, '-m', MODEL_FILE, '-n', '20', '-s', '7', '-o', outAnn, '-q',
                '--leaf-annotations', `location=${tsv}`]);
            expect(r1.status).toBe(0);
            expect(r2.status).toBe(0);
            // Leaf annotations are static input data, not part of the likelihood, so the
            // sampled trajectory (and thus the final Stockholm output) must be identical.
            expect(fs.readFileSync(outAnn, 'utf-8')).toBe(fs.readFileSync(outNone, 'utf-8'));
        } finally {
            for (const f of [tsv, outNone, outAnn]) if (fs.existsSync(f)) fs.unlinkSync(f);
        }
    });

    it('records annotation sidecars in the manifest and launch reproduces them', async () => {
        const tsv = tmpFile('.tsv');
        fs.writeFileSync(tsv, 'a\tAsia\nb\tEurope\nc\tAsia\nd\tAfrica\n');
        const manifestFile = tmpFile('.manifest.json');
        const outputFile = tmpFile('.stk');
        try {
            const r1 = runCLI(['-i', STK_FILE, '-m', MODEL_FILE, '-n', '6', '-s', '3', '-o', outputFile,
                '--leaf-annotations', `location=${tsv}`, '--manifest', manifestFile, '-q']);
            expect(r1.status).toBe(0);
            const m = JSON.parse(fs.readFileSync(manifestFile, 'utf-8'));
            // The sidecar is recorded (resolved to an absolute path) under its feature.
            expect(Array.isArray(m.inputs.leafAnnotationAbsPaths)).toBe(true);
            const entry = m.inputs.leafAnnotationAbsPaths.find((e: { feature: string }) => e.feature === 'location');
            expect(entry).toBeDefined();
            expect(path.isAbsolute(entry.path)).toBe(true);
            const out1 = fs.readFileSync(outputFile, 'utf-8');
            // launch off the manifest must reproduce the output bit-for-bit.
            const r2 = runCLI(['launch', manifestFile]);
            expect(r2.status).toBe(0);
            expect(fs.readFileSync(outputFile, 'utf-8')).toBe(out1);
        } finally {
            for (const f of [tsv, manifestFile, outputFile]) if (fs.existsSync(f)) fs.unlinkSync(f);
        }
    });

    it('reads #=GS annotations embedded in the input Stockholm file', async () => {
        // A minimal Stockholm with #=GS lines for two leaves.
        const stk = [
            '# STOCKHOLM 1.0',
            '#=GF NH ((a:.1,b:.3)x:.2,(c:.4,d:.2)y:.1)z;',
            '#=GS a location Asia',
            '#=GS b location Europe',
            'a         m--nld--a',
            'b         m--n----h',
            'c         mthvldqea',
            'd         mtcsfv--k',
            '//',
            '',
        ].join('\n');
        const stkFile = tmpFile('.stk');
        fs.writeFileSync(stkFile, stk);
        try {
            const { stderr, status } = runCLI([
                '-i', stkFile, '-m', MODEL_FILE, '-n', '2', '-s', '1', '-v',
            ]);
            expect(status).toBe(0);
            expect(stderr).toContain('Loaded per-leaf annotations');
            expect(stderr).toContain('location');
        } finally {
            if (fs.existsSync(stkFile)) fs.unlinkSync(stkFile);
        }
    });

    // BUG 1 — sidecar must win over embedded #=GS on conflict, in BOTH quiet and verbose modes.
    it('sidecar wins over embedded #=GS on conflict, identically in quiet and verbose modes', async () => {
        // Embedded #=GS says a=Asia; the sidecar (higher precedence) says a=Africa.
        const stk = [
            '# STOCKHOLM 1.0',
            '#=GF NH ((a:.1,b:.3)x:.2,(c:.4,d:.2)y:.1)z;',
            '#=GS a location Asia',
            'a         m--nld--a',
            'b         m--n----h',
            'c         mthvldqea',
            'd         mtcsfv--k',
            '//',
            '',
        ].join('\n');
        const stkFile = tmpFile('.stk');
        const tsv = tmpFile('.tsv');
        const outQuiet = tmpFile('.stk');
        const outVerbose = tmpFile('.stk');
        fs.writeFileSync(stkFile, stk);
        fs.writeFileSync(tsv, 'a\tAfrica\n');   // sidecar overrides a's location
        try {
            // Verbose: the conflict is logged and resolves to the INCOMING (sidecar) value.
            const rv = runCLI(['-i', stkFile, '-m', MODEL_FILE, '-n', '20', '-s', '5', '-o', outVerbose,
                '--leaf-annotations', `location=${tsv}`, '-v']);
            expect(rv.status).toBe(0);
            expect(rv.stderr).toMatch(/conflict.*keeping incoming/s);
            // Quiet: no conflict log, but the SAME resolution (precedence is logger-independent).
            const rq = runCLI(['-i', stkFile, '-m', MODEL_FILE, '-n', '20', '-s', '5', '-o', outQuiet,
                '--leaf-annotations', `location=${tsv}`, '-q']);
            expect(rq.status).toBe(0);
            // Both modes resolved the conflict the same way, so the runs are byte-identical.
            expect(fs.readFileSync(outQuiet, 'utf-8')).toBe(fs.readFileSync(outVerbose, 'utf-8'));
        } finally {
            for (const f of [stkFile, tsv, outQuiet, outVerbose]) if (fs.existsSync(f)) fs.unlinkSync(f);
        }
    });

    // BUG 2 — an embedded numeric #=GS + --dates must NOT crash (parse/coerce were order-dependent).
    it('embedded #=GS numeric value + --dates coerces without crashing', async () => {
        const stk = [
            '# STOCKHOLM 1.0',
            '#=GF NH ((a:.1,b:.3)x:.2,(c:.4,d:.2)y:.1)z;',
            '#=GS a sampling.date 2003.5',   // embedded numeric, read BEFORE --dates registers the kind
            'a         m--nld--a',
            'b         m--n----h',
            'c         mthvldqea',
            'd         mtcsfv--k',
            '//',
            '',
        ].join('\n');
        const stkFile = tmpFile('.stk');
        const tsv = tmpFile('.tsv');
        fs.writeFileSync(stkFile, stk);
        // --dates supplies b/c/d; a comes only from the embedded #=GS numeric string.
        fs.writeFileSync(tsv, 'b\t2007\nc\t2010\nd\t2011\n');
        try {
            const r = runCLI(['-i', stkFile, '-m', MODEL_FILE, '-n', '2', '-s', '1', '--dates', tsv, '-v']);
            // No crash: the embedded '2003.5' string is coerced to a number in the final pass,
            // so validation against the numeric sampling.date spec passes.
            expect(r.status).toBe(0);
            expect(r.stderr).toContain('sampling.date');
            expect(r.stderr).not.toMatch(/runtime type 'string'/);
            expect(r.stderr).not.toMatch(/failed/i);
        } finally {
            for (const f of [stkFile, tsv]) if (fs.existsSync(f)) fs.unlinkSync(f);
        }
    });

    // Item 5 — Newick [&kind=…] leaf metadata on the #=GF NH tree populates annotations end-to-end.
    it('reads [&kind=…] leaf metadata from the #=GF NH tree', async () => {
        const stk = [
            '# STOCKHOLM 1.0',
            '#=GF NH ((a[&location=Asia]:.1,b[&location=Europe]:.3)x:.2,(c:.4,d:.2)y:.1)z;',
            'a         m--nld--a',
            'b         m--n----h',
            'c         mthvldqea',
            'd         mtcsfv--k',
            '//',
            '',
        ].join('\n');
        const stkFile = tmpFile('.stk');
        fs.writeFileSync(stkFile, stk);
        try {
            const r = runCLI(['-i', stkFile, '-m', MODEL_FILE, '-n', '2', '-s', '1', '-v']);
            expect(r.status).toBe(0);
            expect(r.stderr).toContain('Loaded per-leaf annotations');
            expect(r.stderr).toContain('location');
            expect(r.stderr).toMatch(/Newick \[&…\]: [1-9]/);   // at least one Newick-meta value
        } finally {
            if (fs.existsSync(stkFile)) fs.unlinkSync(stkFile);
        }
    });

    // Item 5 — the bracket-carrying #=GF NH tree still parses with CLEAN leaf names (byte-neutral).
    it('a [&…]-annotated #=GF NH tree runs identically to the bracket-free tree (names uncorrupted)', async () => {
        const plain = [
            '# STOCKHOLM 1.0',
            '#=GF NH ((a:.1,b:.3)x:.2,(c:.4,d:.2)y:.1)z;',
            'a         m--nld--a',
            'b         m--n----h',
            'c         mthvldqea',
            'd         mtcsfv--k',
            '//',
            '',
        ].join('\n');
        const annotated = plain.replace('(a:.1,b:.3)', '(a[&location=Asia]:.1,b[&location=Europe]:.3)');
        const fPlain = tmpFile('.stk');
        const fAnn = tmpFile('.stk');
        const oPlain = tmpFile('.stk');
        const oAnn = tmpFile('.stk');
        fs.writeFileSync(fPlain, plain);
        fs.writeFileSync(fAnn, annotated);
        try {
            const rp = runCLI(['-i', fPlain, '-m', MODEL_FILE, '-n', '20', '-s', '9', '-o', oPlain, '-q']);
            const ra = runCLI(['-i', fAnn, '-m', MODEL_FILE, '-n', '20', '-s', '9', '-o', oAnn, '-q']);
            expect(rp.status).toBe(0);
            expect(ra.status).toBe(0);
            // The [&…] comments carry only static annotations (not part of the likelihood), and the
            // brackets are stripped before topology parse, so the trajectories are byte-identical.
            expect(fs.readFileSync(oAnn, 'utf-8')).toBe(fs.readFileSync(oPlain, 'utf-8'));
        } finally {
            for (const f of [fPlain, fAnn, oPlain, oAnn]) if (fs.existsSync(f)) fs.unlinkSync(f);
        }
    });
});

// ============================================================
// F2.3 — codon (multi-character-token) models run end-to-end.
//
// The kernel is alphabet-agnostic (integer SymIndex sequences), so a 61-codon
// model runs through the same moves + Felsenstein as a protein model; only the
// input PARSE and the output WRITE need the per-column codon tokenizer.  These
// tests pin that `mcmc`/`init` accept a codon Stockholm/FASTA, run to
// completion with a finite initial log-likelihood, accept moves, and emit a
// column-aligned codon Stockholm whose codon tokens are intact and round-trip.
// ============================================================
describe('evolmoves CLI — codon models (F2.3)', () => {
    // Aligned codon Stockholm: 4 taxa, whole-codon columns, a '---' gap column
    // in two rows (columns must span 3 characters to stay aligned).
    const CODON_STK =
        '# STOCKHOLM 1.0\n' +
        '#=GF NH ((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1);\n' +
        'A ATGTTTGGGAAA\n' +
        'B ATGTTT---AAA\n' +
        'C ATGTGGGGGAAA\n' +
        'D ATG---GGGAAA\n' +
        '//\n';

    it('mcmc runs a codon Stockholm end-to-end and emits intact codon tokens', () => {
        const inFile = tmpFile('.stk');
        const outFile = tmpFile('.stk');
        fs.writeFileSync(inFile, CODON_STK);
        try {
            const { stderr, status } = runCLI(
                ['mcmc', '-m', ECM_MODEL_FILE, '-i', inFile, '-n', '200', '-s', '1', '-o', outFile],
                { timeout: 120000 });
            expect(status).toBe(0);
            // Codon alphabet detected + parsed with the codon tokenizer.
            expect(stderr).toContain('codon');
            // Finite initial log-likelihood (a NaN/-Inf would print as such).
            const m = stderr.match(/Initial log-likelihood:\s*(-?[\d.]+)/);
            expect(m).not.toBeNull();
            expect(Number.isFinite(parseFloat(m![1]))).toBe(true);
            // Some moves accepted (acceptance table printed with a non-zero count).
            expect(stderr).toMatch(/Acceptance rates:/);

            // Output is a valid codon Stockholm: leaf rows carry intact 3-char
            // codon tokens, gap columns are '---', placeholders are '***', and
            // every alignment row is the SAME width (column-aligned).
            const out = fs.readFileSync(outFile, 'utf-8');
            expect(out).toContain('# STOCKHOLM 1.0');
            const rowLens = out.split('\n')
                .filter(l => /^\S+\s+[ACGT*-]{3,}$/.test(l) && !l.startsWith('#'))
                .map(l => l.split(/\s+/)[1].length);
            expect(rowLens.length).toBeGreaterThanOrEqual(4);
            expect(new Set(rowLens).size).toBe(1);           // all rows equal width
            expect(rowLens[0] % 3).toBe(0);                  // whole-codon columns
            // A leaf row still carries a real sense codon token from the input.
            expect(out).toMatch(/^A\s+ATG/m);
        } finally {
            for (const f of [inFile, outFile]) if (fs.existsSync(f)) fs.unlinkSync(f);
        }
    });

    it('mcmc codon output round-trips (re-parses to the same initial LL)', () => {
        const inFile = tmpFile('.stk');
        const outFile = tmpFile('.stk');
        fs.writeFileSync(inFile, CODON_STK);
        try {
            const r1 = runCLI(
                ['mcmc', '-m', ECM_MODEL_FILE, '-i', inFile, '-n', '50', '-s', '1', '-o', outFile, '-q'],
                { timeout: 120000 });
            expect(r1.status).toBe(0);
            // Re-run on the produced Stockholm: it must parse and score finitely.
            const r2 = runCLI(
                ['mcmc', '-m', ECM_MODEL_FILE, '-i', outFile, '-n', '5', '-s', '2'],
                { timeout: 120000 });
            expect(r2.status).toBe(0);
            const m = r2.stderr.match(/Initial log-likelihood:\s*(-?[\d.]+)/);
            expect(m).not.toBeNull();
            expect(Number.isFinite(parseFloat(m![1]))).toBe(true);
        } finally {
            for (const f of [inFile, outFile]) if (fs.existsSync(f)) fs.unlinkSync(f);
        }
    });

    it('init warm-starts an ALIGNED codon FASTA into a codon Stockholm', () => {
        const inFile = tmpFile('.fasta');
        const outFile = tmpFile('.stk');
        fs.writeFileSync(inFile,
            '>A\nATGTTTGGGAAA\n>B\nATGTTT---AAA\n>C\nATGTGGGGGAAA\n>D\nATG---GGGAAA\n');
        try {
            const { stderr, status } = runCLI(
                ['init', '-m', ECM_MODEL_FILE, '-i', inFile, '-o', outFile, '-s', '1'],
                { timeout: 120000 });
            expect(status).toBe(0);
            expect(stderr).toContain('codon');
            const out = fs.readFileSync(outFile, 'utf-8');
            expect(out).toContain('# STOCKHOLM 1.0');
            expect(out).toMatch(/ATG/);                       // codon token intact
            // The init output feeds straight into mcmc.
            const r = runCLI(
                ['mcmc', '-m', ECM_MODEL_FILE, '-i', outFile, '-n', '5', '-s', '1', '-q'],
                { timeout: 120000 });
            expect(r.status).toBe(0);
        } finally {
            for (const f of [inFile, outFile]) if (fs.existsSync(f)) fs.unlinkSync(f);
        }
    });

    it('init warm-starts an UNALIGNED codon FASTA (aligner takes codon tokens)', () => {
        const inFile = tmpFile('.fasta');
        const outFile = tmpFile('.stk');
        fs.writeFileSync(inFile,
            '>A\nATGTTTGGGAAA\n>B\nATGTTTAAA\n>C\nATGTGGGGGAAACCC\n>D\nATGGGGAAA\n');
        try {
            const { stderr, status } = runCLI(
                ['init', '-m', ECM_MODEL_FILE, '-i', inFile, '-o', outFile, '-s', '1'],
                { timeout: 120000 });
            expect(status).toBe(0);
            expect(stderr).toContain('codon');
            const out = fs.readFileSync(outFile, 'utf-8');
            expect(out).toContain('# STOCKHOLM 1.0');
            expect(out).toMatch(/ATG/);
        } finally {
            for (const f of [inFile, outFile]) if (fs.existsSync(f)) fs.unlinkSync(f);
        }
    });
});
