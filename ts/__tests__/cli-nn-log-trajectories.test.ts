/**
 * End-to-end CLI wiring for the EvolBrew 0D neural-proposal groundwork:
 * `--nn-log-trajectories <file.jsonl>`.
 *
 * The LIBRARY-level logging (runMCMC + makeTrajectoryLogger + replay round-trip) is
 * pinned by `nn-trajectory-logger.test.ts`; this file pins the CLI FLAG specifically —
 * that spawning the `mcmc` command with the flag produces a versioned, replayable JSONL,
 * and that the single-chain-only guard refuses the incompatible multi-chain modes.
 *
 * Correctness is NOT what this tests (the trajectory is a pure sink; the residual seam is
 * bit-identical when unused — see `candidate-scorer-bit-identical.test.ts`). This is a
 * plumbing gate: flag → file → replayable rows.
 */
import { spawnSync, SpawnSyncOptions } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';
import { readTrajectory, verifyRoundTrip } from '../experiments/nn-attach/replay';
import { FEATURE_SCHEMA_VERSION } from '../nn/attach/features';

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
    return path.join(os.tmpdir(), `evolmoves-nn-traj-${Date.now()}-${Math.random().toString(36).slice(2)}${ext}`);
}

describe('evolmoves CLI — --nn-log-trajectories', () => {
    it('writes replayable, versioned JSONL trajectory rows under the likelihood policy', () => {
        const jsonlFile = tmpFile('.jsonl');
        try {
            // Heavy regraft weights + the default likelihood attach policy so reattach
            // moves fire and each records a selection trajectory row.  A modest chain on
            // the 4-taxon fixture produces multiple regraft moves.
            runCLI([
                '-i', STK_FILE, '-m', MODEL_FILE,
                '-n', '120', '-s', '7', '-t', '1',
                '--weight-spra', '6', '--weight-spr', '6',
                '--weight-align', '1', '--weight-branch', '0', '--weight-node', '0',
                '--weight-nni', '0', '--weight-nnia', '0', '--weight-scale', '0', '--weight-slide', '0',
                '--nn-log-trajectories', jsonlFile, '-q',
            ]);

            expect(fs.existsSync(jsonlFile)).toBe(true);
            const rows = readTrajectory(jsonlFile);
            expect(rows.length).toBeGreaterThan(0);            // regraft moves fired + were logged

            for (const row of rows) {
                expect(row.v).toBe(2);
                expect(row.featureSchema).toBe(FEATURE_SCHEMA_VERSION);
                expect(row.candBranches.length).toBe(row.logWs.length);
                expect(row.candBranches.length).toBeGreaterThan(0);
                expect(row.chosenIdx).toBeGreaterThanOrEqual(0);
                expect(row.chosenIdx).toBeLessThan(row.candBranches.length);
                expect(typeof row.j).toBe('number');
                expect(typeof row.x).toBe('number');
                // v2: a self-sufficient per-candidate feature matrix (K × 6 canonical scalars).
                expect(row.features.length).toBe(row.candBranches.length);
                for (const fv of row.features) expect(fv.length).toBe(8);
            }

            // The logs reconstruct the forward selection density for every row.
            const res = verifyRoundTrip(rows);
            expect(res.ok).toBe(true);
            expect(res.n).toBe(rows.length);
        } finally {
            if (fs.existsSync(jsonlFile)) fs.unlinkSync(jsonlFile);
        }
    });

    it('warns (but still runs) under --reattach-attach uniform, producing no rows', () => {
        const jsonlFile = tmpFile('.jsonl');
        try {
            const { stderr, status } = runCLI([
                '-i', STK_FILE, '-m', MODEL_FILE,
                '-n', '30', '-s', '1', '-t', '1',
                '--weight-spra', '6', '--weight-spr', '6',
                '--reattach-attach', 'uniform',
                '--nn-log-trajectories', jsonlFile, '-q',
            ]);
            expect(status).toBe(0);
            expect(stderr).toMatch(/records NO rows/);
            // The file is created but empty (the uniform policy fills no trajectory).
            const rows = fs.existsSync(jsonlFile) ? readTrajectory(jsonlFile) : [];
            expect(rows.length).toBe(0);
        } finally {
            if (fs.existsSync(jsonlFile)) fs.unlinkSync(jsonlFile);
        }
    });

    // The load-bearing guard boundary: --target-ess is a SINGLE-chain hands-free stop
    // (useAsdsf === false), so it must STAY ALLOWED and still write rows.  A wrong-direction
    // useAsdsf predicate would silently refuse exactly this legitimate run.
    it('ALLOWS --nn-log-trajectories with --target-ess (single-chain ESS stop) and writes rows', () => {
        const jsonlFile = tmpFile('.jsonl');
        try {
            // A target ESS far above what 120 iters can reach ⇒ the chain runs the full
            // single-chain budget (never the multi-chain ASDSF path), writing rows.
            const { status } = runCLI([
                '-i', STK_FILE, '-m', MODEL_FILE,
                '-n', '120', '-s', '3', '-t', '1',
                '--target-ess', '100000',
                '--weight-spra', '6', '--weight-spr', '6',
                '--nn-log-trajectories', jsonlFile, '-q',
            ]);
            expect(status).toBe(0);                             // NOT refused
            expect(fs.existsSync(jsonlFile)).toBe(true);
            const rows = readTrajectory(jsonlFile);
            expect(rows.length).toBeGreaterThan(0);             // reached single-chain runMCMC + logged
            expect(verifyRoundTrip(rows).ok).toBe(true);
        } finally {
            if (fs.existsSync(jsonlFile)) fs.unlinkSync(jsonlFile);
        }
    });

    it.each([
        ['--replica', ['--replica']],
        ['--families', ['--families', STK_FILE]],
        ['bare --auto (multi-chain ASDSF)', ['--auto']],
    ])('refuses --nn-log-trajectories with %s (single-chain only)', (_label, extraArgs) => {
        const jsonlFile = tmpFile('.jsonl');
        const { stderr, status } = runCLI([
            '-i', STK_FILE, '-m', MODEL_FILE,
            '-n', '10',
            ...extraArgs,
            '--nn-log-trajectories', jsonlFile, '-q',
        ]);
        expect(status).not.toBe(0);
        expect(stderr).toMatch(/--nn-log-trajectories is single-chain only/);
        if (fs.existsSync(jsonlFile)) fs.unlinkSync(jsonlFile);
    });
});
