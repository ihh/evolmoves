/**
 * Multi-seed parallel DB Report stat test.
 *
 * Spawns N_SEEDS independent chain runs (default 8) in parallel and
 * aggregates per-state visit statistics with proper sample stderr.
 * Replaces single-seed _stat_db_report (which used naive Poisson sigma).
 *
 * Default settings (override via env):
 *   STAT_N_CHAIN=200000   per-seed iterations
 *   STAT_N_SEEDS=8        number of independent chains
 *   STAT_BASE_SEED=20260524
 *   STAT_REPORT_PATH=./db-report.md
 */
import { spawnSync } from 'child_process';
import * as os from 'os';
import * as path from 'path';
import * as fs from 'fs';

describe('Detailed Balance Report multi-seed parallel generator', () => {
    it('regenerates ./db-report.md from N_SEEDS independent chains', async () => {
        const scriptPath = path.join(__dirname, '..', 'experiments', 'diag-db-report-multi.ts');
        const reportPath = path.join(__dirname, '..', '..', 'db-report.md');
        const numCores = os.cpus().length;
        const defaultSeeds = Math.min(8, Math.max(2, numCores - 1));
        const env = {
            ...process.env,
            STAT_N_CHAIN: process.env.STAT_N_CHAIN ?? '200000',
            STAT_N_SEEDS: process.env.STAT_N_SEEDS ?? String(defaultSeeds),
            STAT_BASE_SEED: process.env.STAT_BASE_SEED ?? '20260524',
            STAT_REPORT_PATH: reportPath,
        };
        const r = spawnSync('npx', ['tsx', scriptPath], {
            env, encoding: 'utf8',
            cwd: path.join(__dirname, '..', '..'),
            stdio: ['ignore', 'pipe', 'pipe'],
        });
        if (r.status !== 0) {
            console.error('Multi-seed script failed:', r.stderr);
            throw new Error(`Multi-seed script exit code ${r.status}`);
        }
        expect(fs.existsSync(reportPath)).toBe(true);
        const content = fs.readFileSync(reportPath, 'utf8');
        expect(content).toMatch(/^# Detailed Balance Report \(multi-seed\)/);
        expect(content).toMatch(/State catalog/);
        expect(content).toMatch(/z_real/);
        console.log(`Multi-seed report at ${reportPath}: ${content.length} bytes`);
    }, 3600000);  // 1 hour timeout
});
