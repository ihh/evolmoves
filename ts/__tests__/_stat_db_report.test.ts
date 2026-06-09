/**
 * Stat test wrapper that regenerates the Detailed Balance Report.
 *
 * Invokes ts/experiments/diag-db-report.ts to produce ./db-report.md.
 * Run with: npm run test:stat -- --testPathPattern=_stat_db_report
 * Or directly: STAT_N_CHAIN=200000 npx tsx ts/experiments/diag-db-report.ts
 */
import { spawnSync } from 'child_process';
import * as path from 'path';
import * as fs from 'fs';

describe('Detailed Balance Report generator', () => {
    it('regenerates ./db-report.md from a 200k-iter chain on the bimodal fixture', async () => {
        const scriptPath = path.join(__dirname, '..', 'experiments', 'diag-db-report.ts');
        const reportPath = path.join(__dirname, '..', '..', 'db-report.md');
        const env = {
            ...process.env,
            STAT_N_CHAIN: process.env.STAT_N_CHAIN ?? '200000',
            STAT_SEED: process.env.STAT_SEED ?? '20260524',
            STAT_REPORT_PATH: reportPath,
        };
        const r = spawnSync('npx', ['tsx', scriptPath], { env, encoding: 'utf8', cwd: path.join(__dirname, '..', '..') });
        if (r.status !== 0) {
            console.error('Report script failed:', r.stderr);
            throw new Error(`Report script exit code ${r.status}`);
        }
        expect(fs.existsSync(reportPath)).toBe(true);
        const content = fs.readFileSync(reportPath, 'utf8');
        expect(content).toMatch(/^# Detailed Balance Report/);
        expect(content).toMatch(/State catalog/);
        expect(content).toMatch(/Detailed Balance pair-counts/);
        console.log(`Report at ${reportPath}: ${content.length} bytes`);
    }, 600000);
});
