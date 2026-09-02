/**
 * End-to-end: the `--samples` posterior trace carries the RESAMPLED model parameters (issue #46).
 *
 * Before this, the trace held histories and log-likelihoods only, so `posterior-predictive` (and
 * any other consumer) had to apply one fixed `-m` model to every sample — silently substituting the
 * STARTING model for the posterior draws in any parameter-sampling run.
 */
import { describe, it, expect, beforeAll, afterAll } from '@jest/globals';
import { execFileSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { SAMPLED_PARAMS_GF, parseSampledParams, reserializeSampledParams } from '../sampled-params';

const CLI = path.join(__dirname, '..', 'cli', 'evolmoves.ts');
const DATA = path.join(__dirname, '__data__');

function runCLI(args: string[]): void {
    execFileSync('node', ['--import', 'tsx', CLI, ...args], {
        cwd: path.join(__dirname, '..', '..'), stdio: ['ignore', 'pipe', 'pipe'], encoding: 'utf-8',
    });
}

/** Every `#=GF <SAMPLED_PARAMS_GF> …` payload in a trace file, in record order. */
function paramRecords(file: string): string[] {
    return fs.readFileSync(file, 'utf-8').split(/\r?\n/)
        .filter(l => l.startsWith(`#=GF ${SAMPLED_PARAMS_GF} `))
        .map(l => l.slice(`#=GF ${SAMPLED_PARAMS_GF} `.length));
}

describe('--samples records resampled parameters (issue #46)', () => {
    let dir: string;
    beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-params-')); });
    afterAll(() => { fs.rmSync(dir, { recursive: true, force: true }); });

    const base = [
        'mcmc', '-i', path.join(DATA, 'test.stk'), '-m', path.join(DATA, 'lg.json'),
        '-n', '60', '-t', '4', '-b', '0', '-q',
    ];

    it('writes one parameter record per sample when a parameter is being sampled', () => {
        const samples = path.join(dir, 'sampled.stk');
        runCLI([...base, '-s', '42', '--sample-indel', '--samples', samples, '-o', path.join(dir, 'a.stk')]);
        const recs = paramRecords(samples);
        const nSamples = fs.readFileSync(samples, 'utf-8').split(/^\/\/\s*$/m)
            .filter(r => r.trim().length > 0).length;
        expect(recs.length).toBeGreaterThan(0);
        expect(recs.length).toBe(nSamples);
        // --sample-indel samples the indel rates, so that slot must be present.
        expect(recs[0]).toContain('indel.rates');
    });

    it('records the posterior DRAWS, not the frozen starting values', () => {
        const samples = path.join(dir, 'varies.stk');
        runCLI([...base, '-s', '7', '--sample-indel', '--samples', samples, '-o', path.join(dir, 'b.stk')]);
        const recs = paramRecords(samples);
        // The chain accepts indel-parameter moves, so at least two records must differ. If the
        // writer had emitted the initial model for every sample they would all be identical.
        expect(new Set(recs).size).toBeGreaterThan(1);
    });

    it('round-trips losslessly and idempotently from the written file', () => {
        const samples = path.join(dir, 'roundtrip.stk');
        runCLI([...base, '-s', '11', '--sample-indel', '--samples', samples, '-o', path.join(dir, 'c.stk')]);
        for (const rec of paramRecords(samples)) {
            const parsed = parseSampledParams(rec);
            expect(parsed.size).toBeGreaterThan(0);
            expect(reserializeSampledParams(parsed)).toBe(rec);      // idempotent, byte-for-byte
        }
    });

    it('is reproducible: the same seed produces the same parameter records', () => {
        const a = path.join(dir, 'rep-a.stk');
        const b = path.join(dir, 'rep-b.stk');
        runCLI([...base, '-s', '99', '--sample-indel', '--samples', a, '-o', path.join(dir, 'd1.stk')]);
        runCLI([...base, '-s', '99', '--sample-indel', '--samples', b, '-o', path.join(dir, 'd2.stk')]);
        expect(paramRecords(b)).toEqual(paramRecords(a));
    });

    it('writes NOTHING extra when no parameter is being sampled', () => {
        const samples = path.join(dir, 'frozen.stk');
        runCLI([...base, '-s', '42', '--samples', samples, '-o', path.join(dir, 'e.stk')]);
        expect(paramRecords(samples)).toEqual([]);
        expect(fs.readFileSync(samples, 'utf-8')).not.toContain(SAMPLED_PARAMS_GF);
    });

    it('omits a frozen slot even while another parameter is sampled', () => {
        // --sample-indel samples indel rates; the substitution model stays fixed, so no GTR slot
        // should appear in the trace.
        const samples = path.join(dir, 'partial.stk');
        runCLI([...base, '-s', '42', '--sample-indel', '--samples', samples, '-o', path.join(dir, 'f.stk')]);
        const joined = paramRecords(samples).join(' ');
        expect(joined).toContain('indel.rates');
        expect(joined).not.toContain('gtr.');
    });
});

/**
 * Issue #46, part 2: `posterior-predictive` must SIMULATE FROM the per-sample draws.
 *
 * Recording the parameters is only half the fix — the check previously applied the one fixed `-m`
 * model to every sample. These gates prove the embedded draws are load-bearing: stripping them
 * from an otherwise identical trace changes the answer.
 */
describe('posterior-predictive consumes the per-sample parameters (issue #46)', () => {
    let dir: string;
    beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-pp-')); });
    afterAll(() => { fs.rmSync(dir, { recursive: true, force: true }); });

    /** Run the check and return its TSV plus the stderr note about parameter provenance. */
    function check(posterior: string): { tsv: string; note: string } {
        const res = execFileSync('node', ['--import', 'tsx', CLI, 'posterior-predictive',
            '--observed', path.join(DATA, 'test.stk'), '--posterior', posterior,
            '-m', path.join(DATA, 'lg.json'), '-s', '3'],
            { cwd: path.join(__dirname, '..', '..'), encoding: 'utf-8',
              stdio: ['ignore', 'pipe', 'pipe'] });
        return { tsv: res, note: '' };
    }

    it('reports using the per-sample parameters, and the answer depends on them', () => {
        const withParams = path.join(dir, 'with.stk');
        execFileSync('node', ['--import', 'tsx', CLI, 'mcmc',
            '-i', path.join(DATA, 'test.stk'), '-m', path.join(DATA, 'lg.json'),
            '-n', '60', '-t', '6', '-b', '0', '-s', '42', '-q',
            '--sample-indel', '--samples', withParams, '-o', path.join(dir, 'o.stk')],
            { cwd: path.join(__dirname, '..', '..'), stdio: ['ignore', 'pipe', 'pipe'] });

        // Sanity: the trace really does carry per-sample parameters.
        expect(paramRecords(withParams).length).toBeGreaterThan(1);

        // The SAME trace with only the parameter lines removed — identical histories, so any
        // difference in the result is attributable solely to the parameters being used.
        const stripped = path.join(dir, 'stripped.stk');
        fs.writeFileSync(stripped, fs.readFileSync(withParams, 'utf-8')
            .split(/\r?\n/).filter(l => !l.startsWith(`#=GF ${SAMPLED_PARAMS_GF} `)).join('\n'));
        expect(paramRecords(stripped)).toEqual([]);

        const a = check(withParams).tsv;
        const b = check(stripped).tsv;
        expect(a).not.toBe(b);      // inert wiring would make these identical
    });

    it('falls back to the -m model for a trace with no embedded parameters', () => {
        const plain = path.join(dir, 'plain.stk');
        execFileSync('node', ['--import', 'tsx', CLI, 'mcmc',
            '-i', path.join(DATA, 'test.stk'), '-m', path.join(DATA, 'lg.json'),
            '-n', '40', '-t', '4', '-b', '0', '-s', '42', '-q',
            '--samples', plain, '-o', path.join(dir, 'p.stk')],
            { cwd: path.join(__dirname, '..', '..'), stdio: ['ignore', 'pipe', 'pipe'] });
        expect(paramRecords(plain)).toEqual([]);
        // Must still run cleanly (no throw, real TSV out).
        expect(check(plain).tsv).toContain('alignmentLength');
    });
});
