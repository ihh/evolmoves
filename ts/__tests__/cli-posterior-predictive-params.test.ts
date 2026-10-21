/**
 * Issue #46 regression: posterior-predictive checks must simulate each replicate from ITS
 * posterior draw's model parameters, not from the fixed `-m` model.
 *
 *  - `mcmc --samples` records each draw's sampled parameter slots as `#=GF param.<slot> ...`
 *    (only when such slots exist ⇒ a fixed-parameter run's trace is unchanged);
 *  - `posterior-predictive` folds them onto the `-m` base model, so changing ONLY the `-m` indel
 *    values no longer changes the report for an indel-sampling trace;
 *  - a trace marked unsimulable / unrecorded is refused (exit 1) instead of silently using `-m`.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';
import { parseSampleParamGF, sampleParamGFFields } from '../postproc/sample-params';
import { StateSlot } from '../priors';

const ROOT = path.resolve(__dirname, '..', '..');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const STK = path.join(__dirname, '__data__', 'test.stk');
const MODEL = path.join(__dirname, '__data__', 'lg.json');

function runCLI(args: string[]): { stdout: string; stderr: string; status: number | null } {
    const r = spawnSync('npx', ['tsx', CLI, ...args], { encoding: 'utf-8', timeout: 120000, cwd: ROOT });
    return { stdout: (r.stdout || '').toString(), stderr: (r.stderr || '').toString(), status: r.status };
}

const splitRecords = (text: string) => text.split(/^\/\/\s*$/m).map(r => r.trim()).filter(r => r.length > 0);

describe('sample-params GF codec', () => {
    it('round-trips canonical parameter slots exactly and skips absent ones', () => {
        const extra = new Map<string, StateSlot>([
            ['indel.rates', { kind: 'RealArray', value: [0.1 / 3, 0.0123456789012345, 0.62] }],
            ['rates.gammaAlpha', { kind: 'RealArray', value: [1e-7] }],
            ['something.else', { kind: 'RealArray', value: [9] }],
        ]);
        const fields = sampleParamGFFields(extra);
        expect(fields.map(f => f[0])).toEqual(['param.indel.rates', 'param.rates.gammaAlpha']);
        const text = fields.map(([k, v]) => `#=GF ${k} ${v}`).join('\n');
        const parsed = parseSampleParamGF(text);
        expect(parsed.extra.get('indel.rates')!.value).toEqual([0.1 / 3, 0.0123456789012345, 0.62]);
        expect(parsed.extra.get('rates.gammaAlpha')!.value).toEqual([1e-7]);
        expect(parsed.unrecorded).toBe(false);
        expect(parsed.unsimulable).toBeUndefined();
        expect(sampleParamGFFields(new Map())).toEqual([]);
    });
});

describe('evolmoves CLI — posterior-predictive uses per-sample parameters (issue #46)', () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evolmoves-ppc-'));
    const samples = path.join(dir, 'sampled.stk');
    const altered = path.join(dir, 'lg-altered.json');

    beforeAll(() => {
        const r = runCLI([
            'mcmc', '-i', STK, '-m', MODEL, '-n', '6', '-t', '1', '-b', '0', '-s', '42',
            '--sample-indel',
            '--weight-align', '0', '--weight-branch', '0', '--weight-node', '0',
            '--weight-scale', '0', '--weight-slide', '0', '--weight-spra-pendant-mtm', '0',
            '--samples', samples, '-o', path.join(dir, 'final.stk'), '-q',
        ]);
        expect(r.status).toBe(0);
        const m = JSON.parse(fs.readFileSync(MODEL, 'utf-8'));
        fs.writeFileSync(altered, JSON.stringify({ ...m, insrate: 0.45, delrate: 0.46, insextprob: 0.05, delextprob: 0.05 }));
    });
    afterAll(() => fs.rmSync(dir, { recursive: true, force: true }));

    it('records each draw\'s sampled indel rates in the --samples trace', () => {
        const recs = splitRecords(fs.readFileSync(samples, 'utf-8'));
        expect(recs.length).toBe(6);
        const rates = recs.map(r => parseSampleParamGF(r).extra.get('indel.rates')?.value as number[] | undefined);
        for (const v of rates) {
            expect(v).toBeDefined();
            expect(v!.length).toBe(3);
        }
        // Accepted indel moves ⇒ the recorded draws are not all identical.
        expect(new Set(rates.map(v => v!.join(','))).size).toBeGreaterThan(1);
    });

    it('prediction follows the posterior draws, not the -m indel values', () => {
        const ppc = (model: string) => runCLI([
            'posterior-predictive', '--observed', STK, '--posterior', samples,
            '-m', model, '-K', '4', '-s', '42', '--max-leaf-length', '100', '-q',
        ]);
        const a = ppc(MODEL), b = ppc(altered);
        expect(a.status).toBe(0);
        expect(b.status).toBe(0);
        expect(a.stdout).toContain('alignmentLength');
        expect(b.stdout).toBe(a.stdout);
    });

    it('refuses an unsimulable-model trace and a trace with unrecorded sampled parameters', () => {
        const text = fs.readFileSync(samples, 'utf-8');
        for (const [tag, re] of [
            ['#=GF param.unsimulable --sample-cat', /cannot reproduce/],
            ['#=GF param.unrecorded 1', /not recorded/],
        ] as const) {
            const bad = path.join(dir, 'bad.stk');
            fs.writeFileSync(bad, text.replace(/^(#=GF logL .*)$/gm, `$1\n${tag}`));
            const r = runCLI([
                'posterior-predictive', '--observed', STK, '--posterior', bad,
                '-m', MODEL, '-K', '2', '-s', '1', '--max-leaf-length', '100', '-q',
            ]);
            expect(r.status).toBe(1);
            expect(r.stderr).toMatch(re);
        }
    });

    it('a fixed-parameter run writes no parameter lines (trace unchanged)', () => {
        const fixed = path.join(dir, 'fixed.stk');
        const r = runCLI([
            'mcmc', '-i', STK, '-m', MODEL, '-n', '10', '-t', '2', '-b', '0', '-s', '7',
            '--samples', fixed, '-o', path.join(dir, 'fixed-final.stk'), '-q',
        ]);
        expect(r.status).toBe(0);
        expect(fs.readFileSync(fixed, 'utf-8')).not.toMatch(/^#=GF param\./m);
    });
});
