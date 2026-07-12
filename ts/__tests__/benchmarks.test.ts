// Cross-tool benchmark harness (F4.5) — smoke + unit tests.
//   - Tracer-log parser on real BEAST2 / RevBayes / BAli-Phy fixture logs.
//   - ESS/second + posterior-consistency metrics.
//   - Every adapter emits a non-empty config with a valid column map.
//   - END-TO-END: run the EvolMoves adapter through the full harness on the globins case (tiny chain),
//     with the three external tools resolved as "not installed" ⇒ config-emitted-and-skipped.

import * as fs from 'fs';
import * as path from 'path';
import { execSync } from 'child_process';
import { parseTracerLog, burnedInValues } from '../benchmarks/tracer-log';
import { columnStats, essPerSecond, consistencyPair } from '../benchmarks/metrics';
import { evolmovesAdapter } from '../benchmarks/adapters/evolmoves';
import { beastAdapter } from '../benchmarks/adapters/beast';
import { revbayesAdapter } from '../benchmarks/adapters/revbayes';
import { baliphyAdapter } from '../benchmarks/adapters/baliphy';
import { runBenchmark, readFastaRows } from '../benchmarks/run';
import { evolmovesInvocation, shellRunCmd } from '../benchmarks/index';
import type { BenchmarkCase } from '../benchmarks/spec';
import { validateCase } from '../benchmarks/spec';

const REPO = path.resolve(__dirname, '../..');
const FIXTURES = path.join(REPO, 'benchmarks/fixtures');
const GLOBINS = path.join(REPO, 'benchmarks/datasets/globins.fasta');

describe('Tracer-log parser (the common format across all four tools)', () => {
    it('parses a BEAST2 tracelog (# banner, Sample index, treeLength column)', () => {
        const log = parseTracerLog(fs.readFileSync(path.join(FIXTURES, 'beast2-sample.log'), 'utf8'));
        expect(log.states).toEqual([0, 200, 400, 600]);
        expect(log.columns.get('likelihood')).toEqual([-2440.2, -2422.0, -2419.7, -2420.5]);
        expect(log.columns.has('Sample')).toBe(false);   // index column excluded from quantities
        expect(log.columns.get('treeLength.tree')![0]).toBeCloseTo(5.9, 5);
    });
    it('parses a RevBayes mnModel log (Iteration index)', () => {
        const log = parseTracerLog(fs.readFileSync(path.join(FIXTURES, 'revbayes-sample.log'), 'utf8'));
        expect(log.columns.get('Posterior')!.length).toBe(4);
        expect(log.columns.get('alpha')).toEqual([0.85, 0.91, 0.88, 0.90]);
    });
    it('parses a BAli-Phy C1.log (iter index, |T| tree-length)', () => {
        const log = parseTracerLog(fs.readFileSync(path.join(FIXTURES, 'baliphy-sample.log'), 'utf8'));
        expect(log.columns.get('|T|')).toEqual([5.92, 5.86, 5.89, 5.90]);
        expect(log.columns.get('posterior')!.length).toBe(4);
    });
    it('burnedInValues drops the burn-in fraction + non-finite cells', () => {
        const log = parseTracerLog('Sample\tx\n0\t1\n1\t2\n2\tNA\n3\t4\n');
        expect(burnedInValues(log, 'x', 0.5)).toEqual([4]);   // drop first half (0,1), NA dropped, keep 4
    });
});

describe('metrics — ESS/second + consistency', () => {
    it('columnStats + essPerSecond are finite on a real-ish trace', () => {
        const xs = Array.from({ length: 200 }, (_, i) => Math.sin(i / 5) + i * 0.001);
        const st = columnStats(xs);
        expect(st.n).toBe(200);
        expect(Number.isFinite(st.mean)).toBe(true);
        expect(st.ess).toBeGreaterThan(0);
        expect(st.mcse).toBeGreaterThan(0);
        expect(essPerSecond(xs, 2)).toBeCloseTo(st.ess / 2, 6);
    });
    it('consistency: two samples from the SAME distribution agree (small z); a shifted one DIFFERS', () => {
        // deterministic pseudo-samples so the test is stable
        const base = Array.from({ length: 500 }, (_, i) => Math.sin(i) * 0.3 + Math.cos(i * 0.7) * 0.2);
        const same = base.map((v) => v);                       // identical draw
        const shifted = base.map((v) => v + 5);                // same spread, mean +5 (way beyond MCSE)
        expect(consistencyPair('x', 'A', base, 'B', same).z).toBeCloseTo(0, 6);
        expect(consistencyPair('x', 'A', base, 'B', same).consistent).toBe(true);
        const diff = consistencyPair('x', 'A', base, 'B', shifted);
        expect(diff.z).toBeGreaterThan(4);
        expect(diff.consistent).toBe(false);
    });
});

describe('adapters emit valid configs', () => {
    const baseCase: BenchmarkCase = {
        name: 'unit-hky', data: 'x.fasta', seqType: 'dna', substModel: 'HKY', gammaCategories: 4,
        clock: 'none', treePrior: 'uniform', chainLength: 1000, sampleEvery: 10, burnInFraction: 0.1,
        seed: 1, fixedAlignment: true,
    };
    const ctx = { dataAbsPath: '/abs/x.fasta', runName: 'unit-hky', sequences: [{ name: 't1', seq: 'ACGT' }, { name: 't2', seq: 'ACGA' }] };

    it('the base case validates', () => { expect(() => validateCase(baseCase)).not.toThrow(); });

    it('EvolMoves emits an mcmc command with --subst-model + --trace + --electric-monk', () => {
        const e = evolmovesAdapter.emit(baseCase, ctx);
        expect(e.commands[0]).toContain('--subst-model hky85');
        expect(e.commands[0]).toContain('--electric-monk');
        expect(e.commands[0]).toContain('--gamma');
        expect(e.columnMap.likelihood).toBe('log_likelihood');
    });
    it('BEAST2 emits an XML embedding the sequences + a tracelog logger; skipped on joint', () => {
        const e = beastAdapter.emit(baseCase, ctx);
        const xml = e.files[`${ctx.runName}.xml`];
        expect(xml).toContain('<sequence');
        expect(xml).toContain('value="ACGT"');
        expect(xml).toContain('fileName="unit-hky.beast2.log"');
        expect(e.columnMap.posterior).toBe('posterior');
        expect(beastAdapter.appliesTo({ ...baseCase, fixedAlignment: false })).toBe(false);
    });
    it('RevBayes emits a .Rev script with a model monitor; codon/joint refused', () => {
        const e = revbayesAdapter.emit(baseCase, ctx);
        expect(e.files[`${ctx.runName}.Rev`]).toContain('mcmc(');
        expect(e.columnMap.kappa).toBe('kappa');
        expect(revbayesAdapter.appliesTo({ ...baseCase, fixedAlignment: false })).toBe(false);
    });
    it('BAli-Phy emits a bali-phy command; --imodel=none on the fixed case, dropped on joint', () => {
        expect(baliphyAdapter.emit(baseCase, ctx).commands[0]).toContain('--imodel=none');
        expect(baliphyAdapter.emit({ ...baseCase, fixedAlignment: false }, ctx).commands[0]).not.toContain('--imodel=none');
    });
});

// The e2e spawns the tsx CLI (~5s+ startup), too heavy for every fast-suite run — gated behind an env
// flag.  Run it with `RUN_BENCH_E2E=1 npx jest benchmarks` (or `npm run bench:smoke`).
const e2eIt = process.env.RUN_BENCH_E2E ? it : it.skip;
describe('END-TO-END: EvolMoves through the full harness (globins, tiny chain)', () => {
    e2eIt('runs EvolMoves, computes ESS/s, and emits+skips the three uninstalled tools', async () => {
        expect(fs.existsSync(GLOBINS)).toBe(true);
        expect(readFastaRows(fs.readFileSync(GLOBINS, 'utf8')).length).toBe(10);
        const c: BenchmarkCase = {
            name: 'smoke-globins', data: GLOBINS, seqType: 'aa', substModel: 'LG',
            clock: 'none', treePrior: 'uniform', chainLength: 400, sampleEvery: 10, burnInFraction: 0.1,
            seed: 1, fixedAlignment: true,
        };
        const runDir = fs.mkdtempSync(path.join(require('os').tmpdir(), 'bench-smoke-'));
        const result = await runBenchmark(c, [evolmovesAdapter, beastAdapter, revbayesAdapter, baliphyAdapter], {
            runDir, dataAbsPath: GLOBINS,
            // Only EvolMoves is "installed" here (via the in-repo tsx CLI); the others → config-emitted, skipped.
            resolve: (a) => (a.name === 'evolmoves' ? evolmovesInvocation(REPO) : null),
            runCmd: shellRunCmd,
        });
        const ev = result.tools.find((t) => t.tool === 'evolmoves')!;
        expect(ev.status).toBe('ran');
        expect(ev.perQuantity!.likelihood.essPerSecond).toBeGreaterThan(0);
        expect(ev.perQuantity!.treeLength).toBeDefined();
        // the three external tools: configs emitted (files present) + reported as skipped-not-installed.
        for (const name of ['beast2', 'revbayes', 'baliphy']) {
            const t = result.tools.find((x) => x.tool === name)!;
            expect(t.status).toBe('skipped-not-installed');
        }
        expect(fs.existsSync(path.join(runDir, 'smoke-globins.xml'))).toBe(true);        // BEAST config emitted
        expect(fs.existsSync(path.join(runDir, 'smoke-globins.Rev'))).toBe(true);        // RevBayes config emitted
        fs.rmSync(runDir, { recursive: true, force: true });
    }, 120000);
});
