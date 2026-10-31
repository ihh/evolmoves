/**
 * The MixDom d3f1 `exch`-encoding parity gate — native binary vs the **TS CLI**, DEFAULT move weights,
 * comparing the PER-ITERATION trace as well as `-o`.
 *
 * WHY THIS FILE EXISTS.  The native `--mixdom` wire used to push `exch = (sExch·π_b)/π_b` (the
 * `extractExchFlat` round-trip) on BOTH paths, while the TS CLI's plain `--mixdom` evaluates
 * `Q[a][b] = sExch[a][b]·π[b]` in ONE multiplication and never round-trips (no `mixdom.*` slot is set, so
 * `mixDomParamsFromSlots` returns `base` unchanged).  The round-trip is lossy on 57 of 1140 d3f1
 * off-diagonals (5.0%, max rel 2.576e-16), and a 20-letter per-domain peel over every column amplified
 * that to up to **16 ULP** of trace logL: on the fixture below, 181 of 200 rows differed, first at
 * iteration 7, max |Δ| 2.273737e-13.  `doc/findings/rust-port-mixdom-exch-roundtrip-2026-10-31.md`.
 *
 * ⛔ THE TWO BLIND SPOTS THAT LET IT SURVIVE — this gate is shaped to close both:
 *   1. `-o` ONLY.  A 1-ULP `cur_ll` shift flips no accept at modest N, so the final Stockholm stays
 *      byte-identical.  `native-cli-parity.test.ts` N9-mixdom passed with AND without the fix.  ⇒ compare
 *      `--trace --thinning 1` byte-for-byte, and report the logL max |Δ| on failure.
 *   2. TWO-HOP references.  N9-mixdom compares the native binary against `engine_run_mcmc_native` (both
 *      legs the same Rust engine, fed a TS-built wire that itself round-tripped), and
 *      `engine-logsub-parity` §A0-MixDom-2a feeds ONE `exch` array to both `buildGtrRateMatrix` and the
 *      wire — so neither can see a TS↔native encoding disagreement.  ⇒ the reference here is the real
 *      `npx tsx ts/cli/evolmoves.ts mcmc`.
 *
 * `--sample-mixdom` is included because TS DOES round-trip there (it seeds the slots via
 * `mixDomSlotsFromParams` → `extractExchFlat`), so the two paths need DIFFERENT wire encodings; this
 * pins that the train path stayed at exactly 0 while the fixed path was corrected.
 *
 * Native is spawned with `--reproducible` (the Audit/ledger tier); the default ExecMode::Throughput
 * kernels are deliberately NOT cross-tier bit-identical.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');

const runNative = (a: string[]) =>
  spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });
const runTS = (a: string[]) =>
  spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 420000, cwd: REPO });

/** The canary fixture: 4-taxon gapless protein, unrooted after the degree-2 merge. */
const NWK = '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;';
const ROWS = ['A arndcqeghi', 'B ardcqeghik', 'C arndqeghik', 'D arndcqehik'].join('\n');
/** A second, GAPPED fixture with a degree-3 root — the per-domain TKF92 indel half is exercised too. */
const NWK_G = '((A:0.5,B:0.7)P:0.3,(C:0.6,D:0.9)Q:0.4,E:0.8)R;';
const ROWS_G = ['A acdefg-hikl', 'B ad-efgaikl-', 'C acdewghi-km', 'D acnefg-hikl', 'E a-defgahikm'].join('\n');

interface Case { name: string; flags: string[]; input: 'plain' | 'gapped'; seed: string; iters: string }

const CASES: Case[] = [
  // ★ The exact canary configuration (orchestrator-measured: 181/200 rows differed before the fix).
  { name: '--mixdom, seed 42, n=200', flags: ['--mixdom'], input: 'plain', seed: '42', iters: '200' },
  // A short run and a second seed: a 1-ULP wire error is state-dependent, so one (seed, N) is not proof.
  { name: '--mixdom, seed 42, n=60', flags: ['--mixdom'], input: 'plain', seed: '42', iters: '60' },
  { name: '--mixdom, seed 7, n=200', flags: ['--mixdom'], input: 'plain', seed: '7', iters: '200' },
  { name: '--mixdom, gapped deg-3 root, seed 3, n=150', flags: ['--mixdom'], input: 'gapped', seed: '3', iters: '150' },
  // The TRAIN path, which must STAY at exactly 0 (TS round-trips there, so the wire keeps the round-trip).
  { name: '--sample-mixdom, seed 42, n=120', flags: ['--sample-mixdom'], input: 'plain', seed: '42', iters: '120' },
  { name: '--sample-mixdom, gapped, seed 11, n=120', flags: ['--sample-mixdom'], input: 'gapped', seed: '11', iters: '120' },
];

/** Parse a trace TSV into (header, rows-as-fields). */
const readTrace = (p: string): { hdr: string[]; rows: string[][] } => {
  const lines = fs.readFileSync(p, 'utf-8').split('\n').filter((l) => l.length > 0);
  return { hdr: lines[0].split('\t'), rows: lines.slice(1).map((l) => l.split('\t')) };
};

const ready = fs.existsSync(NATIVE);

(ready ? describe : describe.skip)(
  `MixDom d3f1 exch encoding: native vs TS CLI at DEFAULT weights [bin ${ready ? 'ok' : 'MISSING'}]`,
  () => {
    let dir: string;
    const inputs: Record<string, string> = {};
    beforeAll(() => {
      dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-mdexch-'));
      inputs.plain = path.join(dir, 'plain.sto');
      inputs.gapped = path.join(dir, 'gapped.sto');
      fs.writeFileSync(inputs.plain, `# STOCKHOLM 1.0\n#=GF NH ${NWK}\n${ROWS}\n//\n`);
      fs.writeFileSync(inputs.gapped, `# STOCKHOLM 1.0\n#=GF NH ${NWK_G}\n${ROWS_G}\n//\n`);
    });

    for (const c of CASES) {
      test(`${c.name}: trace + output byte-identical (logL max |Δ| == 0)`, () => {
        const tag = c.name.replace(/[^a-z0-9]+/gi, '-');
        const nOut = path.join(dir, `${tag}-n.sto`), tOut = path.join(dir, `${tag}-t.sto`);
        const nTr = path.join(dir, `${tag}-n.tsv`), tTr = path.join(dir, `${tag}-t.tsv`);
        // ★ NO `--weight-*` overrides: the DEFAULT move surface (MixDom zeroes reattachMtm itself).
        const base = (o: string, tr: string) => ['--input', inputs[c.input], '--seed', c.seed,
          '--iterations', c.iters, '--thinning', '1', ...c.flags, '--trace', tr, '-o', o];
        const n = runNative(base(nOut, nTr));
        const t = runTS(base(tOut, tTr));
        if (n.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[native]', n.stderr); }
        if (t.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[TS]', t.stderr); }
        expect(n.status).toBe(0);
        expect(t.status).toBe(0);
        expect(n.stderr).not.toContain('panicked at');

        const a = readTrace(nTr), b = readTrace(tTr);
        expect(a.hdr).toEqual(b.hdr);
        expect(a.rows.length).toBe(Number(c.iters));
        expect(b.rows.length).toBe(Number(c.iters));
        const li = a.hdr.indexOf('log_likelihood');
        expect(li).toBeGreaterThanOrEqual(0);

        // NON-VACUITY (per-case): the chain must actually MOVE, otherwise every row is the initial
        // evaluation and a 1-ULP static error could hide behind a constant column.
        const nat = a.rows.map((r) => Number(r[li]));
        expect(new Set(nat).size).toBeGreaterThan(5);

        // The whole point: the per-iteration logL must agree EXACTLY, not to a tolerance.
        let worst = 0, worstIter = -1, nDiff = 0;
        for (let i = 0; i < a.rows.length; i++) {
          const x = Number(a.rows[i][li]), y = Number(b.rows[i][li]);
          if (a.rows[i][li] !== b.rows[i][li]) {
            nDiff++;
            if (Math.abs(x - y) >= worst) { worst = Math.abs(x - y); worstIter = i + 1; }
          }
        }
        expect({ nDiff, worst, worstIter }).toEqual({ nDiff: 0, worst: 0, worstIter: -1 });
        // …and the structural columns + the final alignment, so a NARROWED move surface is caught too.
        expect(fs.readFileSync(nTr, 'utf-8')).toBe(fs.readFileSync(tTr, 'utf-8'));
        const nativeOut = fs.readFileSync(nOut, 'utf-8');
        expect(nativeOut).toContain('# STOCKHOLM');
        expect(nativeOut.length).toBeGreaterThan(80);
        expect(nativeOut).toBe(fs.readFileSync(tOut, 'utf-8'));
      }, 480000);
    }

    /**
     * NON-VACUITY backstop, read off the TS CLI's acceptance table — the NATIVE binary prints nothing on a
     * successful run.  The default MixDom move surface must really propose all three realign moves plus
     * MixDom's own ψ resampler, otherwise "native == TS" could pass on a chain that never left its start.
     */
    test('non-vacuity: the default --mixdom surface proposes all three realign moves + resampleOrdering', () => {
      const t = runTS(['--input', inputs.plain, '--seed', '42', '--iterations', '200', '--thinning', '1',
        '--mixdom', '-o', path.join(dir, 'nv.sto')]);
      expect(t.status).toBe(0);
      const out = `${t.stdout}${t.stderr}`;
      expect(out).toContain('Acceptance rates');
      for (const mv of ['Subtree realignment', 'Branch realignment (Holmes-Bruno)',
        'Node realignment (Redelings-Suchard)', 'mixdom.resampleOrdering']) {
        const row = out.split('\n').find((l) => l.includes(mv));
        expect(row).toBeDefined();
        const m = /(\d+)\s*\/\s*(\d+)/.exec(row!);
        expect(m).not.toBeNull();
        expect(Number(m![2])).toBeGreaterThan(0);      // proposed
        expect(Number(m![1])).toBeGreaterThan(0);      // accepted ⇒ the MSA/ψ really changes
      }
    }, 420000);
  },
);
