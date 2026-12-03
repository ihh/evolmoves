/**
 * ★★ The CLOCK-TERM VALIDATION mirror — `--clock-sd` / `--clock-mean`.
 *
 * ⛔⛔ THE DEFECT THIS PINS, MEASURED 2026-12-02: `--time-tree --clock-sd 0` exited 0 on the NATIVE
 * binary and ran a COMPLETELY FROZEN chain — 20 iterations, ONE distinct logL — writing a plausible
 * output file, while the reference REFUSES by name at term construction
 * (`uclnClockTerm: logSd must be positive finite, got 0`).
 *
 * MECHANISM: `lognormal_log_density` returns `−∞` for `sigma ≤ 0`, so the clock prior is `−∞` at
 * every state and every proposal rejects.  ⇒ an UNFAITHFUL-PERMISSIVE gap — the native ACCEPTED what
 * the reference refuses — of the same class as the `--checkpoint × --adapt-weights` and
 * non-conforming-`--constraint` mirrors closed by the owner-composition sweep.
 *
 * ⚠ The assertion is on the MESSAGE, not the exit code: an exit code cannot say WHICH guard fired,
 * and the native and the reference deliver the message on different streams (TS throws an uncaught
 * Node error with a stack trace; the native prints one clean `evolmoves: …` line).  Both are
 * required to carry the reference's TERM NAME, which is what a user grepping the TS error will have.
 */
import { execFileSync } from 'node:child_process';
import { mkdtempSync, writeFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const NATIVE = join(__dirname, '..', '..', 'rust', 'target', 'release', 'evolmoves');
const TS_CLI = join(__dirname, '..', 'cli', 'evolmoves.ts');

const STOCKHOLM = [
  '# STOCKHOLM 1.0',
  '#=GF NH ((A:0.15,B:0.2)E:0.1,(C:0.12,D:0.25)F:0.08)G;',
  'A ACGTACGTAC',
  'B ACGTTCGTAC',
  'C ACGAACGTAG',
  'D ACGTACGAAC',
  '//',
  '',
].join('\n');

/** Run a command and return `{ code, text }` with stdout+stderr merged. */
function run(cmd: string, args: string[]): { code: number; text: string } {
  try {
    const out = execFileSync(cmd, args, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], timeout: 600_000 });
    return { code: 0, text: out };
  } catch (e) {
    const err = e as { status?: number; stdout?: string; stderr?: string };
    return { code: err.status ?? 1, text: `${err.stdout ?? ''}${err.stderr ?? ''}` };
  }
}

const dir = mkdtempSync(join(tmpdir(), 'clockval-'));
const input = join(dir, 'in.sto');
writeFileSync(input, STOCKHOLM);

const base = ['mcmc', '-i', input, '--alphabet', 'protein', '--time-tree', '-n', '5', '-s', '1'];

// The native binary is built with `--features cli`; skip rather than fail if it is absent (the
// native-cli tier's standing convention).
const haveNative = existsSync(NATIVE);

(haveNative ? describe : describe.skip)('--clock-sd / --clock-mean are validated on BOTH tiers', () => {
  test.each([
    ['--clock-sd 0 (UCLN)', ['--clock-sd', '0'], 'uclnClockTerm', 'logSd must be positive finite'],
    ['--clock-sd 0 (strict)', ['--strict-clock', '--clock-sd', '0'], 'strictClockTerm', 'logSd must be positive finite'],
    // ⚠ `--clock-sd 0.3` is LOAD-BEARING here, and the reason is a measured REFERENCE DEFECT.
    //    With the SD left to its default the reference computes it EMPIRICALLY as
    //    `max(0.25, sqrt(mean((logRho - M)^2)))` (`ts/run-analysis.ts`), so a NaN `M` CONTAMINATES
    //    sigma and the reference refuses with `logSd must be positive finite, got NaN` — blaming the
    //    flag the user did NOT set.  Supplying a valid SD blocks the propagation and both tiers then
    //    give the IDENTICAL sentence.  ⇒ the cross-tier cell pins the agreeing case; the reference's
    //    mis-diagnosis of the bare `--clock-mean nan` is DECLARED below rather than mirrored, because
    //    the native names the flag that is actually wrong and is the better tier.
    ['--clock-mean NaN', ['--clock-mean', 'nan', '--clock-sd', '0.3'], 'uclnClockTerm', 'logMean must be finite'],
  ])('%s is refused by name on both tiers', (_label, extra, term, needle) => {
    const out = join(dir, `o-${extra.join('')}.sto`);
    const native = run(NATIVE, ['--reproducible', ...base, ...extra, '-o', out]);
    expect(native.text).toContain(needle);
    expect(native.text).toContain(term);
    // ⛔ And NO output file: a refusal that still wrote a history would be the frozen-chain defect
    //    with a warning attached.
    expect(existsSync(out)).toBe(false);

    const ts = run('npx', ['tsx', TS_CLI, ...base, ...extra, '-o', join(dir, 'ts.sto')]);
    expect(ts.text).toContain(needle);
    expect(ts.text).toContain(term);
  });

  /**
   * ⚠ DECLARED DIVERGENCE (native is the BETTER tier, so it is NOT mirrored): a bare
   * `--clock-mean nan` with the SD left to its empirical default makes the reference blame
   * `logSd` (the NaN contaminates its empirical-sigma formula — see the comment on the cell
   * above), while the native names `logMean`.  BOTH tiers refuse, both name the same TERM, and
   * the native's sentence is the correct diagnosis.  Pinned so that a reference fix — which would
   * make the two sentences agree — is a VISIBLE test change rather than a silent drift.
   */
  test('a bare --clock-mean NaN refuses on both tiers, with the reference mis-naming the flag', () => {
    const extra = ['--clock-mean', 'nan'];
    const native = run(NATIVE, ['--reproducible', ...base, ...extra, '-o', join(dir, 'bare-n.sto')]);
    expect(native.text).toContain('uclnClockTerm: logMean must be finite');

    const ts = run('npx', ['tsx', TS_CLI, ...base, ...extra, '-o', join(dir, 'bare-t.sto')]);
    expect(ts.text).toContain('uclnClockTerm:');
    // The reference blames the SD for a bad MEAN.  If this flips, the divergence is closed and the
    // cell above can absorb this one.
    expect(ts.text).toContain('logSd must be positive finite, got NaN');
  });

  /**
   * ⛔ NON-VACUITY: the SAME argv with a valid `--clock-sd` must RUN on both tiers.  Without this the
   * three cells above are satisfied by a binary that refuses every dated run.
   */
  test('a valid --clock-sd runs on both tiers', () => {
    const nOut = join(dir, 'ok-native.sto');
    const native = run(NATIVE, ['--reproducible', ...base, '--clock-sd', '0.3', '-o', nOut]);
    expect(native.code).toBe(0);
    expect(existsSync(nOut)).toBe(true);
    expect(native.text).not.toContain('logSd must be positive finite');

    const tOut = join(dir, 'ok-ts.sto');
    const ts = run('npx', ['tsx', TS_CLI, ...base, '--clock-sd', '0.3', '-o', tOut]);
    expect(ts.code).toBe(0);
    expect(existsSync(tOut)).toBe(true);
  });
});
