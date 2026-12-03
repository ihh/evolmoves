/**
 * ★★ **W6.B — the POSITIVE-FINITE RATE guards, cross-tier.**
 *
 * ⛔⛔ MEASURED 2026-12-03: the reference carries **46** named `must be positive finite` refusals;
 * the native carried **three**.  They guard term-constructor parameters — Exponential prior rates,
 * migration-rate priors — where a zero or negative value is not "off" but DEGENERATE: the
 * log-density is `−∞` at every state, so the chain FREEZES while exiting 0 and writing a plausible
 * output file.
 *
 * ✔ Before the guard, on a 40-iteration chain: `--bd-root-prior 0` went 7 → **2** distinct logL,
 * `--yule-lambda-prior 0` went 11 → **3** — exit 0, stderr EMPTY — where the reference exits 1
 * naming the parameter.  That is the same class as the `--clock-sd 0` defect fixed earlier the same
 * day, whose chain had ONE distinct logL.
 *
 * ⛔⛔ **A BLANKET RULE WOULD BE WRONG, and the control below is what pins that.**  ✔ MEASURED:
 * `--bl-prior-rate 0` runs correctly and is UNCHANGED from the no-flag chain — there `0` is the
 * documented OFF sentinel.  Refusing it would delete a shipped feature.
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
  'A ACGTACGTACGGTA',
  'B ACGTTCGTTACGTA',
  'C ACGAACGTAGCGTA',
  'D ACGTACGAACGGTA',
  '//',
  '',
].join('\n');

function run(cmd: string, args: string[]): { code: number; text: string } {
  try {
    const out = execFileSync(cmd, args, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], timeout: 900_000 });
    return { code: 0, text: out };
  } catch (e) {
    const err = e as { status?: number; stdout?: string; stderr?: string };
    return { code: err.status ?? 1, text: `${err.stdout ?? ''}${err.stderr ?? ''}` };
  }
}

const dir = mkdtempSync(join(tmpdir(), 'rateguard-'));
const input = join(dir, 'in.sto');
writeFileSync(input, STOCKHOLM);
const base = ['mcmc', '-i', input, '--alphabet', 'protein', '--time-tree', '-n', '20', '-s', '3'];
const haveNative = existsSync(NATIVE);

/**
 * ⚠ A SUBSET of the native table, chosen as the rows whose tree prior this fixture can actually run
 * — a contemporaneous 4-taxon tree.  The serial-epidemic priors (bdsky/bdsir/epiinf/bdmm) need dated
 * tips, so refusing them here would be a refusal for the WRONG reason and the test would pass while
 * asserting nothing about the guard.  Their rows are covered by the cargo-side census instead.
 */
const CASES: Array<[string, string[], string, string]> = [
  ['yule λ', ['--yule', '--yule-lambda-prior', '0'], 'yuleTerm', 'lambdaPriorRate'],
  ['yule root', ['--yule', '--yule-root-prior', '0'], 'yuleTerm', 'rootAgePriorRate'],
  ['crBD d', ['--birth-death', '--bd-diversification-prior', '0'], 'birthDeathTerm', 'diversificationPriorRate'],
];

(haveNative ? describe : describe.skip)('a degenerate prior rate is refused by name on BOTH tiers', () => {
  test.each(CASES)('%s', (_label, extra, term, param) => {
    const out = join(dir, `o-${extra.join('')}.sto`);
    const native = run(NATIVE, ['--reproducible', ...base, ...extra, '-o', out]);
    expect(native.code).not.toBe(0);
    expect(native.text).toContain(`${term}: ${param} must be positive finite`);
    // ⛔ ...and NOTHING was written: a refusal that still produced a history would be the frozen
    //    chain with a warning attached, which is the defect this guard exists for.
    expect(existsSync(out)).toBe(false);

    const ts = run('npx', ['tsx', TS_CLI, ...base, ...extra, '-o', join(dir, 'ts.sto')]);
    expect(ts.code).not.toBe(0);
    // The reference's wording, which the native mirrors verbatim.
    expect(ts.text).toContain(`${term}: ${param} must be positive finite`);
  });

  /**
   * ★★ **A DECLARED NATIVE-ONLY REFUSAL, pinned separately BECAUSE the wordings differ.**
   *
   * ⛔ MEASURED: the reference names a root-age prior only for `yuleTerm`.  For crBD (and FBD,
   * BDSKY, BDSIR, EpiInf, BDMM, MASCO) `--bd-root-prior 0` still FAILS there — exit 1 — but with
   * `Term operator 'timeTreeMoves.nodeHeightSlide' produced NaN logAccept`, a symptom three steps
   * from the cause.  ⇒ no run that works in the reference is refused natively; the native is simply
   * the tier that says WHICH flag is wrong.
   *
   * ⚠ My first version of this file asserted the native's wording against the REFERENCE too, and it
   * failed — correctly.  Pinning both sentences separately is what keeps the asymmetry visible
   * instead of tempting someone to weaken the native message until the two match.
   */
  test('crBD root: both tiers refuse, and only the native names the flag', () => {
    const extra = ['--birth-death', '--bd-root-prior', '0'];
    const out = join(dir, 'bdroot.sto');
    const native = run(NATIVE, ['--reproducible', ...base, ...extra, '-o', out]);
    expect(native.code).not.toBe(0);
    expect(native.text).toContain('birthDeathTerm: rootAgePriorRate must be positive finite');
    expect(existsSync(out)).toBe(false);

    const ts = run('npx', ['tsx', TS_CLI, ...base, ...extra, '-o', join(dir, 'ts-bdroot.sto')]);
    expect(ts.code).not.toBe(0);
    // The reference's ACTUAL symptom.  If this ever becomes a named refusal, this cell fails and the
    // row moves into CASES above — which is the designed signal, not a regression.
    expect(ts.text).toContain('produced NaN logAccept');
  });

  /** NaN must be refused too — `!(v > 0.0)` catches it where a naive `v <= 0.0` would not. */
  test('a NaN rate is refused, which `v <= 0` would miss', () => {
    const native = run(NATIVE, ['--reproducible', ...base, '--birth-death', '--bd-root-prior', 'nan',
      '-o', join(dir, 'nan.sto')]);
    expect(native.text).toContain('rootAgePriorRate must be positive finite, got NaN');
  });

  /**
   * ⛔ THE CONTROLS, and they carry the real weight: the guard must not refuse a legitimate run.
   * `--bl-prior-rate 0` is the documented OFF sentinel and MUST still run — it is the reason the
   * native carries a TABLE rather than a loop over every `*_prior` field.
   */
  test.each([
    ['the Yule default', ['--yule']],
    ['the crBD default', ['--birth-death']],
    ['the coalescent default', []],
  ])('%s still runs', (_l, extra) => {
    const out = join(dir, `ok-${extra.join('')}.sto`);
    const r = run(NATIVE, ['--reproducible', ...base, ...extra, '-o', out]);
    expect(r.code).toBe(0);
    expect(existsSync(out)).toBe(true);
  });

  test('--bl-prior-rate 0 is the OFF sentinel and must NOT be refused', () => {
    const out = join(dir, 'blzero.sto');
    const r = run(NATIVE, ['--reproducible', 'mcmc', '-i', input, '--alphabet', 'protein',
      '-n', '20', '-s', '3', '--bl-prior-rate', '0', '-o', out]);
    expect(r.code).toBe(0);
    expect(r.text).not.toContain('must be positive finite');
    expect(existsSync(out)).toBe(true);
  });
});
