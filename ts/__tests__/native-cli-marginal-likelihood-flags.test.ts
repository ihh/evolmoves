/**
 * ⛔ `marginal-likelihood`'s flag surface against the REFERENCE's option spec.
 *
 * ✔ MEASURED 2026-12-16: of the 41 flags the TypeScript option spec declares for this subcommand,
 * the native clap accepted 5.  SIX of the absent ones are pure RENAMES — the native implements the
 * same feature under a different name — so a command line copied from the reference died with
 * `error: unexpected argument '--rungs' found` at exit 2, a PARSE error saying nothing about the
 * flag existing as `--mcmc-k`.  Those six are now `visible_alias`es, which is the honest repair: the
 * capability is present and only the spelling differed, so refusing would have been wrong.
 *
 * ⚠ The OTHER 29 are a PLUMBING gap, not missing capability — ✔ measured, all 29 exist on `mcmc`,
 * and `commands/marginal_likelihood.rs` HARDCODES the corresponding `NativeRunConfig` fields
 * (`band_width: INFINITY`, `local_envelope: false`, `minimal_realign_envelope: false`,
 * `realign_only_when_necessary: true`, the move weights).  Wiring them is a FEATURE — each changes
 * what the stepping-stone chain does, hence the estimate — not a defect fix, so it is sized and
 * named rather than smuggled in here.  Their current failure mode is a LOUD parse error, not a
 * silent wrong answer.  `--json` alone is absent from both subcommands.
 *
 * ⚠ This gate exists because `native-cli-flag-surface`'s complete-surface probe is `mcmc`-ONLY, so
 * no subcommand but `mcmc` had its spec surface checked at all.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const STK = path.join(__dirname, '__data__', 'test.stk');
const LG = path.join(__dirname, '__data__', 'lg.json');
const ready = fs.existsSync(NATIVE) && fs.existsSync(STK) && fs.existsSync(LG);

/** The reference spelling -> the native's own name for the SAME feature. */
const RENAMES: ReadonlyArray<readonly [string, string, string]> = [
  ['--rungs', '--mcmc-k', '4'],
  ['--alpha', '--mcmc-alpha', '0.3'],
  ['--num-iter-per-rung', '--iters-per-rung', '20'],
  ['--burn-in-per-rung', '--burnin-per-rung', '5'],
  ['--bootstrap-replicates', '--bootstrap', '3'],
  ['--prior-rate', '--bl-prior-rate', '10'],
];

const run = (a: string[]) => spawnSync(NATIVE, a, { encoding: 'utf-8', timeout: 300000, cwd: REPO });

describe('marginal-likelihood: the reference spellings are accepted', () => {
  (ready ? it : it.skip)('each reference spelling parses, and is not a clap "unexpected argument"', () => {
    for (const [tsFlag, , value] of RENAMES) {
      const r = run(['marginal-likelihood', '-i', STK, '-m', LG, tsFlag, value]);
      // ⛔ exit 2 is clap's parse failure — the defect.  Any other outcome means the flag was PARSED.
      expect(`${tsFlag} -> exit ${r.status}`).not.toBe(`${tsFlag} -> exit 2`);
      expect(r.stderr ?? '').not.toMatch(/unexpected argument/);
    }
  }, 420000);

  (ready ? it : it.skip)('the alias and the native name are the SAME option, not two', () => {
    // ⛔ NON-VACUITY: an alias that silently created a SECOND independent option would let both be
    // passed at once.  clap rejects that for one option, which is what proves they are aliases.
    for (const [tsFlag, nativeFlag, value] of RENAMES) {
      const r = run(['marginal-likelihood', '-i', STK, '-m', LG, tsFlag, value, nativeFlag, value]);
      expect(`${tsFlag}/${nativeFlag} duplicate exit ${r.status}`).not.toBe(
        `${tsFlag}/${nativeFlag} duplicate exit 0`,
      );
    }
  }, 420000);

  (ready ? it : it.skip)('--help lists the reference spelling, so it is discoverable', () => {
    const h = run(['marginal-likelihood', '--help']);
    expect(h.status).toBe(0);
    for (const [tsFlag] of RENAMES) {
      expect(h.stdout ?? '').toContain(tsFlag);
    }
  }, 120000);
});
