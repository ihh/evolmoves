/**
 * ⛔ `marginal-likelihood` accepted 17 of the spec's 41 flags, and the four MOVE WEIGHTS among the
 * missing ones fell through to derive-Default ZERO.
 *
 * ✔ MEASURED 2026-12-16: the native sampled BRANCH LENGTHS ONLY — no alignment, no topology — so
 * this subcommand's primary output was the marginal likelihood of a DIFFERENT POSTERIOR:
 *     native  log p(D) = -166.28      reference  -89.22      (same input, same seed)
 * ✔ The diagnosis was confirmed by making the REFERENCE match rather than by reading code: zeroing
 * its alignment and topology weights moved it to -162.62, beside the native, so ~75 of the 77 nats
 * were exactly this narrowing.
 *
 * ⚠⚠ THE TIERS STILL DISAGREE, AND THIS FILE DOES NOT PRETEND OTHERWISE.  After wiring:
 *     native -40.97 ± 0.031 / -39.66 ± 0.026       reference -87.24 ± 0.041 / -88.44 ± 0.054
 * Each tier is SELF-CONSISTENT across seeds (~1.3 nats) and they differ by ~47 — about 1000x the
 * reported SE, so systematic, not Monte-Carlo error.  RULED OUT by measurement: the per-rung
 * reconstruction (replacing `logL_tempered/beta` with the raw untempered series changed the answer by
 * EXACTLY NOTHING, -40.967 both ways), the beta ladder (reproduces Xie 2011 `(k/K)^(1/alpha)` to 6
 * decimals), the move weights, the branch-length prior rate (1.0 on both tiers) and the chain-tuning
 * defaults.  ⬜ The open lead is the TEMPERING SHAPE: CLAUDE.md records that base TKF92 tempers the
 * pair HMM PER TRANSITION while a factor override tempers RESULT-LEVEL — identical at T=1, different
 * at every hot rung, and stepping-stone's validity rests on each rung sampling P^beta.  That is a
 * LEAD, not a finding; the one hypothesis tested today was equally plausible and was refuted.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const D = __dirname + '/__data__';
const FIX = path.join(D, 'protein-clean4.stk');
const ready = fs.existsSync(NATIVE) && fs.existsSync(FIX) && fs.existsSync(path.join(D, 'lg.json'));

const ml = (extra: string[]) =>
  spawnSync(NATIVE, ['--reproducible', 'marginal-likelihood', '-i', FIX, '-m', path.join(D, 'lg.json'),
                     '--rungs', '2', '--num-iter-per-rung', '4', '-s', '42', ...extra],
            { encoding: 'utf-8', timeout: 120000, cwd: REPO });

/** Flags that were `error: unexpected argument` (exit 2) and the reference accepts. */
const WIRED = [
  ['--band-width', '8'], ['--expansion-prob', '0.25'], ['--scale-bound', '0.2'],
  ['--pendant-tries', '2'], ['--pendant-sigma', '0.5'], ['--slide-reach', '4'],
  ['--slide-decay', '0.9'], ['--slice-width', '2'], ['--slice-steps', '5'],
  ['--weight-align', '2'], ['--weight-spr', '2'], ['--weight-spra', '2'],
  ['--weight-slide', '2'], ['--weight-slice-branch', '1'], ['--weight-slide-node', '1'],
  ['--weight-slide-node-align', '1'], ['--weight-spra-pendant-mtm', '1'],
  ['--weight-batch-reattach', '1'], ['--bmtr-candidates', '8'], ['--bmtr-external', 'uniform'],
  ['--bmtr-reach', '3'], ['--reattach-attach-beta', '0.2'],
];
/** No `NativeRunConfig` field exists — default accepted, non-default REFUSED BY NAME. */
const UNWIRED: ReadonlyArray<readonly [string, string, string]> = [
  ['--weight-timevalid-slide', '0', '1'],
  ['--weight-timevalid-slide-mtm', '0', '1'],
  ['--bmtr-defer-pendant', '', ''],      // boolean: absent ok, present refused
  ['--reattach-attach', 'likelihood', 'uniform'],
];

describe('marginal-likelihood accepts the reference chain-tuning surface', () => {
  for (const [flag, val] of WIRED) {
    (ready ? it : it.skip)(`${flag} parses and runs`, () => {
      const r = ml([flag, val]);
      // ⛔ exit 2 is clap's "unexpected argument" — the exact failure this closes.
      expect(`${flag} :: exit ${r.status}`).toBe(`${flag} :: exit 0`);
    }, 120000);
  }

  for (const [flag, dflt, bad] of UNWIRED) {
    (ready ? it : it.skip)(`${flag} is accepted at its default and refused BY NAME otherwise`, () => {
      const ok = dflt === '' ? ml([]) : ml([flag, dflt]);
      expect(`${flag} default :: exit ${ok.status}`).toBe(`${flag} default :: exit 0`);
      const no = bad === '' ? ml([flag]) : ml([flag, bad]);
      expect(no.status).toBe(1);
      // ⛔ The message must say PORT GAP, not imply the flag is disallowed on the merits.
      expect(no.stderr ?? '').toMatch(/is not wired on the native tier/);
      expect(no.stderr ?? '').toMatch(/PORT GAP/);
    }, 120000);
  }

  (ready ? it : it.skip)('the default chain samples alignment AND topology, not branch lengths alone', () => {
    // ⛔ THE REGRESSION THIS FILE EXISTS FOR.  The four weights defaulting to 0 is what made the
    // native integrate a different posterior, and nothing would have failed if they returned to 0.
    const src = fs.readFileSync(path.join(REPO, 'rust/src/bin/evolmoves/args.rs'), 'utf-8');
    const start = src.indexOf('    MarginalLikelihood {');
    const block = src.slice(start, src.indexOf('\n    }', start));
    for (const [flag, want] of [['weight-align', '5.0'], ['weight-spr', '1.0'],
                                ['weight-spra', '1.0'], ['weight-branch', '3.0'],
                                ['weight-scale', '2.0']] as const) {
      const m = block.match(new RegExp(`long = "${flag}"[^\\]]*?default_value_t = ([0-9.]+)`));
      expect(`${flag} default ${m?.[1]}`).toBe(`${flag} default ${want}`);
    }
  });
});
