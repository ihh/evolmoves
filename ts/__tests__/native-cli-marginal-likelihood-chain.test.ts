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
 * ★ THE TIERS NOW AGREE — BIT-IDENTICALLY (2026-12-16, port-debt I-1 CLOSED).  After this wiring they
 * still differed by ~47 nats (native −40.97 / reference −87.24), and this header recorded that as an
 * open divergence with the TEMPERING SHAPE as its lead.  ⛔ That lead was WRONG.  ✔ The cause was ONE
 * line in `commands/marginal_likelihood.rs`: a `suppress_degree2_nodes` call the reference's arm does
 * not make, which DELETES an internal node and a branch and so reported the evidence for a different
 * model.  Removed; `logMarginalLikelihood` and every `logIncrement` now match to the BIT at seeds
 * 42 / 7 / 11, pinned by `native-cli-marginal-likelihood-cross-tier.test.ts`.
 *
 * ⚠ Kept here because this file is where the next reader lands: the defect was invisible at the
 * INITIAL state (both trees score −169.7357 to 1e-6) and invisible with the alignment/topology movers
 * OFF (0.23 nats apart).  Both of the cheap probes REFUTE it.  The measurement that settled it was
 * making the REFERENCE reproduce both numbers — same `runMCMC`, same seed, β=1, mean untempered logL
 * −87.47 as parsed vs −39.99 suppressed.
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
/** ⚠ The fourth element is the REFUSAL'S OWN NEEDLE, because the three rows no longer share one
 *  message.  ⛔ `--bmtr-defer-pendant` was RE-REASONED 2026-12-21: it used to say "not wired on the
 *  native tier", and the field it named arrived on 2026-12-20 with the M3b deferred-pendant port.
 *  ✔ Wiring it then MEASURED the REFERENCE to SILENTLY DROP the flag in this subcommand (identical
 *  log p(D) with and without, while `manifestRole` is "binding"), so the native refuses rather than
 *  diverging or propagating the drop — GitHub issue #72.  A shared needle would have hidden that. */
const UNWIRED: ReadonlyArray<readonly [string, string, string, RegExp]> = [
  // ⛔⛔ RE-POINTED 2026-12-22 — these two are a MIRRORED refusal, not a port gap, and the old needle
  //    pinned a message that asserted the opposite.  ✔ MEASURED: the reference THROWS, uncaught,
  //    "runMCMC: timeValidSlide/timeValidSlideMtm move requires a uclnClockTerm in priorTerms" —
  //    correct, since the dated movers draw reattachment clock rates from the UCLN created-rate
  //    marginal and this subcommand has no dated tree.  ⇒ the native is the BETTER tier here (one
  //    named line against a Node stack trace); the cell below additionally requires the REFERENCE to
  //    refuse, so if it ever starts accepting them this goes red and the row is re-opened deliberately.
  ['--weight-timevalid-slide', '0', '1', /The reference refuses it too/],
  ['--weight-timevalid-slide-mtm', '0', '1', /The reference refuses it too/],
  ['--bmtr-defer-pendant', '', '', /SILENTLY DROPS/],   // boolean: absent ok, present refused
];

/** ★★ MOVED OUT OF `UNWIRED` 2026-12-22: `--reattach-attach uniform` is PORTED, and its refusal's
 *  reason was wrong about which field it described.  It said "the config carries only
 *  reattach_attach_beta"; ✔ that IS the encoding — `run.rs` reads
 *  `Some(cfg.reattach_attach_beta).filter(|&b| b > 0.0)` into the engine's `attach_likelihood`, so
 *  β = 0.0 IS "uniform", which is how the `mcmc` handler has expressed it all along.  (The
 *  "coerced 0.0⇒1.0 at use" note the register quoted belongs to `pendant_sigma`, a different field
 *  that merely shares the raw-default-0 convention.)
 *  ⛔ `nn` stays refused on BOTH subcommands — it is unported everywhere. */
const ATTACH_POLICIES: ReadonlyArray<readonly [string, boolean]> = [
  ['likelihood', true], ['uniform', true], ['nn', false],
];

describe('marginal-likelihood accepts the reference chain-tuning surface', () => {
  for (const [flag, val] of WIRED) {
    (ready ? it : it.skip)(`${flag} parses and runs`, () => {
      const r = ml([flag, val]);
      // ⛔ exit 2 is clap's "unexpected argument" — the exact failure this closes.
      expect(`${flag} :: exit ${r.status}`).toBe(`${flag} :: exit 0`);
    }, 120000);
  }

  for (const [policy, ok] of ATTACH_POLICIES) {
    (ready ? it : it.skip)(`--reattach-attach ${policy} ${ok ? 'runs' : 'is refused by name'}`, () => {
      const r = ml(['--reattach-attach', policy]);
      if (ok) {
        expect(`${policy} :: exit ${r.status}`).toBe(`${policy} :: exit 0`);
      } else {
        // ★ NEEDLE RE-POINTED 2026-12-26: the `is not ported` refusal was RETIRED on 2026-12-23,
        //   when `--reattach-attach nn` was measured NOT to be a capability at all — the reference's
        //   `coerceOption` validates enums against the spec's own `choices` and FAILS SOFT to the
        //   default, so no `nn` attachment chain is reachable from either CLI by any route.  The
        //   native refusal survives as a DELIBERATE native-stricter divergence (it refuses the
        //   VALUE where the reference silently substitutes), which is what this needle now pins.
        //   ⛔ It must NOT read `not ported`: that sentence would send a reader to work that was
        //   measured not to exist, which is exactly why the message was changed.
        expect(r.status).toBe(1);
        expect(r.stderr ?? '').toMatch(/--reattach-attach must be likelihood\|uniform/);
        expect(r.stderr ?? '').not.toMatch(/not ported/);
      }
    }, 120000);
  }

  /** ⛔ NON-VACUITY: `uniform` must actually SELECT a different policy, not merely parse.  Without
   *  this the three cells above pass on a binary that ignores the value entirely. */
  (ready ? it : it.skip)('--reattach-attach uniform CHANGES the estimate', () => {
    const lik = ml(['--reattach-attach', 'likelihood']);
    const uni = ml(['--reattach-attach', 'uniform']);
    expect(lik.status).toBe(0);
    expect(uni.status).toBe(0);
    expect(uni.stdout).not.toBe(lik.stdout);
  }, 240000);

  for (const [flag, dflt, bad, needle] of UNWIRED) {
    (ready ? it : it.skip)(`${flag} is accepted at its default and refused BY NAME otherwise`, () => {
      const ok = dflt === '' ? ml([]) : ml([flag, dflt]);
      expect(`${flag} default :: exit ${ok.status}`).toBe(`${flag} default :: exit 0`);
      const no = bad === '' ? ml([flag]) : ml([flag, bad]);
      expect(no.status).toBe(1);
      // ⛔ The message must explain itself, not merely decline — for #72 that the REFERENCE drops the
      //    flag and why matching would be worse; for the dated movers that the reference refuses too.
      //    Each row carries its own needle so a reworded refusal cannot pass on a sibling's.
      expect(no.stderr ?? '').toMatch(needle);
      // ⛔⛔ AND NO REFUSAL MAY CLAIM "PORT GAP" HERE ANY MORE.  The one that did was MEASURED WRONG
      //    (the reference throws on the dated movers), and a refusal asserting a false fact about the
      //    other tier sends the next reader to work that does not exist.
      expect(no.stderr ?? '').not.toMatch(/PORT GAP/);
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
