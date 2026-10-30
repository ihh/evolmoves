/**
 * N6: the native `mcmc` composition reject matches the TS mcmc CLI (checkFactorExclusivity +
 * selectTreePrior two-prior + findDeclaredOptsConflict), descriptor-driven (rust/src/cli/validate_composition.rs),
 * with byte-identical message CONTENT.  Both tiers exit 1 + emit the same phrase on an invalid plugin
 * composition; both accept a valid one.  (The `Error:`-vs-`evolmoves:` CLI prefix differs by tier — the
 * assertions use `.toContain` on the core phrase, matching the other native-cli error-contract gates.)
 *
 * The manifest-path-only rules (alphabet-mismatch / requiresGroup clock-needs-dated / requiresInput dates)
 * are NOT run by the TS mcmc CLI, so they are not asserted here — they ride with the launch/import port.
 */
import { describe, test, expect } from '@jest/globals';
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');

function runNative(args: string[]) { return spawnSync(NATIVE, ['--reproducible', ...args], { encoding: 'utf-8', timeout: 120000, cwd: REPO }); }
function runTS(args: string[]) { return spawnSync('npx', ['tsx', CLI, 'mcmc', ...args], { encoding: 'utf-8', timeout: 120000, cwd: REPO }); }
function tmp(name: string, body: string): string {
  const p = path.join(os.tmpdir(), `vc-${name}-${Date.now()}-${Math.random().toString(36).slice(2)}`);
  fs.writeFileSync(p, body); return p;
}

const DNA = [
  '# STOCKHOLM 1.0',
  '#=GF NH ((A:0.1,B:0.1)X:0.1,(C:0.1,D:0.1)Y:0.2)R;',
  'A ACGTACGT', 'B ACGTTCGT', 'C ACGAACGT', 'D TCGTACGT', '//', '',
].join('\n');

const maybe = fs.existsSync(NATIVE) ? describe : describe.skip;

maybe('N6: native mcmc composition reject == TS CLI (message content)', () => {
  // (invalid flags, a core phrase BOTH tiers must emit)
  const INVALID: { label: string; flags: string[]; phrase: string }[] = [
    { label: 'two substitution owners', flags: ['--gtr', '--sample-cat'], phrase: '--gtr / --sample-cat each own the substitution-felsenstein likelihood factor; choose one.' },
    { label: 'two tree priors', flags: ['--yule', '--birth-death'], phrase: '--yule and --birth-death both own the tree prior; choose one.' },
    { label: 'owner × --gamma', flags: ['--sample-cat', '--gamma', '4'], phrase: '--sample-cat and --gamma are mutually exclusive (distinct substitution sub-models); choose one.' },
    { label: 'electric-monk × --sample-indel', flags: ['--electric-monk', '--sample-indel'], phrase: '--electric-monk turns the indel model off, so there are no indel rates to sample; drop --sample-indel.' },
    // ★ 2026-10-29 — THE OPERAND ORDER.  The pairwise exclusivity message names its operands in the
    // CENSUS push order, and `commands/mcmc.rs` pushed `--sample-tkfdp` 3rd while factorPluginRegistry
    // (and `SUBSTITUTION_OWNERS`) has it **11th**, so the native printed "--sample-tkfdp / --sample-raser
    // …" where TS prints "--sample-raser / --sample-tkfdp …".  Decision-identical, so only a
    // message-pinning cell can see it — and the pre-existing `--gtr × --sample-cat` cell could not,
    // because gtr precedes both on BOTH tiers.  These three pin owners that FOLLOW tkfdp on one tier and
    // precede it on the other, which is exactly where the swap shows.  (The ORDER itself is now also
    // guarded source-side by `the_mcmc_census_pushes_substitution_owners_in_registry_order`.)
    { label: 'tkfdp operand order vs raser', flags: ['--sample-raser', '--sample-tkfdp'], phrase: '--sample-raser / --sample-tkfdp each own the substitution-felsenstein likelihood factor; choose one.' },
    { label: 'tkfdp operand order vs raser-persite', flags: ['--sample-raser-persite', '--sample-tkfdp'], phrase: '--sample-raser-persite / --sample-tkfdp each own the substitution-felsenstein likelihood factor; choose one.' },
    { label: 'tkfdp operand order vs mutsel-sites', flags: ['--sample-mutsel-sites', '2', '--sample-tkfdp'], phrase: '--sample-mutsel-sites / --sample-tkfdp each own the substitution-felsenstein likelihood factor; choose one.' },
  ];
  for (const { label, flags, phrase } of INVALID) {
    test(`rejects: ${label}`, () => {
      const fx = tmp('dna', DNA); const o = tmp('o', '');
      try {
        const n = runNative(['mcmc', '-i', fx, '-n', '2', '-o', o, ...flags]);
        const t = runTS(['-i', fx, '-n', '2', '-o', o, ...flags, '-q']);
        expect(n.status).toBe(1);
        expect(t.status).toBe(1);
        expect(n.stderr).toContain(phrase);
        expect(t.stderr).toContain(phrase);
      } finally { fs.unlinkSync(fx); try { fs.unlinkSync(o); } catch { /* */ } }
    }, 120000);
  }

  test('accepts a valid single-owner composition (--gtr) on both', () => {
    const fx = tmp('dna', DNA); const on = tmp('on', ''); const ot = tmp('ot', '');
    try {
      expect(runNative(['mcmc', '-i', fx, '-n', '2', '-o', on, '--gtr']).status).toBe(0);
      expect(runTS(['-i', fx, '-n', '2', '-o', ot, '--gtr', '-q']).status).toBe(0);
    } finally { fs.unlinkSync(fx); try { fs.unlinkSync(on); } catch { /* */ } try { fs.unlinkSync(ot); } catch { /* */ } }
  }, 120000);
});
