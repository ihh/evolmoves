/**
 * ★★ **THE OPTION SPEC AND THE CLAP DEFINITIONS WERE TWO INDEPENDENT DECLARATIONS, and five
 * CHAIN-DEFINING flags fell through the gap.**
 *
 * ✔ MEASURED 2026-12-18, diffing the built binary's `mcmc --help` against `options_spec_table.rs`:
 * **12** flags are in `--help` with no spec row.  Seven are native-only tooling (`--fast`,
 * `--reproducible`, `--dump-engine-config`, `--move-stats`, `--sample-histories`,
 * `--trajectory-hash`, and clap's own `--help`).  The other **five are chain-defining**:
 * `--beta-power` and `--weight-trait-{exch,freq,rate,bssvs}`.
 *
 * ⛔ **WHY A MISSING SPEC ROW IS NOT COSMETIC.**  The spec is the manifest vocabulary: `launch`
 * REFUSES a manifest naming an option that has no row, because *"a manifest naming an option that
 * does not exist would run a DIFFERENT analysis than it describes"*.  So a chain-defining flag
 * outside the spec is **unreachable through manifest replay on both tiers**, carries no
 * `manifestRole` (⇒ the ledger's binding-key partition cannot see it), and never reaches the web UI.
 *
 * ★★ **AND ALL FIVE WERE ALREADY DECLARED ON THE TYPESCRIPT SIDE — this is a gap between two
 * registries, not a native extension.**  ✔ `ts/phylogeo/trait-ctmc.ts` declares
 * `cliFlag: '--weight-trait-rate'` / `'--weight-trait-bssvs'` on its own `MoveDescriptor`s, and
 * `traitCTMCTerm` has accepted `exchWeight`/`freqWeight`/`rateWeight`/`bssvsWeight` (default 1 each)
 * since it was written.  ✔ `runMCMC` has declared AND VALIDATED `betaPower` (in [0,1]) all along.
 * What was missing in TypeScript was the spec row (so commander never registered the flag) and the
 * one-line hop in `run-analysis.ts` that reads it.  Both are now present.
 *
 * ⚠ **A SPEC ROW WITHOUT THE WIRING WOULD HAVE BEEN WORSE than the gap it closes.**  The TypeScript
 * CLI registers commander options GENERICALLY from the spec (`ts/cli/evolmoves.ts:512-537`), so a
 * row alone makes TS *parse* `--beta-power` and then silently ignore it — the issue-#159
 * silent-drop class.  The rows and the wiring are one change for that reason.
 *
 * ⚠ The measured population behind this gate is wider than the five: **14** `MoveDescriptor.cliFlag`
 * declarations have no spec row, and 12 of those exist on NEITHER tier (at least one,
 * `--weight-mix-exch`, is a STALE rename of the shipped `--weight-cmixture-exch`).  That is the same
 * two-registry drift seen from the other side, and it is the subject of the cross-registry census,
 * not of this cross-tier gate.
 */
import { execFileSync } from 'node:child_process';
import { mkdtempSync, writeFileSync, readFileSync, existsSync } from 'node:fs';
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

const dir = mkdtempSync(join(tmpdir(), 'specrow-'));
const input = join(dir, 'in.sto');
writeFileSync(input, STOCKHOLM);
const demes = join(dir, 'demes.tsv');
writeFileSync(demes, 'A\tx\nB\ty\nC\tx\nD\ty\n');
const haveNative = existsSync(NATIVE);

function runNative(args: string[], out: string): number {
  // `--reproducible` is the Audit tier — the one that is bit-identical to the TypeScript.
  try {
    execFileSync(NATIVE, ['--reproducible', ...args, '-o', out],
      { stdio: ['ignore', 'pipe', 'pipe'], timeout: 900_000 });
    return 0;
  } catch (e) { return (e as { status?: number }).status ?? 1; }
}
function runTs(args: string[], out: string): number {
  try {
    execFileSync('npx', ['tsx', TS_CLI, ...args, '-o', out],
      { stdio: ['ignore', 'pipe', 'pipe'], timeout: 900_000, cwd: join(__dirname, '..', '..') });
    return 0;
  } catch (e) { return (e as { status?: number }).status ?? 1; }
}

/** The base chain. 20 iterations is enough for a weight change to move the trajectory. */
const BASE = ['mcmc', '-i', input, '--alphabet', 'protein', '-n', '20', '-s', '42'];
const TRAIT = ['--trait-ctmc', 'x,y', '--trait-data', demes];

/**
 * Each row: the flag under test, the argv that activates whatever it governs, a NON-DEFAULT value,
 * and the DEFAULT value.  The gate asserts three things per row, and all three are needed:
 *   (1) BOTH tiers accept the flag              — the property the spec row buys
 *   (2) the two tiers agree BYTE-FOR-BYTE on it — the port is faithful at a non-default value
 *   (3) non-default ≠ default on BOTH tiers     — NON-VACUITY: without it, a flag that both tiers
 *                                                 parse and both ignore passes (1) and (2)
 */
const CASES: Array<{ name: string; flag: string; extra: string[]; nonDefault: string; dflt: string }> = [
  { name: '--beta-power (the single-rung stepping-stone primitive)',
    flag: '--beta-power', extra: [], nonDefault: '0.5', dflt: '1' },
  { name: '--weight-trait-exch', flag: '--weight-trait-exch', extra: TRAIT, nonDefault: '5', dflt: '1' },
  { name: '--weight-trait-freq', flag: '--weight-trait-freq', extra: TRAIT, nonDefault: '5', dflt: '1' },
  { name: '--weight-trait-rate', flag: '--weight-trait-rate', extra: TRAIT, nonDefault: '5', dflt: '1' },
  { name: '--weight-trait-bssvs', flag: '--weight-trait-bssvs', extra: [...TRAIT, '--trait-bssvs'],
    nonDefault: '5', dflt: '1' },
];

(haveNative ? describe : describe.skip)('spec-row flags are real on BOTH tiers', () => {
  for (const c of CASES) {
    it(`${c.name}: both tiers accept it, agree byte-for-byte, and it MOVES the chain`, () => {
      const argv = [...BASE, ...c.extra];
      const tag = c.flag.replace(/-/g, '');
      const nN = join(dir, `n-${tag}-nd.sto`), nD = join(dir, `n-${tag}-d.sto`);
      const tN = join(dir, `t-${tag}-nd.sto`), tD = join(dir, `t-${tag}-d.sto`);

      // (1) BOTH tiers accept the flag.  A missing spec row made the TS CLI exit 1 on an unknown
      //     option; a missing clap arg makes the native exit 2.  Either way this fails.
      expect(runNative([...argv, c.flag, c.nonDefault], nN)).toBe(0);
      expect(runTs([...argv, c.flag, c.nonDefault], tN)).toBe(0);
      expect(runNative([...argv, c.flag, c.dflt], nD)).toBe(0);
      expect(runTs([...argv, c.flag, c.dflt], tD)).toBe(0);

      // (3) NON-VACUITY first, so a vacuous pass of (2) cannot be mistaken for agreement.
      //     Checked on BOTH tiers: a flag only one tier honours is exactly the defect class here.
      expect(readFileSync(nN, 'utf8')).not.toBe(readFileSync(nD, 'utf8'));
      expect(readFileSync(tN, 'utf8')).not.toBe(readFileSync(tD, 'utf8'));

      // (2) and the two tiers run the SAME chain at the non-default value.
      expect(readFileSync(nN, 'utf8')).toBe(readFileSync(tN, 'utf8'));
    });
  }
});
