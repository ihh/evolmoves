/**
 * MINT a golden fixture cell — the TS-certified half of the golden-fixture harness.
 *
 *     npx tsx scripts/golden/mint.ts --cell mcmc/base-dna [--cell ...] [--all]
 *
 * ## Why this script exists at all, and why it is TypeScript
 * A golden fixture answers "is this the engine we CERTIFIED?".  The dominant risk is therefore freezing
 * a WRONG value: a golden has zero statistical power about correctness, so if the certification was
 * wrong the freeze makes the bug immortal and actively protects it (the next person to fix it sees a red
 * suite and regenerates).  The only moment at which a native answer can be certified is while the
 * TypeScript reference still exists — so minting must run TS, and minting is therefore the ONE part of
 * the harness that is allowed to depend on it.  Verification (`cargo test --test golden_mcmc`,
 * `evolmoves golden verify`) must not, and does not.
 *
 * ## What it asserts before anything is written
 * Per cell, for the cell's exact token-form argv out of `rust/tests/golden/INDEX.json`:
 *   1. **FULL-ARGV equality** — the native binary (spawned `--reproducible`, the Audit tier) and
 *      `npx tsx ts/cli/evolmoves.ts mcmc` must produce byte-identical `-o` output and, where the cell
 *      freezes the trace layer, byte-identical `--trace` output.
 *   2. **GATE-ARGV equality** — the same comparison with the native-only sinks (`--trajectory-hash`,
 *      `--move-stats`) and the trace flags stripped, i.e. literally the invocation shape the live
 *      differential gate named in `--gate` asserts.  This is what ties the frozen cell to EXISTING
 *      green evidence rather than to a new claim made here.
 *   3. The native run must print nothing on stderr beyond informational `note:` lines.
 *
 * Only then does it hand off to `evolmoves golden mint`, which **re-checks the TS bytes in Rust**
 * against the artifacts it is about to freeze.  That re-check is the point: the certification is a
 * CHECKED FACT inside the writer, not a claim this script can assert into existence by passing a flag.
 * There is exactly one writer of the cell schema (Rust), so the schema cannot drift between a TS
 * minting driver and the Rust verifier.
 *
 * ## What it does NOT claim
 * `--trajectory-hash` and `--move-stats` are NATIVE-ONLY outputs — the TS CLI has no counterpart — so
 * they are frozen with `certified_by: "native-self"` and the mint does not pretend TS witnessed them.
 * Their cross-tier anchor is `native-cli-trajectory-hash.test.ts` (native == wasm per move) for the
 * digest, and the TS acceptance table (recorded as text in `minted.non_vacuity_at_mint`) for the
 * counters.
 */
import { spawnSync } from 'node:child_process';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';

// `package.json` is `"type": "module"`, so `__dirname` does not exist; derive it from import.meta.
const HERE = path.dirname(new URL(import.meta.url).pathname);
const REPO = path.resolve(HERE, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.join(REPO, 'ts', 'cli', 'evolmoves.ts');
const INDEX = path.join(REPO, 'rust', 'tests', 'golden', 'INDEX.json');
const ROOT = path.dirname(INDEX);

interface CellSpec {
  id: string;
  family: string;
  file: string;
  argv: string[];
  inputs: Array<{ token: string; file: string }>;
  layers: string[];
  trust: string;
  note: string;
}

/** `--gate` text per cell: the LIVE differential jest suite + test that must be green at mint.
 *  Mandatory — `evolmoves golden mint` refuses without it, because the freeze is a transcription of
 *  existing evidence and never a new claim. */
const GATES: Record<string, string> = {
  'mcmc/base-dna':
    'ts/__tests__/native-cli-resume-cross-tier.test.ts :: "base TKF92: all four legs byte-identical (incl. native-resume == TS-resume)" (leg 1: native-straight == TS-straight)',
  'mcmc/gtr':
    'ts/__tests__/native-cli-resume-cross-tier.test.ts :: "--gtr (+exch): all four legs byte-identical (incl. native-resume == TS-resume)" (leg 1)',
  'mcmc/gamma4':
    'ts/__tests__/native-cli-resume-cross-tier.test.ts :: "--gamma 4: all four legs byte-identical (incl. native-resume == TS-resume)" (leg 1)',
  'mcmc/gy94-codon':
    'ts/__tests__/native-cli-default-weights-parity.test.ts :: "--sample-gy-omega (DEFAULT weights => reattachMtm live) @ DEFAULT weights: native == TS byte-for-byte"',
};

/** `--cross-check` entries per cell.  `ts-only` is the honest marker for a cell with NO independent
 *  oracle (⇒ `trust: "single-oracle"` in the index, so the weakest cells stay a countable list rather
 *  than being indistinguishable from the strong ones). */
const CROSS_CHECKS: Record<string, string[]> = {
  'mcmc/base-dna': [
    'ts-only',
    'gate-argv-reproduced: native -o == TS -o at the gate\'s own argv (native-only sinks + trace flags stripped)',
  ],
  'mcmc/gtr': [
    'ts-only',
    'gate-argv-reproduced: native -o == TS -o at the gate\'s own argv',
  ],
  'mcmc/gamma4': [
    'ts-only',
    'gate-argv-reproduced: native -o == TS -o at the gate\'s own argv',
  ],
  'mcmc/gy94-codon': [
    'ts-only',
    'gate-argv-reproduced: native -o == TS -o at the gate\'s own argv',
  ],
};

function die(msg: string): never {
  process.stderr.write(`mint: ${msg}\n`);
  process.exit(1);
}

/** Render a cell's token argv, resolving `{{in:…}}` against the golden tree and the sink tokens
 *  against `work`.  `drop` removes a flag AND its value (for the gate-shaped argv). */
function render(spec: CellSpec, work: string, drop: string[] = []): { argv: string[]; out: string; trace: string } {
  const out = path.join(work, 'out.sto');
  const trace = path.join(work, 'trace.tsv');
  const argv: string[] = [];
  for (let i = 0; i < spec.argv.length; i++) {
    const tok = spec.argv[i];
    if (drop.includes(tok)) {
      // Flags in `drop` all take exactly one value.
      i++;
      continue;
    }
    if (tok === '{{out}}') argv.push(out);
    else if (tok === '{{trace}}') argv.push(trace);
    else if (tok === '{{hash}}') argv.push(path.join(work, 'trajectory.hash'));
    else if (tok === '{{stats}}') argv.push(path.join(work, 'move-stats.tsv'));
    else if (tok.startsWith('{{in:')) {
      const name = tok.slice(5, -2);
      const ir = spec.inputs.find((x) => x.token === name) ?? die(`cell ${spec.id}: no input token ${name}`);
      argv.push(path.join(ROOT, ir.file));
    } else argv.push(tok);
  }
  return { argv, out, trace };
}

const idx = JSON.parse(fs.readFileSync(INDEX, 'utf-8')) as { cells: CellSpec[] };
const args = process.argv.slice(2);
const wanted: string[] = [];
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--cell') wanted.push(args[++i]);
  else if (args[i] === '--all') wanted.push(...idx.cells.map((c) => c.id));
  else die(`unknown argument ${args[i]}`);
}
if (wanted.length === 0) die('pass --cell <id> (repeatable) or --all');
if (!fs.existsSync(NATIVE)) die(`native binary missing: ${NATIVE}\n  build with: cargo build --release --features cli --manifest-path rust/Cargo.toml`);

const gitSha = (spawnSync('git', ['rev-parse', 'HEAD'], { cwd: REPO, encoding: 'utf-8' }).stdout ?? '').trim() || 'unknown';
const date = new Date().toISOString().slice(0, 10);

let failures = 0;
for (const id of wanted) {
  const spec = idx.cells.find((c) => c.id === id) ?? die(`no cell ${id} in ${INDEX}`);
  const gate = GATES[id] ?? die(`cell ${id} has no --gate text in this script; a cell may only freeze a value a LIVE differential gate was asserting green`);
  const checks = CROSS_CHECKS[id] ?? die(`cell ${id} has no --cross-check entries`);
  if (checks.includes('ts-only') && spec.trust !== 'single-oracle') {
    die(`cell ${id}: cross-checks say "ts-only" (no independent oracle) but the index declares trust ${JSON.stringify(spec.trust)}; such cells must be tagged "single-oracle"`);
  }

  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-mint-'));
  const freezesTrace = spec.layers.includes('trace.tsv');

  // ── (1) FULL-ARGV equality.  Native in the Audit tier; TS with the native-only sinks stripped.
  const nat = render(spec, path.join(work, 'nat'));
  fs.mkdirSync(path.join(work, 'nat'), { recursive: true });
  const rn = spawnSync(NATIVE, ['--reproducible', ...nat.argv], { cwd: REPO, encoding: 'utf-8', timeout: 900000 });
  if (rn.status !== 0) die(`cell ${id}: native exited ${rn.status}\n${rn.stderr}`);
  const noise = (rn.stderr ?? '').split('\n').filter((l) => l.trim() && !l.startsWith('note: '));
  if (noise.length) die(`cell ${id}: native wrote unexpected stderr:\n  ${noise.join('\n  ')}`);

  const ts = render(spec, path.join(work, 'ts'), ['--trajectory-hash', '--move-stats']);
  fs.mkdirSync(path.join(work, 'ts'), { recursive: true });
  const rt = spawnSync('npx', ['tsx', CLI, ...ts.argv], { cwd: REPO, encoding: 'utf-8', timeout: 900000 });
  if (rt.status !== 0) die(`cell ${id}: TS CLI exited ${rt.status}\n${rt.stderr}`);

  const eq = (a: string, b: string) => fs.readFileSync(a) .equals(fs.readFileSync(b));
  if (!eq(nat.out, ts.out)) {
    process.stderr.write(`FAIL ${id}: native -o != TS -o at the full argv — NOT MINTED.\n`);
    failures++;
    continue;
  }
  if (freezesTrace && !eq(nat.trace, ts.trace)) {
    process.stderr.write(`FAIL ${id}: native --trace != TS --trace at the full argv — NOT MINTED.\n`);
    failures++;
    continue;
  }

  // ── (2) GATE-ARGV equality: re-run the live gate's own invocation shape, so the frozen cell is tied
  //        to the EXISTING green evidence and not only to the argv invented here.
  const gnDir = path.join(work, 'gate-nat');
  const gtDir = path.join(work, 'gate-ts');
  fs.mkdirSync(gnDir, { recursive: true });
  fs.mkdirSync(gtDir, { recursive: true });
  const stripAll = ['--trajectory-hash', '--move-stats', '--trace', '--thinning'];
  const gn = render(spec, gnDir, stripAll);
  const gt = render(spec, gtDir, stripAll);
  const gnr = spawnSync(NATIVE, ['--reproducible', ...gn.argv], { cwd: REPO, encoding: 'utf-8', timeout: 900000 });
  const gtr = spawnSync('npx', ['tsx', CLI, ...gt.argv], { cwd: REPO, encoding: 'utf-8', timeout: 900000 });
  if (gnr.status !== 0 || gtr.status !== 0) die(`cell ${id}: gate-shaped argv failed (native ${gnr.status}, TS ${gtr.status})\n${gnr.stderr}\n${gtr.stderr}`);
  if (!eq(gn.out, gt.out)) {
    process.stderr.write(`FAIL ${id}: native -o != TS -o at the GATE's argv — the gate named in --gate cannot be green. NOT MINTED.\n`);
    failures++;
    continue;
  }

  // Record the TS acceptance table as the human-readable non-vacuity witness (the native prints
  // nothing on success; `--move-stats` is the machine-readable twin and is asserted on every verify).
  const accept = (rt.stderr ?? '').split('\n').filter((l) => /\d+\s*\/\s*\d+/.test(l)).map((l) => l.trim());
  process.stdout.write(`\n=== ${id}\n  TS acceptance table at mint:\n${accept.map((l) => `    ${l}`).join('\n')}\n`);

  // ── (3) hand off to the ONE writer, which re-checks the TS bytes itself.
  const mintArgs = [
    'golden', 'mint',
    '--index', INDEX,
    '--cell', id,
    '--ts-output', ts.out,
    ...(freezesTrace ? ['--ts-trace', ts.trace] : []),
    '--gate', gate,
    ...checks.flatMap((c) => ['--cross-check', c]),
    '--git-sha', gitSha,
    '--date', date,
  ];
  const rm = spawnSync(NATIVE, mintArgs, { cwd: REPO, encoding: 'utf-8', timeout: 900000 });
  process.stdout.write(rm.stdout ?? '');
  process.stderr.write(rm.stderr ?? '');
  if (rm.status !== 0) {
    process.stderr.write(`FAIL ${id}: \`evolmoves golden mint\` exited ${rm.status}\n`);
    failures++;
  }
}

if (failures) die(`${failures} cell(s) NOT minted`);
process.stdout.write('\nmint: all requested cells minted and TS-certified.\n');
