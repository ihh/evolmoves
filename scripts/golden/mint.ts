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
 * `--test golden_cli`, `evolmoves golden verify`) must not, and does not.
 *
 * ## What it asserts before anything is written
 * Per cell, for the cell's exact token-form argv out of `rust/tests/golden/INDEX.json`:
 *   1. **FULL-ARGV equality** — the native binary (spawned `--reproducible`, the Audit tier) and
 *      `npx tsx ts/cli/evolmoves.ts <subcommand>` must produce byte-identical bytes for EVERY frozen
 *      layer that is not one of the native-only ones: the `-o` file, the `--trace` file, the process's
 *      own stdout, an `-o <prefix>` sidecar, an `--emit-*` file.
 *   2. **GATE-ARGV equality** — the same comparison with the native-only sinks (`--trajectory-hash`,
 *      `--move-stats`) and the trace flags stripped, i.e. literally the invocation shape the live
 *      differential gate named in `--gate` asserts.  This is what ties the frozen cell to EXISTING
 *      green evidence rather than to a new claim made here.  ★ For a cell that passes NO native-only
 *      sink (every `cli`-family cell), the gate's argv IS the cell's argv, so stage 2 is stage 1 — the
 *      script says so explicitly rather than running the same comparison twice and reporting two checks.
 *   3. The native run must print nothing on stderr beyond informational `note:` lines.
 *
 * Only then does it hand off to `evolmoves golden mint`, which **re-checks the reference bytes in Rust**
 * against the artifacts it is about to freeze, layer by layer, and REFUSES a frozen layer for which no
 * reference bytes were supplied.  That re-check is the point: the certification is a CHECKED FACT inside
 * the writer, not a claim this script can assert into existence by passing a flag.  There is exactly one
 * writer of the cell schema (Rust), so the schema cannot drift between a TS minting driver and the Rust
 * verifier.
 *
 * ⚠ The sink-token → path mapping below MIRRORS `cli::golden::render_sink_token`, and the native-only
 * layer list mirrors `cli::golden::NATIVE_ONLY_LAYERS`.  That duplication is deliberate and SAFE rather
 * than silent: if this side resolved a sink to the wrong path, the reference bytes would be empty or
 * mismatched and the Rust writer would refuse the mint by name.  A drift here cannot bless anything.
 *
 * ## What it does NOT claim
 * `--trajectory-hash` and `--move-stats` are NATIVE-ONLY outputs — the TS CLI has no counterpart — so
 * they are frozen with `certified_by: "native-self"` and the mint does not pretend TS witnessed them.
 * Their cross-tier anchor is `native-cli-trajectory-hash.test.ts` (native == wasm per move) for the
 * digest, and the TS acceptance table (recorded as text in `minted.non_vacuity_at_mint`) for the
 * counters.  A `cli`-family cell has neither; its non-vacuity instrument is `require.content` in the
 * index, RE-MEASURED by `evolmoves golden verify` on every run.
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

/** Mirrors `cli::golden::NATIVE_ONLY_LAYERS`: layers the TS CLI does not produce at all. */
const NATIVE_ONLY_LAYERS = ['trajectory-digest', 'move-stats.tsv'];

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
  'cli/score-msa':
    'ts/__tests__/native-cli-score-msa.test.ts :: "partial human: native stdout == TS stdout byte-for-byte"',
  'cli/consensus-tree':
    'ts/__tests__/native-cli-consensus-tree.test.ts :: "--output: native .nex + .nwk + .clades.tsv == TS byte-for-byte"',
  'cli/consensus-alignment':
    'ts/__tests__/native-cli-consensus-alignment.test.ts :: "MEA --output: native .fasta + .reliabilities.tsv == TS byte-for-byte"',
  'cli/model-finder':
    'ts/__tests__/native-cli-model-finder.test.ts :: "--emit-model JSON (DNA, full-precision fitted params)"',
  'cli/init':
    'ts/__tests__/native-cli-init.test.ts :: "unaligned DNA, --aligner viterbi-sl, byte-identical Stockholm"',
};

/** `--cross-check` entries per cell.  `ts-only` is the honest marker for a cell with NO independent
 *  oracle (⇒ `trust: "single-oracle"` in the index, so the weakest cells stay a countable list rather
 *  than being indistinguishable from the strong ones). */
const CROSS_CHECKS: Record<string, string[]> = {
  'mcmc/base-dna': [
    'ts-only',
    'gate-argv-reproduced: native -o == TS -o at the gate\'s own argv (native-only sinks + trace flags stripped)',
  ],
  'mcmc/gtr': ['ts-only', 'gate-argv-reproduced: native -o == TS -o at the gate\'s own argv'],
  'mcmc/gamma4': ['ts-only', 'gate-argv-reproduced: native -o == TS -o at the gate\'s own argv'],
  'mcmc/gy94-codon': ['ts-only', 'gate-argv-reproduced: native -o == TS -o at the gate\'s own argv'],
  'cli/score-msa': [
    'ts-only',
    'gate-argv-identical: this cell passes no native-only sink, so the gate\'s argv IS the cell\'s argv (asserted, not assumed)',
    'exec-mode-insensitive: every frozen layer is byte-identical with and without --reproducible (measured; pinned by golden_cli.rs)',
  ],
  'cli/consensus-tree': [
    'ts-only',
    'gate-argv-identical: this cell passes no native-only sink, so the gate\'s argv IS the cell\'s argv (asserted, not assumed)',
    'stdout-equals-nwk: the stdout-only invocation is byte-identical to the frozen outprefix:.nwk layer (104 bytes, cmp-equal), so freezing the -o form loses no answer',
    'exec-mode-insensitive: every frozen layer is byte-identical with and without --reproducible (measured; pinned by golden_cli.rs)',
  ],
  'cli/consensus-alignment': [
    'ts-only',
    'gate-argv-identical: this cell passes no native-only sink, so the gate\'s argv IS the cell\'s argv (asserted, not assumed)',
    'stdout-equals-fasta: the stdout-only invocation is byte-identical to the frozen outprefix:.fasta layer (56 bytes, cmp-equal), so freezing the -o form loses no answer',
    'input-trace-reproduced: the committed posterior trace is byte-identical when produced by the NATIVE `mcmc --samples` instead of the TS one (4967 bytes, 20 records), so the input privileges neither tier',
    'exec-mode-insensitive: every frozen layer is byte-identical with and without --reproducible (measured; pinned by golden_cli.rs)',
  ],
  'cli/model-finder': [
    'ts-only',
    'gate-argv-identical: this cell passes no native-only sink, so the gate\'s argv IS the cell\'s argv (asserted, not assumed)',
    'exec-mode-insensitive: stdout AND the emit-model JSON are byte-identical with and without --reproducible (measured; pinned by golden_cli.rs)',
  ],
  'cli/init': [
    'ts-only',
    'gate-argv-identical: this cell passes no native-only sink, so the gate\'s argv IS the cell\'s argv (asserted, not assumed)',
    'aligner-axis-collapse: --aligner {viterbi-sl, fsa, profile-nj} give the SAME sha256 on this fixture (158051ce9e03802f), so this one cell IS all three; the flag is wired (they diverge on a divergent fixture)',
    'exec-mode-insensitive: the frozen out.sto is byte-identical with and without --reproducible (measured; pinned by golden_cli.rs)',
  ],
};

/** Flags the TS CLI does NOT have, stripped (with their value) from the TS invocation.  Empty for every
 *  `cli`-family cell: a subcommand passes no native-only sink. */
const TS_UNSUPPORTED_FLAGS: Record<string, string[]> = {
  'mcmc/base-dna': ['--trajectory-hash', '--move-stats'],
  'mcmc/gtr': ['--trajectory-hash', '--move-stats'],
  'mcmc/gamma4': ['--trajectory-hash', '--move-stats'],
  'mcmc/gy94-codon': ['--trajectory-hash', '--move-stats'],
  'cli/score-msa': [],
  'cli/consensus-tree': [],
  'cli/consensus-alignment': [],
  'cli/model-finder': [],
  'cli/init': [],
};

/** Flags stripped for the GATE-shaped re-run, i.e. the invocation shape the named jest test uses.  When
 *  this list is empty the gate's argv IS the cell's argv and stage 2 is stage 1 (said out loud below,
 *  rather than re-running the identical comparison and calling it a second check). */
const GATE_STRIP_FLAGS: Record<string, string[]> = {
  'mcmc/base-dna': ['--trajectory-hash', '--move-stats', '--trace', '--thinning'],
  'mcmc/gtr': ['--trajectory-hash', '--move-stats', '--trace', '--thinning'],
  'mcmc/gamma4': ['--trajectory-hash', '--move-stats', '--trace', '--thinning'],
  'mcmc/gy94-codon': ['--trajectory-hash', '--move-stats', '--trace', '--thinning'],
  'cli/score-msa': [],
  'cli/consensus-tree': [],
  'cli/consensus-alignment': [],
  'cli/model-finder': [],
  'cli/init': [],
};

function die(msg: string): never {
  process.stderr.write(`mint: ${msg}\n`);
  process.exit(1);
}

/** The per-run path a sink TOKEN renders to.  MIRRORS `cli::golden::render_sink_token`. */
function sinkPath(tok: string, work: string): string | undefined {
  if (tok === '{{out}}') return path.join(work, 'out.sto');
  if (tok === '{{trace}}') return path.join(work, 'trace.tsv');
  if (tok === '{{hash}}') return path.join(work, 'trajectory.hash');
  if (tok === '{{stats}}') return path.join(work, 'move-stats.tsv');
  if (tok === '{{outprefix}}') return path.join(work, 'prefix');
  if (tok.startsWith('{{file:') && tok.endsWith('}}')) {
    return path.join(work, `file-${tok.slice(7, -2)}`);
  }
  return undefined;
}

/** Where one LAYER's bytes land, or `'stdout'` for the process's own output.  MIRRORS
 *  `cli::golden::collect_layer`. */
function layerSource(layer: string, work: string): string | 'stdout' {
  if (layer === 'stdout.txt') return 'stdout';
  if (layer === 'trajectory-digest') return path.join(work, 'trajectory.hash');
  if (layer === 'out.sto') return path.join(work, 'out.sto');
  if (layer === 'trace.tsv') return path.join(work, 'trace.tsv');
  if (layer === 'move-stats.tsv') return path.join(work, 'move-stats.tsv');
  if (layer.startsWith('outprefix:')) return path.join(work, 'prefix') + layer.slice('outprefix:'.length);
  if (layer.startsWith('file:')) return path.join(work, `file-${layer.slice('file:'.length)}`);
  return die(`unknown layer tag ${JSON.stringify(layer)}`);
}

/** Render a cell's token argv, resolving `{{in:…}}` against the golden tree and the sink tokens against
 *  `work`.  `drop` removes a flag AND its value. */
function render(spec: CellSpec, work: string, drop: string[] = []): string[] {
  fs.mkdirSync(work, { recursive: true });
  const argv: string[] = [];
  for (let i = 0; i < spec.argv.length; i++) {
    const tok = spec.argv[i];
    if (drop.includes(tok)) {
      i++; // the flags in `drop` all take exactly one value
      continue;
    }
    const sink = sinkPath(tok, work);
    if (sink !== undefined) {
      argv.push(sink);
    } else if (tok.startsWith('{{in:')) {
      const name = tok.slice(5, -2);
      const ir = spec.inputs.find((x) => x.token === name) ?? die(`cell ${spec.id}: no input token ${name}`);
      argv.push(path.join(ROOT, ir.file));
    } else {
      argv.push(tok);
    }
  }
  return argv;
}

const idx = JSON.parse(fs.readFileSync(INDEX, 'utf-8')) as { cells: CellSpec[] };
const args = process.argv.slice(2);
const wanted: string[] = [];
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--cell') wanted.push(args[++i]);
  else if (args[i] === '--all') wanted.push(...idx.cells.filter((c) => c.family !== 'kernel').map((c) => c.id));
  else die(`unknown argument ${args[i]}`);
}
if (wanted.length === 0) die('pass --cell <id> (repeatable) or --all');
if (!fs.existsSync(NATIVE)) die(`native binary missing: ${NATIVE}\n  build with: cargo build --release --features cli --manifest-path rust/Cargo.toml`);

const gitSha = (spawnSync('git', ['rev-parse', 'HEAD'], { cwd: REPO, encoding: 'utf-8' }).stdout ?? '').trim() || 'unknown';
const date = new Date().toISOString().slice(0, 10);

let failures = 0;
for (const id of wanted) {
  const spec = idx.cells.find((c) => c.id === id) ?? die(`no cell ${id} in ${INDEX}`);
  if (spec.family === 'kernel') {
    die(`cell ${id} is a kernel cell; use \`evolmoves golden mint-kernel\` (there is no TS oracle for a high-precision reference)`);
  }
  const gate = GATES[id] ?? die(`cell ${id} has no --gate text in this script; a cell may only freeze a value a LIVE differential gate was asserting green`);
  const checks = CROSS_CHECKS[id] ?? die(`cell ${id} has no --cross-check entries`);
  const tsStrip = TS_UNSUPPORTED_FLAGS[id] ?? die(`cell ${id} has no TS_UNSUPPORTED_FLAGS entry (declare [] when the cell passes no native-only sink)`);
  const gateStrip = GATE_STRIP_FLAGS[id] ?? die(`cell ${id} has no GATE_STRIP_FLAGS entry (declare [] when the gate's argv IS the cell's argv)`);
  if (checks.includes('ts-only') && spec.trust !== 'single-oracle') {
    die(`cell ${id}: cross-checks say "ts-only" (no independent oracle) but the index declares trust ${JSON.stringify(spec.trust)}; such cells must be tagged "single-oracle"`);
  }
  const certifiable = spec.layers.filter((l) => !NATIVE_ONLY_LAYERS.includes(l));
  if (certifiable.length === 0) {
    die(`cell ${id} freezes only native-only layers (${spec.layers.join(', ')}); there is nothing for the reference implementation to certify`);
  }

  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-mint-'));

  // ── (1) FULL-ARGV equality, per LAYER.  Native in the Audit tier; TS with the sinks it lacks stripped.
  const natDir = path.join(work, 'nat');
  const tsDir = path.join(work, 'ts');
  const natArgv = render(spec, natDir);
  const rn = spawnSync(NATIVE, ['--reproducible', ...natArgv], { cwd: REPO, encoding: 'buffer', timeout: 900000 });
  if (rn.status !== 0) die(`cell ${id}: native exited ${rn.status}\n${(rn.stderr ?? Buffer.alloc(0)).toString()}`);
  const natErr = (rn.stderr ?? Buffer.alloc(0)).toString();
  const noise = natErr.split('\n').filter((l) => l.trim() && !l.startsWith('note: '));
  if (noise.length) die(`cell ${id}: native wrote unexpected stderr:\n  ${noise.join('\n  ')}`);

  const tsArgv = render(spec, tsDir, tsStrip);
  const rt = spawnSync('npx', ['tsx', CLI, ...tsArgv], { cwd: REPO, encoding: 'buffer', timeout: 900000, maxBuffer: 1 << 26 });
  if (rt.status !== 0) die(`cell ${id}: TS CLI exited ${rt.status}\n${(rt.stderr ?? Buffer.alloc(0)).toString()}`);

  const readLayer = (layer: string, dir: string, stdout: Buffer): Buffer => {
    const src = layerSource(layer, dir);
    return src === 'stdout' ? stdout : (fs.existsSync(src) ? fs.readFileSync(src) : Buffer.alloc(0));
  };
  const tsLayerFiles: Array<[string, string]> = [];
  let mismatch = false;
  for (const layer of certifiable) {
    const nb = readLayer(layer, natDir, rn.stdout ?? Buffer.alloc(0));
    const tb = readLayer(layer, tsDir, rt.stdout ?? Buffer.alloc(0));
    if (nb.length === 0) {
      die(`cell ${id}: the NATIVE run produced no bytes for layer ${layer} — the argv is probably missing its sink token`);
    }
    if (!nb.equals(tb)) {
      process.stderr.write(`FAIL ${id}: native ${layer} != TS ${layer} at the full argv (native ${nb.length} B, TS ${tb.length} B) — NOT MINTED.\n`);
      mismatch = true;
      break;
    }
    // Materialise the reference bytes so the Rust writer can RE-READ and re-check them itself.
    const p = path.join(work, `ts-layer-${layer.replace(/[^A-Za-z0-9.]/g, '_')}`);
    fs.writeFileSync(p, tb);
    tsLayerFiles.push([layer, p]);
  }
  if (mismatch) {
    failures++;
    continue;
  }

  // ── (2) GATE-ARGV equality: the live gate's own invocation shape, so the frozen cell is tied to the
  //        EXISTING green evidence and not only to the argv invented here.
  if (gateStrip.length === 0) {
    // ★ Said out loud rather than re-run: with nothing to strip, the gate's argv is the cell's argv
    //   TOKEN FOR TOKEN, so a second comparison would be the first one repeated and reporting it as a
    //   second check would be a lie.  What IS checkable — and is checked — is that the empty strip list
    //   is CONSISTENT with the argv: a cell declaring `[]` while passing a native-only sink would make
    //   the "gate argv == cell argv" claim false, because the gate cannot pass a flag the TS CLI lacks.
    const leaked = spec.argv.filter((t) => t === '{{hash}}' || t === '{{stats}}');
    if (leaked.length) {
      die(`cell ${id}: GATE_STRIP_FLAGS is [] (claiming the gate's argv IS the cell's argv) but the argv passes the native-only sink(s) ${leaked.join(', ')}, which no TS-differential gate can pass`);
    }
    process.stdout.write('  gate argv: IDENTICAL to the cell argv token-for-token (no native-only sink to strip) — stage 2 IS stage 1, not a second check.\n');
  } else {
    const gnDir = path.join(work, 'gate-nat');
    const gtDir = path.join(work, 'gate-ts');
    const gn = render(spec, gnDir, gateStrip);
    const gt = render(spec, gtDir, gateStrip);
    const gnr = spawnSync(NATIVE, ['--reproducible', ...gn], { cwd: REPO, encoding: 'buffer', timeout: 900000 });
    const gtr = spawnSync('npx', ['tsx', CLI, ...gt], { cwd: REPO, encoding: 'buffer', timeout: 900000, maxBuffer: 1 << 26 });
    if (gnr.status !== 0 || gtr.status !== 0) {
      die(`cell ${id}: gate-shaped argv failed (native ${gnr.status}, TS ${gtr.status})\n${(gnr.stderr ?? Buffer.alloc(0)).toString()}\n${(gtr.stderr ?? Buffer.alloc(0)).toString()}`);
    }
    // Compare every layer that survives the strip (for the mcmc family that is `out.sto`).
    for (const layer of certifiable) {
      const src = layerSource(layer, gnDir);
      if (src !== 'stdout' && !fs.existsSync(src)) continue; // the strip removed this layer's sink
      const nb = readLayer(layer, gnDir, gnr.stdout ?? Buffer.alloc(0));
      const tb = readLayer(layer, gtDir, gtr.stdout ?? Buffer.alloc(0));
      if (!nb.equals(tb)) {
        process.stderr.write(`FAIL ${id}: native ${layer} != TS ${layer} at the GATE's argv — the gate named in --gate cannot be green. NOT MINTED.\n`);
        mismatch = true;
        break;
      }
    }
    if (mismatch) {
      failures++;
      continue;
    }
  }

  // The TS acceptance table, as the human-readable non-vacuity witness for an `mcmc` cell (the native
  // prints nothing on success; `--move-stats` is the machine-readable twin, asserted on every verify).
  // A `cli` cell has no acceptance table: its instrument is `require.content`, re-measured by
  // `evolmoves golden verify`.
  const tsErr = (rt.stderr ?? Buffer.alloc(0)).toString();
  const accept = tsErr.split('\n').filter((l) => /\d+\s*\/\s*\d+/.test(l)).map((l) => l.trim());
  process.stdout.write(
    `\n=== ${id}\n` +
      (accept.length
        ? `  TS acceptance table at mint:\n${accept.map((l) => `    ${l}`).join('\n')}\n`
        : `  no acceptance table (not a chain) — non-vacuity is require.content, re-measured by \`evolmoves golden verify\`\n`),
  );

  // ── (3) hand off to the ONE writer, which re-checks the reference bytes itself, per layer.
  const mintArgs = [
    'golden', 'mint',
    '--index', INDEX,
    '--cell', id,
    ...tsLayerFiles.flatMap(([layer, p]) => ['--ts-layer', `${layer}=${p}`]),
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
process.stdout.write('\nmint: all requested cells minted and reference-certified.\n');
