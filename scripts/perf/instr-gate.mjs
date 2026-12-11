#!/usr/bin/env node
/**
 * ★★ THE INSTRUCTION-COUNT PERF GATE — the one perf check that can run unattended.
 *
 * ⛔ WHY IT EXISTS.  Every correctness gate in this estate is a BYTE-IDENTITY gate, and a byte-identical
 * chain that runs twice as slow is byte-identical.  So an observability channel, a refactor that clones in
 * the hot loop, or a lost inline ships GREEN.  The criterion bench (`rust/benches/engine_chain.rs`) measures
 * the right thing and says so in its own header: "NOT a CI gate (shared-runner timing is too noisy for an
 * absolute-threshold gate)" — true, which left the estate with a measurement TOOL and no GATE.
 *
 * ★ THE INSTRUMENT IS A COUNTER, NOT A CLOCK.  callgrind counts retired instructions, which for a
 * deterministic program is a deterministic number.  ✔ MEASURED on `examples/perf_probe`: four runs on a
 * LOADED box spread by 380 instructions in 4,157,460,618 — a relative spread of 9.1e-8 — where the same
 * chain's wall clock moves by tens of percent.  ⇒ no CPU isolation ([[timed-ab-needs-cpu-isolation]]), no
 * quiet machine, no chosen tolerance fitted to noise.
 * ⚠ The determinism is a property of the IN-MEMORY probe, not of callgrind: the same count taken over the
 * native CLI (file read, parse, Stockholm write) spreads by 0.09-0.14 %, because the I/O and allocator
 * paths are where the nondeterminism lives.  A gate pointed at the binary would need a ~1 % band; this one
 * does not.  That is why the probe exists rather than reusing the CLI.
 *
 * ⛔ THE DIGEST IS CHECKED FIRST, AND THAT IS LOAD-BEARING.  Comparing the cost of two chains that did
 * DIFFERENT WORK is not a measurement.  A digest mismatch is reported as FIXTURE STALE (exit 3) and is NOT
 * a regression verdict — the `cli/golden.rs` discipline, for the same reason: re-baselining a cost whose
 * question moved certifies nothing.  Likewise a toolchain change is its own verdict (exit 4), because a
 * different rustc legitimately emits a different count and that is not a regression either.
 *
 * ⚠ THE BAND IS NOT DERIVED FROM THE NOISE, and says so rather than implying it.  At 9.1e-8 measured
 * noise, any band from 1e-6 upward is "huge compared to the noise"; the 0.5 % default is a judgement about
 * what is worth FAILING a PR for, not a statistic.  The delta is PRINTED on a pass too, so a sub-threshold
 * creep is visible instead of invisible — a 0.3 % regression every increment is how an engine gets slow
 * without any one change being the culprit.
 *
 *   node scripts/perf/instr-gate.mjs                      # gate every config against the baseline
 *   node scripts/perf/instr-gate.mjs --only dna4_len20_n100
 *   node scripts/perf/instr-gate.mjs --update --reason "INC-O4: incremental CLV"   # re-baseline
 *   node scripts/perf/instr-gate.mjs --annotate           # on a regression, name the functions that moved
 */
import { execFileSync, spawnSync } from 'node:child_process';
import { readFileSync, writeFileSync, existsSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const BASELINE = join(ROOT, 'scripts', 'perf', 'instr-baseline.json');
const PROBE = join(ROOT, 'rust', 'target', 'release', 'examples', 'perf_probe');

/** Default band. See the header: a judgement about what is worth failing a PR for, not a noise statistic. */
const DEFAULT_BAND = 0.005;
/**
 * ★ THE SECOND METRIC, and why one counter is not enough.
 * Instruction count is blind to LOCALITY: a change that grows a struct, reorders fields or adds a level of
 * indirection can leave Ir flat and still cost real time in cache misses.  ✔ MEASURED: `--cache-sim=yes`
 * is BIT-IDENTICAL run to run (all nine counters) for +45 % harness runtime, so the blind spot is closeable
 * rather than merely nameable.  The gate therefore also tracks LAST-LEVEL DATA MISSES (DLmr+DLmw) — the
 * memory-traffic proxy — on a wider band: it is a far smaller population than Ir, so a legitimate
 * algorithmic change moves it proportionally more.
 */
const DEFAULT_MISS_BAND = 0.02;

const argv = process.argv.slice(2);
const flag = (n) => argv.includes(n);
const val = (n) => { const i = argv.indexOf(n); return i >= 0 ? argv[i + 1] : undefined; };

const UPDATE = flag('--update');
const ANNOTATE = flag('--annotate');
const ONLY = val('--only');
const BAND = Number(val('--band') ?? DEFAULT_BAND);
const MISS_BAND = Number(val('--miss-band') ?? DEFAULT_MISS_BAND);
const REASON = val('--reason');

if (UPDATE && !REASON) {
  // The golden tier's rule: a re-baseline must say WHY, in the diff, or the number is just whatever the
  // engine happened to do that day.
  console.error('instr-gate: --update requires --reason "<why this cost legitimately moved>"');
  process.exit(2);
}
if (!Number.isFinite(BAND) || BAND <= 0) {
  console.error(`instr-gate: --band must be a positive fraction (got ${val('--band')})`);
  process.exit(2);
}

function which(bin) {
  return spawnSync('which', [bin], { encoding: 'utf8' }).status === 0;
}

/**
 * The toolchain fields a count is only comparable WITHIN. Mirrors `rust/build.rs`'s provenance block.
 * ⚠ `rustc` is routinely NOT on PATH here (cargo installs to ~/.cargo/bin and the shell is not a login
 * shell), so resolve it rather than crashing with a spawn stack trace — a gate that dies on its own
 * environment reads as a code failure and sends the reader to the wrong place.
 */
function rustcBin() {
  if (which('rustc')) return 'rustc';
  const home = join(process.env.HOME ?? '', '.cargo', 'bin', 'rustc');
  if (existsSync(home)) return home;
  console.error('instr-gate: rustc not found on PATH or at ~/.cargo/bin/rustc.');
  console.error('  The toolchain identity is what makes two instruction counts comparable, so the gate');
  console.error('  cannot run without it.  export PATH="$HOME/.cargo/bin:$PATH"');
  process.exit(2);
}

function toolchain() {
  const vv = execFileSync(rustcBin(), ['-vV'], { encoding: 'utf8' });
  const get = (k) => (vv.match(new RegExp(`^${k}: (.*)$`, 'm')) ?? [, ''])[1].trim();
  return { rustc: get('release'), llvm: get('LLVM version'), host: get('host') };
}

/**
 * ⛔ BUILD THE PROBE; NEVER TRUST THE BINARY ON DISK.
 * This cost me a poisoned baseline while writing the gate: I reverted a planted regression in the SOURCE,
 * re-baselined, and froze the PERTURBED binary's count — because the restore never rebuilt.  Nothing in a
 * measurement of a stale binary says it is stale, and a wrong baseline is worse than none: it certifies
 * the regression as the new normal.  Cargo is incremental, so an up-to-date tree pays ~nothing.
 */
function buildProbe() {
  const cargo = which('cargo') ? 'cargo' : join(process.env.HOME ?? '', '.cargo', 'bin', 'cargo');
  if (cargo !== 'cargo' && !existsSync(cargo)) {
    console.error('instr-gate: cargo not found on PATH or at ~/.cargo/bin/cargo.');
    process.exit(2);
  }
  const r = spawnSync(cargo, [
    'build', '--release', '--manifest-path', join(ROOT, 'rust', 'Cargo.toml'), '--example', 'perf_probe',
  ], { encoding: 'utf8' });
  if (r.status !== 0) {
    console.error(`instr-gate: building the probe failed (exit ${r.status})\n${r.stderr}`);
    process.exit(2);
  }
  if (!existsSync(PROBE)) {
    console.error(`instr-gate: probe missing at ${PROBE} after a successful build`);
    process.exit(2);
  }
}

/** Run one config under callgrind; return { instructions, digest, out }. */
function measure(config, workDir) {
  const out = join(workDir, `cg.${config}`);
  // ⚠ `--cache-sim=yes` CHANGES the Ir total slightly, so a baseline is only comparable to a run taken
  //   with the SAME flags.  They are fixed here rather than exposed, so the two can never disagree.
  const r = spawnSync('valgrind', [
    '--tool=callgrind', '--cache-sim=yes', `--callgrind-out-file=${out}`, '--quiet', PROBE, config,
  ], { encoding: 'utf8', env: { ...process.env, RAYON_NUM_THREADS: '1' } });
  if (r.status !== 0) {
    console.error(`instr-gate: callgrind failed for ${config} (exit ${r.status})\n${r.stderr}`);
    process.exit(2);
  }
  const digest = (r.stdout.match(/^digest=(\S+)$/m) ?? [])[1];
  // summary fields (callgrind --cache-sim): Ir I1mr ILmr Dr D1mr DLmr Dw D1mw DLmw
  const summary = readFileSync(out, 'utf8').match(/^summary: ([\d ]+)$/m);
  if (!digest || !summary) {
    console.error(`instr-gate: could not read digest/summary for ${config}`);
    process.exit(2);
  }
  const f = summary[1].trim().split(/\s+/).map(Number);
  if (f.length < 9) {
    console.error(`instr-gate: expected 9 cache-sim counters for ${config}, got ${f.length}`);
    process.exit(2);
  }
  return { instructions: f[0], llMiss: f[5] + f[8], digest, out, fns: profile(out) };
}

/**
 * Per-function instruction costs, as a map.  ⛔ This is what makes the gate DIAGNOSTIC rather than a bare
 * tripwire: a total that moved tells you something is slower, and the list of functions sorted by ABSOLUTE
 * COST is the same list whether or not anything regressed — it names the hot path, not the change.  What
 * answers "where" is the per-function DELTA against the baseline, which needs the baseline to carry a
 * profile.  Capped at `PROFILE_TOP` entries so the committed baseline stays a few kB.
 */
function profile(out) {
  const r = spawnSync('callgrind_annotate', ['--threshold=99.9', out], { encoding: 'utf8' });
  if (r.status !== 0) return {};
  const fns = {};
  for (const line of r.stdout.split('\n')) {
    const m = line.match(/^\s*([\d,]+)\s+(?:\S*?:)?([^\s\[]+)/);
    if (!m) continue;
    const name = m[2].trim();
    if (!name || name === 'PROGRAM' || name.startsWith('???')) continue;
    fns[name] = (fns[name] ?? 0) + Number(m[1].replace(/,/g, ''));
  }
  return Object.fromEntries(
    Object.entries(fns).sort((a, b) => b[1] - a[1]).slice(0, PROFILE_TOP),
  );
}

/** How many functions the baseline remembers. Enough to name a mover; small enough to commit. */
const PROFILE_TOP = 40;

/**
 * Name the functions that MOVED — the gate's real value over a bare number.
 * ⚠ Sorted by |delta|, not by cost: the expensive functions are expensive in both runs, so a cost-ordered
 * list is the hot path and says nothing about the change.  A function absent from the baseline profile is
 * reported as NEW, which is the signature of an added call rather than a slower existing one.
 */
function movers(now, was) {
  const names = new Set([...Object.keys(now), ...Object.keys(was ?? {})]);
  const rows = [...names]
    .map((n) => ({ n, d: (now[n] ?? 0) - ((was ?? {})[n] ?? 0), isNew: !(was ?? {})[n] && now[n] }))
    .filter((r) => Math.abs(r.d) > 0)
    .sort((a, b) => Math.abs(b.d) - Math.abs(a.d))
    .slice(0, 10);
  if (rows.length === 0) return '  (no per-function baseline — re-baseline to enable delta reporting)';
  return rows.map((r) => {
    const sign = r.d >= 0 ? '+' : '';
    return `  ${sign}${r.d.toLocaleString().padStart(14)} Ir  ${r.n}${r.isNew ? '   [NEW]' : ''}`;
  }).join('\n');
}

buildProbe();
if (!which('valgrind')) {
  // ⛔ A MISSING INSTRUMENT IS NOT A PASS.  Exiting 0 with no output is how a tier stops running and
  //    nobody notices ([[a-silent-gate-is-not-a-passing-gate]]); this estate has already been bitten by a
  //    GPU tier where 8 of 13 scripts SKIPped at exit 0.  So the default is a hard refusal, and even the
  //    opt-out SAYS, loudly, that nothing was measured.
  console.error('instr-gate: valgrind not found — NOTHING WAS MEASURED.');
  console.error('  The instruction counter IS the gate; without it there is no cheap substitute (the');
  console.error('  wall-clock bench needs an isolated CPU).  Install valgrind, or pass --skip-if-absent');
  console.error('  to downgrade this to a declared non-run.');
  if (!flag('--skip-if-absent')) process.exit(2);
  console.error('\n  SKIPPED (--skip-if-absent): the perf gate did NOT run on this machine.');
  process.exit(0);
}

const configs = execFileSync(PROBE, ['--list'], { encoding: 'utf8' }).trim().split('\n');
const selected = ONLY ? configs.filter((c) => c === ONLY) : configs;
if (selected.length === 0) {
  console.error(`instr-gate: --only ${ONLY} matched no config; known: ${configs.join(', ')}`);
  process.exit(2);
}

const tc = toolchain();
const base = existsSync(BASELINE) ? JSON.parse(readFileSync(BASELINE, 'utf8')) : null;
const workDir = mkdtempSync(join(tmpdir(), 'instr-gate-'));

if (UPDATE) {
  const next = { toolchain: tc, band: BAND, missBand: MISS_BAND, reason: REASON, updated: new Date().toISOString().slice(0, 10), configs: { ...(base?.configs ?? {}) } };
  for (const c of selected) {
    const m = measure(c, workDir);
    next.configs[c] = { instructions: m.instructions, llMiss: m.llMiss, digest: m.digest, fns: m.fns };
    const prev = base?.configs?.[c];
    const delta = prev ? ` (was ${prev.instructions.toLocaleString()}, ${((m.instructions / prev.instructions - 1) * 100).toFixed(3)}%)` : ' (new)';
    console.log(`baselined ${c}: ${m.instructions.toLocaleString()} Ir, ${m.llMiss.toLocaleString()} LL-miss  digest=${m.digest}${delta}`);
  }
  writeFileSync(BASELINE, `${JSON.stringify(next, null, 2)}\n`);
  console.log(`\nwrote ${BASELINE}\nreason: ${REASON}`);
  process.exit(0);
}

if (!base) {
  console.error(`instr-gate: no baseline at ${BASELINE}. Create one:\n  node scripts/perf/instr-gate.mjs --update --reason "initial baseline"`);
  process.exit(2);
}

// A toolchain change legitimately moves the count. Its own verdict, never a regression.
const tcDiff = Object.keys(tc).filter((k) => tc[k] !== base.toolchain?.[k]);
if (tcDiff.length) {
  console.error('TOOLCHAIN CHANGED — instruction counts are only comparable within one toolchain.');
  for (const k of tcDiff) console.error(`  ${k}: baseline ${base.toolchain?.[k]} / here ${tc[k]}`);
  console.error('\nThis is NOT a regression verdict. Re-baseline deliberately:');
  console.error('  node scripts/perf/instr-gate.mjs --update --reason "toolchain bump <old> -> <new>"');
  process.exit(4);
}

const band = base.band ?? BAND;
const missBand = base.missBand ?? MISS_BAND;
let stale = 0; let regressed = 0; let unbaselined = 0;
console.log(`perf gate: instructions ±${(band * 100).toFixed(2)}%, LL data misses ±${(missBand * 100).toFixed(2)}% (rustc ${tc.rustc})\n`);
for (const c of selected) {
  const want = base.configs?.[c];
  if (!want) {
    console.log(`UNBASELINED ${c} — present in the probe, absent from the baseline`);
    unbaselined++;
    continue;
  }
  const m = measure(c, workDir);
  if (m.digest !== want.digest) {
    // The chain moved. Cost is not comparable; say so instead of reporting a meaningless delta.
    console.log(`FIXTURE STALE ${c}: digest ${want.digest} -> ${m.digest}`);
    console.log('  The probe chain changed, so its cost is not comparable to the baseline.');
    console.log('  If the change was intended, re-baseline with --update --reason.');
    stale++;
    continue;
  }
  const rel = m.instructions / want.instructions - 1;
  // ⚠ An older baseline may predate the LL-miss metric; treat it as unbaselined rather than as zero,
  //   which would read as an infinite regression.
  const relMiss = want.llMiss ? m.llMiss / want.llMiss - 1 : null;
  const bad = rel > band || (relMiss !== null && relMiss > missBand);
  const verdict = bad ? 'REGRESSED' : (rel < -band ? 'IMPROVED ' : 'ok       ');
  const pc = (x) => `${x >= 0 ? '+' : ''}${(x * 100).toFixed(3)}%`;
  const missTxt = relMiss === null ? 'LL-miss n/a' : `${m.llMiss.toLocaleString()} LL-miss (${pc(relMiss)})`;
  console.log(`${verdict} ${c}: ${m.instructions.toLocaleString()} Ir (${pc(rel)}), ${missTxt}`);
  if (bad) {
    regressed++;
    if (rel > band) console.log(`  instructions exceeded ±${(band * 100).toFixed(2)}%`);
    if (relMiss !== null && relMiss > missBand) console.log(`  LL data misses exceeded ±${(missBand * 100).toFixed(2)}% — a LOCALITY regression, which the instruction count alone cannot see`);
    if (ANNOTATE) console.log(movers(m.fns, want.fns));
  }
}

if (unbaselined) console.log(`\n${unbaselined} config(s) UNBASELINED — add them with --update --reason.`);
if (stale) { console.error(`\n${stale} config(s) FIXTURE STALE.`); process.exit(3); }
if (regressed) {
  console.error(`\n${regressed} config(s) REGRESSED beyond ±${(band * 100).toFixed(2)}%.`);
  if (!ANNOTATE) console.error('Re-run with --annotate to see which functions moved.');
  process.exit(1);
}
if (unbaselined) process.exit(2);
console.log('\nno regression.');
