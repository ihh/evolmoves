#!/usr/bin/env node
/**
 * ★★ **W2-2 — the wasm tier's oracle, as ONE NUMBER per golden cell.**
 *
 * ## The problem this exists for
 * Fourteen jest suites compare a TS library path against the WASM build. Every one of them dies with the
 * TypeScript kernel: after retirement both legs of those comparisons reach the same Rust engine, so they
 * would be comparing a thing to itself. The wasm tier would then have **no oracle at all** — and it is a
 * tier the project ships (the browser runs it, and the ledger's audit tier rests on native⇔wasm
 * bit-identity).
 *
 * ## What this does instead
 * For every `mcmc`-family golden cell:
 *   1. run the NATIVE binary at the cell's own argv with `--reproducible --dump-engine-config`, so the
 *      resolved engine question is written out as the exact four arguments `engine_run_mcmc_native` takes;
 *   2. feed **those exact bytes** to the WASM export `engine_run_mcmc_native_trajectory_hash`;
 *   3. assert the digest equals the cell's **frozen** `trajectory-digest` layer.
 *
 * ⇒ one comparison asserts native == wasm over the WHOLE engine — every move, every kernel, the entire
 * accept stream — against a value the golden tier has already provenanced. That is strictly more than the
 * fourteen suites covered, and it needs no TypeScript.
 *
 * ## ⛔ Imports NO `ts/` kernel module, by construction
 * This file loads `rust/pkg` directly. If it imported the TS kernel it would be the very thing it
 * replaces, and it would stop working on the day it is most needed. A guard in
 * `rust/tests/golden_mcmc.rs` asserts the absence of such imports.
 *
 * ## Usage
 *   node scripts/wasm-tier/verify.mjs                 # verify every mcmc cell
 *   node scripts/wasm-tier/verify.mjs --only base-dna # one cell
 *   node scripts/wasm-tier/verify.mjs --perturb       # self-test: must FAIL (see below)
 *   node scripts/wasm-tier/verify.mjs --built-here   # CI: the wasm was built in THIS job (see below)
 *
 * Exit 0 = every cell agreed. Exit 1 = a digest differed. Exit 2 = the harness could not run (missing
 * binary, missing `rust/pkg`, stale wasm, no cells matched).
 *
 * ⚠ **Exit 2 is deliberately NOT exit 0.** "The harness could not run" and "the engine agrees" must never
 * be the same outcome — a CI job that silently passes when `rust/pkg` is absent is the failure mode this
 * whole tier exists to prevent.
 */
import { spawnSync } from 'node:child_process';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, '..', '..');
const GOLDEN = path.join(REPO, 'rust', 'tests', 'golden');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const PKG = path.join(REPO, 'rust', 'pkg');
const PROVENANCE = path.join(GOLDEN, 'WASM-PROVENANCE.json');

const argv = process.argv.slice(2);
const only = argv.includes('--only') ? argv[argv.indexOf('--only') + 1] : null;
const perturb = argv.includes('--perturb');
const builtHere = argv.includes('--built-here');

function die(code, msg) {
  console.error(`wasm-tier: ${msg}`);
  process.exit(code);
}

/**
 * ⛔ **THE STALENESS CHECK — the single most load-bearing assertion here.**
 *
 * T-4 (a native-only rebuild leaves the wasm leg on old code) has bitten this repo **three times**. If
 * `rust/pkg` is stale, every comparison below runs the OLD engine against a CURRENT native binary and
 * reports a difference that is an artifact of the build, not of the code — or, worse, reports agreement
 * because both happen to predate a change.
 *
 * ⚠ **It needs a committed record, and there was none.** `npm run provenance` writes
 * `ts/ledger/kernel-provenance.generated.ts`, which `.gitignore:38` EXCLUDES, and `rust/.gitignore`
 * excludes `/pkg` and `/pkg-web` — so nothing about the built wasm survives in git. This harness
 * therefore reads `rust/tests/golden/WASM-PROVENANCE.json`, which IS committed, and refuses to run when
 * the built artifact does not match it.
 *
 * ★ Refusing (exit 2) rather than warning: a stale-wasm run produces a *number*, and a number that looks
 * like a verdict is worse than no run.
 */
function assertWasmFresh() {
  if (!fs.existsSync(PKG)) die(2, `rust/pkg is absent — run \`npm run build:wasm\` first.`);
  if (!fs.existsSync(PROVENANCE)) {
    die(2, `${path.relative(REPO, PROVENANCE)} is absent. It is the COMMITTED record of which wasm build\n` +
           `  this tier was last verified against; without it a stale rust/pkg cannot be detected.\n` +
           `  Regenerate with: node scripts/wasm-tier/write-provenance.mjs`);
  }
  const rec = JSON.parse(fs.readFileSync(PROVENANCE, 'utf-8'));
  const actual = wasmDigests();
  const drift = Object.entries(rec.artifacts ?? {}).filter(([k, v]) => actual[k] !== v);
  if (drift.length) {
    die(2,
      `the built wasm does not match the committed provenance record — the two legs would not be\n` +
      `  comparing the same engine (T-4: a native-only rebuild has left the wasm leg on old code three\n` +
      `  times in this repo).\n` +
      drift.map(([k, v]) => `    ${k}\n      committed: ${v}\n      built:     ${actual[k] ?? '(absent)'}`).join('\n') +
      `\n  If the wasm is the stale one: \`npm run build:wasm\`.\n` +
      `  If the ENGINE changed deliberately: re-run \`node scripts/wasm-tier/write-provenance.mjs\` and\n` +
      `  commit the updated record IN THE SAME CHANGE as the engine edit.`);
  }
}

/**
 * ★★ **THE CI FORM OF THE STALENESS CHECK — a DIFFERENT assertion, not a weaker one.**
 *
 * `assertWasmFresh` compares the built artifact's sha256 to a COMMITTED record. That is the right check
 * on a developer box, where the hazard is *"you rebuilt the native binary and forgot the wasm"* (T-4,
 * three incidents in this repo).
 *
 * ⛔ **It cannot hold in CI, and the reason is structural rather than incidental.** This repo pins NO
 * toolchain for the wasm build — there is no `rust-toolchain.toml`, and the only rustc pin anywhere is
 * the `perf` job's (to 1.96.0, for the instruction-count baseline). A runner's rustc and its
 * freshly-installed `wasm-pack` therefore emit a DIFFERENT-BUT-EQUIVALENT artifact, and the sha differs
 * for a reason that is not staleness. Left in place the check fails with a message that blames a stale
 * build — a MISDIAGNOSIS, and worse than no check at all: it invites the next reader to rebuild and
 * re-commit a provenance record that then breaks every other machine.
 *
 * ★ So in CI the question is ANSWERED DIFFERENTLY rather than skipped. A fresh checkout plus a build in
 * the same job leaves exactly one reachable form of staleness — the artifact predating the source — and
 * that is directly observable without any toolchain assumption: every file under `rust/src` must be
 * OLDER than the built wasm.
 *
 * ⛔⛔ **This is an ASSERTION, not a bypass, and it must never be allowed to become one.** A flag that
 * merely switched the precondition off would re-open T-4 in the one place nobody would look — and the
 * whole point of exit 2 here is that *"the harness could not run"* must never read as *"the engine
 * agrees"*. It fails by NAMING the offending source file, so a genuine stale build in CI is still caught.
 *
 * ⚠ It is deliberately NOT the default: on a developer box `git checkout` rewrites source mtimes, so
 * recency alone would demand a rebuild after every branch switch. The sha record is the better local
 * instrument; this one is the better CI instrument. Each is used where it is sound.
 */
function assertWasmBuiltFromThisSource() {
  if (!fs.existsSync(PKG)) die(2, `rust/pkg is absent — run \`npm run build:wasm\` first.`);
  const artifact = path.join(PKG, 'evolmoves_bg.wasm');
  if (!fs.existsSync(artifact)) {
    die(2, `${path.relative(REPO, artifact)} is absent — the wasm build did not produce an artifact.\n` +
           `  ⛔ Check the BUILD's exit code: \`write-provenance.mjs\` is known to stamp a stale artifact\n` +
           `  when \`build:wasm\` failed, so chain them with && and never with ;.`);
  }
  const artifactMs = fs.statSync(artifact).mtimeMs;
  let newest = null;
  const walk = (dir) => {
    for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, e.name);
      if (e.isDirectory()) { walk(full); continue; }
      if (!e.isFile()) continue;
      const ms = fs.statSync(full).mtimeMs;
      if (newest === null || ms > newest.ms) newest = { ms, full };
    }
  };
  const src = path.join(REPO, 'rust', 'src');
  if (!fs.existsSync(src)) die(2, `rust/src is absent — this is not a checkout of this repository.`);
  walk(src);
  if (newest === null) die(2, `rust/src contains no files — refusing to certify a build against no source.`);
  if (newest.ms > artifactMs) {
    die(2,
      `the built wasm is OLDER than the engine source, so the two legs would not be comparing the same\n` +
      `  engine (T-4: a native-only rebuild has left the wasm leg on old code three times in this repo).\n` +
      `    newest source: ${path.relative(REPO, newest.full)}\n` +
      `      modified:    ${new Date(newest.ms).toISOString()}\n` +
      `    built wasm:    ${path.relative(REPO, artifact)}\n` +
      `      modified:    ${new Date(artifactMs).toISOString()}\n` +
      `  Rebuild with: npm run build:wasm`);
  }
  console.error(`wasm freshness: artifact postdates every rust/src file ` +
                `(newest source ${path.relative(REPO, newest.full)})`);
}

/** sha256 of each built wasm artifact, keyed by repo-relative path. */
function wasmDigests() {
  const out = {};
  for (const rel of ['rust/pkg/evolmoves_bg.wasm', 'rust/pkg-web/evolmoves_bg.wasm']) {
    const p = path.join(REPO, rel);
    if (fs.existsSync(p)) {
      const h = spawnSync('sha256sum', [p], { encoding: 'utf-8' });
      out[rel] = (h.stdout ?? '').trim().split(/\s+/)[0] ?? null;
    }
  }
  return out;
}

/** Render a cell's argv, substituting the sink + input tokens into a scratch dir. */
function renderArgv(cell, work) {
  const inputs = Object.fromEntries((cell.question.inputs ?? []).map(i => [i.token, path.join(GOLDEN, i.file)]));
  return cell.question.argv.map(tok => {
    const m = /^\{\{(.+)\}\}$/.exec(tok);
    if (!m) return tok;
    const t = m[1];
    if (t.startsWith('in:')) {
      const file = inputs[t.slice(3)];
      if (!file) die(2, `${cell.id}: argv names input token ${t} with no matching inputs[] entry`);
      return file;
    }
    // Sink tokens: anything the run WRITES. Their exact names do not matter here — only that each
    // resolves to a distinct path inside the scratch dir.
    return path.join(work, t.replace(/[^A-Za-z0-9_.-]/g, '_'));
  });
}

function main() {
  if (!fs.existsSync(NATIVE)) {
    die(2, `the native binary is absent at ${path.relative(REPO, NATIVE)} —\n` +
           `  build it with: cargo build --release --features cli --manifest-path rust/Cargo.toml`);
  }
  if (builtHere) assertWasmBuiltFromThisSource(); else assertWasmFresh();

  const require = createRequire(import.meta.url);
  let wasm;
  try {
    wasm = require(path.join(PKG, 'evolmoves.js'));
  } catch (e) {
    die(2, `could not load rust/pkg: ${e.message}`);
  }
  if (typeof wasm.engine_run_mcmc_native_trajectory_hash !== 'function') {
    die(2, `rust/pkg does not export engine_run_mcmc_native_trajectory_hash — the wasm build is from a\n` +
           `  revision before that export existed, or the build is partial.`);
  }

  const index = JSON.parse(fs.readFileSync(path.join(GOLDEN, 'INDEX.json'), 'utf-8'));
  let cells = index.cells.filter(c => c.family === 'mcmc');
  if (only) cells = cells.filter(c => c.id.endsWith(only));

  // ⛔ An empty filter is a FAILURE, not a pass. A green run over zero cells is the single easiest way
  //    for this tier to look alive while asserting nothing.
  if (cells.length === 0) {
    die(2, only ? `no mcmc cell matched --only ${only}` : `the index contains no mcmc-family cells`);
  }

  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'wasm-tier-'));
  let failures = 0;
  // ⛔ Counted separately from `cells.length`, because a REFUSAL cell has no trajectory-digest layer and
  //    is skipped — so "7 cells, 0 failures" can mean "4 compared, 3 skipped". If the mcmc family ever
  //    drifted to all-refusal cells, iterating 7 and comparing 0 would read as a pass.
  let compared = 0;
  for (const entry of cells) {
    const cell = JSON.parse(fs.readFileSync(path.join(GOLDEN, entry.file), 'utf-8'));
    const frozen = (cell.artifacts ?? []).find(a => a.layer === 'trajectory-digest');
    if (!frozen) {
      // A refusal cell runs no chain, so it has no trajectory to digest. Legitimate, and reported.
      console.error(`SKIP ${cell.id} — no trajectory-digest layer (a refusal cell runs no chain)`);
      continue;
    }
    compared++;

    const dump = path.join(work, `${cell.id.replace(/\W+/g, '_')}.json`);
    const args = ['--reproducible', ...renderArgv(cell, work), '--dump-engine-config', dump];
    const r = spawnSync(NATIVE, args, { encoding: 'utf-8', cwd: REPO, timeout: 300000 });
    if (r.status !== 0 || !fs.existsSync(dump)) {
      console.error(`FAIL ${cell.id} — native run did not produce a dump (exit ${r.status})\n${(r.stderr ?? '').slice(0, 400)}`);
      failures++;
      continue;
    }

    const q = JSON.parse(fs.readFileSync(dump, 'utf-8'));
    if (perturb) {
      // Self-test: a ONE-FIELD change must change the digest. If it does not, the harness is not
      // actually feeding the config through to the engine and every green result above is vacuous.
      q.config.seed = (q.config.seed ?? 0) + 1;
    }
    const got = wasm.engine_run_mcmc_native_trajectory_hash(
      JSON.stringify(q.history), Float64Array.from(q.q_row_major), Float64Array.from(q.pi), JSON.stringify(q.config),
    );
    const want = frozen.value;
    const ok = String(got).trim() === String(want).trim();
    if (ok) console.log(`ok   ${cell.id}  ${want}`);
    else {
      console.error(`FAIL ${cell.id}\n       frozen (native, provenanced): ${want}\n       wasm:                        ${got}`);
      failures++;
    }
  }

  fs.rmSync(work, { recursive: true, force: true });
  const verb = perturb ? 'perturbed' : 'verified';
  console.log(`\nwasm-tier: ${verb} ${compared} of ${cells.length} mcmc cell(s) ` +
              `(${cells.length - compared} skipped), ${failures} failure(s)`);
  // ⛔ NON-VACUITY: at least one cell must have been COMPARED. Iterating cells and comparing none is the
  //    easiest way for this tier to look alive while asserting nothing.
  if (compared === 0) {
    die(2, `no cell was actually compared — every mcmc cell lacked a trajectory-digest layer. A run that\n` +
           `  iterates cells and compares none is not a pass.`);
  }
  if (perturb) {
    // Under --perturb a PASS is the failure: it means the config is not reaching the engine.
    if (failures === 0) die(1, `--perturb changed a config field and NOTHING changed — the harness is not\n` +
                                `  feeding the dumped config through to the engine, so every green verify is vacuous.`);
    console.log('wasm-tier: --perturb behaved correctly (the perturbation was detected).');
    process.exit(0);
  }
  process.exit(failures ? 1 : 0);
}

main();
