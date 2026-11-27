#!/usr/bin/env node
/**
 * ★ **W2-2's sub-step — the COMMITTED wasm provenance record.**
 *
 * ⛔ **There was no committed record of the built wasm, and that is why this file exists.**
 * `npm run provenance` already computes one, but it writes `ts/ledger/kernel-provenance.generated.ts`,
 * which `.gitignore:38` EXCLUDES — and `rust/.gitignore` excludes `/pkg` and `/pkg-web`. So nothing about
 * the wasm artifact survived in git, and `scripts/wasm-tier/verify.mjs` had nothing to compare a possibly
 * stale `rust/pkg` against.
 *
 * T-4 — a native-only rebuild leaving the wasm leg on old code — has bitten this repo **three times**. A
 * stale wasm does not fail loudly; it produces a *number*, and a number that looks like a verdict is worse
 * than no run at all. Hence a committed record and a refusal, not a warning.
 *
 * ## Usage
 *   node scripts/wasm-tier/write-provenance.mjs
 *
 * ⚠ **Run it in the SAME change as the engine edit that moved the wasm**, and commit the result. A record
 * updated in a later commit is a window in which the tier verifies against the wrong engine, and the
 * commit that moved the engine looks clean.
 */
import { spawnSync } from 'node:child_process';
import * as fs from 'node:fs';
import * as path from 'node:path';
import { fileURLToPath } from 'node:url';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const OUT = path.join(REPO, 'rust', 'tests', 'golden', 'WASM-PROVENANCE.json');

const artifacts = {};
for (const rel of ['rust/pkg/evolmoves_bg.wasm', 'rust/pkg-web/evolmoves_bg.wasm']) {
  const p = path.join(REPO, rel);
  if (!fs.existsSync(p)) {
    console.error(`write-provenance: ${rel} is absent — run \`npm run build:wasm\` first (it builds BOTH targets).`);
    process.exit(2);
  }
  artifacts[rel] = spawnSync('sha256sum', [p], { encoding: 'utf-8' }).stdout.trim().split(/\s+/)[0];
}

const commit = spawnSync('git', ['rev-parse', 'HEAD'], { cwd: REPO, encoding: 'utf-8' }).stdout.trim();
const dirty = spawnSync('git', ['status', '--porcelain'], { cwd: REPO, encoding: 'utf-8' }).stdout.trim().length > 0;

const record = {
  _comment:
    'W2-2: the COMMITTED record of which wasm build the wasm-tier harness was last verified against. ' +
    'rust/pkg is gitignored, so without this a stale wasm is undetectable — and a stale wasm produces a ' +
    'number rather than an error (T-4, three incidents). Regenerate with ' +
    'scripts/wasm-tier/write-provenance.mjs IN THE SAME CHANGE as the engine edit that moved it.',
  artifacts,
  git_commit: commit,
  // ⚠ Recorded, not refused on: regenerating from a dirty tree is the NORMAL case, because the engine
  //    edit and this record must land in one commit. It is here so a reader can tell whether the hashes
  //    correspond to a clean revision.
  git_dirty_at_write: dirty,
};

fs.writeFileSync(OUT, JSON.stringify(record, null, 2) + '\n');
console.log(`wrote ${path.relative(REPO, OUT)}`);
for (const [k, v] of Object.entries(artifacts)) console.log(`  ${k}  ${v.slice(0, 16)}…`);
