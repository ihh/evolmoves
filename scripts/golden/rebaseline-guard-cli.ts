/**
 * W1-7 — THE RE-BASELINE GUARDRAIL: the thin git shell.
 *
 * All of the decision lives in `./rebaseline-guard` (pure, imports nothing, unit-tested).  This file is
 * only "ask git what moved, print the verdict, pick an exit code" — and it is a SEPARATE file because
 * the pure half is imported by a jest test and `import.meta.url` at module scope would throw there.
 *
 * usage: npx tsx scripts/golden/rebaseline-guard-cli.ts <base-sha> [head-sha]
 */
import { classifyCellChanges, guardVerdict } from './rebaseline-guard';
import { spawnSync } from 'child_process';
import * as path from 'path';
import { pathToFileURL } from 'url';

/** The golden tree and its index, relative to the repo root. */
export const GOLDEN_DIR = 'rust/tests/golden';
export const INDEX_PATH = `${GOLDEN_DIR}/INDEX.json`;

function git(args: string[], cwd: string): { ok: boolean; out: string } {
  const r = spawnSync('git', args, { cwd, encoding: 'utf-8', maxBuffer: 1 << 28 });
  return { ok: r.status === 0, out: r.stdout ?? '' };
}

/** The cell files touched between `base` and `head`, and their text on each side. */
export function collectRange(
  repo: string,
  base: string,
  head: string,
): { before: Map<string, string | undefined>; after: Map<string, string | undefined>; commitMessages: string[] } {
  const names = git(['diff', '--name-only', `${base}..${head}`], repo);
  if (!names.ok) throw new Error(`git diff ${base}..${head} failed — is the base commit fetched?`);
  // ★ WHICH FILES ARE CELLS is read from INDEX.json on BOTH sides, never inferred from the name.
  //   ⛔ A filename rule is wrong here and measured so: the artifact of the `cli/import-manifest` cell
  //   is `import-manifest.manifest.json`, which any `endsWith('.json')` test classifies as a cell.
  //   The union of the two sides' `file` fields also means a cell RENAMED or DELETED in the range is
  //   still recognised on the side where it existed.
  const cellFiles = new Set<string>();
  for (const rev of [base, head]) {
    const idx = git(['show', `${rev}:${INDEX_PATH}`], repo);
    if (!idx.ok) continue;
    try {
      for (const c of (JSON.parse(idx.out) as { cells?: Array<{ file?: string }> }).cells ?? []) {
        if (c.file) cellFiles.add(path.posix.join(GOLDEN_DIR, c.file));
      }
    } catch {
      throw new Error(`golden re-baseline guard: ${rev}:${INDEX_PATH} does not parse as JSON`);
    }
  }
  if (cellFiles.size === 0) {
    // T-17: a guard that silently finds nothing to check is indistinguishable from a pass.
    throw new Error(
      `golden re-baseline guard: neither ${base} nor ${head} has a readable ${INDEX_PATH}, so no cell ` +
        'file can be identified.  Refusing rather than reporting "nothing moved".',
    );
  }
  const before = new Map<string, string | undefined>();
  const after = new Map<string, string | undefined>();
  for (const f of names.out.split('\n').map(s => s.trim()).filter(Boolean)) {
    // ⚠ Only the CELL files.  The sibling artifact files (`*.out.sto`, `*.stderr.txt`,
    // `*.manifest.json`, …) are covered BY THEIR SHA inside the cell, so scanning them too would
    // double-count a single moved answer — and an artifact edited WITHOUT its sha being updated is
    // the tamper case, which `load_cell` already refuses by name on every verify.
    if (!cellFiles.has(f)) continue;
    const b = git(['show', `${base}:${f}`], repo);
    const a = git(['show', `${head}:${f}`], repo);
    before.set(f, b.ok ? b.out : undefined);
    after.set(f, a.ok ? a.out : undefined);
  }
  const log = git(['log', '--format=%B%x00', `${base}..${head}`], repo);
  const commitMessages = log.out.split('\0').map(s => s.trim()).filter(Boolean);
  return { before, after, commitMessages };
}

function main(): void {
  // Derived from this file's own location, like `mint.ts` does — never from the cwd, so the guard works
  // from anywhere.  (`package.json` is `"type": "module"`, so there is no `__dirname`.)
  const repo = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..', '..');
  const base = process.argv[2];
  const head = process.argv[3] ?? 'HEAD';
  if (!base) {
    // ⛔ LOUD, not a skip (T-17): a guard that quietly passes when it has no base is a guard that
    // passes forever on the one workflow shape nobody checked.
    process.stderr.write(
      'golden re-baseline guard: NO BASE COMMIT GIVEN.\n' +
        '  usage: npx tsx scripts/golden/rebaseline-guard-cli.ts <base-sha> [head-sha]\n' +
        '  In CI pass the PR base (github.event.pull_request.base.sha).  This guard cannot run without\n' +
        '  one, and it says so rather than exiting 0 and looking like a pass.\n',
    );
    process.exit(2);
  }
  const { before, after, commitMessages } = collectRange(repo, base, head);
  const verdict = guardVerdict(classifyCellChanges(before, after), commitMessages);
  process.stdout.write(verdict.report + '\n');
  process.exit(verdict.ok ? 0 : 1);
}

// Run only as a script, never on import — the pure half above is unit-tested.
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main();
