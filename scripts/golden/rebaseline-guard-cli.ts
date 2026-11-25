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

/**
 * Every cell declared on EITHER side of the range, keyed by its **ID**, with the file's text on each
 * side (`undefined` where the cell does not exist there).
 *
 * ⛔ **ID-KEYED, and the whole range is enumerated rather than the git diff.**  Two measured reasons,
 * each of which defeated the first version:
 *
 * 1. **`git diff --name-only` reports only the DESTINATION of a detected rename**, so a `git mv` of a
 *    cell file made the source path invisible and an identical re-baseline flipped from exit 1 to
 *    exit 0.  MEASURED by two reviewers on the γ batch itself.
 * 2. **A path is not a cell's identity; its `id` is.**  `golden verify` resolves a cell by id and is
 *    green across a rename (`input_digest` does not hash `spec.file`), so keying on the path let an
 *    unlimited re-baseline land in the never-counted `added`/`removed` buckets.
 *
 * Enumerating both INDEX.json revisions costs one `git show` per cell per side (~38 × 2), which is
 * nothing next to the clone, and it means the guard never depends on git's rename heuristics at all.
 */
export function collectRange(
  repo: string,
  base: string,
  head: string,
): { before: Map<string, string | undefined>; after: Map<string, string | undefined>; commitMessages: string[] } {
  // ★ The (id → file) map is read from INDEX.json on each side, never inferred from a filename.
  //   ⛔ A filename rule is wrong here and measured so: the `cli/import-manifest` cell's ARTIFACT is
  //   `import-manifest.manifest.json`, which any `endsWith('.json')` test classifies as a cell.
  const indexAt = (rev: string): Map<string, string> => {
    const idx = git(['show', `${rev}:${INDEX_PATH}`], repo);
    const out = new Map<string, string>();
    if (!idx.ok) return out;
    let parsed: { cells?: Array<{ id?: string; file?: string }> };
    try {
      parsed = JSON.parse(idx.out);
    } catch {
      throw new Error(`golden re-baseline guard: ${rev}:${INDEX_PATH} does not parse as JSON`);
    }
    for (const c of parsed.cells ?? []) {
      if (c.id && c.file) out.set(c.id, path.posix.join(GOLDEN_DIR, c.file));
    }
    return out;
  };
  const baseCells = indexAt(base);
  const headCells = indexAt(head);
  if (baseCells.size === 0 && headCells.size === 0) {
    // T-17: a guard that silently finds nothing to check is indistinguishable from a pass.
    throw new Error(
      `golden re-baseline guard: neither ${base} nor ${head} has a readable ${INDEX_PATH}, so no cell ` +
        'can be identified.  Refusing rather than reporting "nothing moved".',
    );
  }
  const read = (rev: string, file: string | undefined): string | undefined => {
    if (file === undefined) return undefined;
    const r = git(['show', `${rev}:${file}`], repo);
    // A declared-but-missing file is the INDEX DESYNC case, which `check_index_sync` refuses at verify;
    // here it is simply "no cell on this side", so a half-landed rename cannot read as an answer move.
    return r.ok ? r.out : undefined;
  };
  const before = new Map<string, string | undefined>();
  const after = new Map<string, string | undefined>();
  for (const id of new Set([...baseCells.keys(), ...headCells.keys()])) {
    before.set(id, read(base, baseCells.get(id)));
    after.set(id, read(head, headCells.get(id)));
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
