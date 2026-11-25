/**
 * Render a golden cell's argv from `rust/tests/golden/INDEX.json`, for a jest gate that must ask THE
 * CELL'S OWN QUESTION.
 *
 * ⛔ **WHY THIS IS SHARED RATHER THAN COPIED.**  Two `native-cli-import-*` suites each grew their own
 * copy of this loop within a day of each other, and an adversarial review found them one commit after
 * the SAME class had been eliminated on the Rust side — `golden_mcmc.rs::run_without_reproducible`
 * carried a third replica of the render map that had ALREADY DRIFTED (`{{hash}}` → `h` instead of
 * `trajectory.hash`), self-consistently and therefore invisibly.  A renderer is exactly the shape that
 * drifts: it is small, it looks obvious, and a wrong answer still runs.
 *
 * ★ And the jest copies were WEAKER than the production one in a way that matters: both ended
 * `return t`, so an UNRECOGNISED `{{…}}` token fell through as a literal string and the binary was
 * invoked with `-o '{{outprefix}}'` — a file of that name, then a confusing ENOENT in the gate rather
 * than "this renderer does not know that token".  `golden.rs::render_sink_token` refuses an undeclared
 * token by design (W1-4 made `SINK_TOKENS` load-bearing DATA); this mirror does the same.
 *
 * ⚠ It IS still a cross-tier mirror of `render_sink_token`, and that is unavoidable from TypeScript —
 * but it is now ONE mirror with a refusal, not N copies with a fall-through.  The third mirror
 * (`scripts/golden/mint.ts`'s `renderWithPaths`) is deliberate and separately guarded: the Rust writer
 * re-checks the bytes it freezes, so a drift there cannot bless anything.
 */
import * as fs from 'fs';
import * as path from 'path';

/** Mirrors `cli::golden::SINK_TOKENS` + `SINK_TOKEN_PREFIXES` → the per-run path each renders to. */
export function renderSinkToken(tok: string, work: string): string | undefined {
  switch (tok) {
    case '{{out}}': return path.join(work, 'out.sto');
    case '{{trace}}': return path.join(work, 'trace.tsv');
    case '{{hash}}': return path.join(work, 'trajectory.hash');
    case '{{stats}}': return path.join(work, 'move-stats.tsv');
    case '{{outprefix}}': return path.join(work, 'prefix');
    case '{{outdir}}': return path.join(work, 'outdir');
    default:
      if (tok.startsWith('{{file:') && tok.endsWith('}}')) {
        return path.join(work, `file-${tok.slice(7, -2)}`);
      }
      return undefined;
  }
}

export interface CellSpecLite {
  id: string;
  family: string;
  argv: string[];
  layers: string[];
  inputs?: Array<{ token: string; file: string }>;
  normalize?: Record<string, string[]>;
  expect_exit?: number;
  [k: string]: unknown;
}

/** The golden tree's root, derived from this file's location (never from the cwd). */
export const GOLDEN_ROOT = path.resolve(__dirname, '..', '..', '..', 'rust', 'tests', 'golden');

/** One cell's index entry, by id.  Throws (rather than returning undefined) so a renamed cell is a
 *  named failure instead of a suite that silently skips. */
export function loadCellSpec(id: string, goldenRoot: string = GOLDEN_ROOT): CellSpecLite {
  const idx = JSON.parse(fs.readFileSync(path.join(goldenRoot, 'INDEX.json'), 'utf-8')) as {
    cells: CellSpecLite[];
  };
  const spec = idx.cells.find(c => c.id === id);
  if (!spec) {
    throw new Error(
      `golden cell ${JSON.stringify(id)} is not in INDEX.json (cells: ${idx.cells.map(c => c.id).join(', ')})`,
    );
  }
  return spec;
}

/**
 * The cell's argv with every token rendered: `{{in:<name>}}` → the content-addressed input under the
 * golden root, a SINK token → a path under `work`.
 *
 * ⛔ Throws on a token this renderer does not know, by design.  Everything else is passed through
 * verbatim (`"mcmc"`, `"42"`, `"-o"` …) — only `{{…}}`-shaped arguments are rendered, so a literal
 * argument containing braces is not silently eaten.
 */
export function renderCellArgv(spec: CellSpecLite, work: string, goldenRoot: string = GOLDEN_ROOT): string[] {
  return spec.argv.map(t => {
    const m = /^\{\{in:(.+)\}\}$/.exec(t);
    if (m) {
      const ir = (spec.inputs ?? []).find(i => i.token === m[1]);
      if (!ir) {
        throw new Error(`cell ${spec.id}: argv names input token ${JSON.stringify(m[1])}, which it does not declare`);
      }
      return path.join(goldenRoot, ir.file);
    }
    if (t.startsWith('{{') && t.endsWith('}}')) {
      const rendered = renderSinkToken(t, work);
      if (rendered === undefined) {
        throw new Error(
          `cell ${spec.id}: unknown token ${JSON.stringify(t)} in argv.  The sink vocabulary is ` +
            `cli::golden::SINK_TOKENS; this helper mirrors it and REFUSES an undeclared token rather ` +
            `than passing it through as a literal, which would run the binary against a file whose ` +
            `name is the token.`,
        );
      }
      return rendered;
    }
    return t;
  });
}

/**
 * Replace every rendered SINK path in `text` with the token that produced it, for a gate comparing two
 * tiers that rendered into DIFFERENT directories.  Longest-first, like the Rust one, because
 * `{{outprefix}}` renders to a path its siblings extend.
 *
 * ⚠ A **PARTIAL** mirror of `PathNormalizer::apply`, deliberately — not the full one, and an earlier
 * version of this comment over-claimed by calling it "the TS mirror".  The Rust normalizer also
 * records `{{in:…}}` pairs; this skips them, because the two legs of a jest gate share the golden
 * root, so an echoed INPUT path is already equal on both sides and substituting it would only hide
 * which file was named.  Pinned by `golden-cell-argv.test.ts`, which asserts the omission is
 * deliberate rather than an oversight.
 */
export function toTokenForm(text: string, spec: CellSpecLite, work: string): string {
  const pairs: Array<[string, string]> = [];
  for (const t of spec.argv) {
    if (!t.startsWith('{{') || !t.endsWith('}}') || t.startsWith('{{in:')) continue;
    const rendered = renderSinkToken(t, work);
    if (rendered) pairs.push([rendered, t]);
  }
  pairs.sort((a, b) => b[0].length - a[0].length);
  let out = text;
  for (const [rendered, tok] of pairs) out = out.split(rendered).join(tok);
  return out;
}
