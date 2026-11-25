/**
 * The TS mirror of the golden harness's sink-token renderer must not drift from the Rust original.
 *
 * ⛔ WHY.  `ts/__tests__/__test_helpers__/golden-cell-argv.ts` re-implements
 * `rust/src/cli/golden.rs::render_sink_token` so a jest gate can ask a cell's own question.  A
 * renderer is exactly the shape that drifts — small, obvious-looking, and a wrong answer still runs:
 * W1-4 found a THIRD copy inside `golden_mcmc.rs` that had already drifted (`{{hash}}` → `h` instead
 * of `trajectory.hash`), self-consistently and therefore invisibly, and W1-5's review then found two
 * more copies in the jest suites.  Those were collapsed into one helper; this test is what stops the
 * ONE remaining cross-tier mirror from going stale.
 *
 * ★ It reads the VOCABULARY AND THE FILENAMES OUT OF THE RUST SOURCE rather than restating them, so a
 * new sink token (or a renamed sink file) fails here until the mirror is taught about it — the T-6
 * discipline the Rust side already applies to itself with `SINK_TOKENS`.
 *
 * ⚠ Tier-1, deliberately: it needs no binary and no fixture, so the drift guard runs on every commit
 * rather than only in the 37-minute native-cli tier where its consumers live.
 */
import { describe, test, expect } from '@jest/globals';
import * as fs from 'fs';
import * as path from 'path';
import { renderCellArgv, renderSinkToken, toTokenForm } from './__test_helpers__/golden-cell-argv';

const GOLDEN_RS = path.resolve(__dirname, '..', '..', 'rust', 'src', 'cli', 'golden.rs');
const WORK = '/w';

/** `pub const SINK_TOKENS: &[&str] = &[ … ];`, read out of the Rust source. */
function rustSinkTokens(src: string): string[] {
  const m = /pub const SINK_TOKENS: &\[&str\] =\s*&\[([\s\S]*?)\];/.exec(src);
  if (!m) throw new Error('SINK_TOKENS not found in golden.rs — the constant was renamed or removed');
  return [...m[1].matchAll(/"([^"]+)"/g)].map(x => x[1]);
}

/** `pub const SINK_TOKEN_PREFIXES: &[&str] = &[ … ];` */
function rustSinkPrefixes(src: string): string[] {
  const m = /pub const SINK_TOKEN_PREFIXES: &\[&str\] = &\[([\s\S]*?)\];/.exec(src);
  if (!m) throw new Error('SINK_TOKEN_PREFIXES not found in golden.rs');
  return [...m[1].matchAll(/"([^"]+)"/g)].map(x => x[1]);
}

/** The exact-match arms of `render_sink_token`: `"{{out}}" => Some(work.join("out.sto")),` */
function rustExactArms(src: string): Map<string, string> {
  const body = src.slice(src.indexOf('pub fn render_sink_token'));
  const out = new Map<string, string>();
  for (const m of body.matchAll(/"(\{\{[^"]+\}\})" => Some\(work\.join\("([^"]+)"\)\)/g)) {
    out.set(m[1], m[2]);
  }
  return out;
}

describe('the TS mirror of render_sink_token cannot drift from the Rust original', () => {
  const src = fs.readFileSync(GOLDEN_RS, 'utf-8');

  test('every DECLARED sink token renders, to the SAME filename the Rust arm produces', () => {
    const tokens = rustSinkTokens(src);
    const arms = rustExactArms(src);
    expect(tokens.length).toBeGreaterThanOrEqual(6); // the vocabulary as of W1-4; it may only grow
    for (const tok of tokens) {
      const rendered = renderSinkToken(tok, WORK);
      if (rendered === undefined) {
        throw new Error(`the TS mirror does not know ${tok}, which SINK_TOKENS declares`);
      }
      const rustName = arms.get(tok);
      if (rustName === undefined) throw new Error(`render_sink_token has no join() arm for ${tok}`);
      // ★ The FILENAME, not just "it rendered something" — the drift W1-4 found was `h` vs
      //   `trajectory.hash`, which any "is defined" check would have passed.
      expect(rendered).toBe(path.join(WORK, rustName));
    }
  });

  test('the PREFIX families render, and their payload is preserved distinctly', () => {
    const prefixes = rustSinkPrefixes(src);
    expect(prefixes).toContain('{{file:');
    for (const p of prefixes) {
      const a = renderSinkToken(`${p}alpha}}`, WORK);
      const b = renderSinkToken(`${p}beta}}`, WORK);
      expect(a).toBeDefined();
      expect(b).toBeDefined();
      expect(a).not.toBe(b); // a many-to-one renderer would make token-form substitution lossy
    }
  });

  test('an UNDECLARED token renders to undefined, and renderCellArgv REFUSES it by name', () => {
    expect(renderSinkToken('{{nope}}', WORK)).toBeUndefined();
    const spec = { id: 'x/y', family: 'cli', argv: ['import', '{{nope}}'], layers: [] };
    // ⛔ The jest copies this helper replaced ended `return t`, so an unknown token was passed through
    //    as a LITERAL: the binary then wrote to a file called `{{outprefix}}` and the gate failed with
    //    an unrelated-looking ENOENT.  Refusing by name is the whole point of centralising it.
    expect(() => renderCellArgv(spec, WORK)).toThrow(/unknown token "\{\{nope\}\}"/);
  });

  test('distinct tokens render to distinct paths — the invariant token-form substitution rests on', () => {
    const seen = new Map<string, string>();
    for (const tok of rustSinkTokens(src)) {
      const p = renderSinkToken(tok, WORK)!;
      if (seen.has(p)) throw new Error(`${tok} and ${seen.get(p)} both render to ${p}`);
      seen.set(p, tok);
    }
  });

  test('renderCellArgv passes non-token arguments through and resolves {{in:…}} against the golden root', () => {
    const spec = {
      id: 'x/y',
      family: 'cli',
      argv: ['import', '{{in:xml}}', '-o', '{{outdir}}', '--no-provenance', '42'],
      layers: [],
      inputs: [{ token: 'xml', file: 'inputs/ab/c.xml' }],
    };
    const argv = renderCellArgv(spec, WORK, '/golden');
    expect(argv).toEqual(['import', '/golden/inputs/ab/c.xml', '-o', '/w/outdir', '--no-provenance', '42']);
    // An input token the cell does not declare is a named failure, not a silent empty path.
    expect(() => renderCellArgv({ ...spec, inputs: [] }, WORK, '/golden')).toThrow(/does not declare/);
  });

  test('toTokenForm substitutes LONGEST-FIRST, like PathNormalizer::seal', () => {
    // `{{outprefix}}` renders to a stem that `{{out}}`-style siblings extend; substituting the short
    // one first would leave the long one half-rewritten.  The Rust side sorts by rendered length
    // descending for exactly this reason.
    const spec = { id: 'x/y', family: 'cli', argv: ['{{outprefix}}', '{{outdir}}'], layers: [] };
    const text = `wrote ${path.join(WORK, 'prefix')}.clades.tsv and ${path.join(WORK, 'outdir')}/m.json`;
    expect(toTokenForm(text, spec, WORK)).toBe('wrote {{outprefix}}.clades.tsv and {{outdir}}/m.json');
    // ...and an {{in:…}} token is NOT substituted by toTokenForm (it is not a sink), so a cell's input
    // path stays visible as itself.
    expect(toTokenForm('/golden/inputs/ab/c.xml', { ...spec, argv: ['{{in:xml}}'] }, WORK)).toBe(
      '/golden/inputs/ab/c.xml',
    );
  });
});
