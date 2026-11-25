/**
 * W1-7 — the RE-BASELINE guardrail's pure core.
 *
 * The plan's acceptance condition is "the check fires on a synthetic 10-cell regen", and that is the
 * first test here.  The rest pin the distinctions that make the guard worth having rather than noise:
 * a provenance-only edit must NOT fire, a first mint must NOT fire, and a single moved answer must pass
 * while still being REPORTED.
 *
 * ⛔ Every case is a pure function call.  The git plumbing is a thin shell by design, so the decision
 * can be tested without constructing repositories — and a guard whose decision is untestable is how the
 * previous one ("named but unimplemented") stayed unimplemented.
 */
import { describe, test, expect } from '@jest/globals';
import {
  MAX_SILENT_MOVED_CELLS,
  REBASELINE_TRAILER,
  classifyCellChanges,
  frozenIdentities,
  guardVerdict,
  rebaselineReason,
} from '../../scripts/golden/rebaseline-guard';

/** A minimal cell file: one file-backed layer, one inline layer, plus the provenance prose. */
function cell(opts: { sha?: string; digest?: string; note?: string }): string {
  return JSON.stringify(
    {
      schema: 1,
      id: 'mcmc/x',
      question: { argv: ['mcmc'], exec_mode: 'Audit' },
      artifacts: [
        { layer: 'out.sto', file: 'cells/mcmc/x.out.sto', sha256: opts.sha ?? 'aaaa', certified_by: 'ts-cli' },
        { layer: 'trajectory-digest', value: opts.digest ?? 'd0d0', certified_by: 'native-self' },
      ],
      minted: { oracle: 'ts-cli', gate_at_mint: opts.note ?? 'suite.test.ts :: a test' },
      history: [],
    },
    null,
    1,
  );
}
const m = (xs: Record<string, string | undefined>) => new Map(Object.entries(xs));

describe('W1-7 re-baseline guard: the frozen-answer signal', () => {
  test('★ the acceptance condition: a synthetic 10-cell regen FIRES', () => {
    const before: Record<string, string | undefined> = {};
    const after: Record<string, string | undefined> = {};
    for (let i = 0; i < 10; i++) {
      before[`rust/tests/golden/cells/mcmc/c${i}.json`] = cell({ sha: `old${i}` });
      after[`rust/tests/golden/cells/mcmc/c${i}.json`] = cell({ sha: `new${i}` });
    }
    const c = classifyCellChanges(m(before), m(after));
    expect(c.moved).toHaveLength(10);
    const v = guardVerdict(c, ['feat: make the tier green again']);
    expect(v.ok).toBe(false);
    expect(v.report).toContain('10 frozen answers moved');
    expect(v.report).toContain('GOLDEN-REBASELINE:');
    // ...and the SAME regen passes once a commit in the range says so, with its reason echoed back.
    const authorised = guardVerdict(c, ['fix(kernel): expm1 form\n\nGOLDEN-REBASELINE: the TKF91 log-gamma accuracy fix moves logHR by ~5e-14 on every chain cell']);
    expect(authorised.ok).toBe(true);
    expect(authorised.report).toContain('AUTHORISED');
    expect(authorised.report).toContain('log-gamma accuracy fix');
  });

  test('a provenance-only edit does NOT fire — every frozen sha is identical', () => {
    const p = 'rust/tests/golden/cells/mcmc/x.json';
    const c = classifyCellChanges(
      m({ [p]: cell({ note: 'suite.test.ts :: the old name' }) }),
      m({ [p]: cell({ note: 'suite.test.ts :: the NEW name, plus a long explanation' }) }),
    );
    expect(c.moved).toHaveLength(0);
    expect(c.provenanceOnly).toEqual([p]);
    const v = guardVerdict(c, ['docs: re-point a gate name']);
    expect(v.ok).toBe(true);
    // Still reported: the point is that nothing about a cell changes silently.
    expect(v.report).toContain('provenance-only');
  });

  test('a first MINT is an addition, not a moved answer', () => {
    const p = 'rust/tests/golden/cells/cli/new-cell.json';
    const c = classifyCellChanges(m({ [p]: undefined }), m({ [p]: cell({}) }));
    expect(c.moved).toHaveLength(0);
    expect(c.added).toEqual([p]);
    expect(guardVerdict(c, ['feat: freeze a new cell']).ok).toBe(true);
  });

  test('ONE moved answer passes the ceiling but is reported layer by layer', () => {
    const p = 'rust/tests/golden/cells/mcmc/x.json';
    const c = classifyCellChanges(m({ [p]: cell({ sha: 'aaaa', digest: 'd0d0' }) }), m({ [p]: cell({ sha: 'bbbb', digest: 'd1d1' }) }));
    expect(c.moved).toHaveLength(1);
    expect(c.moved[0].layers.map(l => l.layer).sort()).toEqual(['out.sto', 'trajectory-digest']);
    const v = guardVerdict(c, ['fix: a measured accuracy repair']);
    expect(v.ok).toBe(true);
    expect(v.report).toContain('out.sto: sha256:aaaa -> sha256:bbbb');
    expect(v.report).toContain('trajectory-digest: value:d0d0 -> value:d1d1');
  });

  test('the ceiling is the DECLARED constant, and the boundary is inclusive', () => {
    const mk = (n: number) => {
      const b: Record<string, string | undefined> = {};
      const a: Record<string, string | undefined> = {};
      for (let i = 0; i < n; i++) {
        b[`rust/tests/golden/cells/mcmc/c${i}.json`] = cell({ sha: `o${i}` });
        a[`rust/tests/golden/cells/mcmc/c${i}.json`] = cell({ sha: `n${i}` });
      }
      return classifyCellChanges(m(b), m(a));
    };
    expect(guardVerdict(mk(MAX_SILENT_MOVED_CELLS), ['x']).ok).toBe(true);
    expect(guardVerdict(mk(MAX_SILENT_MOVED_CELLS + 1), ['x']).ok).toBe(false);
  });

  test('an UNPARSEABLE cell fails rather than being skipped (T-17)', () => {
    const p = 'rust/tests/golden/cells/mcmc/x.json';
    const c = classifyCellChanges(m({ [p]: cell({}) }), m({ [p]: '{ not json' }));
    expect(c.unparseable).toEqual([p]);
    expect(c.moved).toHaveLength(0);
    const v = guardVerdict(c, ['GOLDEN-REBASELINE: even this does not excuse it']);
    expect(v.ok).toBe(false);
    expect(v.report).toContain('does not parse as JSON');
  });

  test('a REMOVED cell is reported here and left to cargo check_index_sync', () => {
    const p = 'rust/tests/golden/cells/mcmc/x.json';
    const c = classifyCellChanges(m({ [p]: cell({}) }), m({ [p]: undefined }));
    expect(c.removed).toEqual([p]);
    expect(guardVerdict(c, ['chore: drop a cell']).report).toContain('check_index_sync');
  });

  test('frozenIdentities covers BOTH artifact shapes, and an absent layer is not silently equal', () => {
    const ids = frozenIdentities(cell({ sha: 'abc', digest: 'xyz' }));
    expect(ids.get('out.sto')).toBe('sha256:abc');
    expect(ids.get('trajectory-digest')).toBe('value:xyz');
    // Dropping a layer is a moved answer, not a no-op: the comparison must see `(absent)`.
    const dropped = JSON.parse(cell({}));
    dropped.artifacts = [dropped.artifacts[0]];
    const c = classifyCellChanges(
      m({ 'rust/tests/golden/cells/mcmc/x.json': cell({}) }),
      m({ 'rust/tests/golden/cells/mcmc/x.json': JSON.stringify(dropped) }),
    );
    expect(c.moved).toHaveLength(1);
    expect(c.moved[0].layers[0]).toEqual({ layer: 'trajectory-digest', from: 'value:d0d0', to: '(absent)' });
  });
});

describe('W1-7 re-baseline guard: the commit trailer', () => {
  test('accepts the trailer anywhere in a message body, with its reason', () => {
    expect(rebaselineReason(['subject\n\nbody\n\nGOLDEN-REBASELINE: because X\n'])).toBe('because X');
    expect(rebaselineReason(['a', 'b', 'GOLDEN-REBASELINE: second commit'])).toBe('second commit');
  });
  test('REJECTS a bare trailer with no reason — an attestation with no content is not one', () => {
    expect(rebaselineReason(['GOLDEN-REBASELINE:'])).toBeUndefined();
    expect(rebaselineReason(['GOLDEN-REBASELINE:    '])).toBeUndefined();
  });
  test('REJECTS a mention in prose: the trailer must start its own line', () => {
    expect(rebaselineReason(['we should add a GOLDEN-REBASELINE: line one day'])).toBeUndefined();
    expect(REBASELINE_TRAILER.test('  GOLDEN-REBASELINE: indented')).toBe(false);
  });
});
