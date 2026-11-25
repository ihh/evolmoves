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

/** A `kernel`-family cell: a DIFFERENT schema with no `artifacts` array at all. */
function kernelCell(opts: { hex?: string[]; known?: unknown; note?: string }): string {
  return JSON.stringify(
    {
      schema: 2,
      id: 'kernel/expm-x',
      question: { probe: 'reversible-expm', params: { t: 0.3 }, question_digest: 'qd' },
      oracle: {
        method: "mpmath.expm(method='taylor')",
        dps: 60,
        values_dec: ['1.0', '0.0'],
        values_hex: opts.hex ?? ['3ff0000000000000', '0000000000000000'],
      },
      derivation: { tool: 'python3 …/kernel_oracles.py', generator_sha256: 'abcd', note: opts.note ?? '' },
      known_defect: opts.known ?? null,
      minted: { date: '2026-11-24', oracle: 'high-precision' },
    },
    null,
    1,
  );
}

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

  test('★ the ceiling is PINNED AT ITS VALUE, so raising it cannot be a one-character edit', () => {
    // ⛔ MEASURED by an adversarial review: the constant could be swept 2 -> 9 with the whole suite
    //    green, because the only test that read it did so SYMBOLICALLY on both sides.  And the guard
    //    judges a PR using the PR's OWN constant, so a one-character edit was the entire difference
    //    between a blocked merge and a green one, leaving no trace in a green log.  Pinning the value
    //    does not remove the self-judging property (no in-repo check can) — it makes the raise
    //    VISIBLE, as a deliberate edit to a test that says why the number is what it is.
    expect(MAX_SILENT_MOVED_CELLS).toBe(2);
  });

  test('the ceiling boundary is inclusive', () => {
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

  test('a REMOVED cell is reported here and left to the cargo family floors', () => {
    // ⚠ The backstop named here was WRONG until a reviewer measured it: `check_index_sync` refuses an
    //    ORPHANED artifact, but a clean deletion that also drops the INDEX entry is index-synced.
    //    What refuses that is the per-family floors, which have zero slack in `cli` and `kernel`.
    const p = 'mcmc/x';
    const c = classifyCellChanges(m({ [p]: cell({}) }), m({ [p]: undefined }));
    expect(c.removed).toEqual([p]);
    expect(guardVerdict(c, ['chore: drop a cell']).report).toContain('family floors');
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

describe('W1-7 re-baseline guard: the KERNEL schema (24 of 38 cells)', () => {
  const P = 'kernel/expm-x';

  test('★ a kernel cell is NOT structurally invisible — its frozen bits are the identity', () => {
    // ⛔ The first version read `artifacts` only, so every kernel cell returned an EMPTY map and was
    //    filed as "provenance-only edits (every frozen sha identical)" — a label that is not merely
    //    wrong but unmeaning, since a kernel cell contains no sha256 at all (Pattern 8).  63% of the
    //    tier.  An adversarial review measured it; so did the author, mid-re-mint.
    const ids = frozenIdentities(kernelCell({}));
    expect(ids.size).toBeGreaterThan(0);
    expect(ids.get('oracle:values_hex')).toContain('3ff0000000000000');
  });

  test('a re-minted kernel cell (new bits, same question) is a MOVED ANSWER', () => {
    const c = classifyCellChanges(
      m({ [P]: kernelCell({ hex: ['3ff0000000000000', '0000000000000000'] }) }),
      m({ [P]: kernelCell({ hex: ['3ff0000000000001', '0000000000000000'] }) }),
    );
    expect(c.moved).toHaveLength(1);
    expect(c.moved[0].layers[0].layer).toBe('oracle:values_hex');
    // ...and the report ABBREVIATES a long bit-string instead of dumping it.
    const r = guardVerdict(c, ['re-mint']).report;
    expect(r).toContain('oracle:values_hex');
    expect(r.split('\n').every(l => l.length < 200)).toBe(true);
  });

  test('★ WIDENING a known_defect is a re-baseline too, and nothing else can see it', () => {
    // A kernel cell cannot be `golden regen`-ed (the mode is refused for the family), so the only two
    // ways to make a failing one green are to re-mint against a new oracle — caught above — or to
    // EXCUSE more entries.  `kernel_question_digest` hashes probe‖params‖method‖dps‖bound and
    // `derivation.generator_sha256` hashes the python script, so neither sees this.
    const c = classifyCellChanges(
      m({ [P]: kernelCell({ known: null }) }),
      m({ [P]: kernelCell({ known: { id: '#191', labels: ['P[15][36]'] } }) }),
    );
    expect(c.moved).toHaveLength(1);
    expect(c.moved[0].layers[0].layer).toBe('oracle:known_defect');
  });

  test('★ REMOVING a known_defect is strictly stronger and is NOT reported as a move', () => {
    // ⛔ Deliberately asymmetric, and measured: without this the γ batch (`42468cda`) reports SEVEN
    //    moved cells rather than four — the three extra being declarations it legitimately RESOLVED
    //    (#193/#194).  Dropping an excuse cannot bless anything: if the defect persists the cell
    //    fails ENGINE INACCURATE on the next verify, and if it is fixed the cell is simply stricter.
    const c = classifyCellChanges(
      m({ [P]: kernelCell({ known: { id: '#193', labels: ['x'] } }) }),
      m({ [P]: kernelCell({ known: null }) }),
    );
    expect(c.moved).toHaveLength(0);
    expect(c.provenanceOnly).toEqual([P]);
    // ...and the converse is NOT exempt, because it excuses entries that were being asserted.
    const widened = classifyCellChanges(
      m({ [P]: kernelCell({ known: null }) }),
      m({ [P]: kernelCell({ known: { id: '#193', labels: ['x'] } }) }),
    );
    expect(widened.moved).toHaveLength(1);
  });

  test('a kernel cell whose PROSE changed is provenance-only, not a moved answer', () => {
    const c = classifyCellChanges(
      m({ [P]: kernelCell({ note: 'the old wording' }) }),
      m({ [P]: kernelCell({ note: 'a much longer and better wording' }) }),
    );
    expect(c.moved).toHaveLength(0);
    expect(c.provenanceOnly).toEqual([P]);
  });
});

describe('W1-7 re-baseline guard: a RENAME cannot launder a re-baseline', () => {
  // ⛔ THE MEASURED HOLE.  Keying on the repo PATH made a `git mv` erase a re-baseline: the new path
  //    was `added` (ceiling-exempt), the old `removed` (also exempt) — and `git diff --name-only`
  //    emits only the DESTINATION of a detected rename, so the old path never entered the comparison
  //    at all.  Two reviewers measured the same A/B on the γ batch: `42468cda^..42468cda` exits 1
  //    naming 4 moved cells; the same four `git mv`-ed exit 0 with "no frozen answer moved".
  //    The keys here are CELL IDS, so a path is not part of the comparison at all.
  test('the same id with moved bytes is a moved answer, whatever its file is called', () => {
    const c = classifyCellChanges(
      m({ 'mcmc/base-dna': cell({ sha: 'old' }) }),
      m({ 'mcmc/base-dna': cell({ sha: 'new' }) }),
    );
    expect(c.moved).toHaveLength(1);
  });

  test('the same id with the same bytes is UNCHANGED — a pure rename is correctly a non-event', () => {
    const text = cell({ sha: 'same' });
    const c = classifyCellChanges(m({ 'mcmc/base-dna': text }), m({ 'mcmc/base-dna': text }));
    expect(c.moved).toHaveLength(0);
    expect(c.provenanceOnly).toHaveLength(0);
    expect(c.unchanged).toBe(1);
  });

  test('the UNCHANGED count is reported, because the range enumerates EVERY declared cell', () => {
    // The guard no longer trusts `git diff --name-only` (it hides a rename's source), so it walks
    // both INDEX revisions — which means most cells in any real range are untouched.  Counting them
    // keeps the three buckets that matter readable while still proving the walk happened.
    const same = cell({ sha: 'x' });
    const c = classifyCellChanges(
      m({ 'mcmc/a': same, 'mcmc/b': same, 'mcmc/c': cell({ sha: 'o' }) }),
      m({ 'mcmc/a': same, 'mcmc/b': same, 'mcmc/c': cell({ sha: 'n' }) }),
    );
    expect(c.unchanged).toBe(2);
    expect(c.moved).toHaveLength(1);
    expect(guardVerdict(c, ['x']).report).toContain('2 cell(s) byte-identical');
  });

  test('a genuinely NEW id is an addition; a genuinely DROPPED id is a removal', () => {
    const c = classifyCellChanges(
      m({ 'mcmc/old-cell': cell({}) }),
      m({ 'mcmc/new-cell': cell({}) }),
    );
    expect(c.added).toEqual(['mcmc/new-cell']);
    expect(c.removed).toEqual(['mcmc/old-cell']);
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
