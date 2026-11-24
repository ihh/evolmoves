/**
 * THE TEST-TIER PARTITION, as an assertion instead of as prose.
 *
 * ## Why this exists
 * The repo runs its jest estate as THREE separately-invoked tiers, because two of them cannot run under
 * full parallelism: `engine-logsub-parity` is one 21,781-line file (~93 min) and the 73 `native-cli-*`
 * suites each spawn BOTH the native binary and `npx tsx ts/cli/evolmoves.ts` (~37 min, `--runInBand`;
 * `native-cli-tkfdp` passes in-band and TIMES OUT in parallel).
 *
 * For a long time that split lived only in prose — a command line readers retyped — and ⛔ passing
 * `--testPathIgnorePatterns` on the CLI **REPLACES** the config's array rather than extending it, so the
 * retyped recipe had to restate all twelve base patterns. A restated list is a hand-maintained list, the
 * drift class this repo has paid for repeatedly; the easily-missed entry is `ledger-dynamodb-store`,
 * whose omission silently breaks the tier's zero-skip property.
 *
 * `jest.config.tier1.mjs` fixes the mechanism by SPREADING the base array, and `package.json` exposes
 * all three tiers as commands (`test:tier1`, `test:native-cli`, `test:backstop`) so CI and a human run
 * the identical recipe. This file asserts the property that makes that safe:
 *
 *   **the three tiers EXACTLY PARTITION the base config's suite set — no overlap, no gap.**
 *
 * ★ An overlap would silently pull a 93-minute file into the fast tier (the failure that made CI
 * un-passable in the first place). A GAP would silently drop suites from every tier at once, which is
 * strictly worse: it looks like a faster green run. Neither is visible by reading the configs.
 *
 * ⚠ Asserted over the SETS, never over counts. A count in a test is a number someone has to update; the
 * set equality is self-maintaining, so adding a suite — or adding a pattern to `jest.config.mjs` —
 * needs no edit here.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');

/** The suite files one jest invocation would collect, as a sorted set. */
function listTests(args: string[]): string[] {
  const r = spawnSync('npx', ['jest', '--listTests', ...args], {
    cwd: REPO,
    encoding: 'utf-8',
    timeout: 300000,
    maxBuffer: 1 << 26,
  });
  if (r.status !== 0) {
    throw new Error(`jest --listTests ${args.join(' ')} exited ${r.status}\n${r.stderr ?? ''}`);
  }
  return (r.stdout ?? '')
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l.endsWith('.test.ts'))
    .sort();
}

describe('the three jest tiers partition the estate', () => {
  // One collection pass per tier; `--listTests` does not RUN anything, so this is seconds, not minutes.
  const all = listTests(['-c', 'jest.config.mjs']);
  const tier1 = listTests(['-c', 'jest.config.tier1.mjs']);
  const nativeCli = listTests(['-c', 'jest.config.mjs', '--testPathPattern=native-cli-']);
  const backstop = listTests(['-c', 'jest.config.mjs', '--testPathPattern=engine-logsub-parity']);

  test('each tier is non-empty — a tier that collects nothing is a green run that asserts nothing', () => {
    expect(all.length).toBeGreaterThan(400);
    expect(tier1.length).toBeGreaterThan(300);
    expect(nativeCli.length).toBeGreaterThan(50);
    expect(backstop.length).toBe(1); // the backstop IS one file; if that changes, the tier needs re-sizing
  });

  test('NO OVERLAP: the fast tier excludes both heavy tiers entirely', () => {
    const heavy = new Set([...nativeCli, ...backstop]);
    const leaked = tier1.filter((f) => heavy.has(f));
    expect(leaked).toEqual([]);
  });

  test('NO GAP: the union of the three tiers IS the base config set', () => {
    // A gap is the worse failure of the two: it looks like a faster green run.
    const union = [...new Set([...tier1, ...nativeCli, ...backstop])].sort();
    const missing = all.filter((f) => !union.includes(f));
    const extra = union.filter((f) => !all.includes(f));
    expect(missing).toEqual([]);
    expect(extra).toEqual([]);
    expect(union).toEqual(all);
  });

  test('the fast tier DERIVES its ignore patterns from the base config rather than RESTATING them', () => {
    // ★ The MECHANISM, not just the outcome — and a SOURCE-TEXT check is the stronger statement of the
    // two, because it forbids restating rather than merely requiring that today's restatement happens
    // to agree.  A derived list cannot drift; an agreeing copy can, and silently (the drift class every
    // active bug in the Batch-C audit belonged to).
    //
    // ⚠ Read as text rather than imported: jest's transform covers `.ts`/`.js`, not `.mjs`, so
    // `await import('../../jest.config.mjs')` fails with `Unexpected token 'export'`.  Measured, not
    // assumed — the first version of this test did exactly that.
    const read = (f: string) => fs.readFileSync(path.join(REPO, f), 'utf-8');
    const base = read('jest.config.mjs');
    const derived = read('jest.config.tier1.mjs');

    // (a) it SPREADS the base array.
    expect(derived).toContain("import base from './jest.config.mjs'");
    expect(derived).toMatch(/testPathIgnorePatterns:\s*\[\s*\.\.\.base\.testPathIgnorePatterns/);

    // (b) it appends EXACTLY the two heavy tiers, by name.
    const appended = /\.\.\.base\.testPathIgnorePatterns\s*,([^\]]*)\]/.exec(derived);
    expect(appended).not.toBeNull();
    const names = (appended as RegExpExecArray)[1]
      .split(',')
      .map((s) => s.trim().replace(/^['"]|['"]$/g, ''))
      .filter(Boolean)
      .sort();
    expect(names).toEqual(['engine-logsub-parity', 'native-cli-']);

    // (c) ⛔ and it RESTATES none of the base patterns.  This is the half that stops the fix decaying
    //     back into a copy: a future edit that pastes the twelve patterns in here would still satisfy
    //     (a) and (b) while re-creating the drift hazard.
    const basePatterns = [...base.matchAll(/'((?:\\.|[^'\\])*)'/g)]
      .map((m) => m[1])
      .filter((p) => p.includes('/') || p.startsWith('_'));
    const restated = basePatterns.filter((p) => derived.includes(`'${p}'`));
    expect(restated).toEqual([]);
  });
});
