/**
 * ★ **W12-0's census — the unit census must not be able to go stale silently.**
 *
 * `ts/unit-census.ts` classifies and routes every pure-TS unit suite.  **D13 is checked against it**, and
 * W12 is the largest single item in the programme — so a census that has drifted from the filesystem is
 * worse than no census: it reads as coverage for the biggest population in the plan.
 *
 * ⛔ Drift is asserted in BOTH directions (T-6, the same discipline as
 * `stat-successor-register.test.ts`):
 *   * a **MISSING** row — a candidate suite exists with no entry.  That is how a new unit suite gets
 *     written and silently never ported.
 *   * a **STALE** row — an entry naming a file that no longer exists.  That is how a census keeps
 *     claiming credit for work whose subject is gone.
 *
 * ★ **The POPULATION PREDICATE is the load-bearing part, and it lives here rather than in the data.**  The
 * census covers exactly the suites that are *not* `_stat_`/`_ultrastat_` (W5's population),
 * `native-cli-*` (W3's), `engine-logsub-*` (the backstop), `_diag_*` (probes), or the TS-CLI e2e set
 * (`cli-*` + `cli.test.ts`, which W10-2 deletes as a unit).  If that predicate drifts from the plan's
 * §1.2 split, every count derived from this file becomes unmoored — so it is written once, here, and the
 * set comparisons below are what hold the data to it.
 */
import { describe, test, expect } from '@jest/globals';
import * as fs from 'fs';
import { D13_DROPS, STATED_COUNTS, UNIT_CENSUS, type UnitCensusRow } from '../unit-census';

const HERE = __dirname;

/**
 * The census's population predicate — the complement of the other workstreams' populations.
 *
 * ⚠ Each exclusion names the workstream that owns it, so a reader can tell an omission from a
 * delegation.  An un-annotated exclusion is how a suite falls between two registers.
 */
function isCensusCandidate(f: string): boolean {
  if (!/\.test\.ts$/.test(f)) return false;
  if (/^_(ultra)?stat_/.test(f)) return false; // W5 — see stat-successor-register.ts
  if (/^native-cli-/.test(f)) return false; // W3 (freeze) / §4.2 (rehome)
  if (/^engine-logsub/.test(f)) return false; // the ~93-min backstop, its own tier
  if (/^_diag_/.test(f)) return false; // live diagnostic probes, W2's second population
  if (/^cli-/.test(f) || f === 'cli.test.ts') return false; // TS-CLI e2e, deleted as a unit by W10-2
  return true;
}

function candidatesOnDisk(): string[] {
  return fs.readdirSync(HERE).filter(isCensusCandidate).sort();
}

describe('the W12-0 unit census cannot drift from the filesystem', () => {
  const disk = candidatesOnDisk();
  const registered = UNIT_CENSUS.map(r => r.suite).sort();

  test('every candidate suite has a row, and every row names a candidate on disk', () => {
    // Non-vacuity floor FIRST: if the predicate ever excluded everything, the set comparisons below
    // would pass trivially with two empty lists.  334 is the measured population; it may move, never
    // silently empty.
    expect(disk.length).toBeGreaterThanOrEqual(300);

    const missing = disk.filter(s => !registered.includes(s));
    const stale = registered.filter(s => !disk.includes(s));
    if (missing.length) {
      throw new Error(
        `MISSING from ts/unit-census.ts (${missing.length}):\n  ${missing.join('\n  ')}\n` +
          `A unit suite with no row is one nobody can notice was never ported. Add a row naming its ` +
          `POPULATION (the field D13 counts), its subject, its assertion kinds, and its Rust destination.`,
      );
    }
    if (stale.length) {
      throw new Error(
        `STALE rows in ts/unit-census.ts (${stale.length}) — these files do not exist:\n  ` +
          `${stale.join('\n  ')}\nEither the suite was renamed (re-point the row) or deleted (remove it).`,
      );
    }
    expect(registered).toEqual(disk);
  });

  test('no duplicate rows, and every field is substantive', () => {
    const seen = new Set<string>();
    for (const r of UNIT_CENSUS) {
      if (seen.has(r.suite)) throw new Error(`duplicate row for ${r.suite}`);
      seen.add(r.suite);
    }
    const thin = (s: string) => s.trim().length < 12 || /^(tbd|todo|\?+|n\/a|unknown)$/i.test(s.trim());
    for (const r of UNIT_CENSUS) {
      for (const [field, value] of [
        ['subject', r.subject],
        ['destination', r.destination],
      ] as Array<[string, string]>) {
        if (thin(value)) {
          throw new Error(
            `${r.suite}: '${field}' is a placeholder (${JSON.stringify(value)}). The census's value is ` +
              `that each row was MEASURED by reading the suite; a placeholder is the one thing that makes ` +
              `it worse than absent.`,
          );
        }
      }
      // ⛔ `assertKinds` is a LIST because the routing depends on the MIX — an empty one means the row
      //    was never actually read.
      expect(r.assertKinds.length).toBeGreaterThan(0);
      expect(r.blockers.trim().length).toBeGreaterThan(0);
    }
  });

  /**
   * ★★ **D13's own acceptance condition, mechanised: no row in the kernel/plugin population may be
   * DROPPED except the nine already accounted for.**
   *
   * ⛔ D-B leaves no "drop it" option for this population, and D11 permits a `DROPPED-BECAUSE` only
   * where the premise is demonstrably gone — with ONE standing exception (the cap>2 dynfield family).
   * Seven of the nine ARE that single exception; the other two are a closure-term plugin the
   * no-closures hard rule forbids in Rust, and dead TypeScript with no production call sites.
   *
   * ★ Asserted in BOTH directions.  A TENTH drop must be a deliberate, visible edit here — that is the
   * whole mechanism, because a tenth added quietly to the data file is how "all of them" erodes one
   * reasonable-looking row at a time.  And a drop that is REMOVED (someone ports it after all) must
   * shrink the list, or the register keeps excusing work that has since been done.
   */
  test('the only DROPPED rows in the D13 population are the nine declared ones', () => {
    const dropped = UNIT_CENSUS.filter(
      r => r.population === 'kernel-plugin-unit' && /^DROPPED/i.test(r.destination.trim()),
    )
      .map(r => r.suite)
      .sort();
    const declared = [...D13_DROPS].sort();
    const undeclared = dropped.filter(s => !declared.includes(s));
    const noLongerDropped = declared.filter(s => !dropped.includes(s));
    if (undeclared.length) {
      throw new Error(
        `UNDECLARED drop(s) inside the D13 population:\n  ${undeclared.join('\n  ')}\n` +
          `D-B gives this population no "drop it" option, and D11 allows a DROPPED-BECAUSE only where ` +
          `the premise is demonstrably gone, with ONE standing exception (dynfield). A new drop needs an ` +
          `owner exception and an entry in D13_DROPS — not a row edit.`,
      );
    }
    if (noLongerDropped.length) {
      throw new Error(
        `D13_DROPS is STALE — these are no longer dropped, so remove them from the list:\n  ` +
          `${noLongerDropped.join('\n  ')}`,
      );
    }
    expect(dropped).toEqual(declared);
    // Non-vacuity: the detector must find the known nine, or a regex typo would make both comparisons
    // pass with two empty lists.
    expect(dropped.length).toBe(9);
  });

  /**
   * ★★ **Every headline count in the module docs, re-derived from the rows.**
   *
   * ⛔ The counts are hand-written literals in `STATED_COUNTS` precisely so that a change is visible in
   * the diff; this is what holds them to the data.  Without it the docs are Pattern 8 — a claim a reader
   * cannot check sitting in the one place they would trust — and the very first edit to this file proved
   * the exposure is real, not theoretical: adding the census's own self-row moved `tooling-or-io`
   * 88 → 89 and the candidate total 334 → 335, and both figures had already been written into three
   * documents.
   *
   * ⚠ Asserted as EXACT equality, unlike the shape test below.  The two are different obligations: the
   * shape test tolerates rows being corrected as ports land, whereas a stated count is a claim about the
   * data AS IT IS — if it moves, the sentence quoting it is simply false, and the fix is to edit the
   * literal, which is the record that the population moved.
   */
  test('the stated counts are the derived counts, exactly', () => {
    expect(UNIT_CENSUS.length).toBe(STATED_COUNTS.rows);

    const byPop = new Map<string, number>();
    for (const r of UNIT_CENSUS) byPop.set(r.population, (byPop.get(r.population) ?? 0) + 1);
    // Both directions: a population that STOPPED occurring must not silently vanish from the table.
    expect([...byPop.keys()].sort()).toEqual(Object.keys(STATED_COUNTS.byPopulation).sort());
    for (const [pop, n] of Object.entries(STATED_COUNTS.byPopulation)) {
      expect({ pop, n: byPop.get(pop) ?? 0 }).toEqual({ pop, n });
    }

    const kp = UNIT_CENSUS.filter(r => r.population === 'kernel-plugin-unit');
    const byRc = new Map<string, number>();
    for (const r of kp) byRc.set(r.rustCounterpart, (byRc.get(r.rustCounterpart) ?? 0) + 1);
    for (const [rc, n] of Object.entries(STATED_COUNTS.d13ByRustCounterpart)) {
      expect({ rc, n: byRc.get(rc) ?? 0 }).toEqual({ rc, n });
    }
    // ⛔ `n/a-not-kernel` inside the D13 population would be a contradiction in terms: it is the value
    //    that MEANS "not this population", so a row carrying both is mis-filed one way or the other.
    expect(byRc.get('n/a-not-kernel') ?? 0).toBe(0);

    expect(kp.filter(r => /^nothing\b/i.test(r.blockers.trim())).length).toBe(
      STATED_COUNTS.d13PortableToday,
    );
    expect(D13_DROPS.length).toBe(STATED_COUNTS.d13Drops);
  });

  /**
   * The headline numbers the module docs assert, re-derived from the rows so the prose cannot drift
   * from the data it summarises.
   *
   * ⚠ Pinned as INEQUALITIES, not equalities: rows are expected to be corrected as ports land (that is
   * the burn-down working), and an exact pin would turn every legitimate correction red.  What must not
   * change silently is the SHAPE — the D13 population ceasing to be the majority, or the
   * portable-today set emptying, or the estate ceasing to be invariant-dominated.
   */
  test('the derived shape matches what the docs claim', () => {
    const kp = UNIT_CENSUS.filter((r: UnitCensusRow) => r.population === 'kernel-plugin-unit');
    // Measured 2026-11-25: 220 of 334, against the plan's stated 299.
    expect(kp.length).toBeGreaterThanOrEqual(180);
    expect(kp.length).toBeLessThan(UNIT_CENSUS.length);
    // The estate is dominated by invariants + reduction identities — the plan's reason a FREEZE cannot
    // replace W12.  Measured: invariant 268, reduction-identity 126, golden-byte-pin only 28.
    const kinds = new Map<string, number>();
    for (const r of UNIT_CENSUS) for (const k of r.assertKinds) kinds.set(k, (kinds.get(k) ?? 0) + 1);
    expect(kinds.get('invariant') ?? 0).toBeGreaterThan(kinds.get('golden-byte-pin') ?? 0);
    expect(kinds.get('reduction-identity') ?? 0).toBeGreaterThan(kinds.get('golden-byte-pin') ?? 0);
    // A burn-down needs somewhere to start.  Measured: 142 of the 220 are portable today.
    const free = kp.filter(r => /^nothing\b/i.test(r.blockers.trim())).length;
    expect(free).toBeGreaterThanOrEqual(50);
    // Every enum-valued field must be in range — a typo'd value silently falls out of every count a
    // reader makes from this file.
    for (const r of UNIT_CENSUS) {
      expect([
        'kernel-plugin-unit',
        'wasm-parity',
        'differential-native-vs-ts',
        'tooling-or-io',
        'web-or-app',
        'golden-or-fixture',
        'other',
      ]).toContain(r.population);
      expect(['exists', 'partial', 'absent', 'n/a-not-kernel']).toContain(r.rustCounterpart);
      expect(['XS', 'S', 'M', 'L', 'XL']).toContain(r.size);
    }
  });
});
