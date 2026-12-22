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
import * as path from 'path';
import {
  D13_DROPS,
  STATED_COUNTS,
  TRUNCATED_PROSE_UNRECOVERABLE,
  UNIT_CENSUS,
  type UnitCensusRow,
} from '../unit-census';
import {
  auditCitedPaths,
  citedPathRegex,
  danglingCitationMessage,
} from './__test_helpers__/cited-paths';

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
  // ★ PORT-DEBT **D-6 candidate 1 CLOSED (2026-12-21)**: this read `HERE` alone, so the NINE live
  // tier-1 suites under `ts/wasm/__test__/` were in NEITHER register — excluded by the DIRECTORY the
  // walk happens to read, with no annotation.  ⛔ That is precisely the failure this census's own
  // design warns about (*"an UN-annotated exclusion is how a suite falls between two registers and is
  // never ported by either"*), committed by the census itself.
  const WASM = path.join(HERE, '..', 'wasm', '__test__');
  const extra = fs.existsSync(WASM) ? fs.readdirSync(WASM).filter(isCensusCandidate) : [];
  return [...fs.readdirSync(HERE).filter(isCensusCandidate), ...extra].sort();
}

/**
 * ★ **The shared provenance helper's own tests.**
 *
 * `auditCitedPaths` is what makes the path guard in BOTH endgame registers non-vacuous, so a bug in it
 * switches off two guards at once and silently — the exact failure mode the guards exist to prevent, one
 * level up.  It takes its filesystem probe as a parameter for this reason: the cases below need no fixture
 * files and no temp directory.
 *
 * ⚠ They live here, in the helper's first consumer, rather than in a `cited-paths.test.ts` of their own —
 * a new `*.test.ts` under `ts/__tests__/` is a census CANDIDATE and would need its own row, which is a
 * self-reference for a file that tests the census's own infrastructure.  One place, both registers served.
 */
describe('the shared cited-path audit', () => {
  const EXISTS = (p: string) => p === 'rust/src/real.rs' || p === 'ts/real.ts';

  test('it names the row and the field of every dangling citation, and counts the rest', () => {
    const rows = [
      { suite: 'a.test.ts', subject: 'rust/src/real.rs:12 ok', blockers: 'nothing' },
      { suite: 'b.test.ts', subject: 'rust/src/gone.rs:3 moved', blockers: 'needs ts/real.ts' },
      { suite: 'c.test.ts', subject: 'ts/real.ts and ts/vanished.ts', blockers: 'nothing' },
    ];
    const audit = auditCitedPaths(rows, 'suite', ['subject', 'blockers'], EXISTS);
    // 5 citations total: real.rs, gone.rs, real.ts(blockers), real.ts, vanished.ts
    expect(audit.cited).toBe(5);
    expect(audit.dangling).toEqual([
      { row: 'b.test.ts', field: 'subject', path: 'rust/src/gone.rs' },
      { row: 'c.test.ts', field: 'subject', path: 'ts/vanished.ts' },
    ]);
    // The message must name BOTH remedies — a reader who re-points a row that should have moved its
    // citation to the future-tense field turns a true row into a false one.
    const msg = danglingCitationMessage(audit, 'destination');
    expect(msg).toContain('b.test.ts [subject] → rust/src/gone.rs');
    expect(msg).toContain('RENAMED');
    expect(msg).toContain("'destination'");
  });

  test('it does not fire on text that is not a resolvable repo path', () => {
    // ⛔ The false-POSITIVE direction is the one that gets a guard switched off.  None of these is a
    //    checkable path: a bare filename, a bare identifier, a module path with no extension, a line
    //    reference with no root, or an unrecognised root.
    const rows = [
      {
        suite: 'x.test.ts',
        subject:
          'engine.rs, directed_topology, crate::engine::state, :506, node_modules/foo/bar.ts, ' +
          'rust/src/engine/state (no extension)',
        blockers: 'nothing',
      },
    ];
    const audit = auditCitedPaths(rows, 'suite', ['subject', 'blockers'], () => false);
    expect(audit).toEqual({ cited: 0, dangling: [] });
  });

  test('the regex is fresh per call, so repeated audits agree', () => {
    // The `g` flag makes a shared regex literal stateful.  `citedPathRegex()` returns a new one each call
    // precisely so a second audit cannot start from a leftover `lastIndex` — a bug that would present as
    // an intermittently-passing guard rather than as a failure.
    const rows = [{ suite: 'a.test.ts', subject: 'rust/src/gone.rs and ts/also-gone.ts', blockers: 'x' }];
    const first = auditCitedPaths(rows, 'suite', ['subject'], () => false);
    const second = auditCitedPaths(rows, 'suite', ['subject'], () => false);
    expect(second).toEqual(first);
    expect(first.dangling.map(d => d.path)).toEqual(['rust/src/gone.rs', 'ts/also-gone.ts']);
    expect(citedPathRegex().lastIndex).toBe(0);
  });
});

describe('the W12-0 unit census cannot drift from the filesystem', () => {
  const disk = candidatesOnDisk();
  const registered = UNIT_CENSUS.map(r => r.suite).sort();

  test('every candidate suite has a row, and every row names a candidate on disk', () => {
    // Non-vacuity floor FIRST: if the predicate ever excluded everything, the set comparisons below
    // would pass trivially with two empty lists.  The floor is well below the measured population (see
    // STATED_COUNTS, which the test below pins exactly); it may move, never silently empty.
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
   * ★★ **No NEW truncated prose, and no stale entry in the unrecoverable list.**
   *
   * An emit step once severed 662 of this file's 1008 prose fields mid-sentence at a character cap, and
   * 765 fields across both registers were restored from the authoring agents' journals.  The 117 rows in
   * `TRUNCATED_PROSE_UNRECOVERABLE` are the residual whose source did not survive.
   *
   * ⛔ This is asserted in BOTH directions, and both matter:
   *   * a truncated field NOT in the list — the defect GROWING, which is what would happen the next time
   *     anyone generates rows through a character budget.  That is the one that must never pass.
   *   * a listed row whose prose is now complete — the debt OUTLIVING its repair, which is how a register
   *     keeps apologising for work somebody already did.
   *
   * ⚠ Detected on a trailing U+2026 rather than on length: the cap left exactly that marker, and a field
   * that legitimately ENDS in an ellipsis would be indistinguishable — which is itself a reason never to
   * write one.
   */
  test('prose truncation cannot grow, and the unrecoverable list cannot go stale', () => {
    const ELLIPSIS = '\u2026';
    const truncated = UNIT_CENSUS.filter(r =>
      ([r.subject, r.destination, r.blockers] as const).some(v => v.trimEnd().endsWith(ELLIPSIS)),
    )
      .map(r => r.suite)
      .sort();
    const declared = [...TRUNCATED_PROSE_UNRECOVERABLE].sort();
    const fresh = truncated.filter(s => !declared.includes(s));
    const repaired = declared.filter(s => !truncated.includes(s));
    if (fresh.length) {
      throw new Error(
        `${fresh.length} row(s) carry NEWLY truncated prose:\n  ${fresh.join('\n  ')}\n` +
          `A register's prose IS its payload — 'destination' is the routing instruction a porter follows. ` +
          `Do not emit rows through a character budget; write the field in full. If this came from a ` +
          `regeneration, the authoring agent's journal has the untruncated text (that is how 765 fields ` +
          `were recovered once already).`,
      );
    }
    if (repaired.length) {
      throw new Error(
        `TRUNCATED_PROSE_UNRECOVERABLE is STALE — these rows now read in full, so remove them:\n  ` +
          `${repaired.join('\n  ')}\nThe list is a DEBT, and a debt that outlives its repair makes the ` +
          `register apologise for work somebody already did.`,
      );
    }
    expect(truncated).toEqual(declared);
    expect(truncated.length).toBe(STATED_COUNTS.truncatedProseRows);
  });

  /**
   * ★★ **A path a row claims ALREADY EXISTS must exist — the provenance-lie guard.**
   *
   * A census row's value is that it was written by READING the code, and the reader cannot check that by
   * reading.  So a row naming `rust/src/engine/tests.rs:506 hd_root_marginal_matches_closed_form` is making
   * exactly the kind of claim the golden tier learned to guard mechanically
   * (`every_test_a_cell_names_in_its_provenance_actually_exists`): plausible, load-bearing, and silently
   * false the moment someone renames the file.
   *
   * ★ **`destination` is EXEMPT BY DESIGN** — it is a FUTURE-TENSE field, and W12's entire output is new
   * Rust test homes, so a destination naming a file that does not exist yet is the NORMAL case.  The
   * present/future asymmetry, the measurements behind it, and the weaker "must be marked NEW" form that was
   * tried and rejected all live in `__test_helpers__/cited-paths.ts`, which both endgame registers share.
   */
  test('a path a row claims already exists does exist', () => {
    const audit = auditCitedPaths(UNIT_CENSUS, 'suite', ['subject', 'blockers'], fs.existsSync);
    if (audit.dangling.length) throw new Error(danglingCitationMessage(audit, 'destination'));
    // Non-vacuity: a regex that stopped matching would leave `dangling` empty forever.  The floor sits far
    // below the measured citation count, so it is a floor and not a restatement of today's number.
    expect(audit.cited).toBeGreaterThanOrEqual(400);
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
      STATED_COUNTS.d13UnblockedRows,
    );
    // ★ The number that schedules work, kept SEPARATE from the one above: unported, not a declared
    //   drop, and unblocked.  The two differed by 142 at the moment the distinction was drawn, which
    //   is why the old single field was renamed rather than reused.
    expect(
      kp.filter(
        (r) => r.ported === 'no' && !D13_DROPS.includes(r.suite) && /^nothing\b/i.test(r.blockers.trim()),
      ).length,
    ).toBe(STATED_COUNTS.d13UnportedAndUnblocked);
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
    // ⚠ The EXACT counts live in STATED_COUNTS and are pinned by the test above; these are floors, so a
    //   row corrected as a port lands does not turn the suite red.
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

/**
 * ★★ **The W12 BURN-DOWN guard: a `ported` claim must RESOLVE.**
 *
 * ⛔ 31 D13 rows arrived asserting *"ALREADY PORTED"* / *"DISCHARGED"* / *"zero new test code"* in
 * their free-text `destination`. Those are claims in a provenance field — the thing a reader cannot
 * verify by reading — and this project treats an unchecked one as a defect in its own right. The
 * `ported` field replaces the prose with concrete cargo-test names, and these tests resolve every one
 * against the Rust source.
 *
 * ⇒ a row can only claim a port that actually exists, and a port that is later renamed or deleted
 * turns the census red instead of silently overstating progress.
 */
describe('the W12 burn-down cannot overstate itself', () => {
  const REPO = path.resolve(__dirname, '..', '..');

  /** `rust/path.rs::a,b,c` → `{ file, fns }`. */
  /**
   * `'<path>::<fn>[,<fn>…]'`, optionally several such groups separated by `';'`.
   *
   * ⚠ The multi-file form was added 2026-11-30 because it is the NORMAL shape, not an exception: a
   * single TypeScript suite routinely ports to two or three Rust files (`goldman-yang.test.ts` splits
   * across `models/codon.rs` and `kernels/block_gibbs.rs`; `codon-site-omega.test.ts` across
   * `site_classes.rs` and the `[[bin]]`'s `model.rs`). ★ The single-group parser did not silently
   * accept the longer form — it reported `has no \`fn <everything after the first comma>(\``, i.e. the
   * guard refused a claim it could not verify, which is the behaviour it exists for. Returns `null`
   * on any group lacking `::`, so a malformed entry still fails loudly rather than parsing to empty.
   */
  function parsePorted(p: string): { file: string; fns: string[] }[] | null {
    const groups: { file: string; fns: string[] }[] = [];
    for (const g of p.split(';').map((x) => x.trim()).filter(Boolean)) {
      const i = g.indexOf('::');
      if (i < 0) return null;
      groups.push({ file: g.slice(0, i), fns: g.slice(i + 2).split(',').map((x) => x.trim()).filter(Boolean) });
    }
    return groups.length > 0 ? groups : null;
  }

  test('every ported row names a Rust file that exists and fns that are IN it', () => {
    const problems: string[] = [];
    for (const r of UNIT_CENSUS) {
      if (r.ported === 'no') continue;
      const groups = parsePorted(r.ported);
      if (!groups) {
        problems.push(`${r.suite}: ported=${JSON.stringify(r.ported)} is not '<rust path>::<fn>[,<fn>][; …]'`);
        continue;
      }
      for (const parsed of groups) {
        const abs = path.join(REPO, parsed.file);
        if (!fs.existsSync(abs)) {
          problems.push(`${r.suite}: ported names ${parsed.file}, which does not exist`);
          continue;
        }
        if (parsed.fns.length === 0) {
          problems.push(`${r.suite}: ported names no test fn — "it is ported" must say WHERE`);
          continue;
        }
        const src = fs.readFileSync(abs, 'utf-8');
        for (const fn of parsed.fns) {
          // ⚠ Match a DEFINITION, not a mention: a name that only appears in a comment would otherwise
          //    satisfy the guard, which is the failure mode it exists to prevent.
          if (!new RegExp(`fn\\s+${fn.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\s*\\(`).test(src)) {
            problems.push(`${r.suite}: ${parsed.file} has no \`fn ${fn}(\``);
          }
        }
      }
    }
    expect(problems).toEqual([]);
  });

  test('the stated ported count is the derived one, exactly', () => {
    const ported = UNIT_CENSUS.filter((r) => r.ported !== 'no');
    expect(ported.length).toBe(STATED_COUNTS.ported);
    // ⛔ D13 is the population D-B's decision is ABOUT, so its burn-down is counted separately — a
    //    total that mixed in `tooling-or-io` progress would overstate the thing being tracked.
    const d13 = ported.filter((r) => r.population === 'kernel-plugin-unit');
    expect(d13.length).toBe(STATED_COUNTS.d13Ported);
  });

  test('a ported row is not ALSO marked DROPPED — those are contradictory dispositions', () => {
    const both = UNIT_CENSUS.filter((r) => r.ported !== 'no' && r.destination.startsWith('DROPPED'));
    expect(both.map((r) => r.suite)).toEqual([]);
  });
});
