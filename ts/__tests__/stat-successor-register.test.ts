/**
 * ★ **W5-6's census — the register must not be able to go stale silently.**
 *
 * `ts/stat-successor-register.ts` names a Rust successor for every one of the 114
 * `_stat_`/`_ultrastat_` suites.  Its whole value is that *"all of them are ported"* (owner decision
 * D-A) becomes a burn-down a reader can check, and **D12 is checked against it** — so a register that
 * has drifted from the filesystem is worse than no register at all: it reads as coverage.
 *
 * ⛔ This asserts the drift in BOTH directions, which is the T-6 discipline the repo applies to every
 * hand-maintained list:
 *   * a **MISSING** row — a `_stat_` suite exists with no entry.  That is how a new statistical gate
 *     gets written and silently never ported.
 *   * a **STALE** row — an entry names a file that no longer exists.  That is how a register keeps
 *     claiming credit for work whose subject was renamed or deleted.
 *
 * ★ And it asserts over SETS, not counts.  A count check passes when one suite is added and another
 * deleted in the same change — and the whole point is to notice exactly that.
 *
 * ⚠ TIER-1 deliberately: it reads the filesystem and imports a data module, needs no binary and no
 * fixture, so the drift guard runs on every commit rather than only in a heavy lane.
 */
import { describe, test, expect } from '@jest/globals';
import * as fs from 'fs';
import * as path from 'path';
import {
  ASSERT_NOTHING_TODAY,
  DROPPED_BY_DIRECTIVE,
  STAT_DROPS,
  STAT_SUCCESSOR_REGISTER,
  STAT_STATED_COUNTS,
  WROTE_THE_MISSING_ASSERTION,
  type StatSuccessorRow,
} from '../stat-successor-register';
import { auditCitedPaths, danglingCitationMessage } from './__test_helpers__/cited-paths';

const HERE = __dirname;

/** Every `_stat_`/`_ultrastat_` suite on disk — the population D-A commits to porting. */
function suitesOnDisk(): string[] {
  return fs
    .readdirSync(HERE)
    .filter(f => /^_(ultra)?stat_.*\.test\.ts$/.test(f))
    .sort();
}

describe('the W5-6 stat-successor register cannot drift from the filesystem', () => {
  const disk = suitesOnDisk();
  const registered = STAT_SUCCESSOR_REGISTER.map(r => r.suite).sort();

  test('every suite on disk has a row, and every row names a suite on disk', () => {
    // A non-vacuity floor first: if the glob ever matched nothing, every set comparison below would
    // pass trivially.  114 is the measured population; it may grow, never silently empty.
    expect(disk.length).toBeGreaterThanOrEqual(100);

    const missing = disk.filter(s => !registered.includes(s));
    const stale = registered.filter(s => !disk.includes(s));
    if (missing.length) {
      throw new Error(
        `MISSING from ts/stat-successor-register.ts (${missing.length}):\n  ${missing.join('\n  ')}\n` +
          `A statistical suite with no row is one nobody can notice was never ported. Add a row naming ` +
          `its subject, its reference TIER (the field that decides whether it is portable at all), and ` +
          `its Rust successor.`,
      );
    }
    if (stale.length) {
      throw new Error(
        `STALE rows in ts/stat-successor-register.ts (${stale.length}) — these files do not exist:\n  ` +
          `${stale.join('\n  ')}\nA row naming a deleted or renamed suite keeps claiming credit for ` +
          `work whose subject is gone. Delete the row, or re-point it at the new filename.`,
      );
    }
    // Set equality, stated once both directions are known to be empty.
    expect(registered).toEqual(disk);
  });

  test('no duplicate rows, and every field is substantive', () => {
    const seen = new Set<string>();
    for (const r of STAT_SUCCESSOR_REGISTER) {
      if (seen.has(r.suite)) throw new Error(`duplicate row for ${r.suite}`);
      seen.add(r.suite);
    }
    // ⛔ A row whose text is a placeholder is a row that looks like a measurement and is not. The
    //    thresholds are deliberately low — this catches `''`, `'TODO'`, `'?'`, not short-but-real text.
    const thin = (s: string) => s.trim().length < 12 || /^(tbd|todo|\?+|n\/a|unknown)$/i.test(s.trim());
    for (const r of STAT_SUCCESSOR_REGISTER) {
      for (const [field, value] of [
        ['subject', r.subject],
        ['reference', r.reference],
        ['successor', r.successor],
      ] as Array<[string, string]>) {
        if (thin(value)) {
          throw new Error(
            `${r.suite}: '${field}' is a placeholder (${JSON.stringify(value)}). The register's value is ` +
              `that each row was MEASURED by reading the suite; a placeholder is the one thing that makes ` +
              `it worse than absent.`,
          );
        }
      }
      // `blockers` is allowed to be the single word `nothing` — that is the most informative value it
      // can hold (it means "portable today"), so it is exempt from the length floor.
      expect(r.blockers.trim().length).toBeGreaterThan(0);
    }
  });

  /**
   * ★ The suites that assert NOTHING about their statistic are named in the register's own docs,
   * and that list must stay true — in BOTH directions.
   *
   * ⛔ It is the register's most consequential claim: for those suites, "port the suite" has no
   * meaning, because there is no assertion to reproduce.  Porting them requires DECIDING a threshold
   * the TypeScript never committed to.  If one of them acquires a real assertion the list must shrink;
   * if a new suite is written as a diagnostic printer the list must grow, or the next reader believes
   * the problem is bounded at the stated count when it is not.  ⚠ It HAS been under-stated once:
   * the detector below matched only the tautology until 2026-12-06 and so missed five members.
   */
  test('the ASSERT_NOTHING_TODAY list matches the suites that really have no live assertion', () => {
    const trivialOnly: string[] = [];
    for (const suite of disk) {
      const src = fs.readFileSync(path.join(HERE, suite), 'utf-8');
      // ⛔⛔ **WIDENED 2026-12-06: counting `expect(true).toBe(true)` MISSED HALF THE POPULATION.**
      //    ✔ MEASURED — five suites whose ONLY `expect` is a NON-VACUITY FLOOR on a collection size
      //    (`expect(samples.length).toBeGreaterThan(100)`, `expect(chains.length).toBe(seeds.length)`)
      //    were absent from the list, while the statistic they exist to check was only
      //    `console.log`ged.  Three of the five had ALREADY been ported, two of them supplying a
      //    numeric bound with no declaration anywhere, because this detector never flagged them and
      //    so `WROTE_THE_MISSING_ASSERTION` never demanded one.
      //    ⚠ The distinction is the COMPARATOR, not the `.length`: `expect(violations.length).toBe(0)`
      //    and `expect(mismatches.length).toBe(0)` ARE the statistic — a zero-violation claim is the
      //    assertion.  A floor (`toBeGreaterThan*`) or an equality against an INPUT-derived size is
      //    not.  So a `.length` expect counts as substantive only when it is compared to ZERO.
      const calls = [...src.matchAll(/\bexpect\s*\(([^;]{0,200}?)\)\s*\.\s*(to[A-Za-z]+)\s*\(([^;)]{0,80})/g)];
      const isTrivial = (arg: string, matcher: string, expected: string): boolean => {
        if (/^\s*true\s*$/.test(arg) && /^\s*true\s*$/.test(expected)) return true; // the tautology
        if (!/\.length\s*$/.test(arg.trim())) return false; // not a collection-size claim at all
        const zero = /^\s*0\s*$/.test(expected);
        if ((matcher === 'toBe' || matcher === 'toEqual') && zero) return false; // "no violations"
        return true; // a floor, or an equality against an input-derived size
      };
      const total = calls.length;
      const trivial = calls.filter(c => isTrivial(c[1], c[2], c[3])).length;
      // No `expect` at all, or every `expect` asserts nothing about the statistic.
      if (total === 0 || total === trivial) trivialOnly.push(suite);
    }
    trivialOnly.sort();
    const declared = [...ASSERT_NOTHING_TODAY].sort();
    const nowAsserting = declared.filter(s => !trivialOnly.includes(s));
    const newlyTrivial = trivialOnly.filter(s => !declared.includes(s));
    if (nowAsserting.length) {
      throw new Error(
        `ASSERT_NOTHING_TODAY is STALE — these suites now have a real assertion, so remove them:\n  ` +
          `${nowAsserting.join('\n  ')}`,
      );
    }
    if (newlyTrivial.length) {
      throw new Error(
        `These suites assert NOTHING about their statistic (no expect at all, only the tautology, or `+
          `only a non-vacuity floor on a collection size) and are not in ` +
          `ASSERT_NOTHING_TODAY:\n  ${newlyTrivial.join('\n  ')}\n` +
          `A statistical gate that cannot fail reads as coverage. Either give it a real assertion, or ` +
          `add it to the list so the port knows it must INVENT one rather than translate one.`,
      );
    }
    expect(trivialOnly).toEqual(declared);
    // Non-vacuity: the detector must actually find the known seven, or a regex typo would make both
    // set comparisons trivially pass with two empty lists.
    expect(trivialOnly.length).toBeGreaterThanOrEqual(7);
  });

  /**
   * ★★ **A path a row claims ALREADY EXISTS must exist — the provenance-lie guard.**
   *
   * The rationale, the present/future asymmetry and the measurements are in
   * `__test_helpers__/cited-paths.ts`, shared with `unit-census.test.ts`: the two endgame registers have
   * the same shape and the same exposure, and writing the predicate twice is the drift class these
   * registers exist to catch, applied to their own guards.
   *
   * ★ **This register was MEASURED before the guard was added, and the asymmetry is exact:** `subject` 182
   * citations, `reference` 28, `blockers` 8 — **zero missing in all three** — while the future-tense
   * `successor` carries 26 dangling paths, every one a Rust module the port will create.  So the three
   * present-tense fields are audited and `successor` is exempt, for the same reason `destination` is in the
   * sibling.
   *
   * ⚠ `reference` is the field that makes this worth having HERE in particular.  It names what the suite
   * compares against — and after retirement an oracle that has silently moved is not a cosmetic problem:
   * it is the whole question of whether the suite is portable at all (that is what `referenceTier` routes
   * on).  A dangling `reference` path is a port plan built on an oracle nobody can find.
   */
  test('a path a row claims already exists does exist', () => {
    const audit = auditCitedPaths(
      STAT_SUCCESSOR_REGISTER,
      'suite',
      ['subject', 'reference', 'blockers'],
      fs.existsSync,
    );
    if (audit.dangling.length) throw new Error(danglingCitationMessage(audit, 'successor'));
    // Non-vacuity: the floor sits far below the measured citation count across the three fields, so a
    // regex that stopped matching cannot leave `dangling` trivially empty.
    expect(audit.cited).toBeGreaterThanOrEqual(150);
  });

  /**
   * The two headline facts the register's docs assert, re-derived from the rows so the prose cannot
   * drift from the data it summarises.
   *
   * ⚠ Pinned as INEQUALITIES against the measured values, not as equalities: a row's `blockers` text is
   * expected to be corrected as ports land (that is the burn-down working), and an exact pin would turn
   * every legitimate correction into a red test.  What must not happen silently is the SHAPE changing —
   * W5-2 ceasing to be the dominant blocker, or the "portable today" set emptying.
   */
  test('W5-2 is the dominant blocker and the portable-today set is non-empty', () => {
    const mentions = (needle: string) =>
      STAT_SUCCESSOR_REGISTER.filter((r: StatSuccessorRow) => r.blockers.includes(needle)).length;
    const w52 = mentions('W5-2');
    const w51 = mentions('W5-1');
    const free = STAT_SUCCESSOR_REGISTER.filter(r => /^nothing\b/i.test(r.blockers.trim())).length;
    // Measured 2026-11-25: W5-2 45, W5-1 9, portable-today 53 of 114.
    expect(w52).toBeGreaterThan(w51);
    expect(w52).toBeGreaterThanOrEqual(20);
    expect(free).toBeGreaterThanOrEqual(20);
    // Every row's referenceTier must be one of the four — a typo'd tier would silently fall out of
    // every per-tier count a reader makes from this file.
    for (const r of STAT_SUCCESSOR_REGISTER) {
      expect(['mathematics', 'rust-already', 'ts-only', 'both']).toContain(r.referenceTier);
    }
  });
});

/**
 * ★★ **The W5 BURN-DOWN guard — the sibling of `unit-census.test.ts`'s, and it was MISSING.**
 *
 * ⛔ Owner decision **D-A** is that ALL 114 statistical suites get a Rust home, and **D12 is checked
 * against this register** — but until 2026-12-02 the register carried no `ported` field, so there
 * was nothing for D12 to be checked against.  It could describe the work and never track it.
 *
 * These tests do for W5 exactly what their W12 counterparts do: a `ported` claim must RESOLVE to a
 * `fn` DEFINITION in a Rust file that exists, and the stated counts must re-derive exactly.
 */
describe('the W5 burn-down cannot overstate itself', () => {
  const REPO = path.resolve(__dirname, '..', '..');

  /** `'<path>::<fn>[,<fn>…]'`, optionally several groups separated by `';'`. */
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
    for (const r of STAT_SUCCESSOR_REGISTER) {
      if (r.ported === 'no' || r.ported === DROPPED_BY_DIRECTIVE) continue;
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
          // ⚠ A DEFINITION, not a mention: a name appearing only in a comment would otherwise satisfy
          //   the guard, which is the failure mode it exists to prevent.
          if (!new RegExp(`fn\\s+${fn.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\s*\\(`).test(src)) {
            problems.push(`${r.suite}: ${parsed.file} has no \`fn ${fn}(\``);
          }
        }
      }
    }
    expect(problems).toEqual([]);
  });

  test('the stated counts are the derived ones, exactly', () => {
    expect(STAT_SUCCESSOR_REGISTER.length).toBe(STAT_STATED_COUNTS.suites);
    // ⛔ A DROP is not a PORT.  `ported !== 'no'` would count the seven dynfield rows as ported and
    //    overstate the burn-down by exactly the amount the drop mechanism exists to remove.
    expect(
      STAT_SUCCESSOR_REGISTER.filter((r) => r.ported !== 'no' && r.ported !== DROPPED_BY_DIRECTIVE)
        .length,
    ).toBe(STAT_STATED_COUNTS.ported);
    expect(
      STAT_SUCCESSOR_REGISTER.filter((r) => r.ported === DROPPED_BY_DIRECTIVE).length,
    ).toBe(STAT_STATED_COUNTS.droppedByDirective);
    const free = STAT_SUCCESSOR_REGISTER.filter((r) => /^nothing\b/i.test(r.blockers.trim())).length;
    expect(free).toBe(STAT_STATED_COUNTS.portableToday);
    const queue = STAT_SUCCESSOR_REGISTER.filter(
      (r) => r.ported === 'no' && /^nothing\b/i.test(r.blockers.trim()),
    ).length;
    expect(queue).toBe(STAT_STATED_COUNTS.portableAndOwed);
  });

  /**
   * ⛔ The provenance SPLIT is a checked literal too, for the same reason every other count here is:
   * a number computed from the rows at load always agrees with itself, so a row quietly reclassified
   * from `authored` to `adapted` would move the estate's honesty with no diff and no failure.
   */
  test('the stated provenance split re-derives exactly from the rows', () => {
    const ported = STAT_SUCCESSOR_REGISTER.filter(
      (r) => r.ported !== 'no' && r.ported !== DROPPED_BY_DIRECTIVE,
    );
    const count = <T>(k: (r: StatSuccessorRow) => T, v: T) => ported.filter((r) => k(r) === v).length;
    expect(count((r) => r.fixture, 'transcribed')).toBe(STAT_STATED_COUNTS.fixtureTranscribed);
    expect(count((r) => r.fixture, 'adapted')).toBe(STAT_STATED_COUNTS.fixtureAdapted);
    expect(count((r) => r.fixture, 'authored')).toBe(STAT_STATED_COUNTS.fixtureAuthored);
    expect(count((r) => r.threshold, 'inherited')).toBe(STAT_STATED_COUNTS.thresholdInherited);
    expect(count((r) => r.threshold, 'derived')).toBe(STAT_STATED_COUNTS.thresholdDerived);
    expect(count((r) => r.threshold, 'chosen')).toBe(STAT_STATED_COUNTS.thresholdChosen);
    expect(count((r) => r.threshold, 'n/a')).toBe(STAT_STATED_COUNTS.thresholdNotApplicable);
    // …and the two splits must each account for every ported row, so a new enum member cannot hide.
    const fx = STAT_STATED_COUNTS.fixtureTranscribed + STAT_STATED_COUNTS.fixtureAdapted +
      STAT_STATED_COUNTS.fixtureAuthored;
    const th = STAT_STATED_COUNTS.thresholdInherited + STAT_STATED_COUNTS.thresholdDerived +
      STAT_STATED_COUNTS.thresholdChosen + STAT_STATED_COUNTS.thresholdNotApplicable;
    expect(fx).toBe(ported.length);
    expect(th).toBe(ported.length);
  });

  /**
   * ⛔ A suite that ASSERTS NOTHING cannot be "ported" — porting it faithfully would port a no-op.
   * Those in `ASSERT_NOTHING_TODAY` need a THRESHOLD decided first, which is new work, not
   * translation; claiming one as ported would record that decision as already made.
   */
  test('a ported ASSERT_NOTHING_TODAY suite must DECLARE what assertion it supplied', () => {
    const undeclared = STAT_SUCCESSOR_REGISTER.filter(
      (r) =>
        r.ported !== 'no' &&
        r.ported !== DROPPED_BY_DIRECTIVE &&
        ASSERT_NOTHING_TODAY.includes(r.suite) &&
        !(r.suite in WROTE_THE_MISSING_ASSERTION),
    ).map((r) => r.suite);
    expect(undeclared).toEqual([]);

    // ⛔ ...and the declaration must be SUBSTANTIVE — a placeholder would make the list worse than
    //    absent, which is this repo's standing rule for every register field.
    for (const [suite, why] of Object.entries(WROTE_THE_MISSING_ASSERTION)) {
      expect(why.trim().length).toBeGreaterThan(80);
      expect(ASSERT_NOTHING_TODAY).toContain(suite);
    }
  });

  /**
   * ★★ **PROVENANCE — every ported row must say what it did with the reference's fixture and where
   * its bound came from.**
   *
   * ⛔⛔ This exists because an audit (2026-12-06) measured the estate and found **4 fixtures
   * transcribed, 26 adapted, 26 authored**, with **57 of 58 rows recording none of it**.  The
   * practice was defensible more often than not — but it was INVISIBLE, and invisibility is what let
   * `_stat_m1_fixture_validation` ship an INHERITED threshold on an AUTHORED fixture and be reported
   * as a faithful port.
   *
   * ⛔ The load-bearing rule is the last one: **`inherited` + `authored` is REFUSED**.  A bound is
   * only inherited if the fixture it was measured on came with it; applied to a fixture of one's own
   * it is a new number with borrowed authority, and "widen the fixture until the inherited bar
   * passes" is the same act as lowering the bar.
   */
  test('every ported row declares its fixture and threshold provenance', () => {
    const ported = STAT_SUCCESSOR_REGISTER.filter(
      (r) => r.ported !== 'no' && r.ported !== DROPPED_BY_DIRECTIVE,
    );
    expect(ported.length).toBeGreaterThan(40); // non-vacuity: the burn-down is well under way

    const undeclared = ported.filter((r) => !r.fixture || !r.threshold).map((r) => r.suite);
    if (undeclared.length) {
      throw new Error(
        `${undeclared.length} ported row(s) do not declare fixture/threshold provenance:\n  ` +
          `${undeclared.join('\n  ')}\n` +
          `A reader cannot tell a transcribed port from an invented one without opening both files. ` +
          `Declare 'fixture' (transcribed | adapted | authored) and 'threshold' ` +
          `(inherited | derived | chosen | n/a).`,
      );
    }

    // ⛔ THE W5-39 COMBINATION. Refused by name so it cannot recur quietly.
    const borrowed = ported
      .filter((r) => r.threshold === 'inherited' && r.fixture === 'authored')
      .map((r) => r.suite);
    if (borrowed.length) {
      throw new Error(
        `${borrowed.length} row(s) claim an INHERITED threshold on an AUTHORED fixture:\n  ` +
          `${borrowed.join('\n  ')}\n` +
          `The reference's number was measured on the reference's fixture. On a fixture of your own ` +
          `it is a NEW bound: either transcribe the fixture, or DERIVE the bound (measure a clean ` +
          `baseline AND a perturbation) and record both numbers.`,
      );
    }

    // A reason is mandatory wherever something was decided rather than copied, and must be real.
    for (const r of ported) {
      const needsWhy =
        r.fixture !== 'transcribed' || r.threshold === 'derived' || r.threshold === 'chosen';
      if (!needsWhy) continue;
      const why = (r.provenanceWhy ?? '').trim();
      if (why.length < 40 || /^(tbd|todo|\?+|n\/a|unknown|ported)$/i.test(why)) {
        throw new Error(
          `${r.suite}: fixture='${r.fixture}', threshold='${r.threshold}' — this row DECIDED ` +
            `something rather than copying it, so 'provenanceWhy' must say what and why. ` +
            `Got ${JSON.stringify(why)}.`,
        );
      }
    }
  });

  /**
   * ⛔ The declaration list must not OUTLIVE its reason: an entry for a suite nobody has ported yet
   * is a claim about work that has not happened.
   */
  /**
   * ⛔ The DROP list is guarded in BOTH directions, which is what stops it becoming an excuse list.
   * An undeclared drop fails (a row cannot carry the sentinel without a written reason), and a
   * declared drop that someone later ports fails as STALE (the reason cannot outlive itself).
   */
  test('every declared drop carries the sentinel and a substantive reason, and vice versa', () => {
    const declared = Object.keys(STAT_DROPS).sort();
    const carrying = STAT_SUCCESSOR_REGISTER.filter((r) => r.ported === DROPPED_BY_DIRECTIVE)
      .map((r) => r.suite)
      .sort();
    expect(carrying).toEqual(declared);

    for (const [suite, why] of Object.entries(STAT_DROPS)) {
      // A placeholder reason makes the list worse than absent — the standing rule for every
      // register field in this repo.
      expect(why.trim().length).toBeGreaterThan(80);
      // ...and the drop must name a suite the register actually carries.
      expect(STAT_SUCCESSOR_REGISTER.map((r) => r.suite)).toContain(suite);
      // ⛔ Every reason must rest on the DIRECTIVE, not on a judgement made here: D-A leaves no
      //    room for a drop decided locally.
      expect(why).toMatch(/dynfield/);
    }
  });

  test('the declaration list carries no entry for an unported suite', () => {
    const stale = Object.keys(WROTE_THE_MISSING_ASSERTION).filter(
      (suite) => STAT_SUCCESSOR_REGISTER.find((r) => r.suite === suite)?.ported === 'no',
    );
    expect(stale).toEqual([]);
  });
});
