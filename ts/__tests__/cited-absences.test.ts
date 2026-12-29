/**
 * ★★★ **THE CITED-ABSENCE CENSUS — the guard the two endgame registers did not have.**
 *
 * `cited-paths.ts` already checks that a path a row cites as EXISTING is on disk.  Nothing checked the
 * opposite claim, which these registers make by the dozen and which decides whether a row is WORK or a
 * DUPLICATE:
 *
 * > *"`grep -rn 'multi_leaf_match_key' rust/src` returns nothing"* ⇒ *"no Rust peer"* ⇒ *"this is a port
 * > task"*.
 *
 * ⛔ **An absence claim rots by construction.**  Every increment that lands a symbol falsifies every row
 * that said the symbol was absent, and nothing connected the two.  A stale EXISTENCE citation points at a
 * file that moved; a stale ABSENCE citation sends somebody to re-port code that is already there, and
 * makes the burn-down read as more blocked than it is.
 *
 * ## ✔ What it found on the day it shipped — THREE stale claims, in a register that corrects itself
 * | row | the claim | what was true |
 * |---|---|---|
 * | `suppress-degree2.test.ts` | *"`isValidHistory` has NO Rust port"* | **W12-109 ported it** — `engine/history.rs:456`, live at two production call sites |
 * | `fbd-sa-likelihood.test.ts` | *"`observedInternalNodes` and `isValidHistory` do NOT exist in Rust"* | HALF false — the validator exists; only the accessor is missing |
 * | `oracle-constrained-dp-multileaf.test.ts` | *"W5-2 … with no Rust peer today"* | **W5-2 shipped** — `analysis/state_lumping.rs:409` |
 *
 * ★ The third is the one that makes the case for mechanising this: the stat register had **already
 * recorded that exact correction** for its own `_stat_db_batch_reattach` row on 2026-12-15, by hand, and
 * the unit census carried the same dead claim for another thirteen days.  One register knew; the other
 * could not find out.
 *
 * ## ⚠ What it CANNOT check, stated so nobody reads more into a green run
 * It checks the SEARCH, never the CONCLUSION drawn from it.  `multifamily-mixfrag-sharing.test.ts` says
 * *"grep for multifamily/multi_family/MultiFamily across rust/src returns NOTHING, so no module exists to
 * point at"* — the grep still **holds** (no Rust item carries those names) while the inference is
 * **stale** (the driver is ported as `bin/evolmoves/sharedtree.rs`).  That row was found by hand, and the
 * limit is the guard's rather than an oversight: a name-based search cannot find a module that was given
 * a different name.
 */
import { describe, expect, test } from '@jest/globals';
import * as fs from 'fs';
import * as path from 'path';
import { UNIT_CENSUS } from '../unit-census';
import { STAT_SUCCESSOR_REGISTER } from '../stat-successor-register';
import {
  absenceClauses,
  auditCitedAbsences,
  extractPattern,
  isReportedSpeech,
  normaliseGrepPattern,
  refutedAbsenceMessage,
  rustDefinitionSearch,
  stripRustComments,
} from './__test_helpers__/cited-absences';

const REPO = path.resolve(__dirname, '..', '..');

/** Every `rust/src/**\/*.rs`, read once and shared by both register audits. */
function rustSources(): [string, string][] {
  const out: [string, string][] = [];
  const walk = (dir: string): void => {
    for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, e.name);
      if (e.isDirectory()) walk(full);
      else if (e.isFile() && full.endsWith('.rs')) {
        out.push([path.relative(REPO, full), fs.readFileSync(full, 'utf-8')]);
      }
    }
  };
  walk(path.join(REPO, 'rust', 'src'));
  return out;
}

/**
 * ⛔ The present-tense fields only, exactly as `cited-paths.ts` argues.
 *
 * ⚠ `destination`/`successor` ARE audited here even though `cited-paths.ts` exempts them, and the
 * asymmetry is deliberate: a FUTURE path that does not exist yet is the normal case (creating it is the
 * work), but a claim that a symbol is ABSENT is present-tense wherever it is written — and two of the
 * three stale claims found on day one were in `destination`.
 */
const UNIT_FIELDS = ['subject', 'blockers', 'destination'] as const;
const STAT_FIELDS = ['subject', 'reference', 'blockers', 'successor'] as const;

/**
 * ★ The checked literals — the shape every census in this estate uses.
 *
 * ⛔ `claims` is the NON-VACUITY denominator.  A census that finds zero claims passes trivially, and an
 * extractor silently stopping to recognise the registers' idiom is exactly how that happens: the regexes
 * keep compiling and the guard goes quiet.  So the count is PINNED, and adding or removing an absence
 * claim must move this number deliberately.
 */
const STATED = {
  // 11 → 12 and 1 → 2 on 2026-12-29: the `EMPTINESS` idiom gained the `is/are EMPTY` form, which
  // brought TWO previously-UNREAD claims under audit — `dp6b-annealed-repair` (repair_bookkeeping /
  // annealed_repair / coupling_beta_ladder) and `_stat_mixdom_train_sbc` (simulate_mixdom).  ★ Both HOLD;
  // the one that did NOT (`_stat_pinned_realign_db`, falsified by I-31 slice 2) is corrected in its row.
  // ⚠ These counts are the ONLY thing that makes a silent drop to zero visible: a census whose idiom list
  // stops matching reads as “no claims to check”, which is indistinguishable from “every claim passed”.
  unitClaims: 12,
  statClaims: 2,
  /** ⛔ MUST be 0: a claim the extractor cannot read is a claim nobody checks. */
  unparseable: 0,
} as const;

describe('the cited-absence extractor', () => {
  test('a quoted retraction is NOT read as a live claim', () => {
    const corrected =
      'nothing. ⛔ CORRECTED 2026-12-15 — this row claimed "grep for `foo_bar` across rust/src returns ' +
      'NOTHING". ✔ It exists at `rust/src/a.rs:1`.';
    expect(absenceClauses(corrected)).toEqual([]);
    expect(isReportedSpeech('⛔ CORRECTED — it said grep over rust/src returns nothing')).toBe(true);
    expect(isReportedSpeech('grep for `x` over rust/src returns nothing')).toBe(false);
  });

  test('the needle comes from the grep command, not from the nearest quotes', () => {
    // ⛔ The real defect this caught: the first implementation matched `'yields a valid history'` —
    //    ordinary prose — and searched the Rust tree for an English sentence, which cannot match.
    const clause =
      '`isValidHistory` has NO Rust port — ✔ `grep -rn "fn is_valid_history|validate_history" rust/src` ' +
      "returns nothing — so the 'yields a valid history' assertion must be re-expressed";
    expect(extractPattern(clause)).toBe('fn is_valid_history|validate_history');
  });

  test('a basic-grep escaped alternation becomes an extended one', () => {
    // A `\|` read literally searches for a string that cannot occur — a check that cannot fail.
    expect(normaliseGrepPattern(String.raw`a\|b\|c`)).toBe('a|b|c');
    // ⛔ NOT `String.raw` here: a raw template cannot END in a backslash — it escapes the closing
    //    backtick and swallows the rest of the file, which is exactly what it did.
    expect(normaliseGrepPattern('a\\|b\\')).toBe('a|b');
  });

  test('the unquoted form is read too, since four rows write it that way', () => {
    expect(extractPattern('grep multi_leaf_match_key over rust/src/ returns nothing')).toBe(
      'multi_leaf_match_key',
    );
    expect(extractPattern('grep for mcp/modelcontextprotocol across rust/src: ZERO hits')).toBe(
      'mcp|modelcontextprotocol',
    );
  });

  test('a clause must name rust/src, so a TS-side emptiness claim is not audited against Rust', () => {
    expect(absenceClauses('grep for `foo` across ts/ returns nothing')).toEqual([]);
  });

  test('a definition in a COMMENT does not count as the symbol existing', () => {
    // ⛔ Measured: `rust/src/analysis/simulator.rs:659` contains the words `fn is_valid_history` inside a
    //    comment recording this very claim's retraction. A mention-based search reads that as existence.
    const search = rustDefinitionSearch([
      ['rust/src/a.rs', '// exist (`grep -rn "fn is_valid_history" rust/src` is EMPTY)\nlet x = 1;\n'],
    ]);
    expect(search('is_valid_history')).toBeNull();
    const real = rustDefinitionSearch([['rust/src/b.rs', 'pub(crate) fn is_valid_history(h: &H) {}\n']]);
    expect(real('is_valid_history')).toContain('rust/src/b.rs');
  });

  test('stripRustComments removes line and block comments and keeps code', () => {
    expect(stripRustComments('/* fn gone */ fn kept() {}')).toContain('fn kept');
    expect(stripRustComments('/* fn gone */ fn kept() {}')).not.toContain('fn gone');
    expect(stripRustComments('  // fn gone\nfn kept() {}')).not.toContain('fn gone');
  });

  test('a pattern with no identifier alternative is NOT probed, rather than guessed at', () => {
    // A claim scoped to one file ("readouts.rs has no #[test]") cannot be answered tree-wide.
    const search = rustDefinitionSearch([['rust/src/a.rs', '#[test]\nfn t() {}\n']]);
    expect(search(String.raw`#\[test\]`)).toBeNull();
  });
});

describe('no register row claims a Rust symbol is absent when it is present', () => {
  const sources = rustSources();
  const search = rustDefinitionSearch(sources);

  test('the Rust index is non-empty, so a green result is not an empty search', () => {
    expect(sources.length).toBeGreaterThan(100);
    // A positive control: a symbol this estate certainly defines must be FOUND, or the whole audit below
    // is green because the search is broken rather than because the claims hold.
    expect(search('is_valid_history')).toContain('rust/src/engine/history.rs');
  });

  test('the W12 unit census makes no refuted absence claim', () => {
    const a = auditCitedAbsences(UNIT_CENSUS, 'suite', UNIT_FIELDS, search);
    expect(a.unparseable.map((u) => `${u.row} (${u.field})`)).toEqual([]);
    expect(refutedAbsenceMessage(a.refuted)).toBe('');
    expect(a.claimed).toBe(STATED.unitClaims);
  });

  test('the W5 stat register makes no refuted absence claim', () => {
    const a = auditCitedAbsences(STAT_SUCCESSOR_REGISTER, 'suite', STAT_FIELDS, search);
    expect(a.unparseable.map((u) => `${u.row} (${u.field})`)).toEqual([]);
    expect(refutedAbsenceMessage(a.refuted)).toBe('');
    expect(a.claimed).toBe(STATED.statClaims);
  });

  test('every claim found is checkable — an unreadable claim is a claim nobody checks', () => {
    const unit = auditCitedAbsences(UNIT_CENSUS, 'suite', UNIT_FIELDS, search);
    const stat = auditCitedAbsences(STAT_SUCCESSOR_REGISTER, 'suite', STAT_FIELDS, search);
    expect(unit.unparseable.length + stat.unparseable.length).toBe(STATED.unparseable);
    expect(unit.checkable.length).toBe(STATED.unitClaims);
    expect(stat.checkable.length).toBe(STATED.statClaims);
  });
});
