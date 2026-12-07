/**
 * ★ **W10-5's register cannot drift from the binary.**
 *
 * `ts/refusal-register.ts` gives every refusal the native binary can emit a disposition.  It is the **D11**
 * artifact and D11 is **D-C** — *"No capability losses."* — so the register's load-bearing property is not
 * that each row is well described but that **no refusal is absent**: a refusal added later with no
 * disposition is exactly how a capability loss enters without anybody deciding to accept one.
 *
 * ⇒ the population is EXTRACTED FROM THE RUST SOURCE here and compared to the rows as SETS, in both
 * directions (T-6, the same discipline as `stat-successor-register.test.ts` and `unit-census.test.ts`):
 *   * a **MISSING** key — a `die()` site the register does not cover.  The one that matters.
 *   * a **STALE** key — a row naming a refusal that no longer exists, or whose message was reworded.
 *
 * ★ **Rewording counts as drift ON PURPOSE.**  The key is `file + message`, so changing a refusal's wording
 * turns this red.  That is the right outcome: the wording is how a reader knows which capability a row is
 * about, and a reworded refusal is one whose disposition somebody should re-read.  The fix is a one-line
 * register edit that records they did.  Keying on LINE NUMBERS instead would be red on every unrelated edit,
 * and a register that is red constantly gets regenerated without being read — the rubber stamp this repo's
 * golden tier exists to prevent.
 *
 * ⚠ **The per-key SITE COUNT is deliberately not asserted.**  Many `die()` calls are bare `die(e)` error
 * propagation, which all share the empty message and so collapse to one key; adding another narrows no
 * capability, and turning this red for it would be churn with no safety value.  What the set comparison
 * catches is a refusal with NEW WORDING — which is what a by-name capability refusal always has.
 */
import { describe, test, expect } from '@jest/globals';
import * as path from 'path';
import {
  UNSIZED_PORT_ROWS,
  CLASSES_OWING_PROSE,
  CLASS_DISPOSITION,
  DECLARED_DROPS,
  REFUSAL_REGISTER,
  W6B_NOT_APPLICABLE,
  STATED_COUNTS,
  type RefusalClass,
  type RefusalRow,
} from '../refusal-register';
import {
  NATIVE_BIN_DIR,
  extractNativeRefusals,
  refusalKey,
} from './__test_helpers__/native-refusals';

const REPO_ROOT = path.resolve(__dirname, '..', '..');

/** The register stores paths relative to the native-binary directory; the extractor returns repo-relative. */
function registerKey(r: Pick<RefusalRow, 'file' | 'message'>): string {
  return refusalKey({ file: `${NATIVE_BIN_DIR}/${r.file}`, message: r.message });
}

describe('the W10-5 refusal register cannot drift from the native binary', () => {
  const sites = extractNativeRefusals(REPO_ROOT);
  const extracted = [...new Set(sites.map(refusalKey))].sort();
  const registered = [...new Set(REFUSAL_REGISTER.map(registerKey))].sort();

  test('every refusal the binary can emit has a row, and every row names one it can', () => {
    // ⛔ Non-vacuity FIRST. If the extractor broke — a changed `die` signature, a moved directory — both
    //    set comparisons below would pass with two empty lists, and the register would read as complete
    //    while covering nothing. 246 sites is the measured population; it may move, never silently empty.
    expect(sites.length).toBeGreaterThanOrEqual(200);

    const missing = extracted.filter(k => !registered.includes(k));
    const stale = registered.filter(k => !extracted.includes(k));
    if (missing.length) {
      throw new Error(
        `${missing.length} refusal(s) in the native binary have NO disposition:\n  ${missing.join('\n  ')}\n` +
          `D-C ("no capability losses") makes this the register's load-bearing property: an undispositioned ` +
          `refusal is how a capability loss enters without anyone deciding to accept one. Add a row with a ` +
          `class — and if the class is port / mirrored-refusal / composition-guard / dropped-because, with a ` +
          `'why' and a 'w6b' saying which W6.B item it maps to (or that W6.B has no row for it).`,
      );
    }
    if (stale.length) {
      throw new Error(
        `${stale.length} register row(s) name a refusal the binary cannot emit:\n  ${stale.join('\n  ')}\n` +
          `Either the refusal was DELETED (remove the row — and if its class was 'port', the capability may ` +
          `now be ported, so check whether a W6.B item can be closed) or its message was REWORDED (update ` +
          `the row's 'message', and re-read its disposition while you are there: the wording is how a reader ` +
          `knows which capability the row is about).`,
      );
    }
    expect(registered).toEqual(extracted);
  });

  test('every row whose class does not determine its disposition says what it is', () => {
    const thin = (s: string | undefined) => !s || s.trim().length < 24;
    // ★ `W6B_NOT_APPLICABLE` is the most informative value `w6b` can hold for a refusal that is not a
    //   capability gap, so it is exempt from the length floor — the `blockers: 'nothing'` precedent from
    //   the stat register. The non-vacuity check below makes sure the exemption is not a silent hole.
    const thinW6b = (s: string | undefined) => s !== W6B_NOT_APPLICABLE && thin(s);
    let sentinels = 0;
    for (const r of REFUSAL_REGISTER) {
      expect(Object.keys(CLASS_DISPOSITION)).toContain(r.cls);
      if (!CLASSES_OWING_PROSE.includes(r.cls)) continue;
      if (r.w6b === W6B_NOT_APPLICABLE) sentinels++;
      if (thin(r.why) || thinW6b(r.w6b)) {
        throw new Error(
          `${r.file}:${r.lines[0]} is '${r.cls}', which does NOT determine its disposition, but its ` +
            `${thin(r.why) ? "'why'" : "'w6b'"} is missing or a placeholder. The five other classes are ` +
            `disposed of by their class alone; these four are the ones where the register has to say.`,
        );
      }
      // ⛔ A PORT row with no size is a funded item nobody can schedule — and under D-C the port list IS
      //    the programme's remaining scope, so an unsized row understates it silently.
      // ⛔ 'UNSIZED' is allowed ONLY with a declared reason in `UNSIZED_PORT_ROWS` — the escape has to
      //    cost a line, or it becomes the default for every row somebody did not want to measure.
      if (r.cls === 'port') {
        if (r.size === 'UNSIZED') {
          const key = Object.keys(UNSIZED_PORT_ROWS).find(k => r.message.startsWith(k));
          if (!key) {
            throw new Error(
              `${r.file}:${r.lines[0]} is size 'UNSIZED' but has no entry in UNSIZED_PORT_ROWS. An ` +
                `unsized PORT row understates the programme's remaining scope, so the escape must name ` +
                `the reason AND the next action that would retire it.`,
            );
          }
          expect(UNSIZED_PORT_ROWS[key].length).toBeGreaterThan(80);
          expect(UNSIZED_PORT_ROWS[key]).toMatch(/NEXT ACTION/);
        } else {
          expect(['XS', 'S', 'M', 'L', 'XL']).toContain(r.size);
        }
      }
      else expect(r.size).toBeUndefined();
    }
    // The sentinel's exemption is only safe while the sentinel is really in use: if it fell out of the
    // data, `thinW6b` would be a dead branch and a future short `w6b` would slip through unnoticed.
    expect(sentinels).toBeGreaterThan(0);
    // ⛔ And it must NEVER appear on a PORT row — a capability gap by definition HAS a W6.B disposition,
    //    so the sentinel there would mean "funded, mapped to nothing", which is how an item gets lost.
    for (const r of REFUSAL_REGISTER) {
      if (r.cls === 'port') expect(r.w6b).not.toBe(W6B_NOT_APPLICABLE);
    }
  });

  /**
   * ★★ **D-C's own acceptance condition, mechanised.**
   *
   * ⛔ Under D-C the DROPPED-BECAUSE column is EMPTY except where the premise is demonstrably gone, with one
   * standing exception (the cap>2 dynfield family, a PRE-EXISTING directive).  A fourth drop is a request
   * for an owner exception, not a disposition an agent may take — so it must be a visible edit to
   * `DECLARED_DROPS` and not a quietly-changed `cls` field.
   *
   * ★ Asserted in BOTH directions: a drop that is REMOVED (someone ports it after all) must shrink the
   * list, or the register keeps excusing work that has since been done.
   */
  test('the only DROPPED-BECAUSE rows are the declared ones', () => {
    const dropped = REFUSAL_REGISTER.filter(r => r.cls === 'dropped-because')
      .map(r => `${r.file} ${r.message}`)
      .sort();
    const declared = [...DECLARED_DROPS].sort();
    const undeclared = dropped.filter(d => !declared.includes(d));
    const noLonger = declared.filter(d => !dropped.includes(d));
    if (undeclared.length) {
      throw new Error(
        `UNDECLARED drop(s):\n  ${undeclared.join('\n  ')}\n` +
          `D-C leaves this column empty except where the premise is demonstrably gone, with ONE standing ` +
          `exception (cap>2 dynfield). A new drop needs an owner exception AND an entry in DECLARED_DROPS.`,
      );
    }
    if (noLonger.length) {
      throw new Error(`DECLARED_DROPS is STALE — no longer dropped:\n  ${noLonger.join('\n  ')}`);
    }
    expect(dropped).toEqual(declared);
    // Non-vacuity: the filter must find the known three, or a typo'd class name would make both
    // comparisons pass with two empty lists.
    expect(dropped.length).toBe(3);
  });

  /**
   * ⛔ **No `permanent-narrowing` class may exist.**
   *
   * The primary enforcement is the TYPE: `RefusalClass` has no such member, so a row claiming one does not
   * compile.  This checks the other half — that nobody added the member — because a union type is exactly
   * the kind of thing a well-meaning edit widens while "just adding a case".
   *
   * ★ It checks `CLASS_DISPOSITION`'s KEYS rather than the type, because a type has no runtime presence and
   * the record is what every consumer dispatches on.
   */
  test('there is no permanent-narrowing class, and the class set is exactly the nine', () => {
    const classes = Object.keys(CLASS_DISPOSITION).sort();
    expect(classes).toEqual(
      [
        'argument-validation',
        'composition-guard',
        'dropped-because',
        'error-propagation',
        'internal-invariant',
        'mirrored-refusal',
        'native-only-tooling',
        'port',
        'precondition',
      ].sort(),
    );
    for (const c of classes) {
      expect(/narrow/i.test(c)).toBe(false);
      // Every class's disposition text must be substantive: for the five that owe no per-row prose, this
      // text IS the disposition, so a thin one leaves 157 rows disposed of by nothing.
      expect(CLASS_DISPOSITION[c as RefusalClass].length).toBeGreaterThan(80);
    }
  });

  /**
   * The headline counts, re-derived from the rows.
   *
   * ⛔ `STATED_COUNTS` is a hand-written literal so a change is visible in the diff — the same choice, for
   * the same measured reason, as `ts/unit-census.ts`: counts written into prose went stale within the hour
   * of being written, in the register built to prevent exactly that.
   */
  test('the stated counts are the derived counts, exactly', () => {
    expect(sites.length).toBe(STATED_COUNTS.sites);
    expect(registered.length).toBe(STATED_COUNTS.rows);

    const byClass = new Map<string, number>();
    for (const r of REFUSAL_REGISTER) byClass.set(r.cls, (byClass.get(r.cls) ?? 0) + 1);
    expect([...byClass.keys()].sort()).toEqual(Object.keys(STATED_COUNTS.byClass).sort());
    for (const [cls, n] of Object.entries(STATED_COUNTS.byClass)) {
      expect({ cls, n: byClass.get(cls) ?? 0 }).toEqual({ cls, n });
    }

    // ★ The register's actual finding: PORT rows W6.B's sized table has no row for.
    const absent = REFUSAL_REGISTER.filter(
      r => r.cls === 'port' && (r.w6b ?? '').startsWith('ABSENT'),
    );
    expect(absent.length).toBe(STATED_COUNTS.portAbsentFromW6B);
    // Non-vacuity in the other direction: some PORT rows MUST be covered by W6.B, or the 'ABSENT' marker
    // carries no information and the finding is just "all of them".
    expect(REFUSAL_REGISTER.filter(r => r.cls === 'port').length).toBeGreaterThan(absent.length);
  });
});
