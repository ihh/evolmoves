/**
 * ★ **The provenance-lie guard, shared by the two endgame registers.**
 *
 * `ts/stat-successor-register.ts` (W5-6, 114 rows) and `ts/unit-census.ts` (W12-0, 335 rows) both exist so
 * that an owner directive of the form *"all of them"* becomes a burn-down a reader can check — and **D12
 * and D13 are checked against them**.  Their rows cite repo paths by the hundred:
 * `rust/src/engine/tests.rs:506 hd_root_marginal_matches_closed_form`, `ts/mcmc.ts:2391`, and so on.
 *
 * ⛔ **That is the one kind of claim a reader cannot check by reading.**  It is plausible, load-bearing,
 * and silently false the moment someone renames the file — the same exposure the golden tier learned to
 * guard mechanically with `every_test_a_cell_names_in_its_provenance_actually_exists`, after a cell cited a
 * test that did not exist and another cited one in the wrong case.  Both read as coverage; neither was.
 *
 * ## ★ The asymmetry is the design, and it is MEASURED
 * A register row mixes two tenses, and only one of them is checkable:
 *
 * | tense | fields | what a dangling path means |
 * |---|---|---|
 * | **present** | `subject`, `reference`, `blockers` | the code under test, its Rust peer, what stands in the way TODAY — a dangling path is a FALSE CLAIM |
 * | **future** | `successor`, `destination` | where the port will put it — a path that does not exist yet is the NORMAL case, since creating those files IS the work |
 *
 * Measured when this helper was written: **in the present-tense fields of both registers, 747 path
 * citations and ZERO missing** (unit census `subject` 529 + `blockers`; stat register `subject` 182 +
 * `reference` 28 + `blockers` 8).  In the future-tense fields, 42 dangling citations across both — every
 * one a module the row explains it must create.  So the rule costs nothing today and is non-vacuous by a
 * wide margin, which is exactly the shape a guard should have on the day it ships.
 *
 * ⛔ The future-tense fields are therefore **EXEMPT BY DESIGN, not by omission**.  The obvious weaker form
 * — *"a missing future path must be marked NEW"* — was tried and REJECTED: three legitimate unit-census
 * rows name a planned file without that word (`rust/tests/attach_locus_ratchet.rs`, and
 * `rust/tests/golden_io.rs` twice, which is W2-4's own `io` golden family that the plan routes by name).
 * A guard needing three exceptions on day one is a guard that acquires a fourth silently (T-6).
 *
 * ## Why this is shared rather than copied
 * Two registers of the same shape with the same predicate written twice is the drift class these registers
 * were built to catch, applied to their own guards.  One derivation, two consumers.
 */

/**
 * Repo-relative paths under the roots the register rows actually cite.
 *
 * ⚠ A fresh regex per call: the `g` flag makes a shared literal stateful, and although `matchAll` clones
 * internally, a future caller reaching for `.test()` or `.exec()` on a shared instance would get
 * position-dependent answers — a bug that looks like flakiness.
 *
 * ⛔ Deliberately matches only paths with a recognised EXTENSION under a recognised ROOT.  A bare filename
 * (`engine.rs`) or a bare identifier (`directed_topology`) is not resolvable without guessing, and a guard
 * that guesses produces false failures on correct rows — which is how a guard gets switched off.
 */
export function citedPathRegex(): RegExp {
  return /\b((?:rust\/src|rust\/tests|ts|web\/src|scripts|doc)\/[A-Za-z0-9_/.-]*\.(?:rs|ts|tsx|md|json|wgsl|py|tex))/g;
}

/** One dangling citation: which row, which field, which path. */
export interface DanglingCitation {
  readonly row: string;
  readonly field: string;
  readonly path: string;
}

export interface CitedPathAudit {
  /** Every citation found in the audited fields — the non-vacuity denominator. */
  readonly cited: number;
  /** The citations whose path is not on disk. */
  readonly dangling: readonly DanglingCitation[];
}

/**
 * Audit the PRESENT-TENSE fields of a register's rows for paths that do not exist.
 *
 * @param rows        the register rows (anything with a row-name field and the audited string fields)
 * @param rowKey      the field naming the row, for the failure message (`'suite'` in both registers)
 * @param fields      the present-tense fields to audit.  ⛔ Do NOT pass a future-tense field
 *                    (`successor`/`destination`) — see the module docs for why that is a design decision
 *                    and not an oversight.
 * @param exists      filesystem probe, injected so a unit test of this helper needs no fixture files
 */
export function auditCitedPaths<R>(
  rows: readonly R[],
  rowKey: keyof R & string,
  fields: readonly (keyof R & string)[],
  exists: (p: string) => boolean,
): CitedPathAudit {
  const dangling: DanglingCitation[] = [];
  let cited = 0;
  for (const r of rows) {
    for (const field of fields) {
      const text = r[field];
      if (typeof text !== 'string') continue;
      for (const m of text.matchAll(citedPathRegex())) {
        cited++;
        if (!exists(m[1])) dangling.push({ row: String(r[rowKey]), field, path: m[1] });
      }
    }
  }
  return { cited, dangling };
}

/**
 * The failure message.
 *
 * ★ It names the REMEDY, not just the defect — there are two legitimate fixes with opposite meanings (the
 * file was renamed ⇒ re-point the row; the file is somewhere the port will create it ⇒ the citation belongs
 * in the future-tense field), and a reader who picks the wrong one turns a true row into a false one.
 */
export function danglingCitationMessage(
  audit: CitedPathAudit,
  futureTenseField: string,
): string {
  return (
    `${audit.dangling.length} row(s) cite a path that does not exist, in a field that claims it ALREADY ` +
    `DOES:\n  ` +
    audit.dangling.map(d => `${d.row} [${d.field}] → ${d.path}`).join('\n  ') +
    `\nThese fields are PRESENT-TENSE: they describe the code under test, its Rust peer, and what stands ` +
    `in the way TODAY. Two fixes, with opposite meanings — pick deliberately:\n` +
    `  * the file was RENAMED or deleted ⇒ re-point the row at where the subject lives now;\n` +
    `  * the path is somewhere the PORT will create ⇒ move the citation into '${futureTenseField}', which ` +
    `is exempt for exactly that reason.\n` +
    `A provenance field is what a reader cannot verify by reading, so a dangling path there is worse than ` +
    `no path at all.`
  );
}
