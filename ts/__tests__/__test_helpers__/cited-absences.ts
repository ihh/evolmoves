/**
 * ★★ **The cited-ABSENCE guard — the exact mirror of `cited-paths.ts`, and the gap it leaves.**
 *
 * `cited-paths.ts` checks that a path a row cites as EXISTING is on disk.  It is silent on the opposite
 * and equally load-bearing claim, which these registers make by the dozen:
 *
 * > *"`grep -rn 'enumerate_cap2_partitions|partition_summary|cap2_key' rust/src` returns NOTHING"*
 *
 * ⛔ **That claim decides whether a row is WORK or a DUPLICATE**, because "the reference has no Rust peer"
 * is the premise of a port task.  And it is the claim most likely to rot, by construction: every
 * increment that lands a symbol falsifies every row that said the symbol was absent, and nothing
 * connects the two.  A stale *existence* citation points at a file that moved; a stale *absence*
 * citation sends somebody to re-port code that is already there.
 *
 * ## ✔ It is not hypothetical — it has been MEASURED WRONG, twice, both found by hand
 * Both corrections are recorded in `stat-successor-register.ts` itself (2026-12-15):
 *
 * | row | the claim it made | what was true |
 * |---|---|---|
 * | `_stat_cap2_crp_db` | *"grep for `enumerate_cap2_partitions`/`partition_summary`/`cap2_key` across rust/src returns NOTHING, so this is the one row in my batch whose REFERENCE is genuinely TS-only code"* | **all four exist** in `rust/src/engine/submodels/cap2_crp.rs` — and the row was therefore **portable today** |
 * | `_stat_db_bmtr_flux` | *"the W5-2 state lumping has no Rust twin (grep for `multi_leaf_match_key`/`topology_key`/`alignment_key` in rust/src returns nothing)"* | **W5-2 had SHIPPED** — all three are in `rust/src/analysis/state_lumping.rs` |
 *
 * ⇒ one row understated the burn-down by claiming blocked-ness it did not have.  Neither was found by a
 * guard; both were found by somebody re-measuring a row before acting on it.  This helper is that step,
 * made mechanical.
 *
 * ## ⛔ Why it anchors on the GREP COMMAND and not on the emptiness verb
 * The obvious implementation takes a character window around *"returns nothing"* and reads the symbols
 * out of it.  This estate has paid three times for the line-window/character-window class — a window lets
 * **the NEXT claim vouch for this one**, so a row whose own grep is stale passes on its neighbour's.
 *
 * A grep command is **self-delimiting**: its pattern is quoted and its target is named inside it.  So the
 * anchor is the command, the pattern is read from inside its own quotes, and the emptiness verb is
 * required to follow *within the same clause* — bounded by the nearest sentence terminator, never by a
 * fixed character count.
 *
 * ## ★ Claims it CANNOT parse are reported, never skipped
 * `unparseable` is a first-class output, not a silent drop.  A guard that checks the 20 claims it can
 * read and ignores the 8 it cannot is a guard that reads as comprehensive and is not — which is the
 * [[a-silent-gate-is-not-a-passing-gate]] class applied to coverage rather than to exit status.  The
 * consumer pins that list, so a NEW unparseable claim fails the census and has to be either rewritten in
 * the checkable form or declared on purpose.
 */

/** One absence claim this helper could turn into a runnable search. */
export interface CheckableAbsence {
  readonly row: string;
  readonly field: string;
  /** The extended-regex alternation the row's own grep names, normalised for `grep -E`. */
  readonly pattern: string;
  /** The row's own words, for the failure message — never re-worded. */
  readonly claim: string;
}

/** An absence claim whose symbols could not be extracted. Reported, never skipped. */
export interface UnparseableAbsence {
  readonly row: string;
  readonly field: string;
  readonly claim: string;
}

/** A claim the search REFUTED: the row says absent, the tree says present. */
export interface RefutedAbsence extends CheckableAbsence {
  /** Where the supposedly-absent symbol actually is. */
  readonly found: string;
}

export interface CitedAbsenceAudit {
  /** Every absence claim found, parseable or not — the non-vacuity denominator. */
  readonly claimed: number;
  readonly checkable: readonly CheckableAbsence[];
  readonly unparseable: readonly UnparseableAbsence[];
  readonly refuted: readonly RefutedAbsence[];
}

/**
 * The emptiness verbs a row uses to assert a search came back empty.
 *
 * ⚠ `NOTHING`/`nothing` are matched case-sensitively as written rather than via `/i`, because the
 * registers use the capitalisation as emphasis and a case-insensitive match also catches the unrelated
 * ordinary word (*"nothing blocking"*, which is a `blockers: 'nothing'` value and not a search result).
 */
// ⛔⛔ WIDENED 2026-12-29 with the `is/are EMPTY` form, and a MEASURED miss is why — the SECOND time
// this estate has paid for a bounded idiom list in a census (the help census's `NARROWING_CLAIMS` was
// widened once for exactly the same reason).  The W5 row `_stat_pinned_realign_db.test.ts` writes its
// claim as ``grep -rn "…" rust/src` is EMPTY`, which matched NONE of the forms below, so
// `absenceClauses` returned 0 for it and the census stayed green on a claim it never read.
// ⚠ The limit is STRUCTURAL, not an oversight: this census's own doc says *"a future author who invents
// a new way to say it is invisible to it"*, and here the "future author" was a row that already existed
// when the census shipped.  Widening the list does not remove the limit — only the `claimed` COUNT
// literal does, by making a silent drop to zero visible in review.
const EMPTINESS = String.raw`(?:returns?\s+(?:ZERO\s+hits|NOTHING|nothing|no\s+hits|empty)|ZERO\s+hits|: ?ZERO\s+hits|(?:is|are)\s+EMPTY)`;

/** Sentence terminators that bound a clause, so a neighbouring claim cannot vouch for this one. */
const TERMINATOR = /[.;\n]/;

/**
 * Normalise a grep pattern for `grep -E` / JS `RegExp`.
 *
 * ⛔ The registers quote BOTH flavours: `grep -rn 'a\|b'` (basic, escaped alternation) and
 * `grep -rnE 'a|b'` (extended).  Reading a basic-grep `\|` as a literal backslash-pipe would search for a
 * string that cannot occur and the claim would pass vacuously — the inherited-tolerance failure mode, in
 * a regex.
 */
export function normaliseGrepPattern(raw: string): string {
  return raw
    .replace(/\\\|/g, '|')      // basic-grep alternation -> extended
    .replace(/\\+$/, '')        // a trailing escape left by the row's own quoting
    .trim();
}

/**
 * Extract every absence claim from a register's rows.
 *
 * @param rows    the register rows
 * @param rowKey  the field naming the row (`'suite'` in both registers)
 * @param fields  the fields to audit — pass the PRESENT-TENSE ones, as `cited-paths.ts` does
 * @param search  injected: given an extended-regex source, return where it matches under `rust/src`
 *                (`null` = nowhere).  Injected so this helper is testable with no filesystem.
 */
export function auditCitedAbsences<R>(
  rows: readonly R[],
  rowKey: keyof R & string,
  fields: readonly (keyof R & string)[],
  search: (patternSource: string) => string | null,
): CitedAbsenceAudit {
  const checkable: CheckableAbsence[] = [];
  const unparseable: UnparseableAbsence[] = [];
  const refuted: RefutedAbsence[] = [];
  let claimed = 0;

  for (const r of rows) {
    const row = String(r[rowKey]);
    for (const field of fields) {
      const text = r[field];
      if (typeof text !== 'string') continue;
      for (const claim of absenceClauses(text)) {
        claimed++;
        const pattern = extractPattern(claim);
        if (pattern === null) {
          unparseable.push({ row, field, claim });
          continue;
        }
        const entry: CheckableAbsence = { row, field, pattern, claim };
        checkable.push(entry);
        const found = search(pattern);
        if (found !== null) refuted.push({ ...entry, found });
      }
    }
  }
  return { claimed, checkable, unparseable, refuted };
}

/**
 * Split a field into the CLAUSES that assert a `rust/src` search came back empty.
 *
 * ★ A clause runs from the anchor back to the previous terminator and forward to the next one, so its
 * bounds come from the prose's own punctuation rather than from a character budget.  A clause must name
 * `rust/src` itself — otherwise *"returns nothing"* about a TS grep would be audited against the Rust
 * tree, which is a different claim.
 */
export function absenceClauses(text: string): string[] {
  const out: string[] = [];
  const re = new RegExp(EMPTINESS, 'g');
  for (const m of text.matchAll(re)) {
    const at = m.index ?? 0;
    let start = 0;
    for (let i = at - 1; i >= 0; i--) {
      if (TERMINATOR.test(text[i])) { start = i + 1; break; }
    }
    let end = text.length;
    for (let i = at + m[0].length; i < text.length; i++) {
      if (TERMINATOR.test(text[i])) { end = i; break; }
    }
    const clause = text.slice(start, end).trim();
    if (!/rust\/src/.test(clause)) continue;
    if (isReportedSpeech(clause)) continue; // a quoted retraction is not a live claim
    out.push(clause);
  }
  return out;
}

/**
 * Read the searched pattern out of a clause's own grep command.
 *
 * ⛔⛔ **ANCHOR THE QUOTE TO THE COMMAND, NOT TO THE CLAUSE — measured, this was a real defect.**  The
 * first version tried each quote character over the whole clause in turn, so for
 *
 * > ``✔ `grep -rn "fn is_valid_history|validate_history" rust/src` returns nothing — so the 'yields a
 * > valid history' assertion must be re-expressed``
 *
 * it matched the single-quoted **`'yields a valid history'`** — ordinary prose — and searched the Rust
 * tree for an English sentence, which of course came back empty.  ★ That is the
 * [[inherited-tolerance-cannot-fail]] shape in a regex: a check that cannot fail reads exactly like a
 * check that passed.  The fix is to scan forward from `grep` to the FIRST quote character of any flavour
 * and read to its match, so the needle comes from the command's own quoting.
 *
 * ⛔ Returns `null` rather than guessing.  A guess here produces a false failure on a correct row, which
 * is how a guard gets switched off — `cited-paths.ts` makes the same call for the same reason.
 */
export function extractPattern(clause: string): string | null {
  for (const m of clause.matchAll(/grep/g)) {
    const from = (m.index ?? 0) + 4;
    let open = -1;
    for (let i = from; i < clause.length; i++) {
      if (clause[i] === "'" || clause[i] === '"' || clause[i] === '`') { open = i; break; }
      // A sentence terminator before any quote means this `grep` carries no quoted needle.
      if (TERMINATOR.test(clause[i])) break;
    }
    if (open < 0) continue;
    const close = clause.indexOf(clause[open], open + 1);
    if (close < 0) continue;
    const p = normaliseGrepPattern(clause.slice(open + 1, close));
    // A pattern that is the search ROOT, a flag, or plainly a sentence is the command's target or its
    // surrounding prose, never its needle.
    if (!p) continue;
    if (/^(?:-|rust\/src)/.test(p)) continue;
    if (/\s/.test(p) && !/^fn\s|\|fn\s/.test(p)) continue;
    return p;
  }

  // ★★ THE UNQUOTED FORM — and leaving it out would have hidden TWO of the four stale claims this
  //    census found.  Four rows write the search WITHOUT quoting it:
  //      "grep multi_leaf_match_key over rust/src/ returns nothing"
  //      "grep for multifamily/multi_family/MultiFamily across rust/src returns NOTHING"
  //      "grep for apply_empirical / empirical_freq across rust/src/ returns nothing"
  //      "grep for mcp/modelcontextprotocol across rust/src: ZERO hits"
  //    ⛔ Reported as `unparseable` they were checked BY HAND, and two of the four were STALE — so the
  //    unparseable list is a WORK LIST, not a dumping ground, and shrinking it is how the guard grows.
  //    The window is bounded by the command's own words (`grep [for] … {across|over|in|rust/src}`), never
  //    by a character count, so neighbouring prose cannot leak in.
  const unquoted = /grep\s+(?:-\S+\s+)*(?:for\s+)?([A-Za-z_][A-Za-z0-9_]*(?:\s*[\/,]\s*[A-Za-z_][A-Za-z0-9_]*)*)\s*(?:across|over|in|under)?\s*(?:rust\/src)/;
  const m = unquoted.exec(clause);
  if (m) {
    const toks = m[1].split(/[\/,]/).map((t) => t.trim()).filter(Boolean);
    if (toks.length > 0) return toks.join('|');
  }
  return null;
}

/**
 * ★★ **REPORTED SPEECH IS NOT A CLAIM — and leaving this out made the guard fire on the two rows that
 * had ALREADY BEEN FIXED.**
 *
 * Both 2026-12-15 corrections are written, correctly, as a quotation of the retracted sentence followed
 * by the measurement that refuted it:
 *
 * > *"⛔ CORRECTED 2026-12-15 — this row claimed \"✔ MEASURED: grep for `enumerate_cap2_partitions`…
 * > returns NOTHING…\".  ✔ ALL FOUR named items exist in `rust/src/engine/submodels/cap2_crp.rs`…"*
 *
 * A guard that reads the quoted half as a live claim reports the row as stale **because it was fixed** —
 * punishing the one practice the register most needs, and guaranteeing the guard gets switched off.
 *
 * ⚠ The markers are the registers' own existing convention, not a new one imposed on them.
 */
export function isReportedSpeech(clause: string): boolean {
  return /\bCORRECTED\b|\bIS STALE\b|\bwas STALE\b|this row claimed|it said|previously (?:named|claimed|said)|used to (?:say|claim)|\bRETRACTED\b/.test(
    clause,
  );
}

/** The failure message: the row, its own words, and where the symbol actually is. */
export function refutedAbsenceMessage(refuted: readonly RefutedAbsence[]): string {
  return refuted
    .map(
      (d) =>
        `  ${d.row} (${d.field}) claims a search of rust/src comes back empty, and it does NOT:\n` +
        `    pattern: ${d.pattern}\n` +
        `    found:   ${d.found}\n` +
        `    claim:   ${d.claim.slice(0, 220)}`,
    )
    .join('\n');
}

/**
 * ⛔⛔ **MATCH IN JAVASCRIPT, NEVER BY SHELLING OUT TO `grep` — and this was MEASURED, not preferred.**
 *
 * The first implementation of this guard ran the row's own `grep` command. Three findings killed that,
 * and the first is the one that matters:
 *
 * 1. **`grep -E` does not support `(?:`, and it fails SILENTLY.** A probe built as
 *    `\b(?:fn|struct|…)\s+is_valid_history\b` returns **zero matches**; the identical probe with a
 *    capturing `(fn|struct|…)` returns two. No error, no warning — the non-capturing form simply matches
 *    nothing. ⇒ a search built that way reports **every** absence claim as holding, which is this guard
 *    inverted: it would certify exactly the rot it exists to find. The
 *    [[inherited-tolerance-cannot-fail]] shape, in a regex.
 * 2. **The cause is ERE-vs-PCRE, and a by-hand shell check HIDES it.** `(?:` is a PCRE construct that
 *    ERE does not have: `/bin/grep -E` returns **0** on the pattern above and `/bin/grep -P` returns
 *    **1**. The `grep` reachable from an interactive shell in this environment is a shell FUNCTION
 *    routing to a PCRE-capable tool, so the pattern matched by hand and did not from `spawnSync` —
 *    same bytes, same `/bin/grep` on `PATH`, same locale, same cwd. *Measure the tool you will
 *    actually run.*
 * 3. A subprocess search also inherits locale, `--include` globbing and argv quoting, each able to change
 *    the answer without changing the claim.
 *
 * ★ In JavaScript `(?:` is ordinary, the semantics are the language's rather than a tool's, and the whole
 * class is gone.
 *
 * ## ★ It searches for a DEFINITION, not a mention
 * The rows mean *"there is no such function/type in Rust"*. A bare substring search answers a different
 * question and is measurably wrong in both directions here: `rust/src/analysis/simulator.rs:659` contains
 * the words `fn is_valid_history` **inside a comment** that records this very claim being retracted. A
 * guard keying on mentions would read that comment as the symbol existing — correct by accident at that
 * site, and wrong at any site where a row's prose names the symbol it says is absent.
 *
 * ⚠ Comment stripping is deliberately CRUDE (line comments and block comments, no string-literal
 * awareness). It only has to stop prose from voting; a definition inside a Rust string literal is not a
 * case this estate has, and pretending to parse Rust here would be a worse lie than a simple rule.
 */
export function stripRustComments(src: string): string {
  return src
    .replace(/\/\*[\s\S]*?\*\//g, ' ')
    .replace(/^[ \t]*\/\/.*$/gm, ' ')
    .replace(/\s\/\/.*$/gm, ' ');
}

/** The Rust item keywords a row's "no Rust peer" claim is about. */
const RUST_DEFINERS = '(?:fn|struct|enum|trait|const|static|type|mod|union)';

/**
 * Build the `search` probe `auditCitedAbsences` takes, over an in-memory index of the Rust tree.
 *
 * @param files  `[repoRelativePath, contents]` for every `rust/src/**\/*.rs`
 */
export function rustDefinitionSearch(
  files: readonly (readonly [string, string])[],
): (patternSource: string) => string | null {
  const stripped = files.map(([p, src]) => [p, stripRustComments(src)] as const);
  return (patternSource: string): string | null => {
    const alts = patternSource.split('|').map((a) => a.trim()).filter(Boolean);
    const probes: RegExp[] = [];
    for (const a of alts) {
      if (/^fn\s+[A-Za-z_][A-Za-z0-9_]*$/.test(a)) {
        probes.push(new RegExp(`\\b${a.replace(/\s+/g, '\\s+')}\\b`));
      } else if (/^[A-Za-z_][A-Za-z0-9_]*$/.test(a)) {
        // ★★ THE NAME MAY CARRY A MODULE PREFIX — `[A-Za-z0-9_]*` before it, not `\\s+` — and that
        //    relaxation is a MEASURED fix, 2026-12-29.  The W5 row for the pinned-pair realign claimed
        //    `grep -rn "propose_realign_anchors|pinned_realign_spans" rust/src` is EMPTY; the selector was
        //    then ported as `tkfdp_pinned_realign_spans` (the prefix is this module's own convention —
        //    `tkfdp_block_members`, `tkfdp_reassign_sweep`, …), so the row's literal grep returns FOUR hits
        //    while a `\\s+`-anchored probe matched nothing and the census stayed green on a false claim.
        // ⚠ Substring-in-the-NAME, never substring-anywhere: the `RUST_DEFINERS` anchor still stands, so a
        //    bare CALL SITE does not count as a peer.  That distinction is the point — a call site falsifies
        //    "grep returns nothing" but does NOT answer "is there a Rust peer", which is what these rows ask.
        // ⛔ And the definer anchor is NOT what excludes comment mentions — `stripRustComments` already did
        //    that before any probe runs.  The anchor's only remaining job is the call-site exclusion above,
        //    which is why loosening the NAME half costs nothing it was protecting.
        probes.push(new RegExp(`\\b${RUST_DEFINERS}\\s+[A-Za-z0-9_]*${a}\\b`));
      }
      // ⛔ Anything else — regex metacharacters, an attribute like `#[test]`, a prose fragment — is NOT
      //    probed. A claim scoped to one file ("readouts.rs has no #[test]") cannot be answered by a
      //    tree-wide search, and answering it anyway would produce a false failure on a correct row.
    }
    if (probes.length === 0) return null;
    for (const [p, src] of stripped) {
      for (const re of probes) {
        const m = re.exec(src);
        if (m) {
          const line = src.slice(0, m.index).split('\n').length;
          return `${p}:${line}: ${m[0]}`;
        }
      }
    }
    return null;
  };
}
