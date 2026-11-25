/**
 * W1-7 — THE RE-BASELINE GUARDRAIL: the pure decision.
 *
 * ⚠ This module imports NOTHING — no node builtin, no `import.meta` — because
 * `ts/__tests__/golden-rebaseline-guard.test.ts` imports it, and the repo is `"type": "module"` with
 * jest transforming to CommonJS: an `import.meta.url` at module scope (which the sibling CLI needs to
 * find the repo root, as `scripts/golden/mint.ts` does) would throw on import.  The git plumbing
 * therefore lives in `rebaseline-guard-cli.ts`.
 *
 * ⛔ WHY THIS EXISTS.  Golden verification is already gated transitively (CI's `cargo test --features
 * cli` runs the `golden_{mcmc,cli,kernel}.rs` tiers), so an ENGINE CHANGE cannot merge unnoticed.  What
 * is unguarded is the other direction: **re-baselining**.  A frozen cell's whole value is that it says
 * "this is the engine we certified", and the cheapest way to make a failing tier green is to re-mint or
 * `golden regen` the cells until it agrees — which converts a regression into a new certification, in a
 * diff that looks like data rather than like a behaviour change.  `golden regen` already demands a
 * `--reason` IN THE FIXTURE; this adds the COMMIT-level record and a ceiling on how many answers may
 * move at once without one.
 *
 * ★ THE SIGNAL IS THE FROZEN SHA, and that choice is MEASURED rather than obvious.  The tempting signal
 * is `minted.oracle == "rust-regen"` or a grown `history[]` — but those track a `golden regen` ONLY:
 * measured on this tree, `cli/import-sidecars` has `history: 0` after being minted TWICE, while
 * `mcmc/base-dna` carries `history: 2` from the γ-batch regens.  So a RE-MINT that moves the frozen
 * bytes is invisible to a history-based check, and a re-mint is exactly what an author reaches for
 * first.  Comparing `artifacts[].sha256` (and inline `value`s) sees every shape: regen, re-mint, and a
 * hand-edited artifact.
 *
 * ★ IT ALSO IGNORES WHAT IT SHOULD IGNORE.  A changed `note` / `gate_at_mint` / `cross_checks` — the
 * provenance prose, which this programme edits constantly — does not move a sha, so it is not a
 * re-baseline and does not fire.  A NEW cell is an ADDED file, not a moved answer, so freezing the
 * first tranche of a family never trips the guard.
 *
 * The pure half (everything exported below) is where the logic lives; the git plumbing at the bottom is
 * a thin shell, so the behaviour is unit-testable without a repository.
 */

/** The declared ceiling: more than this many cells whose frozen answer MOVED, in one range, needs an
 *  explicit `GOLDEN-REBASELINE:` line in a commit message.
 *
 *  ⚠ Deliberately NOT zero.  One answer moving is the ordinary consequence of a reviewed accuracy fix
 *  (the γ batch moved `logHR_bits` on 14 of 70 records across 4 cells and was right to); demanding the
 *  trailer every time would make it routine, and a routine attestation is not an attestation.  THREE
 *  cells moving in one range is the mass-rebaseline shape this guard exists to stop.  Every moved cell
 *  is REPORTED whether or not the threshold is crossed — the point is that it can never be silent. */
export const MAX_SILENT_MOVED_CELLS = 2;

/** The commit-message line that authorises a mass re-baseline.  A trailer rather than a flag: it lands
 *  in `git log`, which is where someone reading history later will look. */
export const REBASELINE_TRAILER = /^GOLDEN-REBASELINE:[ \t]*(\S.*)$/m;

export interface MovedLayer {
  layer: string;
  from: string;
  to: string;
}
export interface CellChange {
  /** The cell ID (e.g. `mcmc/base-dna`), not a path — see `classifyCellChanges`. */
  file: string;
  layers: MovedLayer[];
}
export interface Classification {
  /** Cells whose FROZEN ANSWER changed — the re-baseline signal. */
  moved: CellChange[];
  /** Newly frozen cells (a first mint): reported, never counted against the ceiling. */
  added: string[];
  /** Deleted cells: reported here, never counted against the ceiling.
   *
   *  ⚠ The backstop is NOT one mechanism, and an earlier version of this comment named the wrong one.
   *  `check_index_sync` refuses an ORPHANED artifact (a cell file deleted while its bytes remain) —
   *  but a clean deletion that also drops the INDEX entry is perfectly index-synced.  What refuses
   *  THAT is the per-family FLOORS in the cargo gates (`golden_mcmc.rs`'s `>= 4` chain cells and its
   *  `find(id == "mcmc/base-dna").expect(…)` lookups, `golden_cli.rs`'s `>= 31` content instruments
   *  and `>= 13` compared layers, `>= 24` kernel cells) — measured by a reviewer to have ZERO slack
   *  in the `cli` and `kernel` families, so deleting any one of those cells reddens cargo. */
  removed: string[];
  /** Cells whose file changed with every frozen identity IDENTICAL — provenance prose, not an answer. */
  provenanceOnly: string[];
  /** Cells byte-identical on both sides.  Counted, never listed: the range enumerates EVERY declared
   *  cell (it cannot trust git's rename detection), so most of them are untouched and naming them
   *  would bury the three buckets that matter. */
  unchanged: number;
  /** Files under the cells directory that could not be parsed as JSON on one side; surfaced rather than
   *  skipped (T-17), because an unparseable cell is a broken fixture either way. */
  unparseable: string[];
}

/**
 * The `(layer → frozen identity)` map of one cell file.
 *
 * ⛔ **TWO SCHEMAS, and missing the second one made 63% of the tier invisible.** A `GoldenCell`
 * (`mcmc`/`cli`) carries an `artifacts` array; a **`KernelCell`** (`kernel`) carries none — its frozen
 * answer is `oracle.values_hex`, the correctly-rounded bits of a high-precision reference. The first
 * version of this function read `artifacts` only, so all 24 kernel cells returned an EMPTY map, were
 * filed as `provenanceOnly`, and were reported under the label *"every frozen sha identical"* — a
 * sentence that is not merely wrong but unmeaning, since a kernel cell contains no sha256 at all
 * (Pattern 8). An adversarial review measured it; so did this author, while re-minting all 24.
 *
 * ⚠ A kernel cell cannot be `golden regen`-ed (that mode is refused for the family), so the only two
 * ways to make a failing one green are to RE-MINT it against a new oracle — which moves `values_hex`
 * — or to WIDEN its `known_defect` scope, which excuses more entries without moving a single frozen
 * value. Both are re-baselines, so both are identities here; the second is otherwise invisible to
 * everything (`kernel_question_digest` hashes probe‖params‖method‖dps‖bound, and
 * `derivation.generator_sha256` hashes the python SCRIPT).
 */
export function frozenIdentities(text: string): Map<string, string> {
  const cell = JSON.parse(text) as {
    artifacts?: Array<{ layer?: string; sha256?: string; value?: string }>;
    oracle?: { values_hex?: string[] };
    known_defect?: unknown;
  };
  const out = new Map<string, string>();
  for (const a of cell.artifacts ?? []) {
    if (!a.layer) continue;
    // ⚠ A file-backed artifact carries `file` + `sha256`; an inline one (`trajectory-digest`,
    // `exit-code`) carries `value` — and, MEASURED on all 7 of them, a `sha256` as well, so the first
    // branch always wins and the `value:` form is a fallback for a shape that does not occur today.
    // (An earlier comment here claimed "a hand-edited inline value moves the literal"; it does not —
    // the sha decides, which is the right answer and the wrong explanation.)
    out.set(a.layer, a.sha256 !== undefined ? `sha256:${a.sha256}` : `value:${a.value ?? ''}`);
  }
  // ── the KERNEL schema.
  const hex = cell.oracle?.values_hex;
  if (hex !== undefined) {
    // The identity is the full joined bit-string, compared exactly; the REPORT abbreviates it.
    out.set('oracle:values_hex', `hex[${hex.length}]:${hex.join('')}`);
  }
  if (cell.known_defect !== undefined && cell.known_defect !== null) {
    out.set('oracle:known_defect', `declared:${JSON.stringify(cell.known_defect)}`);
  }
  // ⚠ DELIBERATELY ASYMMETRIC: a cell with NO declaration contributes no entry at all, so
  // present → ABSENT reads as `(absent)` and is filtered out by `isStrictlyStronger` below.
  // Removing an excuse makes a cell STRICTER and can never be a re-baseline; adding or widening one
  // makes it weaker, which is precisely the move this guard exists to see.
  return out;
}

/**
 * Is this identity change one that can only make the cell STRICTER?
 *
 * Exactly one case today: a `known_defect` that goes from DECLARED to ABSENT.  Dropping an excuse
 * cannot bless anything — if the defect persists the cell fails `ENGINE INACCURATE` on the next
 * verify, and if it is genuinely fixed the cell is simply stronger than it was.  ⚠ The converse is
 * NOT symmetric and is deliberately reported: absent → declared, or a widened scope, excuses entries
 * that were being asserted, which is a re-baseline by another route and the only one a kernel cell
 * has (`WriteMode::Regen` is refused for that family).
 *
 * ★ MEASURED on real history: without this, the γ batch (`42468cda`) reports 7 moved cells rather
 * than 4 — the three extra being `known_defect` declarations it legitimately RESOLVED (#193/#194).
 */
function isStrictlyStronger(layer: string, from: string, to: string): boolean {
  return layer === 'oracle:known_defect' && from !== '(absent)' && to === '(absent)';
}

/** Abbreviate an identity for the report: a sha is already short, a joined bit-string is not. */
function showIdentity(v: string): string {
  return v.length <= 72 ? v : `${v.slice(0, 48)}…(${v.length} chars)`;
}

/**
 * Classify one range's worth of cell changes.
 *
 * `before` / `after` map a **CELL ID** to the file's text, or to `undefined` when the cell does not
 * exist on that side.
 *
 * ⛔ **KEYED ON THE ID, NOT THE PATH, and that is the fix for a measured laundering hole.** Keying on
 * the repo path made a `git mv` erase a re-baseline: the new path is `added` (never counted against
 * the ceiling), the old one is `removed` (also never counted) — and `git diff --name-only` reports
 * only the DESTINATION of a detected rename, so the old path never even entered the comparison.
 * MEASURED by two independent reviewers on the γ batch itself: `42468cda^..42468cda` exits 1 naming 4
 * moved cells, while the same four cells `git mv`-ed exit **0** with "no frozen answer moved".
 * Nothing else caught it — `input_digest` does not hash `spec.file`, and `check_index_sync` is green
 * on a rename.  With the id as the key a rename is correctly a non-event, and a rename that ALSO
 * moves the bytes is correctly a moved answer.
 */
export function classifyCellChanges(
  before: Map<string, string | undefined>,
  after: Map<string, string | undefined>,
): Classification {
  const result: Classification = { moved: [], added: [], removed: [], provenanceOnly: [], unchanged: 0, unparseable: [] };
  const ids = [...new Set([...before.keys(), ...after.keys()])].sort();
  for (const file of ids) {
    const b = before.get(file);
    const a = after.get(file);
    if (b === undefined && a === undefined) continue;
    if (b !== undefined && a !== undefined && b === a) {
      result.unchanged += 1;
      continue;
    }
    if (b === undefined) {
      result.added.push(file);
      continue;
    }
    if (a === undefined) {
      result.removed.push(file);
      continue;
    }
    let bi: Map<string, string>;
    let ai: Map<string, string>;
    try {
      bi = frozenIdentities(b);
      ai = frozenIdentities(a);
    } catch {
      result.unparseable.push(file);
      continue;
    }
    const layers = [...new Set([...bi.keys(), ...ai.keys()])].sort();
    const movedLayers: MovedLayer[] = [];
    for (const layer of layers) {
      const from = bi.get(layer) ?? '(absent)';
      const to = ai.get(layer) ?? '(absent)';
      if (from !== to && !isStrictlyStronger(layer, from, to)) movedLayers.push({ layer, from, to });
    }
    if (movedLayers.length) result.moved.push({ file, layers: movedLayers });
    else result.provenanceOnly.push(file);
  }
  return result;
}

/** Does any commit message in the range authorise a re-baseline, and with what reason? */
export function rebaselineReason(commitMessages: string[]): string | undefined {
  for (const m of commitMessages) {
    const hit = REBASELINE_TRAILER.exec(m);
    if (hit) return hit[1].trim();
  }
  return undefined;
}

export interface GuardVerdict {
  ok: boolean;
  report: string;
}

/** The whole decision, as a pure function of the classification and the commit messages. */
export function guardVerdict(c: Classification, commitMessages: string[]): GuardVerdict {
  const lines: string[] = [];
  const reason = rebaselineReason(commitMessages);
  const describe = (cc: CellChange) =>
    `  ${cc.file}\n${cc.layers.map(l => `      ${l.layer}: ${showIdentity(l.from)} -> ${showIdentity(l.to)}`).join('\n')}`;

  if (c.moved.length) {
    lines.push(`golden re-baseline guard: ${c.moved.length} cell(s) whose FROZEN ANSWER moved:`);
    lines.push(...c.moved.map(describe));
  } else {
    lines.push('golden re-baseline guard: no frozen answer moved in this range.');
  }
  lines.push(`  ${c.unchanged} cell(s) byte-identical (not listed).`);
  for (const [label, xs] of [
    ['newly frozen (first mint — never counted against the ceiling)', c.added],
    ['deleted (the cargo family floors are the refusal — see `Classification.removed`)', c.removed],
    ['provenance-only edits (every frozen identity identical)', c.provenanceOnly],
    ['UNPARSEABLE on one side', c.unparseable],
  ] as Array<[string, string[]]>) {
    if (xs.length) lines.push(`  ${xs.length} ${label}: ${xs.join(', ')}`);
  }
  if (c.unparseable.length) {
    lines.push(
      'FAIL: a cell file does not parse as JSON on one side of the range.  That is a broken fixture, ' +
        'and it is reported rather than skipped so it cannot hide a moved answer.',
    );
    return { ok: false, report: lines.join('\n') };
  }
  if (c.moved.length <= MAX_SILENT_MOVED_CELLS) {
    if (reason !== undefined) lines.push(`  (a GOLDEN-REBASELINE line is present and unnecessary here: ${reason})`);
    return { ok: true, report: lines.join('\n') };
  }
  if (reason !== undefined) {
    lines.push(`AUTHORISED by a GOLDEN-REBASELINE line in this range: ${reason}`);
    return { ok: true, report: lines.join('\n') };
  }
  lines.push(
    `FAIL: ${c.moved.length} frozen answers moved, which is more than MAX_SILENT_MOVED_CELLS=` +
      `${MAX_SILENT_MOVED_CELLS}, and no commit in this range carries a \`GOLDEN-REBASELINE:\` line.\n` +
      '\nA frozen cell says "this is the engine we certified".  Re-minting or `golden regen`-ing several ' +
      'at once converts a behaviour change into a new certification, in a diff that reads as data — so ' +
      'a range that does it must SAY SO, with the reason, in a commit message:\n' +
      '\n    GOLDEN-REBASELINE: <what moved the answer, and why the new one is right>\n' +
      '\n⛔ If you cannot write that line honestly, the cells are telling you something: an answer that ' +
      'moved without a deliberate, understood cause is the regression this tier exists to catch.',
  );
  return { ok: false, report: lines.join('\n') };
}
