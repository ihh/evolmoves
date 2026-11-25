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
  file: string;
  layers: MovedLayer[];
}
export interface Classification {
  /** Cells whose FROZEN ANSWER changed — the re-baseline signal. */
  moved: CellChange[];
  /** Newly frozen cells (a first mint): reported, never counted against the ceiling. */
  added: string[];
  /** Deleted cells: reported here, but the authoritative refusal is cargo's INDEX-vs-disk set equality
   *  (`check_index_sync`), which fails on a deleted cell by design. */
  removed: string[];
  /** Cells whose file changed with every frozen sha IDENTICAL — provenance prose, not an answer. */
  provenanceOnly: string[];
  /** Files under the cells directory that could not be parsed as JSON on one side; surfaced rather than
   *  skipped (T-17), because an unparseable cell is a broken fixture either way. */
  unparseable: string[];
}

/** The `(layer → frozen identity)` map of one cell file: the sha256 of a file-backed artifact, or the
 *  literal for an INLINE one (`trajectory-digest` and `exit-code` are stored as values, not files). */
export function frozenIdentities(text: string): Map<string, string> {
  const cell = JSON.parse(text) as {
    artifacts?: Array<{ layer?: string; sha256?: string; value?: string }>;
  };
  const out = new Map<string, string>();
  for (const a of cell.artifacts ?? []) {
    if (!a.layer) continue;
    // A file-backed artifact carries BOTH `file` and `sha256`; an inline one carries `value`.  Either
    // way the identity is what a verify would compare, so a hand-edited artifact file moves the sha and
    // a hand-edited inline value moves the literal.
    out.set(a.layer, a.sha256 !== undefined ? `sha256:${a.sha256}` : `value:${a.value ?? ''}`);
  }
  return out;
}

/**
 * Classify one range's worth of cell-file changes.
 *
 * `before` / `after` map a repo-relative path to the file's text, or to `undefined` when the file does
 * not exist on that side.  The caller supplies only paths under the golden cells directory.
 */
export function classifyCellChanges(
  before: Map<string, string | undefined>,
  after: Map<string, string | undefined>,
): Classification {
  const result: Classification = { moved: [], added: [], removed: [], provenanceOnly: [], unparseable: [] };
  const paths = [...new Set([...before.keys(), ...after.keys()])].sort();
  for (const file of paths) {
    const b = before.get(file);
    const a = after.get(file);
    if (b === undefined && a === undefined) continue;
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
      if (from !== to) movedLayers.push({ layer, from, to });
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
    `  ${cc.file}\n${cc.layers.map(l => `      ${l.layer}: ${l.from} -> ${l.to}`).join('\n')}`;

  if (c.moved.length) {
    lines.push(`golden re-baseline guard: ${c.moved.length} cell(s) whose FROZEN ANSWER moved:`);
    lines.push(...c.moved.map(describe));
  } else {
    lines.push('golden re-baseline guard: no frozen answer moved in this range.');
  }
  for (const [label, xs] of [
    ['newly frozen (first mint — never counted against the ceiling)', c.added],
    ['deleted (cargo `check_index_sync` is the authoritative refusal)', c.removed],
    ['provenance-only edits (every frozen sha identical)', c.provenanceOnly],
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
